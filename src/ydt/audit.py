"""数据集审计：把训练前的坑一次性查出来。

检查项：
    无标注图片 / 空标签 / 孤立标签 / 坏行
    框越界 / 超小框 / 极端长宽比 / 未知类别 / nc 与 names 数量
    重复图片（感知哈希），并单独判定**同一张图跨 train/val 泄漏**
    多边形标签按任务判定（task=detect 报错，task=seg 视为正常）
    类别不平衡 / 图片尺寸分布
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from . import dataset as ds

TINY_AREA = 0.001        # 相对面积小于 0.1% 视为超小框（640 输入下不足 20 像素）
EXTREME_RATIO = 8.0      # 宽高比超过 8:1 视为异常
IMBALANCE_RATIO = 5.0    # 最多类 / 最少类 超过 5 倍提示不平衡
BOUND_EPS = 1e-6


@dataclass
class Issue:
    level: str          # error / warn
    kind: str
    title: str
    count: int
    advice: str
    examples: list[str] = field(default_factory=list)


@dataclass
class AuditResult:
    root: Path
    images: int = 0
    label_files: int = 0
    instances: int = 0
    class_counts: dict[int, int] = field(default_factory=dict)
    class_names: dict[int, str] = field(default_factory=dict)
    missing_labels: int = 0
    empty_labels: int = 0
    orphan_labels: int = 0
    bad_lines: int = 0
    polygon_lines: int = 0
    out_of_bounds: int = 0
    tiny_boxes: int = 0
    extreme_ratios: int = 0
    unknown_classes: int = 0
    duplicate_groups: int = 0
    duplicate_images: int = 0
    cross_split_leaks: int = 0
    detect_rows: int = 0
    nc_mismatch: int = 0
    sizes: Counter = field(default_factory=Counter)
    split_counts: dict[str, int] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def has_error(self) -> bool:
        return any(issue.level == "error" and issue.count for issue in self.issues)

    @property
    def has_warning(self) -> bool:
        return any(issue.level == "warn" and issue.count for issue in self.issues)

    @property
    def verdict(self) -> str:
        if self.has_error:
            return "FAIL"
        if self.has_warning:
            return "WARN"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "images": self.images,
            "label_files": self.label_files,
            "instances": self.instances,
            "classes": len(self.class_counts),
            "class_counts": {self.class_names.get(k, str(k)): v for k, v in self.class_counts.items()},
            "missing_labels": self.missing_labels,
            "empty_labels": self.empty_labels,
            "orphan_labels": self.orphan_labels,
            "bad_lines": self.bad_lines,
            "polygon_lines": self.polygon_lines,
            "out_of_bounds": self.out_of_bounds,
            "tiny_boxes": self.tiny_boxes,
            "extreme_ratios": self.extreme_ratios,
            "unknown_classes": self.unknown_classes,
            "duplicate_groups": self.duplicate_groups,
            "duplicate_images": self.duplicate_images,
            "cross_split_leaks": self.cross_split_leaks,
            "detect_rows": self.detect_rows,
            "nc_mismatch": self.nc_mismatch,
            "sizes": {f"{w}x{h}": n for (w, h), n in self.sizes.most_common(10)},
            "splits": self.split_counts,
            "verdict": self.verdict,
            "issues": [
                {
                    "level": i.level,
                    "kind": i.kind,
                    "title": i.title,
                    "count": i.count,
                    "advice": i.advice,
                    "examples": i.examples,
                }
                for i in self.issues
            ],
        }


def audit(
    root: str | Path,
    *,
    hash_images: bool = True,
    max_examples: int = 5,
    task: str = "detect",
    tiny_area: float = TINY_AREA,
    max_aspect: float = EXTREME_RATIO,
    imbalance_ratio: float = IMBALANCE_RATIO,
) -> AuditResult:
    """体检一个 YOLO 数据集。

    task="detect"（默认）时多边形标签视为错误；task="seg" 时多边形视为正常，
    反而把纯检测行（5 列）提示出来，因为分割训练读不了它。
    tiny_area / max_aspect / imbalance_ratio 可按数据集特性放宽。
    """
    if task not in {"detect", "seg"}:
        raise ValueError(f"task 只支持 detect / seg，收到：{task}")
    if not 0 < tiny_area <= 1:
        raise ValueError("tiny_area 必须落在 (0, 1] 之间")
    if max_aspect < 1:
        raise ValueError("max_aspect 必须 >= 1")
    if imbalance_ratio < 1:
        raise ValueError("imbalance_ratio 必须 >= 1")

    data = ds.load(root)
    result = AuditResult(root=data.root, class_names=dict(data.names))
    result.images = len(data.images)
    result.split_counts = {k: len(v) for k, v in data.splits.items()}

    missing = empty = bad = oob = tiny = ratio = unknown = 0
    polygon_total = polygon_error = detect_rows = 0
    class_counts: Counter[int] = Counter()
    sizes: Counter[tuple[int, int]] = Counter()

    missing_examples: list[str] = []
    empty_examples: list[str] = []
    bad_examples: list[str] = []
    oob_examples: list[str] = []
    tiny_examples: list[str] = []
    ratio_examples: list[str] = []
    unknown_examples: list[str] = []
    polygon_examples: list[str] = []
    detect_examples: list[str] = []

    for image in data.images:
        label = data.label_path(image)

        try:
            with Image.open(image) as im:
                sizes[im.size] += 1
        except Exception:
            sizes[("unreadable", 0)] += 1  # 图片损坏，单独落进尺寸表里
            continue

        if not label.exists():
            missing += 1
            _add_example(missing_examples, _rel(image, data.root), max_examples)
            continue

        boxes, malformed = ds.parse_label_file(label)
        result.label_files += 1

        if malformed:
            bad += len(malformed)
            _add_example(bad_examples, _rel(label, data.root), max_examples, note=f"{len(malformed)} 行")

        if not boxes and not malformed:
            empty += 1
            _add_example(empty_examples, _rel(label, data.root), max_examples)

        for box in boxes:
            result.instances += 1
            class_counts[box.cls] += 1

            if box.points:
                polygon_total += 1
                if task == "detect":
                    polygon_error += 1
                    _add_example(polygon_examples, f"{_rel(label, data.root)}:{box.line_no}（{box.points} 点）", max_examples)
            elif task == "seg":
                # 分割任务读不了 5 列检测行，训练时同样会丢，只是方向相反
                detect_rows += 1
                _add_example(detect_examples, f"{_rel(label, data.root)}:{box.line_no}", max_examples)

            if data.names and box.cls not in data.names:
                unknown += 1
                _add_example(unknown_examples, f"{label.name}:{box.line_no} cls={box.cls}", max_examples)

            half_w, half_h = box.w / 2, box.h / 2
            if (
                box.x - half_w < -BOUND_EPS
                or box.x + half_w > 1 + BOUND_EPS
                or box.y - half_h < -BOUND_EPS
                or box.y + half_h > 1 + BOUND_EPS
                or box.w <= 0
                or box.h <= 0
            ):
                oob += 1
                _add_example(oob_examples, f"{label.name}:{box.line_no}", max_examples)
                continue

            if box.w * box.h < tiny_area:
                tiny += 1
                _add_example(tiny_examples, f"{label.name}:{box.line_no}", max_examples)

            if box.h > 0 and (box.w / box.h > max_aspect or box.h / box.w > max_aspect):
                ratio += 1
                _add_example(ratio_examples, f"{label.name}:{box.line_no}", max_examples)

    # 孤立标签：labels/ 目录里有 txt，但找不到对应图片
    orphan, orphan_examples = _find_orphan_labels(data, max_examples)

    split_of = _split_index(data)
    duplicates, dup_groups, dup_examples, leaks, leak_examples = (
        _find_duplicates(data.images, max_examples, split_of) if hash_images else (0, 0, [], 0, [])
    )

    # data.yaml 里 nc 和 names 数量对不上，训练会直接报错
    nc_mismatch = 0
    nc_examples: list[str] = []
    if data.nc is not None and data.names and data.nc != len(data.names):
        nc_mismatch = 1
        nc_examples.append(f"nc={data.nc}，names 实际 {len(data.names)} 个")

    result.class_counts = dict(class_counts)
    result.sizes = sizes
    result.missing_labels = missing
    result.empty_labels = empty
    result.bad_lines = bad
    result.polygon_lines = polygon_total
    result.out_of_bounds = oob
    result.tiny_boxes = tiny
    result.extreme_ratios = ratio
    result.unknown_classes = unknown
    result.orphan_labels = orphan
    result.duplicate_images = duplicates
    result.duplicate_groups = dup_groups
    result.cross_split_leaks = leaks
    result.detect_rows = detect_rows
    result.nc_mismatch = nc_mismatch

    result.issues = _build_issues(result, {
        "missing": (missing, missing_examples),
        "empty": (empty, empty_examples),
        "bad": (bad, bad_examples),
        "polygon": (polygon_error, polygon_examples),
        "orphan": (orphan, orphan_examples),
        "oob": (oob, oob_examples),
        "tiny": (tiny, tiny_examples),
        "ratio": (ratio, ratio_examples),
        "unknown": (unknown, unknown_examples),
        "dup": (duplicates, dup_examples),
        "leak": (leaks, leak_examples),
        "detect_rows": (detect_rows, detect_examples),
        "nc": (nc_mismatch, nc_examples),
    }, task=task, tiny_area=tiny_area, max_aspect=max_aspect)

    imbalance = _imbalance(result, ratio=imbalance_ratio)
    if imbalance:
        result.issues.append(imbalance)

    return result


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _add_example(bucket: list[str], value: object, limit: int, *, note: str = "") -> None:
    if len(bucket) >= limit:
        return
    text = str(value)
    bucket.append(f"{text}（{note}）" if note else text)


def _find_orphan_labels(data: ds.Dataset, limit: int) -> tuple[int, list[str]]:
    labels_root = data.root / "labels"
    if not labels_root.exists():
        return 0, []

    expected = {str(data.label_path(img)).casefold() for img in data.images}
    orphans: list[str] = []
    count = 0
    for txt in labels_root.rglob("*.txt"):
        if str(txt).casefold() in expected:
            continue
        count += 1
        if len(orphans) < limit:
            orphans.append(str(txt.relative_to(data.root)))
    return count, orphans


def _ahash(path: Path, size: int = 8) -> str | None:
    try:
        with Image.open(path) as im:
            gray = im.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            pixels = gray.tobytes()  # 8x8 灰度图，每像素一字节
    except Exception:
        return None

    avg = sum(pixels) / len(pixels)
    return "".join("1" if p > avg else "0" for p in pixels)


def _find_duplicates(
    images: list[Path],
    limit: int,
    split_of: dict[str, set[str]] | None = None,
) -> tuple[int, int, list[str], int, list[str]]:
    """返回 (重复图数, 重复组数, 重复样例, 跨 split 泄漏图数, 泄漏样例)。"""
    buckets: dict[str, list[Path]] = defaultdict(list)
    for image in images:
        digest = _ahash(image)
        if digest:
            buckets[digest].append(image)

    duplicate_images = 0
    groups = 0
    examples: list[str] = []
    leaks = 0
    leak_examples: list[str] = []

    for paths in buckets.values():
        if len(paths) < 2:
            continue
        groups += 1
        duplicate_images += len(paths) - 1
        if len(examples) < limit:
            name = paths[0].name
            examples.append(f"{name} 等 {len(paths)} 张")

        if not split_of:
            continue
        spans = set()
        for path in paths:
            spans |= split_of.get(_key(path), set())
        if len(spans) > 1:
            leaks += len(paths)
            if len(leak_examples) < limit:
                leak_examples.append(
                    f"{paths[0].name} 等 {len(paths)} 张：" + " + ".join(sorted(spans))
                )

    return duplicate_images, groups, examples, leaks, leak_examples


def _key(path: Path) -> str:
    try:
        return str(path.resolve()).casefold()
    except OSError:
        return str(path).casefold()


def _split_index(data: ds.Dataset) -> dict[str, set[str]]:
    """图片路径 → 它出现在哪些 split；用来识别跨 split 的同一张图。"""
    index: dict[str, set[str]] = defaultdict(set)
    for name, paths in data.splits.items():
        for path in paths:
            index[_key(path)].add(name)
    return dict(index)


def _imbalance(result: AuditResult, *, ratio: float = IMBALANCE_RATIO) -> Issue | None:
    if not result.class_counts:
        return None

    counts = list(result.class_counts.values())
    missing_classes = [i for i in result.class_names if i not in result.class_counts]
    top = max(counts)
    low = min(counts)

    if missing_classes:
        names = ", ".join(result.class_names[i] for i in missing_classes[:5])
        return Issue(
            level="warn",
            kind="empty_class",
            title="有类别在数据集中一个实例都没有",
            count=len(missing_classes),
            advice=f"检查是否漏标注：{names}。训练时这些类别的 mAP 会直接为 0。",
            examples=names.split(", "),
        )

    if low == 0:
        return None

    if top / low >= ratio:
        worst = max(result.class_counts, key=result.class_counts.get)
        rarest = min(result.class_counts, key=result.class_counts.get)
        return Issue(
            level="warn",
            kind="imbalance",
            title="类别分布不平衡",
            count=top - low,
            advice=(
                f"最多的是「{result.class_names.get(worst, worst)}」{top} 个，"
                f"最少的是「{result.class_names.get(rarest, rarest)}」{low} 个，"
                f"相差 {top / low:.1f} 倍。建议补样本或开类别权重。"
            ),
            examples=[f"{result.class_names.get(worst, worst)}: {top}", f"{result.class_names.get(rarest, rarest)}: {low}"],
        )
    return None


def _build_issues(
    result: AuditResult,
    stats: dict[str, tuple[int, list[str]]],
    *,
    task: str = "detect",
    tiny_area: float = TINY_AREA,
    max_aspect: float = EXTREME_RATIO,
) -> list[Issue]:
    def issue(level: str, kind: str, title: str, count: int, advice: str, examples: list[str]) -> Issue | None:
        return Issue(level=level, kind=kind, title=title, count=count, advice=advice, examples=examples) if count else None

    candidates = [
        issue("error", "leakage", "同一张图同时出现在不同 split（数据泄漏）", stats["leak"][0],
              "感知哈希判定是同一张图，却分布在 train / val（或 test）两侧。这是 val mAP 虚高最常见的原因："
              "同一张图在 train 里见过，val 上自然全中。用 `ydt split` 按组重新切分，同一组图只会落在同一侧。",
              stats["leak"][1]),
        issue("error", "nc_mismatch", "data.yaml 的 nc 与 names 数量不一致", stats["nc"][0],
              "ultralytics 会按 names 的长度建类别表，nc 写错会让类别 id 整体错位或直接报错。"
              "把 nc 改成 `len(names)`，或补齐 names。", stats["nc"][1]),
        issue("error", "polygon", "标签是多边形（分割格式），不是检测框", stats["polygon"][0],
              "每行有 2n+1 个数字，是 YOLO-seg 的多边形导出。检测任务读这种标签会解析错位；"
              "跑 `ydt seg2box` 转成外接框，或改用分割任务训练（`ydt audit --task seg`）。", stats["polygon"][1]),
        issue("error", "bad_line", "标签文件里有无法解析的行", stats["bad"][0],
              "这些行不是 `类别 x y w h` 五列格式，训练时会被静默丢弃，务必修正。", stats["bad"][1]),
        issue("error", "out_of_bounds", "标注框超出图像边界", stats["oob"][0],
              "框的坐标应当归一化到 [0,1]。越界通常是标注工具导出错误，或做了裁剪没同步改标签。", stats["oob"][1]),
        issue("error", "orphan_label", "存在没有对应图片的标签", stats["orphan"][0],
              "`labels/` 下有 txt 却找不到同名图片，通常是删图没删标签，或 images/labels 目录结构不对。", stats["orphan"][1]),
        issue("error", "unknown_class", "标注里的类别 id 不在 names 里", stats["unknown"][0],
              "类别 id 超出 data.yaml 的 names 范围，训练会直接报错或错位。", stats["unknown"][1]),
        issue("warn", "detect_row", "分割任务里出现纯检测框标签", stats["detect_rows"][0],
              f"当前按 --task seg 体检。这 {stats['detect_rows'][0]} 行只有 5 列，是检测格式，"
              "分割训练读不了，会被丢弃。要么用 `ydt seg2box` 的方向相反操作补多边形，要么改回检测任务。",
              stats["detect_rows"][1]),
        issue("warn", "missing_label", "图片没有对应标签文件", stats["missing"][0],
              "这些图会被当作纯背景训练（负样本）。如果不是故意的，会造成漏标。", stats["missing"][1]),
        issue("warn", "empty_label", "标签文件存在但没有任何有效框", stats["empty"][0],
              "空标签等价于负样本；确认这些图里真的没有目标。", stats["empty"][1]),
        issue("warn", "duplicate", "存在重复图片", stats["dup"][0],
              "感知哈希判定为同一张图。若它们还在同一个 split 内，属于冗余样本；跨 split 的情况会单独报 error。", stats["dup"][1]),
        issue("warn", "tiny_box", "存在超小标注框", stats["tiny"][0],
              f"框面积小于整图的 {tiny_area:.1%}，训练时几乎学不到；确认不是误标或分辨率过低。"
              "小目标数据集可用 `--min-box-area` 放宽。", stats["tiny"][1]),
        issue("warn", "extreme_ratio", "存在极端长宽比的框", stats["ratio"][0],
              f"宽高比超过 {max_aspect:.0f}:1，可能是把长条物体框成了一整行，或坐标写反。"
              "可用 `--max-aspect` 调整阈值。", stats["ratio"][1]),
    ]

    issues = [i for i in candidates if i is not None]

    unreadable = result.sizes.get(("unreadable", 0), 0)
    if unreadable:
        issues.append(Issue(
            level="error", kind="unreadable", title="有图片无法读取",
            count=unreadable, advice="文件可能损坏或扩展名与实际格式不符，训练时会报错。",
            examples=[],
        ))

    return issues
