"""按"近重复图片分组"切分数据集，避免同一张图横跨 train/val 造成精度虚高。

做法：
    1. 用感知哈希把近重复图归为一组
    2. 以"组"为单位整体分到某一个 split
    3. 按类别分布贪心分配，让各 split 的类别比例尽量接近目标
"""

from __future__ import annotations

import os
import random
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import dataset as ds
from .audit import _ahash


@dataclass
class SplitResult:
    out: Path
    counts: dict[str, int] = field(default_factory=dict)
    groups: int = 0
    duplicates_grouped: int = 0
    class_dist: dict[str, dict[str, int]] = field(default_factory=dict)


def _key(image: Path, mode: str, pattern: re.Pattern[str] | None) -> str:
    if mode == "none":
        return str(image)
    if mode == "stem":
        return image.stem
    if pattern is not None:
        m = pattern.search(image.stem)
        if m:
            return m.group(0)
    digest = _ahash(image)
    if digest:
        return digest
    return str(image)


def split(
    root: str | Path,
    out: str | Path,
    *,
    ratios: tuple[float, float, float] = (0.8, 0.2, 0.0),
    seed: int = 42,
    mode: str = "copy",
    group_by: str = "hash",
    prefix_pattern: str | None = None,
    stratify: bool = True,
) -> SplitResult:
    data = ds.load(root)
    if sum(ratios) <= 0:
        raise ValueError("ratios 之和必须大于 0")

    norm = tuple(r / sum(ratios) for r in ratios)
    splits = [name for name, r in zip(("train", "val", "test"), norm) if r > 0]
    weights = {name: r for name, r in zip(("train", "val", "test"), norm) if r > 0}

    pattern = re.compile(prefix_pattern) if prefix_pattern else None

    groups: dict[str, list[Path]] = {}
    for image in data.images:
        groups.setdefault(_key(image, group_by, pattern), []).append(image)

    gids = list(groups)
    random.Random(seed).shuffle(gids)

    # 预先统计每个组包含哪些类别，用于分层
    group_classes: dict[str, set[int]] = {}
    for gid in gids:
        classes: set[int] = set()
        for image in groups[gid]:
            for box in ds.read_labels(data.label_path(image)):
                classes.add(box.cls)
        group_classes[gid] = classes

    total_per_class = {c: sum(1 for g in gids if c in group_classes[g]) for c in set().union(*group_classes.values())} if group_classes else {}

    assignment: dict[str, str] = {}
    running: dict[str, dict[int, int]] = {name: {} for name in splits}
    running_groups: dict[str, int] = {name: 0 for name in splits}

    for gid in gids:
        candidates = splits
        if stratify and total_per_class:
            best = _best_split(gid, group_classes[gid], running, running_groups, weights, total_per_class, splits)
            candidates = [best]
        # 总量控制：优先给"离目标还差最多"的 split
        if len(candidates) == 1 and running_groups[candidates[0]] / max(1, len(gids)) > weights[candidates[0]] + 0.15:
            candidates = [s for s in splits if running_groups[s] / max(1, len(gids)) <= weights[s] + 0.05] or [candidates[0]]

        target = random.choice(candidates)
        assignment[gid] = target
        running_groups[target] += 1
        for cls in group_classes[gid]:
            running[target][cls] = running[target].get(cls, 0) + 1

    out_dir = Path(out).expanduser().resolve()
    result = SplitResult(out=out_dir, groups=len(gids))

    for name in splits:
        (out_dir / name / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / name / "labels").mkdir(parents=True, exist_ok=True)

    class_dist: dict[str, dict[str, int]] = {name: {} for name in splits}

    for gid, images in groups.items():
        name = assignment[gid]
        if len(images) > 1:
            result.duplicates_grouped += len(images) - 1

        for image in images:
            _place(image, out_dir / name / "images" / image.name, mode)
            label = data.label_path(image)
            if label.exists():
                _place(label, out_dir / name / "labels" / label.name, mode)
                for box in ds.read_labels(label):
                    class_dist[name][data.names.get(box.cls, f"class_{box.cls}")] = (
                        class_dist[name].get(data.names.get(box.cls, f"class_{box.cls}"), 0) + 1
                    )

        result.counts[name] = result.counts.get(name, 0) + len(images)

    result.class_dist = class_dist
    _write_yaml(out_dir, data.names, splits)
    return result


def _best_split(
    gid: str,
    classes: set[int],
    running: dict[str, dict[int, int]],
    running_groups: dict[str, int],
    weights: dict[str, float],
    total_per_class: dict[int, int],
    splits: list[str],
) -> str:
    scores: dict[str, float] = {}
    for name in splits:
        score = 0.0
        for cls in classes:
            want = weights[name] * total_per_class.get(cls, 0)
            have = running[name].get(cls, 0)
            deficit = (want - have) / max(1.0, total_per_class.get(cls, 1))
            score += deficit
        # 组数配额也纳入，避免 val 被塞满
        score -= 0.25 * (running_groups[name] / max(1, sum(running_groups.values()) + 1) - weights[name])
        scores[name] = score
    return max(scores, key=scores.get)


def _place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists():
        return
    if mode in {"hardlink", "link"}:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _write_yaml(out: Path, names: dict[int, str], splits: list[str]) -> None:
    lines = ["path: ."]
    for name in splits:
        lines.append(f"{name}: {name}/images")
    lines.append("names:")
    for i in sorted(names):
        lines.append(f"  {i}: {names[i]}")
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def distribution_table(result: SplitResult) -> str:
    """生成 markdown 表格，CLI 和 README 都能用。"""
    classes = sorted({c for d in result.class_dist.values() for c in d})
    head = "| 类别 | " + " | ".join(result.counts) + " |"
    sep = "| --- | " + " | ".join("---" for _ in result.counts) + " |"
    rows = [head, sep]
    for cls in classes:
        rows.append("| " + cls + " | " + " | ".join(str(result.class_dist.get(s, {}).get(cls, 0)) for s in result.counts) + " |")
    return "\n".join(rows)


def sizes(root: str | Path) -> dict[str, int]:
    """读目录里各 split 的图片数（给外部脚本做 sanity check）。"""
    root = Path(root)
    out: dict[str, int] = {}
    for name in ("train", "val", "test"):
        d = root / name / "images"
        if d.exists():
            out[name] = sum(1 for p in d.iterdir() if p.suffix.lower() in ds.IMAGE_SUFFIXES)
    return out
