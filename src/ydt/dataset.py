"""数据集发现与标签读取。

兼容两种常见结构：
1. 带 data.yaml 的标准 YOLO 数据集（train/val/test 字段指向目录或 txt 列表）
2. 只有 images/ + labels/ 的裸目录

不依赖 ultralytics，解析逻辑自己实现，方便在纯 CPU 机器上跑体检。
"""

from __future__ import annotations

import configparser
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# 常见 YOLO 数据集里的权重/缓存目录，不该算进样本
_SKIP_DIRS = {".git", "__pycache__", "weights", "runs", "wandb"}


class DatasetError(RuntimeError):
    """目录结构不符合预期。"""


@dataclass
class LabelBox:
    """一行 YOLO 标注。

    points > 0 表示这行是多边形（分割格式），x/y/w/h 已按外接框算好。
    """

    cls: int
    x: float
    y: float
    w: float
    h: float
    line_no: int
    raw: str
    points: int = 0


@dataclass
class Dataset:
    root: Path
    images: list[Path] = field(default_factory=list)
    names: dict[int, str] = field(default_factory=dict)
    yaml_path: Path | None = None
    splits: dict[str, list[Path]] = field(default_factory=dict)
    nc: int | None = None  # data.yaml 里的类别数，用于和 names 长度交叉校验

    @property
    def image_count(self) -> int:
        return len(self.images)

    def label_path(self, image: Path) -> Path:
        """按 YOLO 约定推断标签路径：images/ → labels/，扩展名换 .txt。"""
        parts = list(image.parts)
        for i, part in enumerate(parts):
            if part.lower() in {"images", "image", "imgs", "jpegimages"}:
                parts[i] = "labels"
                return Path(*parts).with_suffix(".txt")
        return image.with_suffix(".txt")

    def iter_pairs(self) -> Iterator[tuple[Path, Path, list[LabelBox]]]:
        for image in self.images:
            path = self.label_path(image)
            yield image, path, read_labels(path)


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError:  # pragma: no cover - 依赖缺失时给出明确提示
        raise DatasetError("读取 data.yaml 需要 PyYAML：pip install pyyaml") from None

    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _resolve(base: Path, value: object) -> list[Path]:
    """把 yaml 里的 train/val/test 字段解析成路径列表。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: list[Path] = []
        for item in value:
            out += _resolve(base, item)
        return out

    p = Path(str(value))
    p = p if p.is_absolute() else (base / p)
    p = p.resolve()

    if p.is_file() and p.suffix.lower() == ".txt":
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines()]
        return [Path(ln) if Path(ln).is_absolute() else (base / ln) for ln in lines if ln]
    return [p]


def _walk_images(base: Path) -> Iterator[Path]:
    if base.is_file():
        if base.suffix.lower() in IMAGE_SUFFIXES:
            yield base
        return
    if not base.exists():
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d.lower() not in _SKIP_DIRS]
        for name in filenames:
            if Path(name).suffix.lower() in IMAGE_SUFFIXES:
                yield Path(dirpath) / name


def load(root: str | Path) -> Dataset:
    """加载数据集：优先 data.yaml，其次 images/ 目录。"""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        raise DatasetError(f"路径不存在：{root}")

    yaml_path = root if root.is_file() and root.suffix in {".yaml", ".yml"} else root / "data.yaml"
    if root.is_file() and root.suffix not in {".yaml", ".yml"}:
        raise DatasetError(f"请传入数据集目录或 data.yaml，而不是：{root.name}")

    if yaml_path.exists():
        cfg = _load_yaml(yaml_path)
        base = Path(cfg.get("path") or yaml_path.parent)
        base = base if base.is_absolute() else (yaml_path.parent / base)
        base = base.resolve()

        raw_names = cfg.get("names")
        names = _parse_names(raw_names)
        nc = _parse_nc(cfg.get("nc"))

        splits: dict[str, list[Path]] = {}
        images: list[Path] = []
        for key in ("train", "val", "test"):
            paths = _resolve(base, cfg.get(key))
            if not paths:
                continue
            found = [img for p in paths for img in _walk_images(p)]
            splits[key] = found
            images += found

        if not images:
            raise DatasetError(f"{yaml_path.name} 里没有解析到任何图片路径")

        unique = _dedupe(images)
        return Dataset(root=root, images=unique, names=names, yaml_path=yaml_path, splits=splits, nc=nc)

    images_dir = root / "images"
    if images_dir.exists():
        images = _dedupe(list(_walk_images(images_dir)))
        if not images:
            raise DatasetError(f"{images_dir} 里没有图片")
        return Dataset(root=root, images=images, names={})

    raise DatasetError(
        f"{root} 既没有 data.yaml，也没有 images/ 目录。\n"
        "请传入标准 YOLO 数据集根目录，或直接指定 data.yaml。"
    )


def _parse_names(raw: object) -> dict[int, str]:
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    if isinstance(raw, (list, tuple)):
        return {i: str(v) for i, v in enumerate(raw)}
    return {}


def _parse_nc(raw: object) -> int | None:
    """data.yaml 里的 nc；写成字符串或浮点也认，写错就当作没写。"""
    try:
        value = int(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _dedupe(paths: Iterable[Path]) -> list[Path]:
    seen: dict[str, Path] = {}
    for p in paths:
        seen.setdefault(str(p).casefold(), p)
    return sorted(seen.values(), key=lambda p: str(p).lower())


def read_labels(path: Path) -> list[LabelBox]:
    """读标签文件；不存在或格式错误的行会被跳过（错误由审计单独统计）。"""
    if not path.exists():
        return []

    boxes: list[LabelBox] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        boxes.append(LabelBox(cls=cls, x=x, y=y, w=w, h=h, line_no=line_no, raw=line))
    return boxes


def parse_label_file(path: Path) -> tuple[list[LabelBox], list[tuple[int, str]]]:
    """严格解析：返回 (有效框, 坏行列表)，供审计统计 malformed。

    兼容两种行：
        class x y w h                        检测框
        class x1 y1 x2 y2 ... xn yn          多边形（分割导出），按外接框处理
    """
    if not path.exists():
        return [], []

    boxes: list[LabelBox] = []
    bad: list[tuple[int, str]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return [], []

    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        try:
            cls = int(float(parts[0]))
            nums = [float(v) for v in parts[1:]]
        except (ValueError, IndexError):
            bad.append((line_no, line))
            continue
        if not all(map(_is_finite, nums)):
            bad.append((line_no, line))
            continue

        if len(parts) == 5:
            x, y, w, h = nums
            boxes.append(LabelBox(cls=cls, x=x, y=y, w=w, h=h, line_no=line_no, raw=line))
            continue

        if len(nums) >= 6 and len(nums) % 2 == 0:
            xs, ys = nums[0::2], nums[1::2]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            w, h = x1 - x0, y1 - y0
            boxes.append(LabelBox(
                cls=cls,
                x=(x0 + x1) / 2,
                y=(y0 + y1) / 2,
                w=w, h=h,
                line_no=line_no,
                raw=line,
                points=len(xs),
            ))
            continue

        bad.append((line_no, line))
    return boxes, bad


def _is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def read_data_yaml(root: str | Path) -> dict:
    """单独读取 data.yaml（转换器写完后自检用）。"""
    path = Path(root) / "data.yaml"
    if not path.exists():
        return {}
    try:
        return _load_yaml(path)
    except Exception:
        return {}
