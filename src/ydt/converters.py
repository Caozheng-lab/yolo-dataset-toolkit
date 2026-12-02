"""常见标注格式 → YOLO 格式转换。

支持：
    COCO (annotations/*.json)
    Pascal VOC (Annotations/*.xml + JPEGImages/)
    LabelMe (*.json)

输出统一结构：
    out/images/   图片（默认复制，可用 --link 改为硬链接省磁盘）
    out/labels/   同名 .txt
    out/data.yaml
"""

from __future__ import annotations

import json
import os
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image


@dataclass
class ConvertResult:
    out: Path
    images: int = 0
    boxes: int = 0
    names: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    @property
    def class_count(self) -> int:
        return len(self.names)


def _safe_filename(value: str, *, context: str) -> str:
    """Reject paths and ambiguous names before using annotation-controlled filenames.

    Conversion intentionally writes a flat images/labels directory, so only a
    single safe filename is accepted. This prevents ../ traversal and collisions
    caused by silently discarding parent directories.
    """
    candidate = Path(value)
    if (not value or candidate.is_absolute() or candidate.name != value
            or value in {".", ".."} or "/" in value or "\\" in value):
        raise ValueError(f"{context}: 不安全或不支持的文件名 {value!r}")
    return value


def _prepare(out: Path) -> tuple[Path, Path]:
    img_dir = out / "images"
    lbl_dir = out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    return img_dir, lbl_dir


def _place(src: Path, dst_dir: Path, mode: str) -> Path:
    dst = dst_dir / src.name
    if dst.exists():
        return dst
    if mode == "link":
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass  # 跨盘或文件系统不支持时退回复制
    shutil.copy2(src, dst)
    return dst


def _clip(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _write_labels(path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _write_yaml(out: Path, names: list[str]) -> None:
    lines = ["path: .", "train: images", "val: images", "names:"]
    for i, name in enumerate(names):
        lines.append(f"  {i}: {name}")
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[float, float, float, float] | None:
    if w <= 0 or h <= 0:
        return None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, y1 = max(x1, 0.0), max(y1, 0.0)
    x2, y2 = min(x2, float(w)), min(y2, float(h))

    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    if bw <= 0 or bh <= 0:
        return None
    cx = _clip((x1 + x2) / 2 / w)
    cy = _clip((y1 + y2) / 2 / h)
    return cx, cy, _clip(bw), _clip(bh)


# ---------------------------------------------------------------- COCO

def coco_to_yolo(
    annotation: str | Path,
    images_dir: str | Path,
    out: str | Path,
    *,
    mode: str = "copy",
    include_empty: bool = True,
) -> ConvertResult:
    ann_path = Path(annotation).expanduser().resolve()
    src_dir = Path(images_dir).expanduser().resolve()
    out_dir = Path(out).expanduser().resolve()
    img_dir, lbl_dir = _prepare(out_dir)

    payload = json.loads(ann_path.read_text(encoding="utf-8"))
    result = ConvertResult(out=out_dir)

    categories = sorted(payload.get("categories", []), key=lambda c: c["id"])
    result.names = [c["name"] for c in categories]
    cat_to_idx = {c["id"]: i for i, c in enumerate(categories)}

    anns: dict[int, list[dict]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        if ann.get("iscrowd"):
            result.skipped.append(f"ann {ann.get('id')}: iscrowd")
            continue
        if "bbox" not in ann:
            result.skipped.append(f"ann {ann.get('id')}: 无 bbox（只有分割）")
            continue
        if ann.get("category_id") not in cat_to_idx:
            result.skipped.append(f"ann {ann.get('id')}: 未知类别 {ann.get('category_id')}")
            continue
        anns[ann["image_id"]].append(ann)

    done: set[str] = set()
    for img in payload.get("images", []):
        name = _safe_filename(str(img.get("file_name", "")), context="COCO file_name")
        if name in done:
            result.skipped.append(f"{name}: 重名，已跳过")
            continue
        done.add(name)

        src = src_dir / name
        if not src.exists():
            result.skipped.append(f"{name}: 图片不存在")
            continue

        width, height = img.get("width"), img.get("height")
        if not width or not height:
            with Image.open(src) as im:
                width, height = im.size

        rows = []
        for ann in anns.get(img.get("id"), []):
            x, y, bw, bh = ann["bbox"]
            box = _xyxy_to_yolo(x, y, x + bw, y + bh, width, height)
            if box is None:
                result.skipped.append(f"{name}: 退化框")
                continue
            rows.append((cat_to_idx[ann["category_id"]], *box))

        if not rows and not include_empty:
            continue

        _place(src, img_dir, mode)
        _write_labels(lbl_dir / (Path(name).stem + ".txt"), rows)
        result.images += 1
        result.boxes += len(rows)

    _write_yaml(out_dir, result.names)
    return result


# ---------------------------------------------------------------- VOC

def voc_to_yolo(
    voc_root: str | Path,
    out: str | Path,
    *,
    mode: str = "copy",
) -> ConvertResult:
    root = Path(voc_root).expanduser().resolve()
    ann_dir = root / "Annotations"
    src_dir = root / "JPEGImages"
    if not ann_dir.exists() or not src_dir.exists():
        raise FileNotFoundError(f"{root} 需要包含 Annotations/ 与 JPEGImages/")

    out_dir = Path(out).expanduser().resolve()
    img_dir, lbl_dir = _prepare(out_dir)
    result = ConvertResult(out=out_dir)

    xmls = sorted(ann_dir.glob("*.xml"))
    names_set = set()
    parsed = []
    for xml in xmls:
        try:
            tree = ET.parse(xml)
        except ET.ParseError:
            result.skipped.append(f"{xml.name}: XML 解析失败")
            continue
        node = tree.getroot()
        objects = []
        for obj in node.findall("object"):
            label = (obj.findtext("name") or "").strip()
            box = obj.find("bndbox")
            if not label or box is None:
                continue
            try:
                x1 = float(box.findtext("xmin"))
                y1 = float(box.findtext("ymin"))
                x2 = float(box.findtext("xmax"))
                y2 = float(box.findtext("ymax"))
            except (TypeError, ValueError):
                result.skipped.append(f"{xml.name}: 坐标缺失")
                continue
            objects.append((label, x1, y1, x2, y2))
            names_set.add(label)
        size = node.find("size")
        try:
            width = int(float(size.findtext("width")))
            height = int(float(size.findtext("height")))
        except (AttributeError, TypeError, ValueError):
            width = height = 0

        filename = (node.findtext("filename") or xml.stem + ".jpg").strip()
        parsed.append((xml, filename, width, height, objects))

    result.names = sorted(names_set)
    idx = {name: i for i, name in enumerate(result.names)}

    for xml, filename, width, height, objects in parsed:
        try:
            filename = _safe_filename(filename, context=f"VOC {xml.name}")
        except ValueError as exc:
            result.skipped.append(str(exc))
            continue
        src = src_dir / filename
        if not src.exists():
            candidates = list(src_dir.glob(Path(filename).stem + ".*"))
            if not candidates:
                result.skipped.append(f"{filename}: 图片不存在")
                continue
            src, filename = candidates[0], candidates[0].name

        if not width or not height:
            with Image.open(src) as im:
                width, height = im.size

        rows = []
        for label, x1, y1, x2, y2 in objects:
            box = _xyxy_to_yolo(x1, y1, x2, y2, width, height)
            if box is None:
                result.skipped.append(f"{filename}: 退化框 {label}")
                continue
            rows.append((idx[label], *box))

        _place(src, img_dir, mode)
        _write_labels(lbl_dir / (Path(filename).stem + ".txt"), rows)
        result.images += 1
        result.boxes += len(rows)

    _write_yaml(out_dir, result.names)
    return result


# ---------------------------------------------------------------- LabelMe

def labelme_to_yolo(
    labelme_dir: str | Path,
    out: str | Path,
    *,
    mode: str = "copy",
) -> ConvertResult:
    root = Path(labelme_dir).expanduser().resolve()
    out_dir = Path(out).expanduser().resolve()
    img_dir, lbl_dir = _prepare(out_dir)
    result = ConvertResult(out=out_dir)

    jsons = sorted(root.rglob("*.json"))
    if not jsons:
        raise FileNotFoundError(f"{root} 下没有找到 LabelMe 的 json")

    items = []
    names_set = set()
    for js in jsons:
        try:
            payload = json.loads(js.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result.skipped.append(f"{js.name}: JSON 解析失败")
            continue
        shapes = payload.get("shapes") or []
        image_path = payload.get("imagePath") or ""
        if not shapes:
            continue
        for shape in shapes:
            if shape.get("shape_type") not in {"rectangle", "polygon"}:
                continue
            names_set.add(str(shape.get("label", "")).strip())
        items.append((js, payload, image_path, shapes))

    result.names = sorted(n for n in names_set if n)
    idx = {name: i for i, name in enumerate(result.names)}

    for js, payload, image_path, shapes in items:
        try:
            if image_path:
                image_path = _safe_filename(str(image_path), context=f"LabelMe {js.name} imagePath")
        except ValueError as exc:
            result.skipped.append(str(exc))
            continue
        src = (js.parent / image_path) if image_path else None
        if src is None or not src.exists():
            candidates = [p for p in js.parent.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
            src = candidates[0] if candidates else None
        if src is None or not src.exists():
            result.skipped.append(f"{js.name}: 找不到对应图片")
            continue

        width = payload.get("imageWidth")
        height = payload.get("imageHeight")
        if not width or not height:
            with Image.open(src) as im:
                width, height = im.size

        rows = []
        for shape in shapes:
            label = str(shape.get("label", "")).strip()
            points = shape.get("points") or []
            if label not in idx or len(points) < 2:
                continue
            xs = [float(p[0]) for p in points]
            ys = [float(p[1]) for p in points]
            box = _xyxy_to_yolo(min(xs), min(ys), max(xs), max(ys), width, height)
            if box is None:
                continue
            rows.append((idx[label], *box))

        _place(src, img_dir, mode)
        _write_labels(lbl_dir / (js.stem + ".txt"), rows)
        result.images += 1
        result.boxes += len(rows)

    _write_yaml(out_dir, result.names)
    return result


# ---------------------------------------------------------------- YOLO-seg → 检测框

def yolo_seg_to_box(
    root: str | Path,
    out: str | Path,
    *,
    mode: str = "copy",
) -> ConvertResult:
    """把 YOLO-seg 的多边形标签转成检测外接框，目录结构原样保留。"""
    from . import dataset as ds

    data = ds.load(root)
    out_dir = Path(out).expanduser().resolve()
    result = ConvertResult(out=out_dir)

    for image in data.images:
        label = data.label_path(image)
        if not label.exists():
            continue
        boxes, _bad = ds.parse_label_file(label)

        rel_img = image.relative_to(data.root)
        dst_img = out_dir / rel_img
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        _place(image, dst_img.parent, mode)

        dst_lbl = out_dir / label.relative_to(data.root)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        _write_labels(
            dst_lbl,
            [(b.cls, _clip(b.x), _clip(b.y), _clip(b.w), _clip(b.h)) for b in boxes],
        )
        result.images += 1
        result.boxes += len(boxes)

    result.names = [data.names[i] for i in sorted(data.names)] if data.names else []

    lines = ["path: ."]
    for key, images in data.splits.items():
        parents = {p.parent for p in images}
        if len(parents) == 1:
            try:
                lines.append(f"{key}: {(parents.pop().relative_to(data.root)).as_posix()}")
            except ValueError:
                lines.append(f"{key}: images")
    lines.append("names:")
    for i in sorted(data.names):
        lines.append(f"  {i}: {data.names[i]}")
    (out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------- 统一入口

def detect_format(path: str | Path) -> str:
    """按目录内容猜格式，供 CLI 自动分派。"""
    p = Path(path).expanduser()
    if p.is_file() and p.suffix.lower() == ".json":
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if "images" in payload and "annotations" in payload:
                return "coco"
        except json.JSONDecodeError:
            pass
        return "labelme"
    if (p / "Annotations").exists() and (p / "JPEGImages").exists():
        return "voc"
    if p.is_dir() and any(p.glob("*.json")):
        return "labelme"
    return "unknown"
