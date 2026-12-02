"""可疑标注可视化：把有问题的框画出来，拼成缩略图网格。

体检（`ydt audit`）告的是数字，这一层解决「到底是哪几张图」——人眼扫一遍网格，
就能判断是标注工具的问题，还是数据本身就长这样。

只依赖 Pillow，不装 matplotlib，输出单张或多张 PNG，直接贴进 issue / README。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import dataset as ds

TINY_AREA = 0.001
EXTREME_RATIO = 8.0

# 问题代码 → 画在图上的短标签（只用 ASCII，避免缺字库时画出方块）
SHORT = {
    "oob": "OOB",
    "polygon": "POLY",
    "unknown": "CLS",
    "bad": "BADLINE",
    "tiny": "TINY",
    "ratio": "RATIO",
    "missing": "NOLABEL",
    "empty": "EMPTY",
}
ERROR_KINDS = {"oob", "polygon", "unknown", "bad"}
BOX_KINDS = {"oob", "polygon", "unknown", "tiny", "ratio"}

_COLORS = {
    "error": (220, 38, 38),
    "warn": (234, 140, 0),
    "normal": (90, 94, 102),
}


@dataclass
class Finding:
    """一张图 + 它命中的问题 + 需要高亮的框。"""

    image: Path
    kinds: list[str] = field(default_factory=list)
    boxes: list[tuple[ds.LabelBox, str]] = field(default_factory=list)
    label: Path | None = None

    @property
    def worst(self) -> str:
        return "error" if any(k in ERROR_KINDS for k in self.kinds) else "warn"


@dataclass
class InspectResult:
    out: Path
    sheets: list[Path] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    scanned: int = 0
    total_problem: int = 0


def collect(
    root: str | Path,
    *,
    limit: int = 16,
    only: set[str] | None = None,
    tiny_area: float = TINY_AREA,
    max_aspect: float = EXTREME_RATIO,
) -> tuple[list[Finding], int]:
    """扫描数据集，返回 (按严重程度排序的问题图, 问题图总数)。"""
    data = ds.load(root)
    findings: list[Finding] = []

    for image in data.images:
        label = data.label_path(image)
        if not label.exists():
            findings.append(Finding(image=image, kinds=["missing"], label=label))
            continue

        boxes, malformed = ds.parse_label_file(label)
        if not boxes and not malformed:
            findings.append(Finding(image=image, kinds=["empty"], label=label))
            continue

        kinds: list[str] = []
        marked: list[tuple[ds.LabelBox, str]] = []
        if malformed:
            kinds.append("bad")

        for box in boxes:
            reasons: list[str] = []
            if box.points:
                reasons.append("polygon")
            if data.names and box.cls not in data.names:
                reasons.append("unknown")

            half_w, half_h = box.w / 2, box.h / 2
            if (
                box.x - half_w < -1e-6
                or box.x + half_w > 1 + 1e-6
                or box.y - half_h < -1e-6
                or box.y + half_h > 1 + 1e-6
                or box.w <= 0
                or box.h <= 0
            ):
                reasons.append("oob")
            elif box.w * box.h < tiny_area:
                reasons.append("tiny")
            elif box.h > 0 and (box.w / box.h > max_aspect or box.h / box.w > max_aspect):
                reasons.append("ratio")

            if reasons:
                kinds.extend(reasons)
                marked.append((box, reasons[0]))

        if kinds:
            findings.append(Finding(image=image, kinds=sorted(set(kinds)), boxes=marked, label=label))

    findings.sort(key=lambda f: (f.worst != "error", -len(f.kinds), f.image.name))

    if only:
        findings = [f for f in findings if set(f.kinds) & only]

    return findings[:limit], len(findings)


def render(
    root: str | Path,
    out: str | Path,
    *,
    limit: int = 16,
    only: set[str] | None = None,
    cols: int = 4,
    thumb: int = 320,
) -> InspectResult:
    """把问题图拼成 4 列缩略图网格；超过一屏时自动多张，文件名带序号。"""
    shown, total = collect(root, limit=limit, only=only)
    out = Path(out).expanduser()
    if out.suffix.lower() != ".png":
        out = out / "inspect.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    result = InspectResult(out=out, findings=shown, total_problem=total)
    if not shown:
        _empty_sheet(out, "no suspicious boxes found")
        result.sheets.append(out)
        return result

    font = _font(max(12, thumb // 22))
    text_h = getattr(font, "size", 14) + 10
    pad = 10
    cell_w = thumb + pad * 2
    cell_h = thumb + text_h + pad * 2

    cols = min(cols, len(shown))
    rows = (len(shown) + cols - 1) // cols
    canvas = Image.new("RGB", (cell_w * cols, cell_h * rows), (250, 250, 252))
    for index, finding in enumerate(shown):
        row, col = divmod(index, cols)
        _draw_cell(canvas, finding, col * cell_w, row * cell_h, thumb, pad, text_h, font)

    canvas.save(out, optimize=True)
    result.sheets.append(out)
    return result


def _draw_cell(
    canvas: Image.Image,
    finding: Finding,
    x: int,
    y: int,
    thumb: int,
    pad: int,
    text_h: int,
    font: ImageFont.ImageFont,
) -> None:
    ImageDraw.Draw(canvas).rectangle(
        [x + pad, y + pad, x + pad + thumb, y + pad + thumb], fill=(255, 255, 255)
    )
    try:
        with Image.open(finding.image) as im:
            frame = im.convert("RGB")
    except Exception:
        frame = Image.new("RGB", (thumb, thumb), (235, 235, 235))

    frame.thumbnail((thumb, thumb))
    offset_x = x + pad + (thumb - frame.width) // 2
    offset_y = y + pad + (thumb - frame.height) // 2
    draw = ImageDraw.Draw(frame)

    marked = {box.line_no: kind for box, kind in finding.boxes}
    boxes: list[ds.LabelBox] = []
    if finding.label is not None and finding.label.exists():
        boxes, _ = ds.parse_label_file(finding.label)
    for box in boxes:
        kind = marked.get(box.line_no)
        if kind is None:
            color, width = _COLORS["normal"], 2
        else:
            color = _COLORS["error" if kind in ERROR_KINDS else "warn"]
            width = 3
        xy = _to_pixels(box, frame.width, frame.height)
        if xy:
            draw.rectangle(xy, outline=color, width=width)

    canvas.paste(frame, (offset_x, offset_y))

    caption = f"{finding.image.name}  [{' '.join(SHORT.get(k, k.upper()) for k in finding.kinds)}]"
    ImageDraw.Draw(canvas).text(
        (x + pad, y + pad + thumb + 4), caption, fill=_COLORS[finding.worst], font=font
    )


def _to_pixels(box: ds.LabelBox, width: int, height: int) -> list[float] | None:
    x0 = (box.x - box.w / 2) * width
    y0 = (box.y - box.h / 2) * height
    x1 = (box.x + box.w / 2) * width
    y1 = (box.y + box.h / 2) * height
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width - 1, x1), min(height - 1, y1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return [x0, y0, x1, y1]


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def _empty_sheet(path: Path, text: str) -> None:
    font = _font(18)
    canvas = Image.new("RGB", (640, 200), (250, 250, 252))
    ImageDraw.Draw(canvas).text((32, 90), text, fill=(0, 168, 112), font=font)
    canvas.save(path, optimize=True)
