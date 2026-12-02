"""生成一个合成的小数据集，用来演示 / 自测，不需要下载真实数据。"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

CLASSES = ["apple", "orange", "leaf"]
COLORS = {"apple": (200, 40, 50), "orange": (235, 140, 30), "leaf": (40, 140, 70)}


def build(out: str | Path, *, images: int = 60, size: tuple[int, int] = (320, 240), seed: int = 7,
          inject_issues: bool = False) -> Path:
    out_dir = Path(out).expanduser().resolve()
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    if lbl_dir.exists():
        shutil.rmtree(lbl_dir)
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    rng = random.Random(seed)
    width, height = size

    for i in range(images):
        canvas = Image.new("RGB", size, (245, 243, 235))
        draw = ImageDraw.Draw(canvas)

        # 背景纹理：随机浅色斜线，避免纯色图
        for _ in range(12):
            x0, y0 = rng.randrange(width), rng.randrange(height)
            draw.line([(x0, y0), (x0 + rng.randrange(20, 90), y0 + rng.randrange(10, 40))],
                      fill=(225, 222, 210), width=1)

        rows = []
        for _ in range(rng.randint(2, 6)):
            cls = rng.choices(CLASSES, weights=(0.45, 0.35, 0.2))[0]
            r = rng.randint(12, 34)
            cx, cy = rng.randint(r + 2, width - r - 2), rng.randint(r + 2, height - r - 2)
            color = tuple(max(0, c + rng.randint(-25, 25)) for c in COLORS[cls])
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(120, 90, 60))
            rows.append((CLASSES.index(cls),
                         cx / width, cy / height,
                         (2 * r) / width, (2 * r) / height))

        name = f"demo_{i:04d}"
        canvas.save(img_dir / f"{name}.jpg", quality=88)
        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in rows]
        (lbl_dir / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if inject_issues:
        _inject(out_dir, rng)

    (out_dir / "data.yaml").write_text(
        "path: .\ntrain: images\nnames:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)),
        encoding="utf-8",
    )
    return out_dir


def _inject(out_dir: Path, rng: random.Random) -> None:
    """故意埋几个典型错误，用来演示 audit 能查出什么。"""
    img_dir, lbl_dir = out_dir / "images", out_dir / "labels"

    # 1) 一张图没有标签
    (lbl_dir / "demo_0001.txt").unlink(missing_ok=True)
    # 2) 一个空标签
    (lbl_dir / "demo_0002.txt").write_text("", encoding="utf-8")
    # 3) 一行坏数据 + 一个越界框
    target = lbl_dir / "demo_0003.txt"
    if target.exists():
        with target.open("a", encoding="utf-8") as fh:
            fh.write("2 0.5 0.5 0.9\n")          # 只有 4 列，坏行
            fh.write("0 1.05 0.5 0.3 0.3\n")     # 中心越界
    # 4) 复制一张图制造重复
    src = img_dir / "demo_0004.jpg"
    if src.exists():
        shutil.copy2(src, img_dir / "demo_0004_copy.jpg")
        shutil.copy2(lbl_dir / "demo_0004.txt", lbl_dir / "demo_0004_copy.txt")


if __name__ == "__main__":  # pragma: no cover
    build("demo-dataset", inject_issues=True)
    print("已生成 demo-dataset/")
