"""把真实命令输出渲染成终端 GIF，产出 docs/demo.gif。

不录制屏幕，只做「文字排版 + 逐行出现」：跑一遍 demo / audit，抓 stdout，
再按行渲染成帧。输出可复现，改文案时重跑即可。
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo.gif"

WIDTH, HEIGHT = 1000, 700
PAD = 26
BAR = 40
LINE_H = 26
FONT_SIZE = 16

BG = (13, 17, 23)
BAR_BG = (32, 37, 45)
INK = (226, 232, 240)
DIM = (148, 163, 184)
GREEN = (74, 222, 128)
RED = (248, 113, 113)
YELLOW = (250, 204, 21)
BLUE = (96, 165, 250)


def _font() -> ImageFont.FreeTypeFont:
    for candidate in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, FONT_SIZE)
    raise SystemExit("找不到可用的字体，请手动指定一个 ttf/ttc")


def _run(args: list[str], cwd: Path) -> str:
    env = dict(
        os.environ,
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=str(ROOT / "src"),
        MPLBACKEND="Agg",
    )
    proc = subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode not in (0, 1):  # audit 发现 FAIL 时退出码就是 1
        raise SystemExit(proc.stderr or proc.stdout)
    return proc.stdout.rstrip("\n").replace(str(cwd) + os.sep, "")


def _color_for(line: str) -> tuple[int, int, int]:
    stripped = line.strip()
    if stripped.startswith("$"):
        return BLUE
    if stripped.startswith("[FAIL]") or stripped.startswith("[ERR ]"):
        return RED
    if stripped.startswith("[WARN]") or stripped.startswith("[ OK ]"):
        return YELLOW if stripped.startswith("[WARN]") else GREEN
    if stripped.startswith("[ OK ]"):
        return GREEN
    if stripped.startswith("·"):
        return DIM
    return INK


def _frame(lines: list[tuple[str, tuple[int, int, int]]], cursor: bool, font: ImageFont.FreeTypeFont) -> Image.Image:
    im = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, WIDTH, BAR], fill=BAR_BG)
    for i, color in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        draw.ellipse([18 + i * 22, 14, 30 + i * 22, 26], fill=color)
    draw.text((96, 11), "ydt — yolo-dataset-toolkit", fill=DIM, font=font)

    y = BAR + PAD
    for text, color in lines:
        if y > HEIGHT - PAD:
            break
        draw.text((PAD, y), text, fill=color, font=font)
        y += LINE_H
    if cursor:
        draw.rectangle([PAD, y + 2, PAD + 9, y + FONT_SIZE + 2], fill=INK)
    return im


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="ydt-gif-"))
    demo_out = _run(["-m", "ydt", "demo", "-o", "demo-dataset", "--inject-issues", "--images", "40"], work)
    audit_out = _run(["-m", "ydt", "audit", "demo-dataset", "--examples", "1"], work)

    command1 = "$ ydt demo -o demo-dataset --inject-issues"
    command2 = "$ ydt audit demo-dataset --examples 1"

    script = [command1] + demo_out.splitlines() + ["", command2] + audit_out.splitlines()
    font = _font()

    frames: list[Image.Image] = []
    durations: list[int] = []
    built: list[tuple[str, tuple[int, int, int]]] = []
    for index, raw in enumerate(script):
        color = _color_for(raw)
        if raw.startswith("$"):
            # 命令逐字出现，像真的在敲
            for cut in range(12, len(raw) + 1, 6):
                frames.append(_frame(built + [(raw[:cut], color)], True, font))
                durations.append(80)
            built.append((raw, color))
            frames.append(_frame(built, True, font))
            durations.append(600)
        else:
            built.append((raw, color))
            if index % 2 == 1:
                frames.append(_frame(built, True, font))
                durations.append(220)
    # 结尾停留：光标闪两下，顺带避免连续相同帧被合并
    for blink in (True, False, True, False):
        frames.append(_frame(built, blink, font))
        durations.append(1600)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUT, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True, disposal=2,
    )
    print(f"{OUT}  {OUT.stat().st_size / 1024:.0f} KB  {len(frames)} 帧")
    print(f"临时数据集：{work}")


if __name__ == "__main__":
    main()
