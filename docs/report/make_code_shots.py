"""把源码片段渲染为 PNG, 供 LaTeX 报告作为代码截图使用.

这些图片是源文件在指定行范围内的逐行截图; 报告用它满足"代码截图"要求,
不依赖 GUI 编辑器.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

EXCERPTS = [
    ("dqn/core/agent.py", 31, 128, "agent_target_and_update.png"),
    ("dqn/core/buffer.py", 33, 85, "buffer_replay.png"),
    ("dqn/training/train.py", 162, 221, "train_loop.png"),
    ("dqn/envs/adapter.py", 46, 94, "env_adapter.png"),
]


def render(source: str, start: int, end: int, output: str) -> None:
    lines = (ROOT / source).read_text(encoding="utf-8").splitlines()[start - 1 : end]
    code_font = ImageFont.truetype(FONT, 15)
    title_font = ImageFont.truetype(FONT_BOLD, 17)
    line_height = 21
    padding = 22
    gutter = 58
    max_chars = max(len(line) for line in lines)
    char_width = int(code_font.getlength("M"))
    width = gutter + max_chars * char_width + padding
    height = padding * 2 + 34 + line_height * len(lines)

    image = Image.new("RGB", (width, height), "#f7f7f7")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 36), fill="#2f3542")
    draw.text((padding, 9), f"{source}:{start}-{end}", font=title_font, fill="#ffffff")

    y = 36 + padding
    for offset, line in enumerate(lines):
        number = start + offset
        draw.text((padding, y), f"{number:4d}", font=code_font, fill="#8a8f98")
        color = "#1f6f3f" if line.strip().startswith("#") else "#1e1e1e"
        draw.text((gutter, y), line, font=code_font, fill=color)
        y += line_height

    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / output, dpi=(150, 150))
    print(f"wrote docs/figures/{output}")


def main() -> None:
    for source, start, end, output in EXCERPTS:
        render(source, start, end, output)


if __name__ == "__main__":
    main()
