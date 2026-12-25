"""Ghép dải ảnh kiểm chứng (`Contact Sheet`) kèm mốc thời gian `mm:ss` phục vụ kiểm tra ca sai."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


def format_mm_ss(ms: int) -> str:
    total_sec = max(0, ms // 1000)
    return f"{total_sec // 60:02d}:{total_sec % 60:02d}"


def render_contact_sheet(
    frames: list[tuple[Path, int, str]],
    out_path: Path,
    *,
    tile_width: int = 280,
    tile_height: int = 158,
    padding: int = 10,
) -> Path:
    """Ghép danh sách `(image_path, pts_ms, label)` thành 1 dải phim PNG ngang có gắn nhãn `mm:ss`."""
    if not frames:
        raise ValueError("Danh sách khung hình tạo contact sheet không được rỗng")

    n = len(frames)
    header_h = 28
    canvas_w = padding + n * (tile_width + padding)
    canvas_h = padding * 2 + tile_height + header_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(13, 43, 51))
    draw = ImageDraw.Draw(canvas)

    for idx, (img_path, pts_ms, role_lbl) in enumerate(frames):
        x0 = padding + idx * (tile_width + padding)
        y0 = padding
        if img_path.is_file():
            with Image.open(img_path) as im:
                tile = im.convert("RGB").resize((tile_width, tile_height))
        else:
            tile = Image.new("RGB", (tile_width, tile_height), color=(32, 74, 84))
            tdraw = ImageDraw.Draw(tile)
            tdraw.text((12, tile_height // 2 - 8), img_path.name, fill=(210, 235, 238))

        canvas.paste(tile, (x0, y0))
        caption = f"{format_mm_ss(pts_ms)} · {role_lbl}" if role_lbl else format_mm_ss(pts_ms)
        draw.text((x0 + 4, y0 + tile_height + 6), caption, fill=(232, 244, 245))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path
