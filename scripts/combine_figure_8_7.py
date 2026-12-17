from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

from combine_figure_1_3 import (
    BACKGROUND,
    LABEL_BAND_PX,
    LABEL_TOP_PX,
    VERTICAL_GUTTER_PX,
    _draw_centered_text,
    _label_font,
    _mm_to_pixels,
    _axis_center_x,
)
from figure_paths import FIGURE_DIR


DEFAULT_LEFT_PATH = FIGURE_DIR / "figure8_structure_selection_timeline.png"
DEFAULT_RIGHT_PATH = FIGURE_DIR / "figure7_mix_structure_radar.png"
DEFAULT_OUTPUT_PATH = FIGURE_DIR / "figure8_figure7_combined.png"

LEFT_LABEL = "(a) 自适应结构选择时间线"
RIGHT_LABEL = "(b) 查询热点与结构选择雷达图"


def _dark_pixel_mask(pixel: tuple[int, int, int]) -> bool:
    red, green, blue = pixel
    return red < 80 and green < 80 and blue < 80


def _large_dark_component_boxes(path: Path, *, min_pixels: int = 5_000) -> list[tuple[int, int, int, int, int]]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    pixels = image.load()
    dark_pixels = {
        (x, y)
        for y in range(height)
        for x in range(width)
        if _dark_pixel_mask(pixels[x, y])
    }
    seen: set[tuple[int, int]] = set()
    boxes: list[tuple[int, int, int, int, int]] = []

    for start in dark_pixels:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        xs: list[int] = []
        ys: list[int] = []
        while stack:
            x, y = stack.pop()
            xs.append(x)
            ys.append(y)
            for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if neighbor in dark_pixels and neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        if len(xs) >= min_pixels:
            boxes.append((len(xs), min(xs), min(ys), max(xs), max(ys)))

    return sorted(boxes, reverse=True)


def _radar_group_center_x(path: Path) -> float:
    boxes = _large_dark_component_boxes(path)
    radar_boxes = sorted(boxes[:3], key=lambda box: box[1])
    if len(radar_boxes) < 3:
        image = Image.open(path)
        return image.width / 2.0
    left = min(box[1] for box in radar_boxes)
    right = max(box[3] for box in radar_boxes)
    return (left + right) / 2.0


def _combine_figures_vertical_centered_on_body(
    top_path: Path,
    bottom_path: Path,
    output_path: Path,
    *,
    top_label: str,
    bottom_label: str,
    top_anchor_x: float,
    bottom_anchor_x: float,
) -> Path:
    top = Image.open(top_path).convert("RGBA")
    bottom = Image.open(bottom_path).convert("RGBA")

    source_dpi = top.info.get("dpi", (300, 300))
    side_margin_px = _mm_to_pixels(2.0, source_dpi)
    left_extent = max(math.ceil(top_anchor_x), math.ceil(bottom_anchor_x))
    right_extent = max(
        math.ceil(top.width - top_anchor_x),
        math.ceil(bottom.width - bottom_anchor_x),
    )
    half_width = max(left_extent, right_extent) + side_margin_px
    canvas_width = half_width * 2
    center_x = canvas_width / 2.0

    bottom_y = top.height + LABEL_BAND_PX + VERTICAL_GUTTER_PX
    canvas_height = bottom_y + bottom.height + LABEL_BAND_PX
    canvas = Image.new("RGBA", (canvas_width, canvas_height), BACKGROUND)

    top_x = int(round(center_x - top_anchor_x))
    bottom_x = int(round(center_x - bottom_anchor_x))
    canvas.alpha_composite(top, (top_x, 0))
    canvas.alpha_composite(bottom, (bottom_x, bottom_y))

    draw = ImageDraw.Draw(canvas)
    font = _label_font(source_dpi)
    _draw_centered_text(draw, top_label, center_x=center_x, y=top.height + LABEL_TOP_PX, font=font)
    _draw_centered_text(
        draw,
        bottom_label,
        center_x=center_x,
        y=bottom_y + bottom.height + LABEL_TOP_PX,
        font=font,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, dpi=source_dpi)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine Figure 8 and Figure 7 vertically.")
    parser.add_argument("--left", type=Path, default=DEFAULT_LEFT_PATH)
    parser.add_argument("--right", type=Path, default=DEFAULT_RIGHT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    top_anchor_x = _axis_center_x(Image.open(args.left).convert("RGBA"))
    bottom_anchor_x = _radar_group_center_x(args.right)
    output_path = _combine_figures_vertical_centered_on_body(
        args.left,
        args.right,
        args.output,
        top_label=LEFT_LABEL,
        bottom_label=RIGHT_LABEL,
        top_anchor_x=top_anchor_x,
        bottom_anchor_x=bottom_anchor_x,
    )
    print(f"combined: {output_path}")


if __name__ == "__main__":
    main()
