from __future__ import annotations

import argparse
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from figure_paths import FIGURE_DIR


DEFAULT_LEFT_PATH = FIGURE_DIR / "figure1_query_latency.png"
DEFAULT_RIGHT_PATH = FIGURE_DIR / "figure3_query_latency_violin.png"
DEFAULT_OUTPUT_PATH = FIGURE_DIR / "figure1_figure3_combined.png"

GUTTER_PX = 80
VERTICAL_GUTTER_PX = 60
LABEL_BAND_PX = 145
LABEL_TOP_PX = 24
AXIS_LABEL_FONT_POINTS = 12
SIDE_MARGIN_MM = 2.0
BACKGROUND = "white"
TEXT_COLOR = "#303030"
LEFT_LABEL = "(a) 不同数据结构策略下平均时延"
RIGHT_LABEL = "(b) 不同数据结构策略下时延分布"


def _dark_pixel_mask(pixel: tuple[int, int, int]) -> bool:
    red, green, blue = pixel
    return red < 85 and green < 85 and blue < 85


def _cluster_midpoint(values: list[int]) -> float | None:
    if not values:
        return None

    clusters: list[list[int]] = [[values[0]]]
    for value in values[1:]:
        if value <= clusters[-1][-1] + 1:
            clusters[-1].append(value)
        else:
            clusters.append([value])

    first_cluster = clusters[0]
    last_cluster = clusters[-1]
    left_edge = (first_cluster[0] + first_cluster[-1]) / 2.0
    right_edge = (last_cluster[0] + last_cluster[-1]) / 2.0
    return (left_edge + right_edge) / 2.0


def _axis_center_x(image: Image.Image) -> float:
    rgb = image.convert("RGB")
    width, height = rgb.size
    min_dark_pixels = height * 0.25
    axis_columns: list[int] = []

    for x in range(width):
        dark_pixels = 0
        for y in range(height):
            if _dark_pixel_mask(rgb.getpixel((x, y))):
                dark_pixels += 1
        if dark_pixels >= min_dark_pixels:
            axis_columns.append(x)

    center_x = _cluster_midpoint(axis_columns)
    return center_x if center_x is not None else width / 2.0


def _dpi_x(dpi: tuple[float, float] | tuple[int, int] | object) -> float:
    if isinstance(dpi, tuple) and dpi:
        return float(dpi[0])
    return 300.0


def _point_size_to_pixels(point_size: float, dpi: tuple[float, float] | tuple[int, int] | object) -> int:
    return max(1, int(round(point_size * _dpi_x(dpi) / 72.0)))


def _mm_to_pixels(mm: float, dpi: tuple[float, float] | tuple[int, int] | object) -> int:
    return max(0, int(round(mm * _dpi_x(dpi) / 25.4)))


def _label_font(dpi: tuple[float, float] | tuple[int, int] | object) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_size_px = _point_size_to_pixels(AXIS_LABEL_FONT_POINTS, dpi)
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = (
        windows_fonts / "simsun.ttc",
        windows_fonts / "msyh.ttc",
        windows_fonts / "simhei.ttf",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(str(candidate), font_size_px)
    return ImageFont.load_default()


def _draw_centered_text(draw: ImageDraw.ImageDraw, text: str, *, center_x: float, y: int, font) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    draw.text((center_x - width / 2.0, y), text, fill=TEXT_COLOR, font=font)


def _vertical_offset(image_height: int, panel_height: int, align: str) -> int:
    if align == "bottom":
        return panel_height - image_height
    if align == "center":
        return (panel_height - image_height) // 2
    return 0


def combine_figures(
    left_path: Path,
    right_path: Path,
    output_path: Path,
    *,
    left_label: str = LEFT_LABEL,
    right_label: str = RIGHT_LABEL,
    vertical_align: str = "top",
) -> Path:
    left = Image.open(left_path).convert("RGBA")
    right = Image.open(right_path).convert("RGBA")

    source_dpi = left.info.get("dpi", (300, 300))
    panel_width = max(left.width, right.width)
    panel_height = max(left.height, right.height)
    side_margin_px = _mm_to_pixels(SIDE_MARGIN_MM, source_dpi)
    right_x = side_margin_px + panel_width + GUTTER_PX
    canvas = Image.new(
        "RGBA",
        (panel_width * 2 + GUTTER_PX + side_margin_px * 2, panel_height + LABEL_BAND_PX),
        BACKGROUND,
    )
    left_y = _vertical_offset(left.height, panel_height, vertical_align)
    right_y = _vertical_offset(right.height, panel_height, vertical_align)
    canvas.alpha_composite(left, (side_margin_px, left_y))
    canvas.alpha_composite(right, (right_x, right_y))

    draw = ImageDraw.Draw(canvas)
    font = _label_font(source_dpi)
    label_y = panel_height + LABEL_TOP_PX
    _draw_centered_text(
        draw,
        left_label,
        center_x=side_margin_px + _axis_center_x(left),
        y=label_y,
        font=font,
    )
    _draw_centered_text(
        draw,
        right_label,
        center_x=right_x + _axis_center_x(right),
        y=label_y,
        font=font,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, dpi=source_dpi)
    return output_path


def combine_figures_vertical(
    top_path: Path,
    bottom_path: Path,
    output_path: Path,
    *,
    top_label: str,
    bottom_label: str,
    top_anchor_x: float | None = None,
    bottom_anchor_x: float | None = None,
) -> Path:
    top = Image.open(top_path).convert("RGBA")
    bottom = Image.open(bottom_path).convert("RGBA")

    source_dpi = top.info.get("dpi", (300, 300))
    panel_width = max(top.width, bottom.width)
    side_margin_px = _mm_to_pixels(SIDE_MARGIN_MM, source_dpi)
    canvas_width = panel_width + side_margin_px * 2
    bottom_y = top.height + LABEL_BAND_PX + VERTICAL_GUTTER_PX
    canvas_height = bottom_y + bottom.height + LABEL_BAND_PX
    canvas = Image.new("RGBA", (canvas_width, canvas_height), BACKGROUND)

    bottom_x = side_margin_px + (panel_width - bottom.width) // 2
    if top_anchor_x is not None and bottom_anchor_x is not None:
        top_x = int(round(bottom_x + bottom_anchor_x - top_anchor_x))
    else:
        top_x = side_margin_px + (panel_width - top.width) // 2
    canvas.alpha_composite(top, (top_x, 0))
    canvas.alpha_composite(bottom, (bottom_x, bottom_y))

    draw = ImageDraw.Draw(canvas)
    font = _label_font(source_dpi)
    top_label_center_x = top_x + (top_anchor_x if top_anchor_x is not None else _axis_center_x(top))
    bottom_label_center_x = bottom_x + (
        bottom_anchor_x if bottom_anchor_x is not None else _axis_center_x(bottom)
    )
    _draw_centered_text(
        draw,
        top_label,
        center_x=top_label_center_x,
        y=top.height + LABEL_TOP_PX,
        font=font,
    )
    _draw_centered_text(
        draw,
        bottom_label,
        center_x=bottom_label_center_x,
        y=bottom_y + bottom.height + LABEL_TOP_PX,
        font=font,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, dpi=source_dpi)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine Figure 1 and Figure 3 side by side.")
    parser.add_argument("--left", type=Path, default=DEFAULT_LEFT_PATH)
    parser.add_argument("--right", type=Path, default=DEFAULT_RIGHT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(f"combined: {combine_figures(args.left, args.right, args.output)}")


if __name__ == "__main__":
    main()
