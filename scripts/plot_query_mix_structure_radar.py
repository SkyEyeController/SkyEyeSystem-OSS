from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    TEXT_COLOR,
    adaptive_rows_by_epoch,
    configure_plot_style,
    hotspot_counts,
    structure_counts,
    plt,
    read_rows,
)
from matplotlib.lines import Line2D


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "query_mix_structure_radar.png"

RADAR_AXES = (
    ("merkle_bplus", ("exact", "range"), "MB+\nExact+Range"),
    ("merkle_trie", ("prefix_hash",), "MTrie\nPrefix"),
    ("fenwick_tree", ("agg_sum",), "Fenwick\nAggSum"),
    ("auth_set", ("bool",), "AuthSet\nBool"),
)

QUERY_COLOR = "#D8C4E4"
STRUCTURE_COLOR = "#4E7098"
RADIAL_LIMIT = 50


def _percentage(counts: Dict[str, int], name: str) -> float:
    total = sum(counts.values()) or 1
    return counts.get(name, 0) / total * 100.0


def _query_axis_values(row: Dict[str, str]) -> list[float]:
    counts = hotspot_counts(row)
    return [
        sum(_percentage(counts, query_name) for query_name in query_names)
        for _, query_names, _ in RADAR_AXES
    ]


def _structure_axis_values(row: Dict[str, str]) -> list[float]:
    counts = structure_counts(row)
    return [_percentage(counts, structure_name) for structure_name, _, _ in RADAR_AXES]


def _closed(values: Sequence[float]) -> list[float]:
    return [*values, values[0]]


def _draw_radar(ax, *, epoch: int, row: Dict[str, str]) -> None:
    labels = [label for _, _, label in RADAR_AXES]
    angles = [index / len(labels) * 2.0 * math.pi for index in range(len(labels))]
    closed_angles = [*angles, angles[0]]
    query_values = _query_axis_values(row)
    structure_values = _structure_axis_values(row)

    ax.set_theta_offset(math.pi / 2.0)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, RADIAL_LIMIT)
    ax.set_yticks([10, 20, 30, 40, 50])
    ax.set_yticklabels(["10", "20", "30", "40", "50"], fontsize=7)
    ax.set_rlabel_position(135)
    ax.grid(color="#e4e4e4", linewidth=0.8, alpha=0.85)
    ax.spines["polar"].set_color(TEXT_COLOR)
    ax.spines["polar"].set_linewidth(1.45)
    ax.tick_params(colors=TEXT_COLOR, pad=3)

    ax.plot(closed_angles, _closed(query_values), color=QUERY_COLOR, linewidth=2.0, zorder=4)
    ax.fill(closed_angles, _closed(query_values), color=QUERY_COLOR, alpha=0.28, zorder=3)
    ax.plot(closed_angles, _closed(structure_values), color=STRUCTURE_COLOR, linewidth=2.0, zorder=5)
    ax.fill(closed_angles, _closed(structure_values), color=STRUCTURE_COLOR, alpha=0.20, zorder=2)
    ax.set_title(f"{epoch} epoch", y=1.22, fontsize=11)


def plot_query_mix_structure_radar(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    rows = read_rows(csv_paths)
    rows_by_epoch = adaptive_rows_by_epoch(rows)
    if not rows_by_epoch:
        raise ValueError("No adaptive rows found in input CSV files.")

    configure_plot_style(compact=True)
    fig, axes = plt.subplots(
        1,
        len(rows_by_epoch),
        figsize=(10.4, 3.8),
        subplot_kw={"projection": "polar"},
    )
    if len(rows_by_epoch) == 1:
        axes = [axes]

    for ax, (epoch, row) in zip(axes, rows_by_epoch.items()):
        _draw_radar(ax, epoch=epoch, row=row)

    legend_handles = [
        Line2D([0], [0], color=QUERY_COLOR, linewidth=2.4, label="查询类别 (Q)"),
        Line2D([0], [0], color=STRUCTURE_COLOR, linewidth=2.4, label="结构选择 (S)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0.84, 0.52),
        ncols=1,
        frameon=False,
        handlelength=2.2,
        labelspacing=0.75,
    )
    fig.subplots_adjust(left=0.035, right=0.80, bottom=0.12, top=0.78, wspace=0.52)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot adaptive query mix and structure choice radar charts.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(f"plot: {plot_query_mix_structure_radar(args.csv, args.output, dpi=args.dpi)}")


if __name__ == "__main__":
    main()
