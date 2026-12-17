from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    QUERY_TYPE_LABELS,
    STRUCTURE_LABELS,
    adaptive_rows_by_epoch,
    configure_plot_style,
    hotspot_counts,
    structure_counts,
    plt,
    read_rows,
    style_spines,
)
from matplotlib.patches import Patch


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "query_mix_structure_choice.png"
FIGURE_SIZE = (6.55, 4.13)
GROUP_SPACING = 0.83
BAR_WIDTH = 0.245
BAR_OFFSET = 0.17

PALETTE = {
    "mbplus_blue": "#4E7098",
    "mtrie_blue": "#9FC3DA",
    "fenwick_green": "#93C69B",
    "authset_beige": "#E1CEA7",
    "agg_sum": "#E3F1F8",
    "bool": "#DCEEDF",
    "exact": "#EADDD5",
    "prefix_hash": "#D8C4E4",
    "range": "#E6D778",
}

QUERY_MIX_COLORS = {
    "agg_sum": PALETTE["agg_sum"],
    "bool": PALETTE["bool"],
    "exact": PALETTE["exact"],
    "prefix_hash": PALETTE["prefix_hash"],
    "range": PALETTE["range"],
}

STRUCTURE_CHOICE_COLORS = {
    "merkle_bplus": PALETTE["mbplus_blue"],
    "merkle_trie": PALETTE["mtrie_blue"],
    "fenwick_tree": PALETTE["fenwick_green"],
    "auth_set": PALETTE["authset_beige"],
}


def _stack_values(counts: Dict[str, int], names: Sequence[str]) -> Dict[str, float]:
    total = sum(counts.values()) or 1
    return {name: counts.get(name, 0) / total * 100.0 for name in names}


def _draw_stacked_bar(
    ax,
    *,
    x_position: float,
    values: Dict[str, float],
    names: Sequence[str],
    colors: Dict[str, str],
    width: float,
) -> None:
    bottom = 0.0
    for name in names:
        value = values.get(name, 0.0)
        ax.bar(
            x_position,
            value,
            bottom=bottom,
            width=width,
            color=colors[name],
            edgecolor="none",
            linewidth=0.0,
            zorder=3,
        )
        bottom += value


def _draw_combined_stacked(ax, rows_by_epoch: Dict[int, Dict[str, str]]) -> None:
    epochs = list(rows_by_epoch)
    group_positions = [index * GROUP_SPACING for index in range(len(epochs))]
    query_names = list(QUERY_MIX_COLORS)
    structure_names = list(STRUCTURE_CHOICE_COLORS)
    label_transform = ax.get_xaxis_transform()

    for group_position, epoch in zip(group_positions, epochs):
        row = rows_by_epoch[epoch]
        query_values = _stack_values(hotspot_counts(row), query_names)
        structure_values = _stack_values(structure_counts(row), structure_names)
        _draw_stacked_bar(
            ax,
            x_position=group_position - BAR_OFFSET,
            values=query_values,
            names=query_names,
            colors=QUERY_MIX_COLORS,
            width=BAR_WIDTH,
        )
        _draw_stacked_bar(
            ax,
            x_position=group_position + BAR_OFFSET,
            values=structure_values,
            names=structure_names,
            colors=STRUCTURE_CHOICE_COLORS,
            width=BAR_WIDTH,
        )
        ax.text(
            group_position - BAR_OFFSET,
            -0.022,
            "Q",
            ha="center",
            va="top",
            fontsize=8,
            transform=label_transform,
            clip_on=False,
        )
        ax.text(
            group_position + BAR_OFFSET,
            -0.022,
            "S",
            ha="center",
            va="top",
            fontsize=8,
            transform=label_transform,
            clip_on=False,
        )
        ax.text(
            group_position,
            -0.073,
            str(epoch),
            ha="center",
            va="top",
            fontsize=9,
            transform=label_transform,
            clip_on=False,
        )

    ax.set_xticks(group_positions)
    ax.set_xticklabels([])
    data_left = group_positions[0] - BAR_OFFSET - BAR_WIDTH / 2.0
    data_right = group_positions[-1] + BAR_OFFSET + BAR_WIDTH / 2.0
    data_padding = (data_right - data_left) * 0.05
    ax.set_xlim(data_left - data_padding, data_right + data_padding)
    ax.set_ylim(-0.5, 100.8)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.tick_params(axis="both", direction="in", length=3.8, width=1.25)
    ax.tick_params(axis="x", length=0, width=0)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)
    style_spines(ax, linewidth=1.65)


def plot_query_mix_structure_choice(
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
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    _draw_combined_stacked(ax, rows_by_epoch)

    query_handles = [
        Patch(facecolor=color, edgecolor="white", label=QUERY_TYPE_LABELS.get(name, name))
        for name, color in QUERY_MIX_COLORS.items()
    ]
    structure_handles = [
        Patch(facecolor=color, edgecolor="white", label=STRUCTURE_LABELS.get(name, name))
        for name, color in STRUCTURE_CHOICE_COLORS.items()
    ]
    query_legend = ax.legend(
        handles=query_handles,
        title="查询类别 (Q)",
        loc="upper left",
        bbox_to_anchor=(1.012, 0.98),
        frameon=False,
        ncols=1,
        labelspacing=0.12,
        handlelength=1.35,
        borderaxespad=0.0,
    )
    ax.add_artist(query_legend)
    ax.legend(
        handles=structure_handles,
        title="结构选择 (S)",
        loc="upper left",
        bbox_to_anchor=(1.012, 0.48),
        frameon=False,
        ncols=1,
        labelspacing=0.12,
        handlelength=1.35,
        borderaxespad=0.0,
    )

    ax.set_xlabel("总 epoch 数", labelpad=23)
    ax.set_ylabel("占比 (%)", labelpad=3)

    fig.subplots_adjust(left=0.105, right=0.71, bottom=0.19, top=0.95)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot query hotspot mix and adaptive structure choice mix.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(f"plot: {plot_query_mix_structure_choice(args.csv, args.output, dpi=args.dpi)}")


if __name__ == "__main__":
    main()
