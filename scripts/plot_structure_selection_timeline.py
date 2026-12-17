from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    QUERY_TYPE_COLORS,
    QUERY_TYPE_LABELS,
    STRUCTURE_COLORS,
    STRUCTURE_LABELS,
    adaptive_rows_by_epoch,
    configure_plot_style,
    parse_json_mapping,
    parse_json_series,
    plt,
    read_rows,
    style_spines,
)
from matplotlib.patches import Patch, Rectangle


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "structure_selection_timeline.png"


def _timeline_values(row: Dict[str, str]) -> tuple[List[str], List[str]]:
    chosen = parse_json_mapping(row.get("chosen_structures"))
    hotspots = parse_json_series(row.get("hotspot_prediction_series"))
    hotspot_by_epoch = {
        int(float(point.get("logical_epoch", point.get("epoch", 0)) or 0)): str(point.get("actual_hotspot", ""))
        for point in hotspots
    }
    epochs = sorted(int(epoch) for epoch in chosen)
    structures = [str(chosen[str(epoch)]) for epoch in epochs]
    actual_hotspots = [hotspot_by_epoch.get(epoch, "") for epoch in epochs]
    return structures, actual_hotspots


def _draw_row(ax, values: Sequence[str], colors: Dict[str, str], *, y: float) -> None:
    for index, value in enumerate(values):
        ax.add_patch(
            Rectangle(
                (index, y),
                1,
                1,
                facecolor=colors.get(value, "#eeeeee"),
                edgecolor="white",
                linewidth=0.45,
            )
        )


def plot_structure_selection_timeline(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    rows = read_rows(csv_paths)
    adaptive_rows = adaptive_rows_by_epoch(rows)
    if not adaptive_rows:
        raise ValueError("No adaptive rows found in input CSV files.")

    configure_plot_style(compact=True)
    fig, axes = plt.subplots(len(adaptive_rows), 1, figsize=(10.4, 4.8), sharex=False)
    if len(adaptive_rows) == 1:
        axes = [axes]

    for ax, (epoch_count, row) in zip(axes, adaptive_rows.items()):
        structures, hotspots = _timeline_values(row)
        if not structures:
            raise ValueError(f"No chosen_structures found for {epoch_count} epochs.")

        _draw_row(ax, structures, STRUCTURE_COLORS, y=1)
        _draw_row(ax, hotspots, QUERY_TYPE_COLORS, y=0)
        ax.set_xlim(0, len(structures))
        ax.set_ylim(0, 2)
        ax.set_yticks([1.5, 0.5])
        ax.set_yticklabels(["结构选择", "实际热点"])
        tick_step = 5 if len(structures) <= 50 else 10
        tick_positions = list(range(0, len(structures), tick_step))
        if len(structures) - 1 not in tick_positions:
            tick_positions.append(len(structures) - 1)
        ax.set_xticks([position + 0.5 for position in tick_positions])
        ax.set_xticklabels([str(position + 1) for position in tick_positions])
        ax.set_ylabel(f"{epoch_count} epoch", labelpad=8)
        ax.tick_params(axis="both", direction="in", length=3.0, width=1.1)
        style_spines(ax, linewidth=1.45)

    axes[-1].set_xlabel("逻辑 epoch", labelpad=6)

    structure_handles = [
        Patch(facecolor=color, edgecolor="white", label=STRUCTURE_LABELS.get(name, name))
        for name, color in STRUCTURE_COLORS.items()
    ]
    query_handles = [
        Patch(facecolor=color, edgecolor="white", label=QUERY_TYPE_LABELS.get(name, name))
        for name, color in QUERY_TYPE_COLORS.items()
    ]
    fig.legend(
        handles=structure_handles,
        loc="center left",
        bbox_to_anchor=(0.81, 0.66),
        ncols=1,
        frameon=False,
        title="主结构",
        handlelength=1.7,
        labelspacing=0.45,
    )
    fig.legend(
        handles=query_handles,
        loc="center left",
        bbox_to_anchor=(0.81, 0.34),
        ncols=1,
        frameon=False,
        title="查询热点",
        handlelength=1.7,
        labelspacing=0.45,
    )

    fig.subplots_adjust(left=0.1, right=0.76, bottom=0.12, top=0.96, hspace=0.28)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot adaptive structure selection timeline.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(f"plot: {plot_structure_selection_timeline(args.csv, args.output, dpi=args.dpi)}")


if __name__ == "__main__":
    main()
