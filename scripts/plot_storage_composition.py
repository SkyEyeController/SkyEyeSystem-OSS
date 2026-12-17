from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    BYTES_PER_MB,
    STRATEGY_LABELS,
    available_epochs,
    available_strategies,
    configure_plot_style,
    parse_json_series,
    plt,
    read_rows,
    style_spines,
    to_float,
    to_int,
)
from matplotlib.patches import Patch


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "storage_composition_grouped.png"
BOTTOM_AXIS_GAP_MM = 0.5
EPOCH_COLORS = {
    30: "#F7C1CF",
    50: "#7B92C7",
    80: "#FFD47F",
}
FALLBACK_EPOCH_COLORS = ["#F7C1CF", "#DCA9C8", "#7B92C7", "#E7B590", "#FFD47F"]
STORAGE_SCOPE_LABELS = {
    "total": "累计存储开销 (MB)",
    "average": "平均 epoch 存储开销 (MB)",
    "final": "最终 epoch 存储开销 (MB)",
}


def _storage_component(row: Dict[str, str], field: str, fallback_field: str, scope: str) -> float:
    """Reduce one stacked storage component for total, average, or final storage views."""
    series = parse_json_series(row.get("storage_growth_series"))
    values = [to_float(point.get(field)) for point in series if field in point]
    if values:
        if scope == "total":
            return sum(values) / BYTES_PER_MB
        if scope == "average":
            return sum(values) / len(values) / BYTES_PER_MB
        return values[-1] / BYTES_PER_MB

    value = to_float(row.get(fallback_field))
    if scope == "total":
        value *= max(1, to_int(row.get("epochs")))
    return value / BYTES_PER_MB


def _storage_table(
    rows: Sequence[Dict[str, str]],
    field: str,
    fallback_field: str,
    scope: str,
) -> Dict[str, Dict[int, float]]:
    table: Dict[str, Dict[int, float]] = {}
    for row in rows:
        strategy = row.get("strategy", "")
        epoch = to_int(row.get("epochs"))
        if not strategy or epoch <= 0:
            continue
        table.setdefault(strategy, {})[epoch] = _storage_component(row, field, fallback_field, scope)
    return table


def _epoch_color(epoch: int, index: int) -> str:
    return EPOCH_COLORS.get(epoch, FALLBACK_EPOCH_COLORS[index % len(FALLBACK_EPOCH_COLORS)])


def _bottom_axis_gap_data_units(fig, ax, upper: float, gap_mm: float) -> float:
    fig.canvas.draw()
    axis_height_mm = ax.get_window_extent().height / fig.dpi * 25.4
    if axis_height_mm <= gap_mm:
        return 0.0
    return upper * gap_mm / (axis_height_mm - gap_mm)


def _hide_zero_y_tick_mark(ax) -> None:
    for tick in ax.yaxis.get_major_ticks():
        if abs(tick.get_loc()) < 1e-9:
            tick.tick1line.set_visible(False)
            tick.tick2line.set_visible(False)


def plot_storage_composition(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    dpi: int = 300,
    scope: str = "total",
) -> Path:
    rows = read_rows(csv_paths)
    epochs = available_epochs(rows)
    strategies = available_strategies(rows)
    main_table = _storage_table(rows, "main_storage_bytes", "final_main_storage_bytes", scope)
    fallback_table = _storage_table(rows, "fallback_storage_bytes", "final_fallback_storage_bytes", scope)

    configure_plot_style()
    fig, ax = plt.subplots(figsize=(7.2, 5.25))
    x_positions = list(range(len(strategies)))
    bar_width = min(0.22, 0.78 / max(len(epochs), 1))
    offsets = [(i - (len(epochs) - 1) / 2.0) * bar_width for i in range(len(epochs))]

    max_total = 0.0
    for index, epoch in enumerate(epochs):
        color = _epoch_color(epoch, index)
        xs = [x + offsets[index] for x in x_positions]
        main_values = [main_table[strategy][epoch] for strategy in strategies]
        fallback_values = [fallback_table[strategy][epoch] for strategy in strategies]
        max_total = max(max_total, max(m + f for m, f in zip(main_values, fallback_values)))
        ax.bar(
            xs,
            main_values,
            width=bar_width * 0.88,
            color=color,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )
        ax.bar(
            xs,
            fallback_values,
            bottom=main_values,
            width=bar_width * 0.88,
            color=color,
            alpha=0.42,
            hatch="///",
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([STRATEGY_LABELS.get(strategy, strategy) for strategy in strategies])
    ax.set_xlabel("数据结构策略", labelpad=6)
    ax.set_ylabel(STORAGE_SCOPE_LABELS[scope], labelpad=4)
    upper = max(10.0, max_total * 1.14)
    ax.set_ylim(0, upper)
    ax.tick_params(axis="both", direction="in", length=4.5, width=1.45)
    ax.tick_params(axis="x", length=0, width=0)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)
    ax.margins(x=0.08)
    style_spines(ax)

    epoch_handles = [
        Patch(facecolor=_epoch_color(epoch, index), edgecolor="white", label=f"{epoch} epoch")
        for index, epoch in enumerate(epochs)
    ]
    component_handles = [
        Patch(facecolor="#909090", edgecolor="white", label="主结构"),
        Patch(facecolor="#909090", edgecolor="white", hatch="///", alpha=0.42, label="Fallback"),
    ]
    legend1 = ax.legend(handles=epoch_handles, loc="upper left", bbox_to_anchor=(0.035, 0.965), frameon=False)
    ax.add_artist(legend1)
    ax.legend(handles=component_handles, loc="upper left", bbox_to_anchor=(0.035, 0.76), frameon=False)

    fig.tight_layout(pad=0.8)
    bottom_padding = _bottom_axis_gap_data_units(fig, ax, upper, BOTTOM_AXIS_GAP_MM)
    ax.set_ylim(-bottom_padding, upper)
    fig.canvas.draw()
    _hide_zero_y_tick_mark(ax)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot storage composition by strategy and epoch.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--scope",
        choices=sorted(STORAGE_SCOPE_LABELS),
        default="total",
        help="Storage view to plot: total retained storage, average per-epoch storage, or final epoch storage.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(f"plot: {plot_storage_composition(args.csv, args.output, dpi=args.dpi, scope=args.scope)}")


if __name__ == "__main__":
    main()
