from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    STRATEGY_LABELS,
    available_epochs,
    available_strategies,
    configure_plot_style,
    nice_tick_interval,
    plt,
    read_rows,
    to_float,
    to_int,
)
from matplotlib.ticker import MultipleLocator


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "epoch_query_latency_grouped.png"


EPOCH_COLORS = {
    30: "#DFEEDD",
    50: "#94C59A",
    80: "#3D7A5B",
}
FALLBACK_EPOCH_COLORS = ["#DFEEDD", "#BADDB8", "#94C59A", "#68A178", "#3D7A5B"]


def _build_latency_table(rows: Sequence[Dict[str, str]]) -> Dict[str, Dict[int, float]]:
    table: Dict[str, Dict[int, float]] = {}
    for row in rows:
        strategy = row.get("strategy", "")
        epoch = to_int(row.get("epochs"))
        if not strategy or epoch <= 0:
            continue
        table.setdefault(strategy, {})[epoch] = to_float(row.get("avg_query_ms"))
    return table


def _epoch_color(epoch: int, index: int) -> str:
    return EPOCH_COLORS.get(epoch, FALLBACK_EPOCH_COLORS[index % len(FALLBACK_EPOCH_COLORS)])


def plot_epoch_query_latency(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    epochs: Sequence[int] | None = None,
    strategies: Sequence[str] | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    rows = read_rows(csv_paths)
    if not rows:
        raise ValueError("No rows found in input CSV files.")

    selected_epochs = list(epochs) if epochs else available_epochs(rows)
    selected_strategies = list(strategies) if strategies else available_strategies(rows)
    if not selected_epochs:
        raise ValueError("No epoch values found in input CSV files.")
    if not selected_strategies:
        raise ValueError("No strategies found in input CSV files.")

    table = _build_latency_table(rows)
    missing = [
        f"{strategy}@{epoch}"
        for strategy in selected_strategies
        for epoch in selected_epochs
        if epoch not in table.get(strategy, {})
    ]
    if missing:
        raise ValueError("Missing avg_query_ms values for: " + ", ".join(missing))

    configure_plot_style(legend_size=12)
    fig, ax = plt.subplots(figsize=(7.2, 5.25))

    x_positions = list(range(len(selected_strategies)))
    bar_width = min(0.22, 0.78 / max(len(selected_epochs), 1))
    offsets = [
        (index - (len(selected_epochs) - 1) / 2.0) * bar_width
        for index in range(len(selected_epochs))
    ]

    all_values: List[float] = []
    for index, epoch in enumerate(selected_epochs):
        values = [table[strategy][epoch] for strategy in selected_strategies]
        all_values.extend(values)
        ax.bar(
            [x + offsets[index] for x in x_positions],
            values,
            width=bar_width * 0.88,
            color=_epoch_color(epoch, index),
            edgecolor="white",
            linewidth=0.9,
            label=f"{epoch} epoch",
            zorder=3,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([STRATEGY_LABELS.get(strategy, strategy) for strategy in selected_strategies])
    ax.set_xlabel("数据结构策略", labelpad=6)
    ax.set_ylabel("平均查询时延 (ms)", labelpad=10)

    if title:
        ax.set_title(title, pad=18, fontsize=17)

    y_max = max(all_values) if all_values else 1.0
    tick_interval = nice_tick_interval(y_max)
    tick_upper_bound = max(tick_interval, math.ceil(y_max * 1.08 / tick_interval) * tick_interval)
    display_upper_bound = tick_upper_bound + tick_interval * 0.24
    bottom_padding = display_upper_bound * 0.008
    ax.set_ylim(-bottom_padding, display_upper_bound)
    ax.set_yticks(list(range(tick_interval, int(tick_upper_bound) + tick_interval, tick_interval)))

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#303030")
        spine.set_linewidth(1.9)

    ax.tick_params(axis="both", direction="in", length=4.5, width=1.45, colors="#303030")
    ax.tick_params(axis="x", length=0, width=0)
    ax.grid(False)
    ax.margins(x=0.08)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.035, 0.965 if title is None else 0.925),
        ncols=1,
        frameon=False,
        handlelength=1.6,
        handletextpad=0.55,
        labelspacing=0.12,
        borderaxespad=0.0,
    )

    fig.tight_layout(pad=0.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot grouped average query latency bars for 30/50/80 epoch benchmark summaries."
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        type=Path,
        default=DEFAULT_CSV_PATHS,
        help="Input benchmark summary CSV files. Defaults to the three stream-cycle-heavy summaries in artifacts/benchmarks/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output image path. Defaults to artifacts/figures/epoch_query_latency_grouped.png.",
    )
    parser.add_argument(
        "--epochs",
        nargs="+",
        type=int,
        default=None,
        help="Epoch groups to draw. Defaults to every epoch found in the input CSVs.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="Strategy order to draw. Defaults to adaptive, merkle_bplus, merkle_trie, fenwick_tree, auth_set.",
    )
    parser.add_argument("--title", default=None, help="Optional chart title.")
    parser.add_argument("--dpi", type=int, default=300, help="Output image DPI.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = plot_epoch_query_latency(
        args.csv,
        args.output,
        epochs=args.epochs,
        strategies=args.strategies,
        title=args.title,
        dpi=args.dpi,
    )
    print(f"plot: {output_path}")


if __name__ == "__main__":
    main()
