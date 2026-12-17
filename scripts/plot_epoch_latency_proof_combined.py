from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    BYTES_PER_MB,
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


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "epoch_latency_proof_combined.png"


PROOF_COLORS = {
    30: "#D9EAF2",
    50: "#8FB7D3",
    80: "#476A92",
}

LATENCY_COLORS = {
    30: "#DFEEDD",
    50: "#94C59A",
    80: "#3D7A5B",
}

FALLBACK_PROOF_COLORS = ["#D9EAF2", "#B7D3E4", "#8FB7D3", "#6A8FB6", "#476A92"]
FALLBACK_LATENCY_COLORS = ["#DFEEDD", "#BADDB8", "#94C59A", "#68A178", "#3D7A5B"]


def _build_metric_table(
    rows: Sequence[Dict[str, str]],
    *,
    metric: str,
    divisor: float = 1.0,
) -> Dict[str, Dict[int, float]]:
    table: Dict[str, Dict[int, float]] = {}
    for row in rows:
        strategy = row.get("strategy", "")
        epoch = to_int(row.get("epochs"))
        if not strategy or epoch <= 0:
            continue
        table.setdefault(strategy, {})[epoch] = to_float(row.get(metric)) / divisor
    return table


def _validate_table(
    table: Dict[str, Dict[int, float]],
    *,
    strategies: Sequence[str],
    epochs: Sequence[int],
    metric_name: str,
) -> None:
    missing = [
        f"{strategy}@{epoch}"
        for strategy in strategies
        for epoch in epochs
        if epoch not in table.get(strategy, {})
    ]
    if missing:
        raise ValueError(f"Missing {metric_name} values for: " + ", ".join(missing))


def _draw_grouped_bars(
    ax: plt.Axes,
    table: Dict[str, Dict[int, float]],
    *,
    epochs: Sequence[int],
    strategies: Sequence[str],
    colors: Dict[int, str],
    fallback_colors: Sequence[str],
) -> List[float]:
    x_positions = list(range(len(strategies)))
    bar_width = min(0.22, 0.78 / max(len(epochs), 1))
    offsets = [
        (index - (len(epochs) - 1) / 2.0) * bar_width
        for index in range(len(epochs))
    ]

    all_values: List[float] = []
    for index, epoch in enumerate(epochs):
        values = [table[strategy][epoch] for strategy in strategies]
        all_values.extend(values)
        ax.bar(
            [x + offsets[index] for x in x_positions],
            values,
            width=bar_width * 0.88,
            color=colors.get(epoch, fallback_colors[index % len(fallback_colors)]),
            edgecolor="white",
            linewidth=0.7,
            label=f"{epoch} epoch",
            zorder=3,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([STRATEGY_LABELS.get(strategy, strategy) for strategy in strategies])
    return all_values


def _style_axis(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#303030")
        spine.set_linewidth(1.55)

    ax.tick_params(axis="both", direction="in", length=3.2, width=1.2, colors="#303030")
    ax.tick_params(axis="x", length=0, width=0)
    ax.grid(False)
    ax.margins(x=0.08)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.04, 0.96),
        ncols=1,
        frameon=False,
        handlelength=1.55,
        handletextpad=0.48,
        labelspacing=0.08,
        borderaxespad=0.0,
    )


def _set_proof_axis(ax: plt.Axes, values: Sequence[float]) -> None:
    y_max = max(values) if values else 1.0
    tick_interval = 1
    tick_upper_bound = max(tick_interval, math.ceil(y_max / tick_interval) * tick_interval)
    display_upper_bound = tick_upper_bound + tick_interval * 0.24
    bottom_padding = display_upper_bound * 0.008
    ax.set_ylim(-bottom_padding, display_upper_bound)
    ax.set_yticks(list(range(tick_interval, int(tick_upper_bound) + tick_interval, tick_interval)))


def _set_latency_axis(ax: plt.Axes, values: Sequence[float]) -> None:
    y_max = max(values) if values else 1.0
    tick_interval = nice_tick_interval(y_max)
    tick_upper_bound = max(tick_interval, math.ceil(y_max * 1.08 / tick_interval) * tick_interval)
    display_upper_bound = tick_upper_bound + tick_interval * 0.24
    bottom_padding = display_upper_bound * 0.008
    ax.set_ylim(-bottom_padding, display_upper_bound)
    ax.set_yticks(list(range(tick_interval, int(tick_upper_bound) + tick_interval, tick_interval)))


def plot_epoch_latency_proof_combined(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    epochs: Sequence[int] | None = None,
    strategies: Sequence[str] | None = None,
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

    proof_table = _build_metric_table(rows, metric="avg_proof_bytes", divisor=BYTES_PER_MB)
    latency_table = _build_metric_table(rows, metric="avg_query_ms")
    _validate_table(proof_table, strategies=selected_strategies, epochs=selected_epochs, metric_name="avg_proof_bytes")
    _validate_table(latency_table, strategies=selected_strategies, epochs=selected_epochs, metric_name="avg_query_ms")

    configure_plot_style(compact=True, legend_size=8)
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, axes = plt.subplots(1, 2, figsize=(9.72, 4.13), gridspec_kw={"wspace": 0.18})

    proof_values = _draw_grouped_bars(
        axes[0],
        proof_table,
        epochs=selected_epochs,
        strategies=selected_strategies,
        colors=PROOF_COLORS,
        fallback_colors=FALLBACK_PROOF_COLORS,
    )
    axes[0].set_xlabel("数据结构策略", labelpad=4)
    axes[0].set_ylabel("平均证明大小 (MB)", labelpad=3)
    _set_proof_axis(axes[0], proof_values)
    _style_axis(axes[0])

    latency_values = _draw_grouped_bars(
        axes[1],
        latency_table,
        epochs=selected_epochs,
        strategies=selected_strategies,
        colors=LATENCY_COLORS,
        fallback_colors=FALLBACK_LATENCY_COLORS,
    )
    axes[1].set_xlabel("数据结构策略", labelpad=4)
    axes[1].set_ylabel("平均查询时延 (ms)", labelpad=3)
    _set_latency_axis(axes[1], latency_values)
    _style_axis(axes[1])

    captions = [
        "(a) 不同 epoch 下平均证明大小对比",
        "(b) 不同 epoch 下平均查询时延对比",
    ]
    for ax, caption in zip(axes, captions):
        ax.text(
            0.5,
            -0.17,
            caption,
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=9,
            color="#303030",
        )

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.2, top=0.96, wspace=0.18)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot proof size and query latency grouped bars side by side."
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
        help="Output image path. Defaults to artifacts/figures/epoch_latency_proof_combined.png.",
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
    parser.add_argument("--dpi", type=int, default=300, help="Output image DPI.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = plot_epoch_latency_proof_combined(
        args.csv,
        args.output,
        epochs=args.epochs,
        strategies=args.strategies,
        dpi=args.dpi,
    )
    print(f"plot: {output_path}")


if __name__ == "__main__":
    main()
