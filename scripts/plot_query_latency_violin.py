from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    STRATEGY_LABELS,
    available_epochs,
    available_strategies,
    configure_plot_style,
    plt,
    read_rows,
    sample_values,
    to_int,
)
from matplotlib.patches import Patch


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "query_latency_violin.png"


EPOCH_COLORS = {
    30: "#DFEEDD",
    50: "#94C59A",
    80: "#3D7A5B",
}
FALLBACK_EPOCH_COLORS = ["#DFEEDD", "#BADDB8", "#94C59A", "#68A178", "#3D7A5B"]


def _parse_query_latencies(row: Dict[str, str]) -> List[float]:
    try:
        points = json.loads(row.get("proof_overhead_series") or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(points, list):
        return []

    values: List[float] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        value = point.get("query_cpu_ms")
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric > 0:
            values.append(numeric)
    return values


def _build_latency_distribution_table(
    rows: Sequence[Dict[str, str]],
    *,
    max_points_per_violin: int,
) -> Dict[str, Dict[int, List[float]]]:
    table: Dict[str, Dict[int, List[float]]] = {}
    for row in rows:
        strategy = row.get("strategy", "")
        epoch = to_int(row.get("epochs"))
        if not strategy or epoch <= 0:
            continue
        values = _parse_query_latencies(row)
        if not values:
            continue
        sampled = sample_values(values, max_points=max_points_per_violin, seed=epoch * 1009 + len(strategy))
        table.setdefault(strategy, {})[epoch] = [math.log10(value) for value in sampled]
    return table


def _epoch_color(epoch: int, index: int) -> str:
    return EPOCH_COLORS.get(epoch, FALLBACK_EPOCH_COLORS[index % len(FALLBACK_EPOCH_COLORS)])


def plot_query_latency_violin(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    epochs: Sequence[int] | None = None,
    strategies: Sequence[str] | None = None,
    title: str | None = None,
    dpi: int = 300,
    max_points_per_violin: int = 1600,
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

    table = _build_latency_distribution_table(rows, max_points_per_violin=max_points_per_violin)
    missing = [
        f"{strategy}@{epoch}"
        for strategy in selected_strategies
        for epoch in selected_epochs
        if epoch not in table.get(strategy, {})
    ]
    if missing:
        raise ValueError("Missing query_cpu_ms distributions for: " + ", ".join(missing))

    configure_plot_style(legend_size=12)
    fig, ax = plt.subplots(figsize=(7.2, 5.25))

    x_positions = list(range(len(selected_strategies)))
    violin_width = min(0.2, 0.72 / max(len(selected_epochs), 1))
    offsets = [
        (index - (len(selected_epochs) - 1) / 2.0) * violin_width
        for index in range(len(selected_epochs))
    ]

    all_log_values: List[float] = []
    for epoch_index, epoch in enumerate(selected_epochs):
        datasets = [table[strategy][epoch] for strategy in selected_strategies]
        positions = [x + offsets[epoch_index] for x in x_positions]
        color = _epoch_color(epoch, epoch_index)
        all_log_values.extend(value for dataset in datasets for value in dataset)

        parts = ax.violinplot(
            datasets,
            positions=positions,
            widths=violin_width * 0.86,
            showmeans=False,
            showmedians=False,
            showextrema=False,
            bw_method=0.35,
        )
        for body in parts["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor("white")
            body.set_linewidth(0.55)
            body.set_alpha(0.82)

        ax.boxplot(
            datasets,
            positions=positions,
            widths=violin_width * 0.28,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": "#303030", "linewidth": 0.8, "alpha": 0.72},
            medianprops={"color": "#303030", "linewidth": 1.0},
            whiskerprops={"color": "#303030", "linewidth": 0.75},
            capprops={"color": "#303030", "linewidth": 0.75},
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([STRATEGY_LABELS.get(strategy, strategy) for strategy in selected_strategies])
    ax.set_xlabel("数据结构策略", labelpad=6)
    ax.set_ylabel("查询 CPU 时延 (ms)", labelpad=10)

    if title:
        ax.set_title(title, pad=18, fontsize=17)

    y_min = math.floor(min(all_log_values) * 2) / 2
    y_max = math.ceil(max(all_log_values) * 2) / 2
    ax.set_ylim(y_min - 0.08, y_max + 0.12)
    tick_values = [0, 1, 2, 3]
    if y_max >= 4:
        tick_values.append(4)
    ax.set_yticks([tick for tick in tick_values if y_min <= tick <= y_max + 0.1])
    ax.set_yticklabels([f"{10 ** tick:g}" for tick in ax.get_yticks()])

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#303030")
        spine.set_linewidth(1.9)

    ax.tick_params(axis="both", direction="in", length=4.5, width=1.45, colors="#303030")
    ax.tick_params(axis="x", length=0, width=0)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    ax.margins(x=0.08)

    legend_handles = [
        Patch(facecolor=_epoch_color(epoch, index), edgecolor="white", label=f"{epoch} epoch")
        for index, epoch in enumerate(selected_epochs)
    ]
    ax.legend(
        handles=legend_handles,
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
        description="Plot grouped violin distributions for per-query latency."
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
        help="Output image path. Defaults to artifacts/figures/query_latency_violin.png.",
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
    parser.add_argument(
        "--max-points-per-violin",
        type=int,
        default=1600,
        help="Deterministic sample size per strategy/epoch violin.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = plot_query_latency_violin(
        args.csv,
        args.output,
        epochs=args.epochs,
        strategies=args.strategies,
        title=args.title,
        dpi=args.dpi,
        max_points_per_violin=args.max_points_per_violin,
    )
    print(f"plot: {output_path}")


if __name__ == "__main__":
    main()
