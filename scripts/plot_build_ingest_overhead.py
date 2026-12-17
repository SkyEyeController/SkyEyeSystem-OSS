from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    EPOCH_COLORS,
    STRATEGY_LABELS,
    available_epochs,
    available_strategies,
    configure_plot_style,
    plt,
    read_rows,
    style_spines,
    to_float,
    to_int,
)


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "build_ingest_overhead_grouped.png"


def _metric_table(rows: Sequence[Dict[str, str]], field: str) -> Dict[str, Dict[int, float]]:
    table: Dict[str, Dict[int, float]] = {}
    for row in rows:
        strategy = row.get("strategy", "")
        epoch = to_int(row.get("epochs"))
        if not strategy or epoch <= 0:
            continue
        table.setdefault(strategy, {})[epoch] = to_float(row.get(field))
    return table


def _draw_grouped_metric(ax, table: Dict[str, Dict[int, float]], strategies: Sequence[str], epochs: Sequence[int]) -> None:
    x_positions = list(range(len(strategies)))
    bar_width = min(0.22, 0.78 / max(len(epochs), 1))
    offsets = [(i - (len(epochs) - 1) / 2.0) * bar_width for i in range(len(epochs))]
    for index, epoch in enumerate(epochs):
        ax.bar(
            [x + offsets[index] for x in x_positions],
            [table[strategy][epoch] for strategy in strategies],
            width=bar_width * 0.88,
            color=EPOCH_COLORS.get(epoch, "#8FB7D3"),
            edgecolor="white",
            linewidth=0.9,
            label=f"{epoch} epoch",
            zorder=3,
        )
    ax.set_xticks(x_positions)
    ax.set_xticklabels([STRATEGY_LABELS.get(strategy, strategy) for strategy in strategies])
    ax.tick_params(axis="both", direction="in", length=3.8, width=1.25)
    ax.tick_params(axis="x", length=0, width=0)
    ax.grid(axis="y", color="#e4e4e4", linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)
    ax.margins(x=0.08)
    style_spines(ax, linewidth=1.65)


def plot_build_ingest_overhead(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    rows = read_rows(csv_paths)
    epochs = available_epochs(rows)
    strategies = available_strategies(rows)
    build_table = _metric_table(rows, "avg_build_ms_per_epoch")
    ingest_table = _metric_table(rows, "avg_ingest_ms_per_epoch")

    configure_plot_style(compact=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.72, 4.13), gridspec_kw={"wspace": 0.18})
    _draw_grouped_metric(axes[0], build_table, strategies, epochs)
    _draw_grouped_metric(axes[1], ingest_table, strategies, epochs)

    axes[0].set_ylabel("平均构建开销 (ms/epoch)", labelpad=3)
    axes[0].set_xlabel("数据结构策略", labelpad=4)
    axes[1].set_ylabel("平均写入开销 (ms/epoch)", labelpad=3)
    axes[1].set_xlabel("数据结构策略", labelpad=4)
    axes[0].set_title("构建开销", pad=8)
    axes[1].set_title("写入开销", pad=8)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.035, 0.965), frameon=False)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.13, top=0.9, wspace=0.18)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot build and ingest overhead by strategy and epoch.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(f"plot: {plot_build_ingest_overhead(args.csv, args.output, dpi=args.dpi)}")


if __name__ == "__main__":
    main()
