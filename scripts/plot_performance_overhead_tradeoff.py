from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_figure_utils import (
    BYTES_PER_MB,
    STRATEGY_COLORS,
    STRATEGY_LABELS,
    configure_plot_style,
    plt,
    read_rows,
    style_spines,
    to_float,
    to_int,
)
from matplotlib.lines import Line2D


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "performance_overhead_tradeoff.png"


def plot_performance_overhead_tradeoff(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    rows = read_rows(csv_paths)
    if not rows:
        raise ValueError("No rows found in input CSV files.")

    configure_plot_style()
    fig, ax = plt.subplots(figsize=(7.2, 5.25))

    for row in rows:
        strategy = row.get("strategy", "")
        epoch = to_int(row.get("epochs"))
        avg_query_ms = to_float(row.get("avg_query_ms"))
        proof_mb = to_float(row.get("avg_proof_bytes")) / BYTES_PER_MB
        fallback_rate = to_float(row.get("fallback_access_rate_percent"))
        size = 55 + fallback_rate * 3.0
        ax.scatter(
            avg_query_ms,
            proof_mb,
            s=size,
            color=STRATEGY_COLORS.get(strategy, "#777777"),
            alpha=0.82,
            edgecolors="white",
            linewidths=1.0,
            zorder=3,
        )
        ax.text(
            avg_query_ms,
            proof_mb + 0.11,
            str(epoch),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#4f4f4f",
        )

    ax.set_xlabel("平均查询时延 (ms)", labelpad=6)
    ax.set_ylabel("平均证明大小 (MB)", labelpad=4)
    ax.grid(axis="both", color="#e4e4e4", linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", direction="in", length=4.5, width=1.45)
    style_spines(ax)

    strategy_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=color,
            markeredgecolor="white",
            markersize=8,
            label=STRATEGY_LABELS.get(strategy, strategy),
        )
        for strategy, color in STRATEGY_COLORS.items()
    ]
    size_handles = [
        plt.scatter([], [], s=55 + rate * 3.0, color="#9a9a9a", alpha=0.6, edgecolors="white", label=f"{rate}%")
        for rate in (20, 60, 90)
    ]
    legend1 = ax.legend(handles=strategy_handles, loc="upper left", bbox_to_anchor=(0.035, 0.965), frameon=False)
    ax.add_artist(legend1)
    ax.legend(handles=size_handles, loc="lower right", frameon=False, title="Fallback rate")

    fig.tight_layout(pad=0.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot performance-overhead trade-off scatter.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    print(f"plot: {plot_performance_overhead_tradeoff(args.csv, args.output, dpi=args.dpi)}")


if __name__ == "__main__":
    main()
