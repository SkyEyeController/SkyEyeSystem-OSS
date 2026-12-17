from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR, REPO_ROOT
from plot_figure_utils import (
    TEXT_COLOR,
    configure_plot_style,
    plt,
    read_rows,
    to_float,
    to_int,
)


# Allow the script to generate missing baselines from a source checkout.
sys.path.insert(0, str(REPO_ROOT / "src"))
from skyeye.experiments.chapter5 import (
    RESULTS_DIR as CHAPTER5_RESULTS_DIR,
    Chapter5Config,
    run_prediction_experiment,
)


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "epoch_prediction_accuracy.png"
LINE_COLOR = "#476A92"
MARKER_FACE = "#D9EAF2"
EMPIRICAL_LINE_COLOR = "#94C59A"
EMPIRICAL_MARKER_FACE = "#D8E9DA"


def _prediction_points(rows: Sequence[Dict[str, str]]) -> List[tuple[int, float, int, int]]:
    points: List[tuple[int, float, int, int]] = []
    for row in rows:
        if row.get("strategy") != "adaptive":
            continue
        evaluated = to_int(row.get("hotspot_prediction_evaluated"))
        if evaluated <= 0:
            continue
        epoch = to_int(row.get("epochs"))
        matches = to_int(row.get("hotspot_prediction_matches"))
        accuracy = to_float(row.get("hotspot_prediction_accuracy_percent"))
        points.append((epoch, accuracy, matches, evaluated))
    return sorted(points)


def _chapter5_prediction_csvs() -> List[Path]:
    if not CHAPTER5_RESULTS_DIR.exists():
        return []
    return sorted(
        CHAPTER5_RESULTS_DIR.glob("chapter5_prediction_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _chapter5_empirical_points_from_csvs(
    epochs: Sequence[int],
    csv_paths: Sequence[Path],
) -> Dict[int, tuple[float, int, int]]:
    wanted = set(epochs)
    points: Dict[int, tuple[float, int, int]] = {}
    for csv_path in csv_paths:
        rows = read_rows([csv_path])
        total_steps_values = {
            to_int(row.get("total_steps"))
            for row in rows
            if row.get("predictor") == "frequency"
        }
        for total_steps in sorted(total_steps_values):
            if total_steps not in wanted or total_steps in points:
                continue
            subset = [
                row
                for row in rows
                if row.get("predictor") == "frequency"
                and to_int(row.get("total_steps")) == total_steps
            ]
            if not subset:
                continue
            matches = sum(1 for row in subset if str(row.get("top1_correct")).lower() == "true")
            evaluated = len(subset)
            points[total_steps] = (matches / evaluated * 100.0, matches, evaluated)
    return points


def _run_chapter5_empirical_prediction(total_steps: int) -> Path:
    config = Chapter5Config(
        single_epochs=0,
        dynamic_phase_epochs=total_steps,
    )
    output_path = run_prediction_experiment(config)
    unique_path = output_path.with_name(f"{output_path.stem}_steps{total_steps}{output_path.suffix}")
    counter = 1
    while unique_path.exists():
        unique_path = output_path.with_name(f"{output_path.stem}_steps{total_steps}_{counter}{output_path.suffix}")
        counter += 1
    output_path.replace(unique_path)
    return unique_path


def _empirical_prediction_points(epochs: Sequence[int]) -> List[tuple[int, float, int, int]]:
    empirical_by_epoch = _chapter5_empirical_points_from_csvs(epochs, _chapter5_prediction_csvs())
    missing_epochs = [epoch for epoch in dict.fromkeys(epochs) if epoch not in empirical_by_epoch]
    generated_paths: List[Path] = []
    for epoch in missing_epochs:
        generated_paths.append(_run_chapter5_empirical_prediction(epoch))
    if generated_paths:
        empirical_by_epoch.update(_chapter5_empirical_points_from_csvs(epochs, generated_paths))
    points: List[tuple[int, float, int, int]] = []
    for epoch in epochs:
        if epoch not in empirical_by_epoch:
            continue
        accuracy, matches, evaluated = empirical_by_epoch[epoch]
        points.append((epoch, accuracy, matches, evaluated))
    return points


def plot_epoch_prediction_accuracy(
    csv_paths: Sequence[Path],
    output_path: Path,
    *,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    rows = read_rows(csv_paths)
    points = _prediction_points(rows)
    if not points:
        raise ValueError("No adaptive prediction accuracy values found in input CSV files.")

    epochs = [epoch for epoch, _, _, _ in points]
    accuracies = [accuracy for _, accuracy, _, _ in points]
    empirical_points = _empirical_prediction_points(epochs)
    empirical_accuracies = [accuracy for _, accuracy, _, _ in empirical_points]

    configure_plot_style(legend_size=12)
    fig, ax = plt.subplots(figsize=(7.2, 5.25))

    ax.plot(
        epochs,
        accuracies,
        color=LINE_COLOR,
        linewidth=2.2,
        marker="o",
        markersize=8.0,
        markerfacecolor=MARKER_FACE,
        markeredgecolor=LINE_COLOR,
        markeredgewidth=1.6,
        zorder=3,
        label="基准测试中的自适应策略",
    )

    if empirical_points:
        ax.plot(
            [epoch for epoch, _, _, _ in empirical_points],
            empirical_accuracies,
            color=EMPIRICAL_LINE_COLOR,
            linewidth=2.2,
            marker="s",
            markersize=7.4,
            markerfacecolor=EMPIRICAL_MARKER_FACE,
            markeredgecolor=EMPIRICAL_LINE_COLOR,
            markeredgewidth=1.5,
            zorder=3,
            label="经验预测准确率",
        )

    for epoch, accuracy, matches, evaluated in points:
        ax.text(
            epoch,
            accuracy + 0.50,
            f"{accuracy:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            color=TEXT_COLOR,
        )
        ax.text(
            epoch,
            accuracy - 0.75,
            f"{matches}/{evaluated}",
            ha="center",
            va="top",
            fontsize=9,
            color="#5f5f5f",
        )

    for epoch, accuracy, matches, evaluated in empirical_points:
        ax.text(
            epoch,
            accuracy + 1.25,
            f"{accuracy:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#4f6f54",
        )
        ax.text(
            epoch,
            accuracy - 1.05,
            f"{matches}/{evaluated}",
            ha="center",
            va="top",
            fontsize=8.5,
            color="#5f5f5f",
        )

    ax.set_xticks(epochs)
    ax.set_xlabel("训练轮次 (epoch)", labelpad=6)
    ax.set_ylabel("平均预测准确率 (%)", labelpad=4)
    y_values = accuracies + empirical_accuracies
    y_min = min(y_values) if y_values else 85.0
    y_max = max(y_values) if y_values else 95.0
    ax.set_ylim(max(0.0, y_min - 4.0), min(100.0, y_max + 4.0))

    if title:
        ax.set_title(title, pad=18, fontsize=17)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(TEXT_COLOR)
        spine.set_linewidth(1.9)

    ax.tick_params(axis="both", direction="in", length=4.5, width=1.45, colors=TEXT_COLOR)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)
    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.98, 0.54),
        frameon=False,
        fontsize=11,
        handlelength=2.2,
    )

    fig.tight_layout(pad=0.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot average prediction accuracy for 30/50/80 epoch benchmark summaries. "
            "Missing frequency baselines are generated in logs/chapter5/."
        )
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
        help="Output image path. Defaults to artifacts/figures/epoch_prediction_accuracy.png.",
    )
    parser.add_argument("--title", default=None, help="Optional chart title.")
    parser.add_argument("--dpi", type=int, default=300, help="Output image DPI.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = plot_epoch_prediction_accuracy(
        args.csv,
        args.output,
        title=args.title,
        dpi=args.dpi,
    )
    print(f"plot: {output_path}")


if __name__ == "__main__":
    main()
