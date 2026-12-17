from __future__ import annotations

import argparse
from pathlib import Path

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_query_latency_violin import plot_query_latency_violin


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "figure6_query_latency_violin.png"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Figure 6: query latency distribution violin plot.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--title", default=None)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--max-points-per-violin", type=int, default=1600)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = plot_query_latency_violin(
        args.csv,
        args.output,
        title=args.title,
        dpi=args.dpi,
        max_points_per_violin=args.max_points_per_violin,
    )
    print(f"plot: {output_path}")


if __name__ == "__main__":
    main()
