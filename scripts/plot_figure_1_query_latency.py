from __future__ import annotations

import argparse
from pathlib import Path

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_epoch_query_latency import plot_epoch_query_latency


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "figure1_query_latency.png"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Figure 1: average query latency by epoch.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--title", default=None)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = plot_epoch_query_latency(args.csv, args.output, title=args.title, dpi=args.dpi)
    print(f"plot: {output_path}")


if __name__ == "__main__":
    main()
