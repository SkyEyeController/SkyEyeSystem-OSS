from __future__ import annotations

import argparse
from pathlib import Path

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_query_mix_structure_radar import plot_query_mix_structure_radar


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "figure7_mix_structure_radar.png"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Figure 7: query mix and structure choice radar charts.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = plot_query_mix_structure_radar(args.csv, args.output, dpi=args.dpi)
    print(f"plot: {output_path}")


if __name__ == "__main__":
    main()
