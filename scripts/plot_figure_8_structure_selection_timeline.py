from __future__ import annotations

import argparse
from pathlib import Path

from figure_paths import DEFAULT_CSV_PATHS, FIGURE_DIR
from plot_structure_selection_timeline import plot_structure_selection_timeline


DEFAULT_OUTPUT_PATH = FIGURE_DIR / "figure8_structure_selection_timeline.png"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Figure 8: adaptive structure selection timeline.")
    parser.add_argument("--csv", nargs="+", type=Path, default=DEFAULT_CSV_PATHS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = plot_structure_selection_timeline(args.csv, args.output, dpi=args.dpi)
    print(f"plot: {output_path}")


if __name__ == "__main__":
    main()
