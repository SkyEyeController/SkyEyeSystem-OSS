from __future__ import annotations

import argparse
from pathlib import Path

from combine_figure_1_3 import combine_figures
from figure_paths import FIGURE_DIR


DEFAULT_LEFT_PATH = FIGURE_DIR / "figure2_proof_size.png"
DEFAULT_RIGHT_PATH = FIGURE_DIR / "figure4_proof_size_violin.png"
DEFAULT_OUTPUT_PATH = FIGURE_DIR / "figure2_figure4_combined.png"

LEFT_LABEL = "(a) 不同数据结构策略下平均证明大小"
RIGHT_LABEL = "(b) 不同数据结构策略下证明大小分布"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine Figure 2 and Figure 4 side by side.")
    parser.add_argument("--left", type=Path, default=DEFAULT_LEFT_PATH)
    parser.add_argument("--right", type=Path, default=DEFAULT_RIGHT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = combine_figures(
        args.left,
        args.right,
        args.output,
        left_label=LEFT_LABEL,
        right_label=RIGHT_LABEL,
    )
    print(f"combined: {output_path}")


if __name__ == "__main__":
    main()
