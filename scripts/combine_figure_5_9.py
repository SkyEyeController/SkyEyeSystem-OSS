from __future__ import annotations

import argparse
from pathlib import Path

from combine_figure_1_3 import combine_figures
from figure_paths import FIGURE_DIR


DEFAULT_LEFT_PATH = FIGURE_DIR / "figure5_fallback_rate.png"
DEFAULT_RIGHT_PATH = FIGURE_DIR / "figure9_epoch_prediction_accuracy.png"
DEFAULT_OUTPUT_PATH = FIGURE_DIR / "figure5_figure9_combined.png"

LEFT_LABEL = "(a) 不同数据结构策略下结构回退率"
RIGHT_LABEL = "(b) 自适应热点预测准确率"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine Figure 5 and Figure 9 side by side.")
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
