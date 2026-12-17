from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Render benchmark comparison plots from CSV.")
    parser.add_argument("--csv", required=True, help="Summary or aggregate benchmark CSV path.")
    parser.add_argument("--output-dir", default=None, help="Directory for generated plot images.")
    parser.add_argument("--title", default=None, help="Optional custom chart title.")
    args = parser.parse_args()

    try:
        from skyeye.experiments.plotting import plot_benchmark_csv
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        parser.error('Plotting requires matplotlib. Run python -m pip install ".[plot]" in the repository.')
    outputs = plot_benchmark_csv(args.csv, output_dir=args.output_dir, title=args.title)
    for path in outputs:
        print("plot:", path)


if __name__ == "__main__":
    main()
