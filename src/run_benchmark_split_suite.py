from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
LOGS_ROOT = PROJECT_ROOT / "logs"
SPLIT_PARTS_ROOT = LOGS_ROOT / "split_suite_parts"
RUN_BENCHMARK = SRC_ROOT / "run_benchmark.py"
BENCHMARK_LOG_PATH = LOGS_ROOT / "benchmark_run.log"
DEFAULT_STRATEGIES = ["adaptive", "merkle_bplus", "merkle_trie", "fenwick_tree", "auth_set"]


def _timestamp_suffix() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _csv_field_size_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def _reset_benchmark_log() -> None:
    LOGS_ROOT.mkdir(parents=True, exist_ok=True)
    BENCHMARK_LOG_PATH.write_text("", encoding="utf-8")


def _pythonpath_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_ROOT) if not existing else f"{SRC_ROOT}{os.pathsep}{existing}"
    return env


def _read_csv_rows(csv_path: Path) -> List[dict[str, str]]:
    _csv_field_size_limit()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _csv_matches_run(
    csv_path: Path,
    *,
    workload: str,
    strategy: str,
    chain_profile: str,
    epochs: int | None,
) -> bool:
    try:
        rows = _read_csv_rows(csv_path)
    except Exception:
        return False
    if not rows:
        return False
    return all(
        row.get("workload") == workload
        and row.get("strategy") == strategy
        and row.get("chain_profile") == chain_profile
        and (epochs is None or row.get("epochs") == str(epochs))
        for row in rows
    )


def _find_latest_completed_csv(
    *,
    workload: str,
    strategy: str,
    chain_profile: str,
    epochs: int | None,
) -> Path | None:
    candidates = sorted(
        SPLIT_PARTS_ROOT.glob(f"benchmark_{workload}_{strategy}_*_summary.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if _csv_matches_run(
            candidate,
            workload=workload,
            strategy=strategy,
            chain_profile=chain_profile,
            epochs=epochs,
        ):
            return candidate
    return None


def _run_strategy(
    *,
    workload: str,
    strategy: str,
    chain_profile: str,
    repeat: int,
    save_json: bool,
    epochs: int | None,
) -> Path:
    command = [
        sys.executable,
        str(RUN_BENCHMARK),
        "--workload",
        workload,
        "--strategy",
        strategy,
        "--chain-profile",
        chain_profile,
        "--repeat",
        str(repeat),
        "--save-csv",
        "--append-log",
    ]
    if epochs is not None:
        command.extend(["--epochs", str(epochs)])
    if save_json:
        command.append("--save-json")

    print(f"[split-suite] start strategy={strategy}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        env=_pythonpath_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    saved_csv: Path | None = None
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith("saved_csv:"):
            saved_csv = PROJECT_ROOT / line.split(":", 1)[1].strip()

    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"strategy {strategy} failed with exit code {return_code}")
    if saved_csv is None:
        raise RuntimeError(f"strategy {strategy} completed but did not print saved_csv")

    SPLIT_PARTS_ROOT.mkdir(parents=True, exist_ok=True)
    stable_csv = SPLIT_PARTS_ROOT / f"benchmark_{workload}_{strategy}_{_timestamp_suffix()}_summary.csv"
    shutil.copyfile(saved_csv, stable_csv)
    print(f"[split-suite] done strategy={strategy} csv={stable_csv}", flush=True)
    return stable_csv


def _merge_csvs(csv_paths: Iterable[Path], *, output_path: Path) -> Path:
    rows: List[dict[str, str]] = []
    fieldnames: List[str] | None = None

    for csv_path in csv_paths:
        _csv_field_size_limit()
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise RuntimeError(f"missing CSV header: {csv_path}")
            if fieldnames is None:
                fieldnames = list(reader.fieldnames)
            elif fieldnames != list(reader.fieldnames):
                raise RuntimeError(f"CSV header mismatch: {csv_path}")
            rows.extend(dict(row) for row in reader)

    if not rows or fieldnames is None:
        raise RuntimeError("no benchmark rows were produced")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a benchmark suite as separate per-strategy processes, then merge CSVs and plot."
    )
    parser.add_argument(
        "--workload",
        default="stream_cycle_heavy",
        choices=["mixed", "prefix_heavy", "analytics_heavy", "stream_cycle_heavy"],
        help="Benchmark workload profile.",
    )
    parser.add_argument(
        "--chain-profile",
        default="ethereum",
        choices=["local", "ethereum", "bsc", "polygon"],
        help="Simulated blockchain environment for on-chain anchoring.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=DEFAULT_STRATEGIES,
        choices=DEFAULT_STRATEGIES,
        help="Strategies to run sequentially.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Repeat each strategy within its own process.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the number of logical epochs for each benchmark process.",
    )
    parser.add_argument("--save-json", action="store_true", help="Also save each per-strategy JSON result.")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not reuse matching completed per-strategy CSVs from logs/split_suite_parts.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue with later strategies if one strategy is killed or fails.",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Do not run benchmarks; merge the latest matching completed CSVs for the selected strategies.",
    )
    parser.add_argument("--no-plot", action="store_true", help="Only merge CSVs; do not generate plots.")
    parser.add_argument("--output-dir", default=None, help="Directory for generated plot images.")
    parser.add_argument("--title", default=None, help="Optional custom chart title.")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be a positive integer")

    csv_paths: List[Path] = []
    failed_strategies: List[str] = []
    log_reset = False
    for strategy in args.strategies:
        completed_csv = None if args.no_resume else _find_latest_completed_csv(
            workload=args.workload,
            strategy=strategy,
            chain_profile=args.chain_profile,
            epochs=args.epochs,
        )
        if completed_csv is not None:
            print(f"[split-suite] reuse strategy={strategy} csv={completed_csv}", flush=True)
            csv_paths.append(completed_csv)
            continue
        if args.merge_only:
            failed_strategies.append(strategy)
            print(f"[split-suite] missing completed csv strategy={strategy}", flush=True)
            continue

        try:
            if not log_reset:
                _reset_benchmark_log()
                log_reset = True
            csv_paths.append(
                _run_strategy(
                    workload=args.workload,
                    strategy=strategy,
                    chain_profile=args.chain_profile,
                    repeat=args.repeat,
                    save_json=args.save_json,
                    epochs=args.epochs,
                )
            )
        except RuntimeError as exc:
            failed_strategies.append(strategy)
            print(f"[split-suite] failed strategy={strategy}: {exc}", flush=True)
            if not args.keep_going:
                raise

    merged_csv = _merge_csvs(
        csv_paths,
        output_path=LOGS_ROOT / f"benchmark_{args.workload}_split_suite_{_timestamp_suffix()}_summary.csv",
    )
    print("merged_csv:", merged_csv, flush=True)
    if failed_strategies:
        print("failed_strategies:", ",".join(failed_strategies), flush=True)

    if not args.no_plot:
        from skyeye.experiments.plotting import plot_benchmark_csv

        for plot_path in plot_benchmark_csv(merged_csv, output_dir=args.output_dir, title=args.title):
            print("saved_plot:", plot_path, flush=True)


if __name__ == "__main__":
    main()
