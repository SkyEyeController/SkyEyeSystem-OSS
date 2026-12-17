from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable

from skyeye.experiments.benchmark import (
    aggregate_benchmark_runs,
    aggregate_to_text,
    benchmark_to_text,
    build_stream_cycle_fixture,
    configure_benchmark_log,
    reset_benchmark_log,
    run_benchmark,
    save_aggregate_csv,
    save_benchmark_csv,
    save_benchmark_results,
    STREAM_CYCLE_HEAVY_BLOCKS_PER_EPOCH,
    STREAM_CYCLE_HEAVY_BLOCK_SIZE,
    STREAM_CYCLE_HEAVY_EPOCHS,
    STREAM_CYCLE_HEAVY_QUERIES_PER_BLOCK,
)


_PARALLEL_STREAM_FIXTURE = None


def _suite_process_context():
    try:
        return mp.get_context("fork")
    except ValueError:
        return None


def _run_suite_strategy_worker(payload):
    configure_benchmark_log()
    strategy, workload, chain_profile, repeat, epochs = payload
    stream_fixture = _PARALLEL_STREAM_FIXTURE if workload == "stream_cycle_heavy" else None
    if workload == "stream_cycle_heavy" and stream_fixture is None:
        stream_fixture = build_stream_cycle_fixture(epochs=epochs or STREAM_CYCLE_HEAVY_EPOCHS)

    def emit(message: str) -> None:
        print(f"[progress:{strategy}] {message}", flush=True)

    repeated = [
        run_benchmark(
            workload=workload,
            strategy=strategy,
            chain_profile=chain_profile,
            epochs=epochs,
            progress_callback=emit,
            stream_fixture=stream_fixture,
        )
        for _ in range(repeat)
    ]
    return strategy, repeated


def _build_progress_logger() -> Callable[[str], None]:
    last_emit = {"ts": 0.0}

    def emit(message: str) -> None:
        now = time.time()
        # Avoid flooding stdout during heavy stream benchmarks while still
        # keeping the user informed that work is advancing.
        if "progress block=" in message and now - last_emit["ts"] < 2.0:
            return
        last_emit["ts"] = now
        print(f"[progress] {message}", flush=True)

    return emit


def main() -> None:
    parser = argparse.ArgumentParser(description="Run performance benchmarks for SkyEyeSystem.")
    parser.add_argument(
        "--workload",
        default="mixed",
        choices=["mixed", "prefix_heavy", "analytics_heavy", "stream_cycle_heavy"],
        help="Benchmark workload profile.",
    )
    parser.add_argument(
        "--strategy",
        default="suite",
        choices=["suite", "adaptive", "merkle_bplus", "merkle_trie", "fenwick_tree", "auth_set"],
        help="Structure strategy to evaluate. Use suite to compare all strategies.",
    )
    parser.add_argument(
        "--chain-profile",
        default="ethereum",
        choices=["local", "ethereum", "bsc", "polygon"],
        help="Simulated blockchain environment for on-chain anchoring.",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Persist benchmark summaries into logs/ as JSON.",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Persist benchmark summaries into logs/ as CSV.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat the same benchmark multiple times and print aggregate stats.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the number of logical epochs for the selected workload.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate comparison plots from the exported CSV.",
    )
    parser.add_argument(
        "--suite-workers",
        type=int,
        default=0,
        help="Parallel worker processes for --strategy suite. Use 1 for sequential execution.",
    )
    parser.add_argument(
        "--append-log",
        action="store_true",
        help="Append to logs/benchmark_run.log instead of clearing it before this run.",
    )
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be a positive integer")
    if args.repeat < 1:
        parser.error("--repeat must be a positive integer")
    if args.suite_workers < 0:
        parser.error("--suite-workers must be nonnegative")
    if args.plot:
        try:
            from skyeye.experiments.plotting import plot_benchmark_csv
        except ModuleNotFoundError as exc:
            if exc.name != "matplotlib":
                raise
            parser.error('Plotting requires matplotlib. Run python -m pip install ".[plot]" in the repository.')
    if not args.append_log:
        reset_benchmark_log()
    configure_benchmark_log()
    progress_logger = _build_progress_logger()
    stream_fixture = None
    if args.workload == "stream_cycle_heavy":
        stream_epochs = args.epochs or STREAM_CYCLE_HEAVY_EPOCHS
        progress_logger(
            "prebuilding shared stream_cycle_heavy fixture "
            f"epochs={stream_epochs} "
            f"blocks_per_epoch={STREAM_CYCLE_HEAVY_BLOCKS_PER_EPOCH} "
            f"block_size={STREAM_CYCLE_HEAVY_BLOCK_SIZE} "
            f"queries_per_epoch={STREAM_CYCLE_HEAVY_QUERIES_PER_BLOCK}"
        )
        stream_fixture = build_stream_cycle_fixture(epochs=stream_epochs)
        progress_logger(
            f"fixture ready blocks={len(stream_fixture.block_records)} "
            f"query_plans={len(stream_fixture.query_plans)} "
            f"records={len(stream_fixture.block_records) * stream_fixture.block_size} "
            f"fixture_id={stream_fixture.fixture_id}"
        )

    summaries = []
    aggregate_groups = []
    if args.strategy == "suite":
        global _PARALLEL_STREAM_FIXTURE
        strategy_names = ["adaptive", "merkle_bplus", "merkle_trie", "fenwick_tree", "auth_set"]
        suite_workers = len(strategy_names) if args.suite_workers <= 0 else min(args.suite_workers, len(strategy_names))
        if suite_workers == 1:
            for strategy in strategy_names:
                if stream_fixture is not None:
                    progress_logger(
                        f"suite strategy={strategy} using shared fixture_id={stream_fixture.fixture_id} "
                        f"fixture_object_id={id(stream_fixture)}"
                    )
                repeated = [
                    run_benchmark(
                        workload=args.workload,
                        strategy=strategy,
                        chain_profile=args.chain_profile,
                        epochs=args.epochs,
                        progress_callback=progress_logger,
                        stream_fixture=stream_fixture,
                    )
                    for _ in range(args.repeat)
                ]
                summaries.extend(repeated)
                aggregate_groups.append(aggregate_benchmark_runs(repeated))
        else:
            _PARALLEL_STREAM_FIXTURE = stream_fixture
            progress_logger(
                f"suite parallel start strategies={len(strategy_names)} workers={suite_workers} repeat={args.repeat}"
            )
            results_by_strategy = {}
            with ProcessPoolExecutor(max_workers=suite_workers, mp_context=_suite_process_context()) as executor:
                futures = {
                    executor.submit(
                        _run_suite_strategy_worker,
                        (strategy, args.workload, args.chain_profile, args.repeat, args.epochs),
                    ): strategy
                    for strategy in strategy_names
                }
                for future in as_completed(futures):
                    strategy = futures[future]
                    completed_strategy, repeated = future.result()
                    results_by_strategy[completed_strategy] = repeated
                    progress_logger(
                        f"suite parallel done strategy={strategy} runs={len(repeated)}"
                    )
            for strategy in strategy_names:
                repeated = results_by_strategy[strategy]
                summaries.extend(repeated)
                aggregate_groups.append(aggregate_benchmark_runs(repeated))
            _PARALLEL_STREAM_FIXTURE = None
    else:
        repeated = [
            run_benchmark(
                workload=args.workload,
                strategy=args.strategy,
                chain_profile=args.chain_profile,
                epochs=args.epochs,
                progress_callback=progress_logger,
                stream_fixture=stream_fixture,
            )
            for _ in range(args.repeat)
        ]
        summaries.extend(repeated)
        aggregate_groups.append(aggregate_benchmark_runs(repeated))

    for summary in summaries:
        print(benchmark_to_text(summary))
        print("  chosen_structures:", summary.chosen_structures)
        print("  query_type_counts:", summary.query_type_counts)
        print(
            "  onchain:",
            {
                "total_anchor_ops": summary.total_anchor_ops,
                "avg_anchor_submit_ms": round(summary.avg_anchor_submit_ms, 3),
                "avg_anchor_inclusion_ms": round(summary.avg_anchor_inclusion_ms, 3),
                "avg_anchor_finality_ms": round(summary.avg_anchor_finality_ms, 3),
                "avg_anchor_gas": round(summary.avg_anchor_gas, 1),
                "avg_anchor_calldata_bytes": round(summary.avg_anchor_calldata_bytes, 1),
                "query_audit_anchor_ops": summary.query_audit_anchor_ops,
                "chain_head_block": summary.chain_head_block,
                "finalized_block": summary.finalized_block,
            },
        )

    if args.repeat > 1:
        for aggregate in aggregate_groups:
            print(aggregate_to_text(aggregate))

    summary_csv_path = None
    aggregate_csv_path = None
    if args.save_json:
        saved_path = save_benchmark_results(summaries, prefix=f"benchmark_{args.workload}")
        print("saved_json:", saved_path)
    if args.save_csv or args.plot:
        summary_csv_path = save_benchmark_csv(summaries, prefix=f"benchmark_{args.workload}")
        print("saved_csv:", summary_csv_path)
        if args.repeat > 1:
            aggregate_csv_path = save_aggregate_csv(aggregate_groups, prefix=f"benchmark_{args.workload}")
            print("saved_aggregate_csv:", aggregate_csv_path)
    if args.plot:
        for source in (aggregate_csv_path, summary_csv_path):
            if source is not None:
                for path in plot_benchmark_csv(source):
                    print("saved_plot:", path)


if __name__ == "__main__":
    main()
