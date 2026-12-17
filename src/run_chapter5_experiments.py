from __future__ import annotations

import argparse

from skyeye.experiments.chapter5 import (
    Chapter5Config,
    plot_chapter5_csvs,
    run_ads_mapping_experiment,
    run_all_chapter5_experiments,
    run_correctness_experiment,
    run_dynamic_hotspot_experiment,
    run_fixed_query_latency_experiment,
    run_history_locality_experiment,
    run_prediction_experiment,
    run_proof_scaling_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chapter 5 experiment suites for SkyEyeSystem.")
    parser.add_argument(
        "--experiment",
        default="all",
        choices=[
            "all",
            "correctness",
            "ads-mapping",
            "fixed-query-latency",
            "dynamic",
            "history",
            "proof-scaling",
            "prediction",
        ],
        help="Experiment group to run.",
    )
    parser.add_argument("--records-per-epoch", type=int, default=400)
    parser.add_argument("--queries-per-epoch", type=int, default=80)
    parser.add_argument("--single-epochs", type=int, default=8)
    parser.add_argument("--dynamic-phase-epochs", type=int, default=5)
    parser.add_argument("--proof-scale-records-per-epoch", type=int, default=200)
    parser.add_argument(
        "--fixed-query-types",
        nargs="+",
        default=None,
        choices=["bool", "exact", "excat", "agg", "range", "prefix"],
        help="Query types for fixed-query-latency. Defaults to all five query types.",
    )
    parser.add_argument(
        "--fixed-structures",
        nargs="+",
        default=None,
        choices=["auth_set", "merkle_bplus", "merkle_trie", "fenwick_tree"],
        help="Main structures for fixed-query-latency. Defaults to all four local ADS choices.",
    )
    parser.add_argument("--seed", type=int, default=20260428)
    parser.add_argument("--no-plot", action="store_true", help="Skip plot generation.")
    args = parser.parse_args()

    config = Chapter5Config(
        records_per_epoch=args.records_per_epoch,
        queries_per_epoch=args.queries_per_epoch,
        single_epochs=args.single_epochs,
        dynamic_phase_epochs=args.dynamic_phase_epochs,
        proof_scale_records_per_epoch=args.proof_scale_records_per_epoch,
        seed=args.seed,
    )

    if args.experiment == "all":
        outputs = run_all_chapter5_experiments(config, plot=not args.no_plot)
    else:
        runner = {
            "correctness": run_correctness_experiment,
            "ads-mapping": run_ads_mapping_experiment,
            "fixed-query-latency": lambda cfg: run_fixed_query_latency_experiment(
                cfg,
                query_types=args.fixed_query_types,
                structures=args.fixed_structures,
            ),
            "dynamic": run_dynamic_hotspot_experiment,
            "history": run_history_locality_experiment,
            "proof-scaling": run_proof_scaling_experiment,
            "prediction": run_prediction_experiment,
        }[args.experiment]
        csv_path = runner(config)
        outputs = [csv_path]
        if not args.no_plot:
            outputs.extend(plot_chapter5_csvs([csv_path]))

    for path in outputs:
        print("output:", path)


if __name__ == "__main__":
    main()
