"""Run the deterministic four-epoch example."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from skyeye.experiments.demo import configure_demo_log, run_demo_workload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print all observations as JSON.")
    args = parser.parse_args()
    configure_demo_log()
    summary = run_demo_workload()
    if args.json:
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    else:
        print("SkyEyeSystem | adaptive indexing demo")
        for epoch in summary.epoch_observations:
            print(
                f"  epoch {epoch.epoch_id}  {epoch.record_count} records  "
                f"time [{epoch.time_start}, {epoch.time_end}]  {epoch.main_structure}"
            )
        last = summary.query_observations[-1]
        print(f"queries: {len(summary.query_observations)}")
        print(f"cross-epoch sum: {last.aggregate_value}")
        print(f"routes: {', '.join(last.local_structures)}")
        print(f"verification_ok: {summary.verification_ok}")
    if not summary.verification_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
