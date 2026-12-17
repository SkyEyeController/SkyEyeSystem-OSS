from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from skyeye.experiments.gaussian_workload import GaussianHotspotStream


QUERY_COLUMNS = ["bool", "exact", "prefix_hash", "range", "agg_sum"]
FEATURE_COLUMNS = [*QUERY_COLUMNS, "gf_ratio", "avg_latency_ms", "avg_proof_bytes"]
PATTERN_TO_COLUMN = {
    "bool": "bool",
    "exact": "exact",
    "prefix": "prefix_hash",
    "range": "range",
    "agg": "agg_sum",
}


@dataclass(frozen=True)
class HotspotPulse:
    qtype: str
    rise_start: int
    plateau_start: int
    plateau_end: int
    fall_end: int
    amplitude: float
    rise_sigma: float
    fall_sigma: float

    def value_at(self, step: int) -> float:
        if step < self.rise_start or step > self.fall_end:
            return 0.0
        if self.plateau_start <= step <= self.plateau_end:
            return self.amplitude
        if step < self.plateau_start:
            distance = self.plateau_start - step
            return self.amplitude * math.exp(-0.5 * (distance / self.rise_sigma) ** 2)
        distance = step - self.plateau_end
        return self.amplitude * math.exp(-0.5 * (distance / self.fall_sigma) ** 2)


def _clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return min(hi, max(lo, value))


def _build_pulses(windows: int, rng: random.Random) -> list[HotspotPulse]:
    pulses: list[HotspotPulse] = []
    step = -rng.randint(12, 32)
    previous = rng.choice(QUERY_COLUMNS)
    while step < windows:
        candidates = [name for name in QUERY_COLUMNS if name != previous]
        qtype = rng.choice(candidates)
        previous = qtype

        rise = rng.randint(18, 54)
        plateau = rng.randint(10, 42)
        fall = rng.randint(18, 58)
        amplitude = rng.uniform(0.75, 1.45)
        plateau_start = step + rise
        plateau_end = plateau_start + plateau
        pulses.append(
            HotspotPulse(
                qtype=qtype,
                rise_start=step,
                plateau_start=plateau_start,
                plateau_end=plateau_end,
                fall_end=plateau_end + fall,
                amplitude=amplitude,
                rise_sigma=max(6.0, rise / rng.uniform(2.2, 3.4)),
                fall_sigma=max(6.0, fall / rng.uniform(2.0, 3.2)),
            )
        )
        overlap = rng.randint(10, 36)
        gap = rng.randint(-4, 18)
        step = plateau_end + fall - overlap + gap
    return pulses


def _distribution_at(step: int, pulses: list[HotspotPulse], rng: random.Random, noise: float) -> dict[str, float]:
    intensities = {name: rng.uniform(0.018, 0.052) for name in QUERY_COLUMNS}
    for pulse in pulses:
        intensities[pulse.qtype] += pulse.value_at(step)

    if rng.random() < 0.035:
        intensities[rng.choice(QUERY_COLUMNS)] += rng.uniform(0.08, 0.22)

    for name in QUERY_COLUMNS:
        intensities[name] = max(1e-6, intensities[name] + rng.gauss(0.0, noise))

    total = sum(intensities.values()) or 1.0
    return {name: intensities[name] / total for name in QUERY_COLUMNS}


def _cost_features(distribution: dict[str, float], rng: random.Random) -> dict[str, float]:
    gf_weights = {
        "bool": 0.16,
        "exact": 0.09,
        "prefix_hash": 0.27,
        "range": 0.18,
        "agg_sum": 0.36,
    }
    latency_weights = {
        "bool": 0.18,
        "exact": 0.23,
        "prefix_hash": 0.34,
        "range": 0.43,
        "agg_sum": 0.50,
    }
    proof_weights = {
        "bool": 0.20,
        "exact": 0.26,
        "prefix_hash": 0.33,
        "range": 0.45,
        "agg_sum": 0.54,
    }
    entropy = -sum(value * math.log(value + 1e-12) for value in distribution.values()) / math.log(len(QUERY_COLUMNS))
    top = max(distribution.values())
    mix_penalty = 0.12 * entropy + 0.08 * (1.0 - top)
    gf_ratio = sum(distribution[name] * gf_weights[name] for name in QUERY_COLUMNS) + mix_penalty
    avg_latency = sum(distribution[name] * latency_weights[name] for name in QUERY_COLUMNS) + 0.10 * distribution["range"]
    avg_proof = sum(distribution[name] * proof_weights[name] for name in QUERY_COLUMNS) + 0.12 * distribution["agg_sum"]
    return {
        "gf_ratio": _clip(gf_ratio + rng.gauss(0.0, 0.018)),
        "avg_latency_ms": _clip(avg_latency + rng.gauss(0.0, 0.018)),
        "avg_proof_bytes": _clip(avg_proof + rng.gauss(0.0, 0.018)),
    }


def generate_dataset(output: Path, windows: int, seed: int, noise: float) -> None:
    rng = random.Random(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = GaussianHotspotStream(total_steps=windows, seed=seed, noise=noise)
    start = datetime(2026, 1, 1)
    fieldnames = ["date", *FEATURE_COLUMNS]
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for step in range(windows):
            pattern_distribution = stream.distribution(step)
            features = {
                PATTERN_TO_COLUMN[pattern]: value
                for pattern, value in pattern_distribution.items()
            }
            features.update(_cost_features(features, rng))
            row = {"date": (start + timedelta(minutes=step)).isoformat()}
            row.update({name: f"{features[name]:.6f}" for name in fieldnames if name != "date"})
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate window-level query hotness features for PatchTST.")
    parser.add_argument("--output", type=Path, default=Path("logs/query_hotness.csv"))
    parser.add_argument("--windows", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20260428)
    parser.add_argument("--noise", type=float, default=0.012)
    args = parser.parse_args()
    generate_dataset(args.output, args.windows, args.seed, args.noise)
    print(args.output)


if __name__ == "__main__":
    main()
