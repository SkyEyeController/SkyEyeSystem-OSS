from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence


QUERY_PATTERNS = ("bool", "exact", "prefix", "range", "agg")
MIN_HOTSPOT_DURATION_SCALE = 0.45
MAX_HOTSPOT_DURATION_SCALE = 2.20
DEFAULT_HOTSPOT_SCALE_STEPS = 30.0
HOTSPOT_COVERAGE_TARGET_STEPS_PER_PATTERN = 14.0


@dataclass(frozen=True)
class GaussianHotspotPulse:
    pattern: str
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


class GaussianHotspotStream:
    """Deterministic smooth hotspot stream shared by benchmark and Chapter 5.

    Each pulse is a workload cycle: one query type rises smoothly, stays near a
    90% share for a plateau window, and then decays smoothly before the next
    hotspot cycle starts.
    """

    def __init__(
        self,
        *,
        total_steps: int,
        seed: object,
        patterns: Sequence[str] = QUERY_PATTERNS,
        noise: float = 0.004,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if not patterns:
            raise ValueError("patterns must not be empty")
        self.total_steps = total_steps
        self.patterns = tuple(patterns)
        self.noise = noise
        self.seed = repr(seed)
        self._rng = random.Random(seed)
        self._pulses = self._build_pulses()

    def distribution(self, step: int) -> Dict[str, float]:
        rng = random.Random(f"{self.seed}:{step}:{self.total_steps}:{len(self._pulses)}")
        intensities = {pattern: rng.uniform(0.010, 0.024) for pattern in self.patterns}
        for pulse in self._pulses:
            intensities[pulse.pattern] += pulse.value_at(step)
        for pattern in self.patterns:
            intensities[pattern] = max(1e-6, intensities[pattern] + rng.gauss(0.0, self.noise))
        total = sum(intensities.values()) or 1.0
        return {pattern: intensities[pattern] / total for pattern in self.patterns}

    def dominant(self, step: int) -> str:
        dist = self.distribution(step)
        return max(dist, key=dist.get)

    def plan(self, *, step: int, count: int, rng: random.Random) -> List[str]:
        return distribution_to_plan(self.distribution(step), count=count, rng=rng)

    def _duration_scale(self) -> float:
        # Keep the hotspot order and per-pulse amplitude logic intact, but
        # compress pulse duration for shorter experiments so the first cycle
        # can expose every query hotspot instead of spending all epochs on the
        # first few plateau windows.
        baseline_scale = max(
            MIN_HOTSPOT_DURATION_SCALE,
            min(MAX_HOTSPOT_DURATION_SCALE, self.total_steps / DEFAULT_HOTSPOT_SCALE_STEPS),
        )
        coverage_scale = max(
            MIN_HOTSPOT_DURATION_SCALE,
            self.total_steps / (len(self.patterns) * HOTSPOT_COVERAGE_TARGET_STEPS_PER_PATTERN),
        )
        return min(baseline_scale, coverage_scale)

    def _build_pulses(self) -> List[GaussianHotspotPulse]:
        pulses: List[GaussianHotspotPulse] = []
        step = -self._rng.randint(1, 3)
        order = list(self.patterns)
        self._rng.shuffle(order)
        order_index = 0
        scale = self._duration_scale()
        while step < self.total_steps:
            if order_index and order_index % len(order) == 0:
                self._rng.shuffle(order)
                if order[0] == pulses[-1].pattern:
                    order.append(order.pop(0))
            pattern = order[order_index % len(order)]
            order_index += 1
            rise = self._rng.randint(max(2, int(2 * scale)), max(3, int(4 * scale)))
            plateau = self._rng.randint(max(3, int(5 * scale)), max(4, int(9 * scale)))
            fall = self._rng.randint(max(2, int(2 * scale)), max(3, int(4 * scale)))
            amplitude = self._rng.uniform(1.05, 1.28)
            plateau_start = step + rise
            plateau_end = plateau_start + plateau
            pulses.append(
                GaussianHotspotPulse(
                    pattern=pattern,
                    rise_start=step,
                    plateau_start=plateau_start,
                    plateau_end=plateau_end,
                    fall_end=plateau_end + fall,
                    amplitude=amplitude,
                    rise_sigma=max(1.0, rise / self._rng.uniform(2.2, 3.0)),
                    fall_sigma=max(1.0, fall / self._rng.uniform(2.2, 3.0)),
                )
            )
            gap = self._rng.randint(0, max(1, int(1.5 * scale)))
            step = plateau_end + fall + gap
        return pulses


def distribution_to_plan(distribution: Dict[str, float], *, count: int, rng: random.Random) -> List[str]:
    if count <= 0:
        return []
    total = sum(max(0.0, distribution.get(pattern, 0.0)) for pattern in distribution) or 1.0
    normalized = {pattern: max(0.0, value) / total for pattern, value in distribution.items()}
    exact = {pattern: normalized[pattern] * count for pattern in normalized}
    counts = {pattern: int(exact[pattern]) for pattern in normalized}
    remaining = count - sum(counts.values())
    remainders = sorted(normalized, key=lambda pattern: exact[pattern] - counts[pattern], reverse=True)
    for index in range(remaining):
        counts[remainders[index % len(remainders)]] += 1
    plan: List[str] = []
    for pattern, amount in counts.items():
        plan.extend([pattern] * amount)
    rng.shuffle(plan)
    return plan


def average_distribution(distributions: Iterable[Dict[str, float]]) -> Dict[str, float]:
    rows = list(distributions)
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row.get(key, 0.0) for row in rows) / len(rows) for key in keys}
