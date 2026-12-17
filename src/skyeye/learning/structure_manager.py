from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from skyeye.bridge.engine import CrossStructureBridge
from skyeye.core.models import Query, QueryType, StructureType
from skyeye.learning.predictor import Predictor, build_patchtst_predictor


LOCAL_STRUCTURE_TYPES = [
    StructureType.AUTH_SET,
    StructureType.MERKLE_BPLUS,
    StructureType.MERKLE_TRIE,
    StructureType.FENWICK_TREE,
]

HEURISTIC_STRUCTURE_BY_QUERY = {
    QueryType.BOOL: StructureType.AUTH_SET,
    QueryType.EXACT: StructureType.MERKLE_BPLUS,
    QueryType.PREFIX_HASH: StructureType.MERKLE_TRIE,
    QueryType.RANGE: StructureType.MERKLE_BPLUS,
    QueryType.AGG_SUM: StructureType.FENWICK_TREE,
}

# Cold-start prior used until benchmark/runtime observations have enough
# samples. Values are relative to the Merkle B+ strategy.
PRIOR_STRUCTURE_QUERY_GAINS = {
    StructureType.MERKLE_BPLUS: {
        QueryType.BOOL: 0.0,
        QueryType.EXACT: 0.0,
        QueryType.PREFIX_HASH: 0.0,
        QueryType.RANGE: 0.0,
        QueryType.AGG_SUM: 0.0,
    },
    StructureType.MERKLE_TRIE: {
        QueryType.BOOL: -0.18,
        QueryType.EXACT: -0.18,
        QueryType.PREFIX_HASH: 0.90,
        QueryType.RANGE: -0.18,
        QueryType.AGG_SUM: -0.18,
    },
    StructureType.AUTH_SET: {
        QueryType.BOOL: 0.80,
        QueryType.EXACT: -0.22,
        QueryType.PREFIX_HASH: -0.22,
        QueryType.RANGE: -0.22,
        QueryType.AGG_SUM: -0.22,
    },
    StructureType.FENWICK_TREE: {
        QueryType.BOOL: -0.25,
        QueryType.EXACT: -0.25,
        QueryType.PREFIX_HASH: -0.25,
        QueryType.RANGE: -0.25,
        QueryType.AGG_SUM: 0.75,
    },
}

PRIOR_MAINTENANCE_PENALTIES = {
    StructureType.MERKLE_BPLUS: 0.0,
    StructureType.AUTH_SET: 0.05,
    StructureType.FENWICK_TREE: 0.08,
    StructureType.MERKLE_TRIE: 0.08,
}

QUERY_COST_WEIGHTS = {
    "query_latency": 0.55,
    "proof_size": 0.25,
    "fallback_rate": 0.20,
}

OBSERVED_GAIN_MIN_SAMPLES = 8
OBSERVED_BUILD_MIN_EPOCHS = 2
MAX_OBSERVED_BLEND = 0.75
SWITCH_MARGIN = 0.02


@dataclass
class StructureRecommendation:
    main_structure: StructureType
    fallback_structure: StructureType
    winning_query_type: Optional[QueryType]
    activate: List[str]
    keep: List[str]
    deactivate: List[str]
    reason: Dict[str, Any]


class StructureManager:
    def __init__(self, predictor: Optional[Predictor] = None) -> None:
        self.predictor = predictor or build_patchtst_predictor()

    def recommend(self, recent_queries: List[Query], bridge: CrossStructureBridge) -> StructureRecommendation:
        latest_epoch = bridge.available_epochs()[-1] if bridge.available_epochs() else None
        forecast = self.predictor.forecast(recent_queries, {"latest_epoch": latest_epoch})
        winning_query_type = forecast.top_query_type()
        query_type_scores, score_meta = self._stabilize_query_scores(recent_queries, forecast.query_type_scores)
        query_gains, gain_meta = self._calibrated_query_gains(recent_queries)
        maintenance_penalties, penalty_meta = self._calibrated_maintenance_penalties(bridge)
        utilities = {
            structure: self._expected_utility(
                structure,
                query_type_scores,
                query_gains,
                maintenance_penalties,
            )
            for structure in LOCAL_STRUCTURE_TYPES
        }
        main_structure = max(utilities, key=lambda structure: (utilities[structure], -LOCAL_STRUCTURE_TYPES.index(structure)))
        latest_manifest = bridge.latest_manifest()
        current_structure = latest_manifest.main_structure if latest_manifest is not None else None
        switch_meta: Dict[str, Any] = {
            "mode": "best-score",
            "switch_margin": SWITCH_MARGIN,
            "current_structure": current_structure.value if current_structure else None,
        }
        if (
            current_structure in utilities
            and utilities[current_structure] > 0
            and utilities[current_structure] + SWITCH_MARGIN >= utilities[main_structure]
        ):
            main_structure = current_structure
            switch_meta["mode"] = "keep-current-within-margin"
        if utilities[main_structure] <= 0:
            main_structure = StructureType.MERKLE_BPLUS
            switch_meta["mode"] = "fallback-nonpositive-score"

        fallback_structure = StructureType.LINEAR_SCAN
        active_structures = [main_structure.value]
        if fallback_structure.value not in active_structures:
            active_structures.append(fallback_structure.value)

        local_structures = {
            StructureType.AUTH_SET.value,
            StructureType.MERKLE_BPLUS.value,
            StructureType.MERKLE_TRIE.value,
            StructureType.FENWICK_TREE.value,
            StructureType.LINEAR_SCAN.value,
        }

        return StructureRecommendation(
            main_structure=main_structure,
            fallback_structure=fallback_structure,
            winning_query_type=winning_query_type,
            activate=active_structures,
            keep=active_structures,
            deactivate=sorted(local_structures - set(active_structures)),
            reason={
                "latest_epoch": latest_epoch,
                "query_type_scores": forecast.query_type_scores,
                "effective_query_type_scores": {
                    qtype.value: query_type_scores[qtype]
                    for qtype in QueryType
                },
                "score_meta": score_meta,
                "structure_scores": forecast.structure_scores,
                "cost_aware_utilities": {
                    structure.value: utilities[structure]
                    for structure in LOCAL_STRUCTURE_TYPES
                },
                "calibrated_query_gains": {
                    structure.value: {
                        qtype.value: query_gains[structure][qtype]
                        for qtype in QueryType
                    }
                    for structure in LOCAL_STRUCTURE_TYPES
                },
                "maintenance_penalties": {
                    structure.value: maintenance_penalties[structure]
                    for structure in LOCAL_STRUCTURE_TYPES
                },
                "calibration_meta": {
                    "query_gain": gain_meta,
                    "maintenance": penalty_meta,
                    "switch": switch_meta,
                    "heuristic_structure_by_query": {
                        qtype.value: structure.value
                        for qtype, structure in HEURISTIC_STRUCTURE_BY_QUERY.items()
                    },
                },
                "forecast_meta": forecast.extra,
            },
        )

    def _stabilize_query_scores(
        self,
        recent_queries: List[Query],
        forecast_scores: Dict[str, float],
    ) -> tuple[Dict[QueryType, float], Dict[str, Any]]:
        forecast_by_type = {
            qtype: float(forecast_scores.get(qtype.value, 0.0))
            for qtype in QueryType
        }
        if not recent_queries:
            return forecast_by_type, {"mode": "forecast-only", "sample_size": 0}

        counts = Counter(query.qtype for query in recent_queries)
        total = float(len(recent_queries))
        empirical_by_type = {
            qtype: counts.get(qtype, 0) / total
            for qtype in QueryType
        }
        empirical_top = max(empirical_by_type, key=empirical_by_type.get)
        forecast_top = max(forecast_by_type, key=forecast_by_type.get)
        max_drift = max(
            abs(empirical_by_type[qtype] - forecast_by_type[qtype])
            for qtype in QueryType
        )
        empirical_ranked = sorted(QueryType, key=lambda qtype: empirical_by_type[qtype], reverse=True)
        if max_drift > 0.35 or forecast_top not in empirical_ranked[:2]:
            return empirical_by_type, {
                "mode": "empirical-guardrail",
                "sample_size": len(recent_queries),
                "forecast_top": forecast_top.value,
                "empirical_top": empirical_top.value,
                "max_drift": max_drift,
            }

        blended = {
            qtype: empirical_by_type[qtype] * 0.70 + forecast_by_type[qtype] * 0.30
            for qtype in QueryType
        }
        return blended, {
            "mode": "forecast-empirical-blend",
            "sample_size": len(recent_queries),
            "forecast_top": forecast_top.value,
            "empirical_top": empirical_top.value,
            "max_drift": max_drift,
        }

    def _expected_utility(
        self,
        structure: StructureType,
        query_type_scores: Dict[QueryType, float],
        query_gains: Dict[StructureType, Dict[QueryType, float]],
        maintenance_penalties: Dict[StructureType, float],
    ) -> float:
        gains = query_gains[structure]
        workload_gain = sum(
            float(query_type_scores.get(qtype, 0.0)) * gains.get(qtype, 0.0)
            for qtype in QueryType
        )
        return workload_gain - maintenance_penalties[structure]

    def _calibrated_query_gains(
        self,
        recent_queries: List[Query],
    ) -> tuple[Dict[StructureType, Dict[QueryType, float]], Dict[str, Any]]:
        gains = {
            structure: dict(PRIOR_STRUCTURE_QUERY_GAINS[structure])
            for structure in LOCAL_STRUCTURE_TYPES
        }
        observations = self._query_cost_observations(recent_queries)
        if not observations:
            return gains, {
                "mode": "prior-only",
                "observation_count": 0,
                "weights": QUERY_COST_WEIGHTS,
            }

        costs: Dict[tuple[StructureType, QueryType], List[float]] = {}
        for structure, qtype, cost in observations:
            costs.setdefault((structure, qtype), []).append(cost)

        adjusted: Dict[str, Dict[str, Any]] = {}
        for qtype in QueryType:
            baseline_samples = costs.get((StructureType.MERKLE_BPLUS, qtype), [])
            if len(baseline_samples) < OBSERVED_GAIN_MIN_SAMPLES:
                continue
            baseline_cost = sum(baseline_samples) / len(baseline_samples)
            for structure in LOCAL_STRUCTURE_TYPES:
                if structure is StructureType.MERKLE_BPLUS:
                    continue
                structure_samples = costs.get((structure, qtype), [])
                if len(structure_samples) < OBSERVED_GAIN_MIN_SAMPLES:
                    continue
                structure_cost = sum(structure_samples) / len(structure_samples)
                observed_gain = baseline_cost - structure_cost
                sample_count = min(len(baseline_samples), len(structure_samples))
                blend = min(MAX_OBSERVED_BLEND, sample_count / (sample_count + OBSERVED_GAIN_MIN_SAMPLES))
                prior_gain = gains[structure][qtype]
                gains[structure][qtype] = (1.0 - blend) * prior_gain + blend * observed_gain
                adjusted.setdefault(structure.value, {})[qtype.value] = {
                    "prior_gain": prior_gain,
                    "observed_gain": observed_gain,
                    "blend": blend,
                    "baseline_samples": len(baseline_samples),
                    "structure_samples": len(structure_samples),
                }

        return gains, {
            "mode": "prior-with-observed-query-cost" if adjusted else "prior-only-insufficient-pairs",
            "observation_count": len(observations),
            "adjusted": adjusted,
            "weights": QUERY_COST_WEIGHTS,
            "min_samples": OBSERVED_GAIN_MIN_SAMPLES,
        }

    def _query_cost_observations(
        self,
        recent_queries: List[Query],
    ) -> List[tuple[StructureType, QueryType, float]]:
        rows = []
        raw = []
        for query in recent_queries:
            structure_name = self._metadata_string(query, "routed_structure")
            if not structure_name:
                continue
            try:
                structure = StructureType(structure_name)
            except ValueError:
                continue
            if structure not in LOCAL_STRUCTURE_TYPES:
                continue
            latency_ms = self._metadata_float(query, "latency_ms", "query_ms")
            proof_size = self._metadata_float(query, "proof_size_bytes", "proof_size", "proof_bytes")
            fallback_count = self._metadata_float(query, "fallback_count")
            covered_count = max(1.0, self._metadata_float(query, "covered_epoch_count", "covered_epochs_count"))
            raw.append((query.qtype, structure, latency_ms, proof_size, fallback_count, covered_count))
        if not raw:
            return rows

        max_latency = max((latency_ms for _, _, latency_ms, _, _, _ in raw), default=0.0)
        max_proof = max((proof_size for _, _, _, proof_size, _, _ in raw), default=0.0)
        latency_denom = max(max_latency, 1.0)
        proof_denom = max(max_proof, 1.0)
        for qtype, structure, latency_ms, proof_size, fallback_count, covered_count in raw:
            fallback_rate = min(1.0, fallback_count / covered_count)
            cost = (
                QUERY_COST_WEIGHTS["query_latency"] * (latency_ms / latency_denom)
                + QUERY_COST_WEIGHTS["proof_size"] * (proof_size / proof_denom)
                + QUERY_COST_WEIGHTS["fallback_rate"] * fallback_rate
            )
            rows.append((structure, qtype, cost))
        return rows

    def _calibrated_maintenance_penalties(
        self,
        bridge: CrossStructureBridge,
    ) -> tuple[Dict[StructureType, float], Dict[str, Any]]:
        penalties = dict(PRIOR_MAINTENANCE_PENALTIES)
        build_samples: Dict[StructureType, List[float]] = {}
        for manifest in bridge.manifests():
            build_ms = manifest.metadata.get("main_build_ms")
            try:
                value = float(build_ms)
            except (TypeError, ValueError):
                continue
            build_samples.setdefault(manifest.main_structure, []).append(value)

        baseline = build_samples.get(StructureType.MERKLE_BPLUS, [])
        if len(baseline) < OBSERVED_BUILD_MIN_EPOCHS:
            return penalties, {
                "mode": "prior-only",
                "sample_counts": {
                    structure.value: len(build_samples.get(structure, []))
                    for structure in LOCAL_STRUCTURE_TYPES
                },
            }

        baseline_avg = sum(baseline) / len(baseline)
        max_avg = max(
            [baseline_avg]
            + [
                sum(samples) / len(samples)
                for samples in build_samples.values()
                if samples
            ]
        )
        denom = max(max_avg, 1.0)
        adjusted: Dict[str, Dict[str, Any]] = {}
        for structure, samples in build_samples.items():
            if structure is StructureType.MERKLE_BPLUS or len(samples) < OBSERVED_BUILD_MIN_EPOCHS:
                continue
            observed_penalty = max(0.0, (sum(samples) / len(samples) - baseline_avg) / denom)
            blend = min(MAX_OBSERVED_BLEND, len(samples) / (len(samples) + OBSERVED_BUILD_MIN_EPOCHS))
            prior_penalty = penalties[structure]
            penalties[structure] = (1.0 - blend) * prior_penalty + blend * observed_penalty
            adjusted[structure.value] = {
                "prior_penalty": prior_penalty,
                "observed_penalty": observed_penalty,
                "blend": blend,
                "samples": len(samples),
            }

        return penalties, {
            "mode": "prior-with-observed-build-cost" if adjusted else "prior-only-insufficient-structures",
            "sample_counts": {
                structure.value: len(build_samples.get(structure, []))
                for structure in LOCAL_STRUCTURE_TYPES
            },
            "adjusted": adjusted,
        }

    def _metadata_float(self, query: Query, *names: str) -> float:
        for name in names:
            value = query.metadata.get(name)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return 0.0

    def _metadata_string(self, query: Query, *names: str) -> str:
        for name in names:
            value = query.metadata.get(name)
            if value is not None:
                return str(value)
        return ""
