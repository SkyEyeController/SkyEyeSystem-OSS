from __future__ import annotations

import copy
import csv
import json
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

from skyeye.core.models import DataField, DataRecord, EpochScope, Query, QueryExecutionResult, QueryType, StructureType
from skyeye.experiments.benchmark import (
    LOCAL_AGG_WINDOW,
    LOCAL_TIME_RANGE_WINDOW,
    MISS_HASH_PREFIX_ALPHABET,
    _aligned_time_window,
    _aligned_value_window,
    _estimate_object_size_bytes,
    _make_diverse_batch,
    _percentile,
    _random_string,
)
from skyeye.experiments.gaussian_workload import GaussianHotspotStream, distribution_to_plan
from skyeye.learning.predictor import EmpiricalFrequencyPredictor
from skyeye.learning.structure_manager import StructureManager
from skyeye.query.verifier import QueryResultVerifier
from skyeye.system.prototype import AdaptiveVerifiableQuerySystem


RESULTS_DIR = Path("logs") / "chapter5"
PLOTS_DIR = RESULTS_DIR / "plots"

STRATEGY_LABELS = {
    "gf_ads": "GF-ADS",
    "fixed_auth_set": "Fixed AuthSet+GF",
    "fixed_merkle_bplus": "Fixed B+",
    "fixed_merkle_trie": "Fixed Trie+GF",
    "fixed_fenwick_tree": "Fixed Fenwick+GF",
    "frequency_adaptive": "Frequency-Adaptive",
    "patchtst_adaptive": "PatchTST-Adaptive",
    "oracle_adaptive": "Oracle-Adaptive",
}

FIXED_STRATEGIES = {
    "gf_ads": StructureType.MERKLE_BPLUS,
    "fixed_auth_set": StructureType.AUTH_SET,
    "fixed_merkle_bplus": StructureType.MERKLE_BPLUS,
    "fixed_merkle_trie": StructureType.MERKLE_TRIE,
    "fixed_fenwick_tree": StructureType.FENWICK_TREE,
}

# Cost-aware oracle used for the current prototype implementation. The paper
# can discuss the theoretical mapping separately; this table reflects measured
# prototype behavior where B+ is the cheaper aggregation path.
ORACLE_STRUCTURE_BY_QUERY = {
    QueryType.BOOL: StructureType.AUTH_SET,
    QueryType.EXACT: StructureType.MERKLE_BPLUS,
    QueryType.PREFIX_HASH: StructureType.MERKLE_TRIE,
    QueryType.RANGE: StructureType.MERKLE_BPLUS,
    QueryType.AGG_SUM: StructureType.MERKLE_BPLUS,
}

FIXED_QUERY_TYPE_CHOICES = {
    "bool": QueryType.BOOL,
    "exact": QueryType.EXACT,
    "excat": QueryType.EXACT,
    "prefix": QueryType.PREFIX_HASH,
    "range": QueryType.RANGE,
    "agg": QueryType.AGG_SUM,
}
DEFAULT_FIXED_QUERY_TYPES = ["bool", "exact", "agg", "range", "prefix"]

FIXED_QUERY_STRUCTURE_CHOICES = {
    "auth_set": ("fixed_auth_set", StructureType.AUTH_SET),
    "merkle_bplus": ("fixed_merkle_bplus", StructureType.MERKLE_BPLUS),
    "merkle_trie": ("fixed_merkle_trie", StructureType.MERKLE_TRIE),
    "fenwick_tree": ("fixed_fenwick_tree", StructureType.FENWICK_TREE),
}


@dataclass(frozen=True)
class Chapter5Config:
    records_per_epoch: int = 400
    queries_per_epoch: int = 80
    single_epochs: int = 8
    dynamic_phase_epochs: int = 5
    proof_scale_records_per_epoch: int = 200
    seed: int = 20260428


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


def _json_cell(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _proof_size_bytes(result: QueryExecutionResult) -> int:
    if result.proof is None:
        return 0
    return len(json.dumps(result.proof, default=str, sort_keys=True).encode("utf-8"))


def _proof_size_and_cpu_ms(result: QueryExecutionResult) -> tuple[int, float]:
    started = time.process_time()
    proof_size = _proof_size_bytes(result)
    return proof_size, (time.process_time() - started) * 1000.0


def _build_records(epoch_id: int, records_per_epoch: int) -> List[DataRecord]:
    return _make_diverse_batch(
        batch_id=epoch_id,
        time_start=epoch_id * records_per_epoch * 3,
        value_base=10.0 + float((epoch_id % 11) * 7),
        size=records_per_epoch,
    )


def _build_system(strategy: str) -> AdaptiveVerifiableQuerySystem:
    if strategy == "frequency_adaptive":
        return AdaptiveVerifiableQuerySystem(
            structure_manager=StructureManager(predictor=EmpiricalFrequencyPredictor()),
            default_main_structure=StructureType.MERKLE_BPLUS,
        )
    if strategy == "patchtst_adaptive":
        return AdaptiveVerifiableQuerySystem(default_main_structure=StructureType.MERKLE_BPLUS)
    return AdaptiveVerifiableQuerySystem(default_main_structure=StructureType.MERKLE_BPLUS)


def _dominant_to_query_type(name: str) -> QueryType:
    return {
        "bool": QueryType.BOOL,
        "exact": QueryType.EXACT,
        "prefix": QueryType.PREFIX_HASH,
        "range": QueryType.RANGE,
        "agg": QueryType.AGG_SUM,
    }[name]


def _query_type_to_pattern(qtype: QueryType) -> str:
    return {
        QueryType.BOOL: "bool",
        QueryType.EXACT: "exact",
        QueryType.PREFIX_HASH: "prefix",
        QueryType.RANGE: "range",
        QueryType.AGG_SUM: "agg",
    }[qtype]


def _pattern_distribution_to_query_distribution(distribution: Dict[str, float]) -> Dict[QueryType, float]:
    return {_dominant_to_query_type(pattern): value for pattern, value in distribution.items()}


def _dominant_to_structure(name: str) -> StructureType:
    return ORACLE_STRUCTURE_BY_QUERY[_dominant_to_query_type(name)]


def _query_scope(
    *,
    rng: random.Random,
    epoch_ids: Sequence[int],
    mode: str,
) -> EpochScope:
    if not epoch_ids:
        return EpochScope()
    latest = epoch_ids[-1]

    def _span(lower: int, upper: int) -> int:
        clamped_upper = min(upper, len(epoch_ids))
        clamped_lower = min(lower, clamped_upper)
        if clamped_lower >= clamped_upper:
            return clamped_upper
        return rng.randint(clamped_lower, clamped_upper)

    if mode == "recent":
        if rng.random() < 0.82:
            span = _span(1, 2)
        elif rng.random() < 0.95:
            span = _span(3, 5)
        else:
            span = _span(6, 10)
        return EpochScope(start_epoch=max(epoch_ids[0], latest - span + 1), end_epoch=latest)
    if mode == "uniform":
        span = rng.randint(1, min(8, len(epoch_ids)))
        start = rng.randint(epoch_ids[0], latest - span + 1)
        return EpochScope(start_epoch=start, end_epoch=start + span - 1)
    if mode == "old":
        upper = epoch_ids[min(max(0, len(epoch_ids) // 5), len(epoch_ids) - 1)]
        start = rng.randint(epoch_ids[0], upper)
        span = rng.randint(1, min(5, latest - start + 1))
        return EpochScope(start_epoch=start, end_epoch=start + span - 1)
    return EpochScope()


def _records_in_scope(records_by_epoch: Dict[int, List[DataRecord]], scope: EpochScope) -> List[DataRecord]:
    selected: List[DataRecord] = []
    for epoch_id, records in records_by_epoch.items():
        if scope.contains(epoch_id):
            selected.extend(records)
    return selected or [record for records in records_by_epoch.values() for record in records]


def _make_query(
    *,
    qtype: QueryType,
    records_by_epoch: Dict[int, List[DataRecord]],
    epoch_ids: Sequence[int],
    rng: random.Random,
    scope_mode: str = "recent",
) -> Query:
    scope = _query_scope(rng=rng, epoch_ids=epoch_ids, mode=scope_mode)
    candidates = _records_in_scope(records_by_epoch, scope)
    record = rng.choice(candidates)

    if qtype is QueryType.BOOL:
        if rng.random() < 0.15:
            record_id = f"miss-{rng.randrange(10**12):064d}"[-64:]
        else:
            record_id = record.record_id
        return Query.bool_exists(record_id=record_id, epoch_scope=scope)

    if qtype is QueryType.EXACT:
        field = rng.choice((DataField.HASH, DataField.FROM, DataField.TO))
        return Query.exact_match(field=field, value=record.field_value(field), epoch_scope=scope)

    if qtype is QueryType.PREFIX_HASH:
        prefix_length = rng.randint(2, min(12, len(record.hash)))
        if rng.random() < 0.28:
            return Query.hash_prefix(
                prefix=_random_string(
                    rng,
                    min_len=prefix_length,
                    max_len=prefix_length,
                    alphabet=MISS_HASH_PREFIX_ALPHABET,
                ),
                epoch_scope=scope,
            )
        return Query.hash_prefix(prefix=record.hash[:prefix_length], epoch_scope=scope)

    if qtype is QueryType.RANGE:
        if rng.random() < 0.65:
            start_time, end_time = _aligned_time_window(
                records=candidates,
                center_time=record.time,
                rng=rng,
                local_window=LOCAL_TIME_RANGE_WINDOW,
            )
            return Query.range_query(
                field=DataField.TIME,
                start=start_time,
                end=end_time,
                epoch_scope=scope,
            )
        start_value, end_value = _aligned_value_window(record, rng)
        return Query.range_query(
            field=DataField.VALUE,
            start=start_value,
            end=end_value,
            epoch_scope=scope,
        )

    if qtype is QueryType.AGG_SUM:
        start_time, end_time = _aligned_time_window(
            records=candidates,
            center_time=record.time,
            rng=rng,
            local_window=LOCAL_AGG_WINDOW,
        )
        return Query.time_range_sum_value(
            start_time=start_time,
            end_time=end_time,
            epoch_scope=scope,
        )

    raise ValueError(f"unsupported query type: {qtype.value}")


def _build_query_mix(
    *,
    dominant: QueryType,
    count: int,
    dominant_ratio: float,
    records_by_epoch: Dict[int, List[DataRecord]],
    epoch_ids: Sequence[int],
    rng: random.Random,
    scope_mode: str = "recent",
    query_distribution: Dict[QueryType, float] | None = None,
) -> List[Query]:
    if query_distribution:
        pattern_distribution = {
            _query_type_to_pattern(qtype): float(score)
            for qtype, score in query_distribution.items()
        }
        plan = [_dominant_to_query_type(pattern) for pattern in distribution_to_plan(pattern_distribution, count=count, rng=rng)]
    else:
        query_types = [qtype for qtype in QueryType]
        dominant_count = int(count * dominant_ratio)
        plan = [dominant] * dominant_count
        others = [qtype for qtype in query_types if qtype is not dominant]
        while len(plan) < count:
            plan.append(others[(len(plan) - dominant_count) % len(others)])
        rng.shuffle(plan)
    return [
        _make_query(qtype=qtype, records_by_epoch=records_by_epoch, epoch_ids=epoch_ids, rng=rng, scope_mode=scope_mode)
        for qtype in plan
    ]


def _execute_queries(system: AdaptiveVerifiableQuerySystem, queries: Sequence[Query]) -> Dict[str, float]:
    verifier = QueryResultVerifier(system.query_engine.global_root_index)
    query_latencies: List[float] = []
    verify_latencies: List[float] = []
    proof_sizes: List[int] = []
    proof_cpu: List[float] = []
    result_sizes: List[int] = []
    fallback_uses = 0
    covered_epoch_visits = 0
    verification_ok = True

    for query in queries:
        query_started = time.perf_counter()
        result = system.execute_query(query)
        query_latencies.append((time.perf_counter() - query_started) * 1000.0)
        proof_size, proof_cpu_ms = _proof_size_and_cpu_ms(result)
        proof_sizes.append(proof_size)
        proof_cpu.append(proof_cpu_ms)
        result_sizes.append(len(result.records))
        covered_epochs = list(result.metadata.get("covered_epochs", []))
        covered_epoch_visits += len(covered_epochs)
        fallback_uses += int(result.metadata.get("fallback_count", 0))

        verify_started = time.perf_counter()
        report = verifier.verify(result)
        verify_latencies.append((time.perf_counter() - verify_started) * 1000.0)
        verification_ok = verification_ok and report.ok

    gf_usage_rate = fallback_uses / covered_epoch_visits if covered_epoch_visits else 0.0
    return {
        "query_count": float(len(queries)),
        "avg_query_ms": statistics.fmean(query_latencies) if query_latencies else 0.0,
        "p95_query_ms": _percentile(query_latencies, 0.95),
        "avg_verify_ms": statistics.fmean(verify_latencies) if verify_latencies else 0.0,
        "p95_verify_ms": _percentile(verify_latencies, 0.95),
        "avg_proof_bytes": statistics.fmean(proof_sizes) if proof_sizes else 0.0,
        "avg_proof_gen_ms": statistics.fmean(proof_cpu) if proof_cpu else 0.0,
        "avg_result_count": statistics.fmean(result_sizes) if result_sizes else 0.0,
        "fallback_uses": float(fallback_uses),
        "covered_epoch_visits": float(covered_epoch_visits),
        "gf_ads_usage_rate": gf_usage_rate,
        "main_ads_hit_rate": 1.0 - gf_usage_rate,
        "verification_ok": 1.0 if verification_ok else 0.0,
    }


def _storage_metrics(system: AdaptiveVerifiableQuerySystem) -> Dict[str, float]:
    rows = []
    for epoch_id in system.query_engine.bridge.available_epochs():
        storage = system.query_engine.get_epoch_storage(epoch_id)
        manifest = system.query_engine.bridge.get_epoch(epoch_id)
        if storage is None or manifest is None:
            continue
        rows.append(
            {
                "storage_bytes": float(_estimate_object_size_bytes(storage.main_structure) + _estimate_object_size_bytes(storage.fallback_structure)),
                "build_ms": float(manifest.metadata.get("epoch_build_ms", 0.0)),
            }
        )
    return {
        "avg_epoch_storage_bytes": statistics.fmean(row["storage_bytes"] for row in rows) if rows else 0.0,
        "avg_build_ms_per_epoch": statistics.fmean(row["build_ms"] for row in rows) if rows else 0.0,
    }


def _combine_metrics(metric_rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not metric_rows:
        return {
            "query_count": 0.0,
            "avg_query_ms": 0.0,
            "p95_query_ms": 0.0,
            "avg_verify_ms": 0.0,
            "p95_verify_ms": 0.0,
            "avg_proof_bytes": 0.0,
            "avg_proof_gen_ms": 0.0,
            "avg_result_count": 0.0,
            "fallback_uses": 0.0,
            "covered_epoch_visits": 0.0,
            "gf_ads_usage_rate": 0.0,
            "main_ads_hit_rate": 1.0,
            "verification_ok": 1.0,
        }
    total_queries = sum(row["query_count"] for row in metric_rows)

    def _weighted(name: str) -> float:
        return sum(row[name] * row["query_count"] for row in metric_rows) / total_queries if total_queries else 0.0

    fallback_uses = sum(row["fallback_uses"] for row in metric_rows)
    covered_visits = sum(row["covered_epoch_visits"] for row in metric_rows)
    gf_usage_rate = fallback_uses / covered_visits if covered_visits else 0.0
    return {
        "query_count": total_queries,
        "avg_query_ms": _weighted("avg_query_ms"),
        "p95_query_ms": max(row["p95_query_ms"] for row in metric_rows),
        "avg_verify_ms": _weighted("avg_verify_ms"),
        "p95_verify_ms": max(row["p95_verify_ms"] for row in metric_rows),
        "avg_proof_bytes": _weighted("avg_proof_bytes"),
        "avg_proof_gen_ms": _weighted("avg_proof_gen_ms"),
        "avg_result_count": _weighted("avg_result_count"),
        "fallback_uses": fallback_uses,
        "covered_epoch_visits": covered_visits,
        "gf_ads_usage_rate": gf_usage_rate,
        "main_ads_hit_rate": 1.0 - gf_usage_rate,
        "verification_ok": min(row["verification_ok"] for row in metric_rows),
    }


def _write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> Path:
    if not rows:
        raise ValueError(f"cannot write empty csv: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _ingest_epochs(
    system: AdaptiveVerifiableQuerySystem,
    *,
    records_by_epoch: Dict[int, List[DataRecord]],
    strategy: str,
    dominant: str | None = None,
    recent_window: int | None = None,
) -> Dict[int, str]:
    chosen: Dict[int, str] = {}
    for epoch_id, records in records_by_epoch.items():
        if strategy in FIXED_STRATEGIES:
            main_structure = FIXED_STRATEGIES[strategy]
        elif strategy == "oracle_adaptive":
            main_structure = _dominant_to_structure(dominant or "range")
        else:
            main_structure = None
        decision = system.ingest_epoch(
            epoch_id=epoch_id,
            records=records,
            main_structure=main_structure,
            recent_window=recent_window,
        )
        chosen[epoch_id] = decision.chosen_main_structure.value
    return chosen


def run_correctness_experiment(config: Chapter5Config) -> Path:
    records_by_epoch = {epoch_id: _build_records(epoch_id, config.records_per_epoch) for epoch_id in range(1, 4)}
    system = _build_system("gf_ads")
    _ingest_epochs(system, records_by_epoch=records_by_epoch, strategy="gf_ads")
    verifier = QueryResultVerifier(system.query_engine.global_root_index)
    rng = random.Random(config.seed)
    queries = [
        _make_query(qtype=QueryType.RANGE, records_by_epoch=records_by_epoch, epoch_ids=list(records_by_epoch), rng=rng, scope_mode="uniform"),
        _make_query(qtype=QueryType.AGG_SUM, records_by_epoch=records_by_epoch, epoch_ids=list(records_by_epoch), rng=rng, scope_mode="uniform"),
        _make_query(qtype=QueryType.PREFIX_HASH, records_by_epoch=records_by_epoch, epoch_ids=list(records_by_epoch), rng=rng, scope_mode="uniform"),
    ]
    base_results = [system.execute_query(query) for query in queries]

    def _report(name: str, result: QueryExecutionResult, expected_reject: bool = True) -> Dict[str, object]:
        report = verifier.verify(result)
        rejected = not report.ok
        return {
            "experiment": "correctness_attacks",
            "attack_type": name,
            "supported_by_current_prototype": True,
            "verifier_result": "reject" if rejected else "accept",
            "expected": "reject" if expected_reject else "accept",
            "matches_expected": rejected == expected_reject,
            "errors": "; ".join(report.errors[:3]),
        }

    rows: List[Dict[str, object]] = []
    rows.append(_report("normal_result", copy.deepcopy(base_results[0]), expected_reject=False))

    tampered_record = copy.deepcopy(base_results[0])
    if tampered_record.records:
        first = tampered_record.records[0]
        tampered_record.records[0] = DataRecord(
            hash=first.hash,
            time=first.time,
            from_addr=first.from_addr,
            to_addr=first.to_addr,
            value=first.value + 1.0,
        )
    rows.append(_report("record_content_tamper", tampered_record))

    omitted_record = copy.deepcopy(base_results[0])
    if omitted_record.records:
        omitted_record.records = omitted_record.records[:-1]
        omitted_record.metadata["record_origins"] = omitted_record.metadata.get("record_origins", [])[:-1]
    rows.append(_report("matched_result_omission", omitted_record))

    missing_epoch_proof = copy.deepcopy(base_results[0])
    if missing_epoch_proof.proof and missing_epoch_proof.proof.local_epoch_proofs:
        missing_epoch_proof.proof.local_epoch_proofs = missing_epoch_proof.proof.local_epoch_proofs[:-1]
    rows.append(_report("delete_epoch_proof", missing_epoch_proof))

    old_root = copy.deepcopy(base_results[0])
    if old_root.proof:
        old_root.proof.verification_root = "old-root"
    rows.append(_report("old_version_root", old_root))

    fenwick_tamper = copy.deepcopy(base_results[1])
    if fenwick_tamper.proof:
        for local_proof in fenwick_tamper.proof.local_epoch_proofs:
            payload = local_proof.get("proof", {})
            if "sum_value" in payload:
                payload["sum_value"] = float(payload.get("sum_value", 0.0) or 0.0) + 1.0
                break
    rows.append(_report("aggregate_node_tamper", fenwick_tamper))

    omitted_agg_epoch = copy.deepcopy(base_results[1])
    if omitted_agg_epoch.proof and omitted_agg_epoch.proof.local_epoch_proofs:
        omitted_agg_epoch.proof.local_epoch_proofs = omitted_agg_epoch.proof.local_epoch_proofs[:-1]
    rows.append(_report("aggregate_epoch_proof_omission", omitted_agg_epoch))

    tampered_manifest = copy.deepcopy(base_results[0])
    manifests = tampered_manifest.proof.global_epoch_proof["all_epoch_manifests"]
    first_manifest = next(iter(manifests.values()))
    first_manifest["metadata"]["version"] += 1
    rows.append(_report("metadata_tamper", tampered_manifest))
    return _write_csv(RESULTS_DIR / f"chapter5_correctness_{_timestamp_suffix()}.csv", rows)


def run_ads_mapping_experiment(config: Chapter5Config) -> Path:
    workloads = [
        ("bool_heavy", QueryType.BOOL, 0.80),
        ("exact_heavy", QueryType.EXACT, 0.80),
        ("range_heavy", QueryType.RANGE, 0.80),
        ("prefix_heavy", QueryType.PREFIX_HASH, 0.80),
        ("agg_heavy", QueryType.AGG_SUM, 0.80),
    ]
    strategies = ["gf_ads", "fixed_auth_set", "fixed_merkle_bplus", "fixed_merkle_trie", "fixed_fenwick_tree"]
    rows: List[Dict[str, object]] = []
    for workload_name, dominant, ratio in workloads:
        for strategy in strategies:
            rng = random.Random(f"{config.seed}:{workload_name}:{strategy}")
            stream = GaussianHotspotStream(
                total_steps=config.single_epochs,
                seed=f"{config.seed}:ads:{workload_name}:{strategy}",
            )
            query_distribution = _pattern_distribution_to_query_distribution(stream.distribution(config.single_epochs // 2))
            query_distribution[dominant] = max(query_distribution.get(dominant, 0.0), ratio)
            total = sum(query_distribution.values()) or 1.0
            query_distribution = {qtype: value / total for qtype, value in query_distribution.items()}
            records_by_epoch = {
                epoch_id: _build_records(epoch_id, config.records_per_epoch)
                for epoch_id in range(1, config.single_epochs + 1)
            }
            system = _build_system(strategy)
            _ingest_epochs(system, records_by_epoch=records_by_epoch, strategy=strategy)
            queries = _build_query_mix(
                dominant=dominant,
                count=config.queries_per_epoch * config.single_epochs,
                dominant_ratio=ratio,
                records_by_epoch=records_by_epoch,
                epoch_ids=list(records_by_epoch),
                rng=rng,
                scope_mode="recent",
                query_distribution=query_distribution,
            )
            metrics = _execute_queries(system, queries)
            metrics.update(_storage_metrics(system))
            rows.append(
                {
                    "experiment": "ads_mapping",
                    "workload": workload_name,
                    "dominant_query": dominant.value,
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    **metrics,
                }
            )
    return _write_csv(RESULTS_DIR / f"chapter5_ads_mapping_{_timestamp_suffix()}.csv", rows)


def run_fixed_query_latency_experiment(
    config: Chapter5Config,
    *,
    query_types: Sequence[str] | None = None,
    structures: Sequence[str] | None = None,
) -> Path:
    selected_query_names = list(query_types or DEFAULT_FIXED_QUERY_TYPES)
    selected_structure_names = list(structures or FIXED_QUERY_STRUCTURE_CHOICES)
    rows: List[Dict[str, object]] = []

    for query_name in selected_query_names:
        if query_name not in FIXED_QUERY_TYPE_CHOICES:
            raise ValueError(f"unsupported fixed query type: {query_name}")
        qtype = FIXED_QUERY_TYPE_CHOICES[query_name]
        canonical_query_name = _query_type_to_pattern(qtype)
        records_by_epoch = {
            epoch_id: _build_records(epoch_id, config.records_per_epoch)
            for epoch_id in range(1, config.single_epochs + 1)
        }

        for structure_name in selected_structure_names:
            if structure_name not in FIXED_QUERY_STRUCTURE_CHOICES:
                raise ValueError(f"unsupported fixed structure: {structure_name}")
            strategy, structure_type = FIXED_QUERY_STRUCTURE_CHOICES[structure_name]
            rng = random.Random(f"{config.seed}:fixed_query:{canonical_query_name}:{structure_name}")
            system = _build_system(strategy)
            _ingest_epochs(system, records_by_epoch=records_by_epoch, strategy=strategy)
            queries = [
                _make_query(
                    qtype=qtype,
                    records_by_epoch=records_by_epoch,
                    epoch_ids=list(records_by_epoch),
                    rng=rng,
                    scope_mode="recent",
                )
                for _ in range(config.queries_per_epoch * config.single_epochs)
            ]
            metrics = _execute_queries(system, queries)
            metrics.update(_storage_metrics(system))
            rows.append(
                {
                    "experiment": "fixed_query_latency",
                    "query_type": canonical_query_name,
                    "main_structure": structure_type.value,
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    "records_per_epoch": config.records_per_epoch,
                    "epochs": config.single_epochs,
                    "queries_per_epoch": config.queries_per_epoch,
                    **metrics,
                }
            )
    return _write_csv(RESULTS_DIR / f"chapter5_fixed_query_latency_{_timestamp_suffix()}.csv", rows)


def run_dynamic_hotspot_experiment(config: Chapter5Config) -> Path:
    phases = [
        ("phase_prefix", "prefix"),
        ("phase_bool", "bool"),
        ("phase_range", "range"),
        ("phase_prefix_2", "prefix"),
        ("phase_exact", "exact"),
    ]
    strategies = [
        "fixed_merkle_bplus",
        "fixed_merkle_trie",
        "fixed_fenwick_tree",
        "frequency_adaptive",
        "patchtst_adaptive",
        "oracle_adaptive",
    ]
    rows: List[Dict[str, object]] = []
    for strategy in strategies:
        rng = random.Random(f"{config.seed}:dynamic:{strategy}")
        stream = GaussianHotspotStream(
            total_steps=config.dynamic_phase_epochs * len(phases),
            seed=f"{config.seed}:dynamic_stream:{strategy}",
        )
        system = _build_system(strategy)
        records_by_epoch: Dict[int, List[DataRecord]] = {}
        epoch_id = 0
        switch_count = 0
        previous_structure = ""
        correct_structure_count = 0
        adaptive_epoch_count = 0
        for phase_index, (phase_name, dominant_name) in enumerate(phases, start=1):
            phase_epoch_ids: List[int] = []
            phase_metric_rows: List[Dict[str, float]] = []
            phase_dominants: List[str] = []
            for _ in range(config.dynamic_phase_epochs):
                epoch_id += 1
                distribution = stream.distribution(epoch_id - 1)
                dominant_name = stream.dominant(epoch_id - 1)
                phase_dominants.append(dominant_name)
                oracle_structure = _dominant_to_structure(dominant_name).value
                phase_epoch_ids.append(epoch_id)
                records_by_epoch[epoch_id] = _build_records(epoch_id, config.records_per_epoch)
                chosen = _ingest_epochs(
                    system,
                    records_by_epoch={epoch_id: records_by_epoch[epoch_id]},
                    strategy=strategy,
                    dominant=dominant_name,
                    recent_window=config.queries_per_epoch,
                )
                chosen_structure = chosen[epoch_id]
                if previous_structure and previous_structure != chosen_structure:
                    switch_count += 1
                previous_structure = chosen_structure
                if strategy in {"frequency_adaptive", "patchtst_adaptive", "oracle_adaptive"}:
                    adaptive_epoch_count += 1
                    if chosen_structure == oracle_structure:
                        correct_structure_count += 1
                epoch_queries = _build_query_mix(
                    dominant=_dominant_to_query_type(dominant_name),
                    count=config.queries_per_epoch,
                    dominant_ratio=0.72,
                    records_by_epoch=records_by_epoch,
                    epoch_ids=list(records_by_epoch),
                    rng=rng,
                    scope_mode="recent",
                    query_distribution=_pattern_distribution_to_query_distribution(distribution),
                )
                phase_metric_rows.append(_execute_queries(system, epoch_queries))
            metrics = _combine_metrics(phase_metric_rows)
            metrics.update(_storage_metrics(system))
            phase_dominant = Counter(phase_dominants).most_common(1)[0][0]
            oracle_structure = _dominant_to_structure(phase_dominant).value
            rows.append(
                {
                    "experiment": "dynamic_hotspot",
                    "phase_index": phase_index,
                    "phase": phase_name,
                    "dominant_query": _dominant_to_query_type(phase_dominant).value,
                    "oracle_structure": oracle_structure,
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    "structure_selection_accuracy": (
                        correct_structure_count / adaptive_epoch_count if adaptive_epoch_count else ""
                    ),
                    "structure_switches_so_far": switch_count,
                    **metrics,
                }
            )
    return _write_csv(RESULTS_DIR / f"chapter5_dynamic_hotspot_{_timestamp_suffix()}.csv", rows)


def run_history_locality_experiment(config: Chapter5Config) -> Path:
    modes = ["recent", "uniform", "old"]
    strategies = ["fixed_merkle_bplus", "frequency_adaptive", "patchtst_adaptive", "oracle_adaptive"]
    rows: List[Dict[str, object]] = []
    total_epochs = config.dynamic_phase_epochs * 4
    for mode in modes:
        for strategy in strategies:
            rng = random.Random(f"{config.seed}:history:{mode}:{strategy}")
            stream = GaussianHotspotStream(
                total_steps=total_epochs,
                seed=f"{config.seed}:history_stream:{mode}:{strategy}",
            )
            system = _build_system(strategy)
            records_by_epoch: Dict[int, List[DataRecord]] = {}
            metric_rows: List[Dict[str, float]] = []
            for epoch_id in range(1, total_epochs + 1):
                distribution = stream.distribution(epoch_id - 1)
                dominant_name = stream.dominant(epoch_id - 1)
                records_by_epoch[epoch_id] = _build_records(epoch_id, config.records_per_epoch)
                _ingest_epochs(
                    system,
                    records_by_epoch={epoch_id: records_by_epoch[epoch_id]},
                    strategy=strategy,
                    dominant=dominant_name,
                    recent_window=config.queries_per_epoch,
                )
                epoch_queries = _build_query_mix(
                    dominant=_dominant_to_query_type(dominant_name),
                    count=config.queries_per_epoch,
                    dominant_ratio=0.75,
                    records_by_epoch=records_by_epoch,
                    epoch_ids=list(records_by_epoch),
                    rng=rng,
                    scope_mode=mode,
                    query_distribution=_pattern_distribution_to_query_distribution(distribution),
                )
                metric_rows.append(_execute_queries(system, epoch_queries))
            metrics = _combine_metrics(metric_rows)
            metrics.update(_storage_metrics(system))
            rows.append(
                {
                    "experiment": "history_locality",
                    "history_mode": mode,
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    **metrics,
                }
            )
    return _write_csv(RESULTS_DIR / f"chapter5_history_locality_{_timestamp_suffix()}.csv", rows)


def _proof_breakdown(result: QueryExecutionResult) -> Dict[str, float]:
    proof = result.proof
    if proof is None:
        return {"global_proof_bytes": 0.0, "local_proof_bytes": 0.0, "result_bytes": 0.0}
    return {
        "global_proof_bytes": float(len(json.dumps(proof.global_epoch_proof, default=str, sort_keys=True).encode("utf-8"))),
        "local_proof_bytes": float(len(json.dumps(proof.local_epoch_proofs, default=str, sort_keys=True).encode("utf-8"))),
        "result_bytes": float(len(json.dumps(result.records, default=str, sort_keys=True).encode("utf-8"))),
    }


def run_proof_scaling_experiment(config: Chapter5Config) -> Path:
    epoch_counts = [5, 10, 20, 50, 100]
    rows: List[Dict[str, object]] = []
    for epoch_count in epoch_counts:
        rng = random.Random(f"{config.seed}:proof:{epoch_count}")
        system = _build_system("gf_ads")
        records_by_epoch = {
            epoch_id: _build_records(epoch_id, config.proof_scale_records_per_epoch)
            for epoch_id in range(1, epoch_count + 1)
        }
        _ingest_epochs(system, records_by_epoch=records_by_epoch, strategy="gf_ads")
        verifier = QueryResultVerifier(system.query_engine.global_root_index)
        query_latencies: List[float] = []
        verify_latencies: List[float] = []
        proof_sizes: List[int] = []
        global_sizes: List[float] = []
        local_sizes: List[float] = []
        result_sizes: List[float] = []
        for _ in range(max(10, config.queries_per_epoch // 2)):
            query = _make_query(
                qtype=QueryType.EXACT,
                records_by_epoch=records_by_epoch,
                epoch_ids=list(records_by_epoch),
                rng=rng,
                scope_mode="all",
            )
            query_started = time.perf_counter()
            result = system.execute_query(query)
            query_latencies.append((time.perf_counter() - query_started) * 1000.0)
            proof_sizes.append(_proof_size_bytes(result))
            breakdown = _proof_breakdown(result)
            global_sizes.append(breakdown["global_proof_bytes"])
            local_sizes.append(breakdown["local_proof_bytes"])
            result_sizes.append(breakdown["result_bytes"])
            verify_started = time.perf_counter()
            verifier.verify(result)
            verify_latencies.append((time.perf_counter() - verify_started) * 1000.0)
        rows.append(
            {
                "experiment": "proof_scaling",
                "epoch_count": epoch_count,
                "records_per_epoch": config.proof_scale_records_per_epoch,
                "avg_query_ms": statistics.fmean(query_latencies),
                "p95_query_ms": _percentile(query_latencies, 0.95),
                "avg_verify_ms": statistics.fmean(verify_latencies),
                "p95_verify_ms": _percentile(verify_latencies, 0.95),
                "avg_proof_bytes": statistics.fmean(proof_sizes),
                "global_proof_bytes": statistics.fmean(global_sizes),
                "local_proof_bytes": statistics.fmean(local_sizes),
                "result_bytes": statistics.fmean(result_sizes),
            }
        )
    return _write_csv(RESULTS_DIR / f"chapter5_proof_scaling_{_timestamp_suffix()}.csv", rows)


def run_prediction_experiment(config: Chapter5Config) -> Path:
    # A lightweight prediction-only experiment. It reports the query-distribution
    # signal that drives frequency and PatchTST adaptive policies. If the
    # PatchTST checkpoint is not calibrated, the guardrail metadata will make
    # that visible instead of hiding it behind query-latency numbers.
    from skyeye.learning.predictor import build_patchtst_predictor

    rng = random.Random(config.seed)
    predictors = {
        "frequency": EmpiricalFrequencyPredictor(),
        "patchtst": build_patchtst_predictor(),
    }
    total_steps = max(1, config.single_epochs + config.dynamic_phase_epochs)
    queries_per_step = max(1, config.queries_per_epoch)
    stream = GaussianHotspotStream(
        total_steps=total_steps,
        seed=f"{config.seed}:prediction_stream:{total_steps}:{queries_per_step}",
    )
    history: List[Query] = []
    rows: List[Dict[str, object]] = []
    dummy_records = {1: _build_records(1, config.records_per_epoch)}
    for step in range(1, total_steps + 1):
        distribution = stream.distribution(step - 1)
        actual = _dominant_to_query_type(stream.dominant(step - 1))
        forecasts = {
            name: predictor.forecast(history, {"latest_epoch": step - 1})
            for name, predictor in predictors.items()
        }
        window_queries = _build_query_mix(
            dominant=actual,
            count=queries_per_step,
            dominant_ratio=0.75,
            records_by_epoch=dummy_records,
            epoch_ids=[1],
            rng=rng,
            scope_mode="recent",
            query_distribution=_pattern_distribution_to_query_distribution(distribution),
        )
        actual_counts = Counter(query.qtype.value for query in window_queries)
        actual_distribution = {
            qtype.value: actual_counts.get(qtype.value, 0) / float(len(window_queries))
            for qtype in QueryType
        }
        for name, forecast in forecasts.items():
            predicted = forecast.top_query_type()
            scores = {qtype.value: float(forecast.query_type_scores.get(qtype.value, 0.0)) for qtype in QueryType}
            ranked = sorted(scores, key=scores.get, reverse=True)
            rows.append(
                {
                    "experiment": "prediction",
                    "predictor": name,
                    "step": step,
                    "total_steps": total_steps,
                    "queries_per_step": queries_per_step,
                    "actual_hotspot": actual.value,
                    "predicted_hotspot": predicted.value if predicted else "",
                    "top1_correct": predicted is actual,
                    "top2_correct": actual.value in ranked[:2],
                    "scores": _json_cell(scores),
                    "actual_distribution": _json_cell(actual_distribution),
                    "forecast_meta": _json_cell(forecast.extra),
                }
            )
        history.extend(window_queries)
    return _write_csv(RESULTS_DIR / f"chapter5_prediction_{_timestamp_suffix()}.csv", rows)


def run_all_chapter5_experiments(config: Chapter5Config | None = None, *, plot: bool = True) -> List[Path]:
    cfg = config or Chapter5Config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        run_correctness_experiment(cfg),
        run_ads_mapping_experiment(cfg),
        run_dynamic_hotspot_experiment(cfg),
        run_history_locality_experiment(cfg),
        run_proof_scaling_experiment(cfg),
        run_prediction_experiment(cfg),
    ]
    if plot:
        outputs.extend(plot_chapter5_csvs(outputs))
    return outputs


def _read_csv(path: Path) -> List[Dict[str, str]]:
    _csv_field_size_limit()
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_chapter5_csvs(csv_paths: Iterable[Path]) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    for path in csv_paths:
        rows = _read_csv(path)
        if not rows:
            continue
        experiment = rows[0].get("experiment", "")
        if experiment == "ads_mapping":
            output = PLOTS_DIR / f"{path.stem}_latency.png"
            workloads = sorted({row["workload"] for row in rows})
            fig, axes = plt.subplots(len(workloads), 1, figsize=(12, 3.2 * len(workloads)))
            axes = axes if isinstance(axes, list) else list(getattr(axes, "flat", [axes]))
            for axis, workload in zip(axes, workloads):
                subset = [row for row in rows if row["workload"] == workload]
                axis.bar([row["strategy_label"] for row in subset], [float(row["avg_query_ms"]) for row in subset])
                axis.set_title(f"{workload}: Average Query Latency")
                axis.set_ylabel("ms")
                axis.tick_params(axis="x", rotation=18)
                axis.grid(axis="y", alpha=0.2)
            fig.tight_layout()
            fig.savefig(output, dpi=180, bbox_inches="tight")
            plt.close(fig)
            outputs.append(output)
        elif experiment == "fixed_query_latency":
            output = PLOTS_DIR / f"{path.stem}_latency.png"
            query_types = sorted({row["query_type"] for row in rows})
            fig, axes = plt.subplots(len(query_types), 1, figsize=(12, 3.4 * len(query_types)))
            axes = axes if isinstance(axes, list) else list(getattr(axes, "flat", [axes]))
            for axis, query_type in zip(axes, query_types):
                subset = [row for row in rows if row["query_type"] == query_type]
                labels = [row["main_structure"] for row in subset]
                avg_values = [float(row["avg_query_ms"]) for row in subset]
                p95_values = [float(row["p95_query_ms"]) for row in subset]
                x = list(range(len(subset)))
                axis.bar(x, avg_values, label="Average latency")
                axis.plot(x, p95_values, marker="o", color="#2f2f2f", label="P95 latency")
                axis.set_xticks(x)
                axis.set_xticklabels(labels, rotation=18)
                axis.set_title(f"{query_type}: Fixed Query Latency by Main ADS")
                axis.set_ylabel("ms")
                axis.grid(axis="y", alpha=0.2)
                axis.legend()
            fig.tight_layout()
            fig.savefig(output, dpi=180, bbox_inches="tight")
            plt.close(fig)
            outputs.append(output)
        elif experiment == "dynamic_hotspot":
            output = PLOTS_DIR / f"{path.stem}_phase_latency.png"
            fig, axis = plt.subplots(figsize=(12, 6))
            for strategy in sorted({row["strategy"] for row in rows}):
                subset = sorted([row for row in rows if row["strategy"] == strategy], key=lambda row: int(row["phase_index"]))
                axis.plot(
                    [row["phase"] for row in subset],
                    [float(row["avg_query_ms"]) for row in subset],
                    marker="o",
                    label=STRATEGY_LABELS.get(strategy, strategy),
                )
            axis.set_title("Dynamic Hotspot: Phase Average Query Latency")
            axis.set_ylabel("ms")
            axis.tick_params(axis="x", rotation=18)
            axis.grid(axis="y", alpha=0.2)
            axis.legend()
            fig.tight_layout()
            fig.savefig(output, dpi=180, bbox_inches="tight")
            plt.close(fig)
            outputs.append(output)

            output = PLOTS_DIR / f"{path.stem}_gf_usage.png"
            fig, axis = plt.subplots(figsize=(12, 6))
            for strategy in sorted({row["strategy"] for row in rows}):
                subset = sorted([row for row in rows if row["strategy"] == strategy], key=lambda row: int(row["phase_index"]))
                axis.plot(
                    [row["phase"] for row in subset],
                    [float(row["gf_ads_usage_rate"]) for row in subset],
                    marker="o",
                    label=STRATEGY_LABELS.get(strategy, strategy),
                )
            axis.set_title("Dynamic Hotspot: GF-ADS Usage Rate")
            axis.set_ylabel("usage rate")
            axis.tick_params(axis="x", rotation=18)
            axis.grid(axis="y", alpha=0.2)
            axis.legend()
            fig.tight_layout()
            fig.savefig(output, dpi=180, bbox_inches="tight")
            plt.close(fig)
            outputs.append(output)
        elif experiment == "history_locality":
            output = PLOTS_DIR / f"{path.stem}_history_modes.png"
            fig, axis = plt.subplots(figsize=(12, 6))
            labels = [f"{row['history_mode']}\\n{row['strategy_label']}" for row in rows]
            axis.bar(labels, [float(row["avg_query_ms"]) for row in rows])
            axis.set_title("History Locality: Average Query Latency")
            axis.set_ylabel("ms")
            axis.tick_params(axis="x", rotation=45)
            axis.grid(axis="y", alpha=0.2)
            fig.tight_layout()
            fig.savefig(output, dpi=180, bbox_inches="tight")
            plt.close(fig)
            outputs.append(output)
        elif experiment == "proof_scaling":
            output = PLOTS_DIR / f"{path.stem}_proof_scaling.png"
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            xs = [int(row["epoch_count"]) for row in rows]
            axes[0].plot(xs, [float(row["avg_proof_bytes"]) for row in rows], marker="o")
            axes[0].set_title("Epoch Count vs Proof Size")
            axes[0].set_xlabel("Epoch count")
            axes[0].set_ylabel("bytes")
            axes[0].grid(alpha=0.2)
            axes[1].plot(xs, [float(row["avg_verify_ms"]) for row in rows], marker="o")
            axes[1].set_title("Epoch Count vs Verification Time")
            axes[1].set_xlabel("Epoch count")
            axes[1].set_ylabel("ms")
            axes[1].grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(output, dpi=180, bbox_inches="tight")
            plt.close(fig)
            outputs.append(output)
        elif experiment == "prediction":
            output = PLOTS_DIR / f"{path.stem}_accuracy.png"
            predictors = sorted({row["predictor"] for row in rows})
            top1 = []
            top2 = []
            for predictor in predictors:
                subset = [row for row in rows if row["predictor"] == predictor]
                top1.append(sum(row["top1_correct"] == "True" for row in subset) / len(subset))
                top2.append(sum(row["top2_correct"] == "True" for row in subset) / len(subset))
            x = range(len(predictors))
            fig, axis = plt.subplots(figsize=(9, 5))
            axis.bar([i - 0.18 for i in x], top1, width=0.36, label="Top-1")
            axis.bar([i + 0.18 for i in x], top2, width=0.36, label="Top-2")
            axis.set_xticks(list(x))
            axis.set_xticklabels(predictors)
            axis.set_ylim(0, 1.05)
            axis.set_title("Hotspot Prediction Accuracy")
            axis.set_ylabel("accuracy")
            axis.grid(axis="y", alpha=0.2)
            axis.legend()
            fig.tight_layout()
            fig.savefig(output, dpi=180, bbox_inches="tight")
            plt.close(fig)
            outputs.append(output)
    return outputs
