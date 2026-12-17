from __future__ import annotations

import csv
import hashlib
import json
import logging
import random
import statistics
import string
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Sequence

from skyeye.core.models import DataField, DataRecord, EpochScope, Query, QueryType, StructureType
from skyeye.experiments.demo import build_demo_system
from skyeye.experiments.gaussian_workload import GaussianHotspotStream, distribution_to_plan
from skyeye.notary.simulator import BlockchainAnchorSimulator
from skyeye.query.verifier import QueryResultVerifier

RESULTS_DIR = Path("logs")
BENCHMARK_LOG_PATH = RESULTS_DIR / "benchmark_run.log"


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    epochs: int
    records_per_epoch: int
    seal_size: int
    bootstrap_structure: StructureType
    query_rounds: List[List[Query]]


@dataclass(frozen=True)
class StreamCycleFixture:
    epochs: int
    blocks_per_epoch: int
    block_size: int
    queries_per_block: int
    fixture_id: str
    block_records: List[List[DataRecord]]
    query_plans: List[List[str]]
    hotspot_schedule: List[str]
    hotspot_distributions: List[Dict[str, float]]


STREAM_QUERY_PATTERNS = ("prefix", "agg", "bool", "range", "exact")
STREAM_HOTSPOT_POOL = (
    "range",
    "range",
    "range",
    "range",
    "exact",
    "exact",
    "exact",
    "exact",
    "prefix",
    "agg",
    "bool",
)
STREAM_CYCLE_HEAVY_EPOCHS = 120
STREAM_CYCLE_HEAVY_BLOCKS_PER_EPOCH = 1
STREAM_CYCLE_HEAVY_BLOCK_SIZE = 10_000
STREAM_CYCLE_HEAVY_QUERIES_PER_BLOCK = 100


@dataclass
class BenchmarkSummary:
    strategy: str
    workload: str
    chain_profile: str
    block_count: int
    epochs: int
    total_records: int
    total_queries: int
    ingest_ms_total: float
    query_ms_total: float
    verify_ms_total: float
    cpu_time_total_ms: float
    query_cpu_ms_total: float
    build_cpu_ms_total: float
    proof_cpu_ms_total: float
    avg_ingest_ms_per_epoch: float
    avg_build_ms_per_epoch: float
    avg_query_ms: float
    p95_query_ms: float
    avg_proof_bytes: float
    avg_result_count: float
    avg_epoch_storage_bytes: float
    final_main_storage_bytes: float
    final_fallback_storage_bytes: float
    final_storage_bytes: float
    fallback_uses: int
    structure_accesses: int
    fallback_access_rate_percent: float
    hotspot_prediction_matches: int
    hotspot_prediction_evaluated: int
    hotspot_prediction_accuracy_percent: float
    total_anchor_ops: int
    avg_anchor_submit_ms: float
    avg_anchor_inclusion_ms: float
    avg_anchor_finality_ms: float
    avg_anchor_gas: float
    avg_anchor_calldata_bytes: float
    chain_head_block: int
    finalized_block: int
    query_audit_anchor_ops: int
    chosen_structures: Dict[int, str]
    query_type_counts: Dict[str, int]
    query_progress_series: str
    cpu_time_series: str
    storage_growth_series: str
    build_time_series: str
    proof_overhead_series: str
    hotspot_prediction_series: str
    verification_ok: bool


@dataclass
class BenchmarkAggregateSummary:
    strategy: str
    workload: str
    chain_profile: str
    repeats: int
    avg_query_ms_mean: float
    avg_query_ms_std: float
    p95_query_ms_mean: float
    avg_ingest_ms_per_epoch_mean: float
    avg_build_ms_per_epoch_mean: float
    avg_proof_bytes_mean: float
    avg_epoch_storage_bytes_mean: float
    fallback_access_rate_percent_mean: float
    structure_accesses_mean: float
    hotspot_prediction_evaluated_mean: float
    hotspot_prediction_accuracy_percent_mean: float
    cpu_time_total_ms_mean: float
    avg_anchor_finality_ms_mean: float
    avg_anchor_gas_mean: float
    avg_anchor_calldata_bytes_mean: float
    query_audit_anchor_ops_mean: float
    verification_ok: bool


BENCHMARK_LOGGER = logging.getLogger(__name__)


def configure_benchmark_log() -> None:
    logger = BENCHMARK_LOGGER
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(BENCHMARK_LOG_PATH, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)


def reset_benchmark_log() -> None:
    logger = BENCHMARK_LOGGER
    for handler in logger.handlers:
        handler.flush()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_LOG_PATH.write_text("", encoding="utf-8")


HASH_ALPHABET = string.ascii_lowercase + string.digits
NAME_ALPHABET = string.ascii_letters
MISS_HASH_PREFIX_ALPHABET = string.ascii_uppercase
MISS_RECORD_ID_ALPHABET = string.ascii_uppercase
GENERATED_HASH_MIN_LEN = 12
GENERATED_HASH_MAX_LEN = 16
QUERY_SUMMARY_LOG_EVERY_N = 50
MAX_QUERY_EPOCH_SPAN = 30
LOCAL_AGG_WINDOW = (80, 400)
LOCAL_TIME_RANGE_WINDOW = (20, 180)
LARGE_TIME_WINDOW_MIN_RATIO = 0.25
LARGE_TIME_WINDOW_MAX_RATIO = 0.70


def _timestamp_suffix() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _json_cell(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _proof_size_bytes(result) -> int:
    if result.proof is None:
        return 0
    return len(json.dumps(result.proof, default=str, sort_keys=True).encode("utf-8"))


def _query_type_name_from_stream_pattern(pattern: str) -> str:
    if pattern == "prefix":
        return QueryType.PREFIX_HASH.value
    if pattern == "agg":
        return QueryType.AGG_SUM.value
    return pattern


def _query_type_from_stream_pattern(pattern: str) -> QueryType:
    return QueryType(_query_type_name_from_stream_pattern(pattern))


def _structure_supports_query_type(structure: StructureType, qtype: QueryType) -> bool:
    if structure is StructureType.AUTH_SET:
        return qtype is QueryType.BOOL
    if structure is StructureType.MERKLE_BPLUS:
        return qtype in {QueryType.EXACT, QueryType.RANGE}
    if structure is StructureType.MERKLE_TRIE:
        return qtype is QueryType.PREFIX_HASH
    if structure is StructureType.FENWICK_TREE:
        return qtype is QueryType.AGG_SUM
    return False


def _dominant_query_type_name(queries: Sequence[Query]) -> str:
    if not queries:
        return ""
    counts = Counter(query.qtype.value for query in queries)
    return counts.most_common(1)[0][0]


def _dominant_query_type_name_from_patterns(patterns: Sequence[str]) -> str:
    if not patterns:
        return ""
    counts = Counter(_query_type_name_from_stream_pattern(pattern) for pattern in patterns)
    return counts.most_common(1)[0][0]


def _hotspot_accuracy_percent(matches: int, evaluated: int) -> float:
    return (float(matches) / float(evaluated) * 100.0) if evaluated else 0.0


def _fallback_access_rate_percent(fallback_uses: int, structure_accesses: int) -> float:
    return (float(fallback_uses) / float(structure_accesses) * 100.0) if structure_accesses else 0.0


def _structure_access_count(result_metadata: Dict[str, object]) -> int:
    covered_epochs = list(result_metadata.get("covered_epochs", []))
    disjoint_epochs = list(result_metadata.get("disjoint_epochs", []))
    return max(0, len(covered_epochs) - len(disjoint_epochs))


def _should_log_query_execution(
    *,
    query_index: int,
    slot_index: int | None = None,
    fallback_count: int = 0,
    result_count: int = 0,
    aggregate_value: float | None = None,
    mode: str,
) -> bool:
    return query_index % QUERY_SUMMARY_LOG_EVERY_N == 0


def _resolve_probe_epoch_id(
    *,
    probe_index: int,
    epoch_ids: List[int],
    sealed_epoch_records: List[List[DataRecord]],
) -> int:
    running = 0
    for epoch_id, epoch_records in zip(epoch_ids, sealed_epoch_records):
        running += len(epoch_records)
        if probe_index < running:
            return epoch_id
    return epoch_ids[-1]


def _record_entries_for_epoch_ids(
    *,
    epoch_ids: List[int],
    sealed_epoch_records: List[List[DataRecord]],
    selected_epoch_ids: set[int] | None = None,
) -> List[tuple[int, DataRecord]]:
    return [
        (epoch_id, record)
        for epoch_id, epoch_records in zip(epoch_ids, sealed_epoch_records)
        if selected_epoch_ids is None or epoch_id in selected_epoch_ids
        for record in epoch_records
    ]


def _compatible_epoch_ids_for_query_type(
    *,
    epoch_ids: List[int],
    structure_by_epoch: Dict[int, StructureType],
    qtype: QueryType,
) -> List[int]:
    return [
        epoch_id
        for epoch_id in epoch_ids
        if _structure_supports_query_type(structure_by_epoch.get(epoch_id, StructureType.LINEAR_SCAN), qtype)
    ]


def _build_compatible_epoch_scope(
    *,
    epoch_ids: List[int],
    compatible_epoch_ids: List[int],
    anchor_epoch_id: int,
    rng: random.Random,
    max_span: int = 3,
) -> EpochScope | None:
    if not compatible_epoch_ids:
        return None
    compatible = set(compatible_epoch_ids)
    if anchor_epoch_id not in compatible:
        previous_compatible = [epoch_id for epoch_id in compatible_epoch_ids if epoch_id <= anchor_epoch_id]
        anchor_epoch_id = previous_compatible[-1] if previous_compatible else compatible_epoch_ids[-1]

    anchor_index = epoch_ids.index(anchor_epoch_id)
    start_index = anchor_index
    while start_index > 0 and epoch_ids[start_index - 1] in compatible:
        start_index -= 1
    end_index = anchor_index
    while end_index + 1 < len(epoch_ids) and epoch_ids[end_index + 1] in compatible:
        end_index += 1

    window_len = end_index - start_index + 1
    span = rng.randint(1, max(1, min(max_span, window_len)))
    left_room = min(anchor_index - start_index, span - 1)
    left_take = rng.randint(0, left_room) if left_room > 0 else 0
    scoped_start = anchor_index - left_take
    scoped_end = min(end_index, scoped_start + span - 1)
    scoped_start = max(start_index, scoped_end - span + 1)
    return EpochScope(
        start_epoch=epoch_ids[scoped_start],
        end_epoch=epoch_ids[scoped_end],
    )


def _epoch_window_around_anchor(
    *,
    epoch_ids: List[int],
    anchor_epoch_id: int,
    max_span: int = MAX_QUERY_EPOCH_SPAN,
) -> EpochScope:
    if not epoch_ids:
        return EpochScope()
    if len(epoch_ids) <= max_span:
        return EpochScope(start_epoch=epoch_ids[0], end_epoch=epoch_ids[-1])

    anchor_index = epoch_ids.index(anchor_epoch_id) if anchor_epoch_id in epoch_ids else len(epoch_ids) - 1
    start_index = anchor_index - max_span // 2
    end_index = start_index + max_span - 1
    if start_index < 0:
        start_index = 0
        end_index = max_span - 1
    if end_index >= len(epoch_ids):
        end_index = len(epoch_ids) - 1
        start_index = end_index - max_span + 1
    return EpochScope(
        start_epoch=epoch_ids[start_index],
        end_epoch=epoch_ids[end_index],
    )


def _limit_query_epoch_scope(
    query: Query,
    *,
    epoch_ids: List[int],
    anchor_epoch_id: int | None = None,
    max_span: int = MAX_QUERY_EPOCH_SPAN,
) -> Query:
    covered_epoch_ids = [epoch_id for epoch_id in epoch_ids if query.epoch_scope.contains(epoch_id)]
    if len(covered_epoch_ids) <= max_span:
        return query
    anchor = anchor_epoch_id if anchor_epoch_id in covered_epoch_ids else covered_epoch_ids[-1]
    return replace(
        query,
        epoch_scope=_epoch_window_around_anchor(
            epoch_ids=covered_epoch_ids,
            anchor_epoch_id=anchor,
            max_span=max_span,
        ),
    )


def _scope_hotspot_queries_to_compatible_epochs(
    queries: Sequence[Query],
    *,
    actual_hotspot: str,
    chosen_structures: Dict[int, str],
    current_epoch_id: int,
    rng: random.Random,
) -> List[Query]:
    if not actual_hotspot:
        return list(queries)
    qtype = QueryType(actual_hotspot)
    epoch_ids = sorted(chosen_structures)
    structures_by_epoch = {
        epoch_id: StructureType(chosen_structures[epoch_id])
        for epoch_id in epoch_ids
    }
    compatible_epoch_ids = _compatible_epoch_ids_for_query_type(
        epoch_ids=epoch_ids,
        structure_by_epoch=structures_by_epoch,
        qtype=qtype,
    )
    if current_epoch_id not in compatible_epoch_ids:
        return list(queries)
    scope = _build_compatible_epoch_scope(
        epoch_ids=epoch_ids,
        compatible_epoch_ids=compatible_epoch_ids,
        anchor_epoch_id=current_epoch_id,
        rng=rng,
        max_span=2,
    )
    if scope is None:
        return list(queries)
    return [
        replace(query, epoch_scope=scope) if query.qtype is qtype else query
        for query in queries
    ]


def _build_stream_epoch_scope(
    *,
    epoch_ids: List[int],
    anchor_epoch_id: int,
    rng: random.Random,
    prefer_global: bool = False,
    scope_profile: str = "default",
) -> EpochScope:
    if not epoch_ids:
        return EpochScope()
    if len(epoch_ids) <= 3:
        return EpochScope(start_epoch=epoch_ids[0], end_epoch=epoch_ids[-1])

    def _pick_span(min_span: int, max_span: int) -> int:
        lower = min(min_span, len(epoch_ids))
        upper = min(max_span, len(epoch_ids))
        if lower >= upper:
            return upper
        return rng.randint(lower, upper)

    anchor_index = epoch_ids.index(anchor_epoch_id)
    if scope_profile == "prefix":
        roll = rng.random()
        if roll < 0.72:
            span = _pick_span(1, 3)
        elif roll < 0.92:
            span = _pick_span(4, 6)
        else:
            span = _pick_span(7, 10)
    elif scope_profile == "agg":
        roll = rng.random()
        if roll < 0.05:
            return _epoch_window_around_anchor(epoch_ids=epoch_ids, anchor_epoch_id=anchor_epoch_id)
        if roll < 0.78:
            span = _pick_span(2, 6)
        else:
            span = _pick_span(7, 10)
    elif prefer_global:
        roll = rng.random()
        if roll < 0.05:
            return _epoch_window_around_anchor(epoch_ids=epoch_ids, anchor_epoch_id=anchor_epoch_id)
        if roll < 0.72:
            span = _pick_span(2, 5)
        else:
            span = _pick_span(6, 10)
    else:
        roll = rng.random()
        if roll < 0.03:
            return _epoch_window_around_anchor(epoch_ids=epoch_ids, anchor_epoch_id=anchor_epoch_id)
        if roll < 0.75:
            span = _pick_span(1, 4)
        else:
            span = _pick_span(5, 8)

    left_room = max(0, span - 1)
    start_index = max(0, anchor_index - rng.randint(0, left_room))
    end_index = min(len(epoch_ids) - 1, start_index + span - 1)
    start_index = max(0, end_index - span + 1)
    return EpochScope(
        start_epoch=epoch_ids[start_index],
        end_epoch=epoch_ids[end_index],
    )


def _log_query_summary(
    *,
    context: str,
    query: Query,
    result,
    query_latency_ms: float,
    verify_latency_ms: float,
) -> None:
    BENCHMARK_LOGGER.info(
        "query_summary context=%s qtype=%s target_field=%s covered_epochs=%s hit_epochs=%s "
        "fallback_count=%s result_count=%s exists=%s aggregate_value=%s proof_bytes=%s "
        "query_ms=%.3f verify_ms=%.3f",
        context,
        query.qtype.value,
        query.target_field.value if query.target_field is not None else None,
        len(result.metadata.get("covered_epochs", [])),
        len(result.metadata.get("hit_epochs", [])),
        int(result.metadata.get("fallback_count", 0)),
        len(result.records),
        result.exists,
        result.aggregate_value,
        _proof_size_bytes(result),
        query_latency_ms,
        verify_latency_ms,
    )


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    position = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _estimate_object_size_bytes(obj: object) -> int:
    seen: set[int] = set()
    total = 0
    stack = [obj]
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        total += sys.getsizeof(current)

        if isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
            continue
        if isinstance(current, (list, tuple, set, frozenset)):
            stack.extend(current)
            continue
        if hasattr(current, "__dict__"):
            stack.append(vars(current))
    return total


def _proof_size_and_cpu_ms(result) -> tuple[int, float]:
    if result.proof is None:
        return 0, 0.0
    proof_started = time.process_time()
    proof_size = len(json.dumps(result.proof, default=str, sort_keys=True).encode("utf-8"))
    return proof_size, (time.process_time() - proof_started) * 1000.0


def _emit_progress(
    message: str,
    *,
    progress_callback: Callable[[str], None] | None = None,
) -> None:
    BENCHMARK_LOGGER.info(message)
    if progress_callback is not None:
        progress_callback(message)


def _memory_usage_mb() -> float:
    # Peak RSS is optional progress information and is unavailable on Windows.
    try:
        import resource
    except ImportError:
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0 ** 2 if sys.platform == "darwin" else 1024.0)


def _seeded_rng(*parts: object) -> random.Random:
    return random.Random("::".join(str(part) for part in parts))


def _random_string(
    rng: random.Random,
    *,
    min_len: int,
    max_len: int,
    alphabet: str,
) -> str:
    length = rng.randint(min_len, max_len)
    return "".join(rng.choice(alphabet) for _ in range(length))


def _aligned_time_window(
    *,
    records: Sequence[DataRecord],
    center_time: int,
    rng: random.Random,
    local_window: tuple[int, int],
    large_probability: float = 0.45,
) -> tuple[int, int]:
    earliest_time = min(record.time for record in records)
    latest_time = max(record.time for record in records)
    full_span = max(1, latest_time - earliest_time + 1)
    local_min, local_max = local_window

    use_large = rng.random() < large_probability and full_span > local_max + 2
    if use_large:
        min_span = max(local_max + 1, int(full_span * LARGE_TIME_WINDOW_MIN_RATIO))
        max_span = max(min_span, int(full_span * LARGE_TIME_WINDOW_MAX_RATIO))
        if full_span > 1:
            max_span = min(max_span, full_span - 1)
            min_span = min(min_span, max_span)
        span = rng.randint(max(1, min_span), max(1, max_span))
    else:
        max_local = min(max(local_min, local_max), full_span)
        min_local = min(local_min, max_local)
        span = rng.randint(max(1, min_local), max(1, max_local))

    start_time = max(earliest_time, center_time - span // 2)
    end_time = min(latest_time, center_time + span // 2)
    return start_time, end_time


def _aligned_value_window(record: DataRecord, rng: random.Random) -> tuple[float, float]:
    delta = 10.0 + rng.random() * 50.0
    return max(0.0, record.value - delta / 2.0), record.value + delta / 2.0


def _make_diverse_batch(
    *,
    batch_id: int,
    time_start: int,
    value_base: float,
    size: int = 100,
) -> List[DataRecord]:
    hot_senders = [
        _random_string(_seeded_rng("hot_sender", batch_id, index), min_len=8, max_len=40, alphabet=NAME_ALPHABET)
        for index in range(12)
    ]
    hot_receivers = [
        _random_string(_seeded_rng("hot_receiver", batch_id, index), min_len=8, max_len=40, alphabet=NAME_ALPHABET)
        for index in range(12)
    ]
    records: List[DataRecord] = []
    for index in range(size):
        rng = _seeded_rng("record", batch_id, index)
        from_addr = (
            hot_senders[rng.randrange(len(hot_senders))]
            if index % 5 in (0, 1, 2)
            else _random_string(rng, min_len=1, max_len=100, alphabet=NAME_ALPHABET)
        )
        to_addr = (
            hot_receivers[rng.randrange(len(hot_receivers))]
            if index % 4 in (0, 1)
            else _random_string(rng, min_len=1, max_len=100, alphabet=NAME_ALPHABET)
        )
        hash_value = _random_string(
            rng,
            min_len=GENERATED_HASH_MIN_LEN,
            max_len=GENERATED_HASH_MAX_LEN,
            alphabet=HASH_ALPHABET,
        )
        timestamp = time_start + index * 2 + rng.randint(0, 2)
        value = round(
            value_base
            + float((index * ((batch_id % 7) + 3)) % 211)
            + float((index % 17) * 0.875)
            + float((batch_id % 5) * 2.25)
            + rng.random() * 6.5,
            6,
        )
        records.append(
            DataRecord(
                hash=hash_value,
                time=timestamp,
                from_addr=from_addr,
                to_addr=to_addr,
                value=value,
            )
        )
    return records


def _resolve_epoch_count(epochs: int | None, default: int) -> int:
    epoch_count = default if epochs is None else epochs
    if epoch_count < 1:
        raise ValueError("epochs must be a positive integer")
    return epoch_count


def _make_workload_batches(*, epochs: int, records_per_epoch: int) -> List[List[DataRecord]]:
    return [
        _make_diverse_batch(
            batch_id=index + 1,
            time_start=100 + index * 200,
            value_base=10.0 + float(index * 12),
            size=records_per_epoch,
        )
        for index in range(epochs)
    ]


def _slice_time_bounds(
    records: List[DataRecord],
    start: int,
    end: int,
    *,
    pad_before: int = 0,
    pad_after: int = 0,
) -> tuple[int, int]:
    window = records[start:end]
    start_time = min(record.time for record in window)
    end_time = max(record.time for record in window)
    return start_time - pad_before, end_time + pad_after


def _slice_value_bounds(
    records: List[DataRecord],
    start: int,
    end: int,
    *,
    pad_before: float = 0.0,
    pad_after: float = 0.0,
) -> tuple[float, float]:
    window = records[start:end]
    start_value = min(record.value for record in window)
    end_value = max(record.value for record in window)
    return max(0.0, start_value - pad_before), end_value + pad_after


def _build_extra_query_round(name: str, batches: List[List[DataRecord]], index: int) -> List[Query]:
    batch = batches[index]
    previous_batch = batches[index - 1] if index > 0 else batch

    if name == "mixed":
        time_start, time_end = _slice_time_bounds(batch, 12, 68)
        value_start, value_end = _slice_value_bounds(batch, 20, 95, pad_before=1.5, pad_after=1.5)
        return [
            Query.hash_prefix(prefix=batch[0].hash[:2]),
            Query.hash_prefix(prefix=batch[1].hash[:4]),
            Query.exact_match(field=DataField.FROM, value=batch[6].from_addr),
            Query.exact_match(field=DataField.TO, value=batch[8].to_addr),
            Query.range_query(field=DataField.TIME, start=time_start, end=time_end),
            Query.range_query(field=DataField.VALUE, start=value_start, end=value_end),
            Query.time_range_sum_value(start_time=previous_batch[0].time, end_time=batch[-1].time),
        ]

    if name == "prefix_heavy":
        return [
            Query.hash_prefix(prefix=batch[0].hash[:2]),
            Query.hash_prefix(prefix=batch[1].hash[:4]),
            Query.hash_prefix(prefix=batch[2].hash[:3]),
            Query.hash_prefix(prefix=batch[12].hash[:2]),
            Query.exact_match(field=DataField.HASH, value=batch[15].hash),
        ]

    if name == "analytics_heavy":
        time_start, time_end = _slice_time_bounds(batch, 8, 75)
        value_start, value_end = _slice_value_bounds(batch, 15, 85, pad_before=1.0, pad_after=1.0)
        return [
            Query.time_range_sum_value(start_time=previous_batch[12].time, end_time=batch[100].time),
            Query.time_range_sum_value(start_time=time_start, end_time=time_end),
            Query.range_query(field=DataField.TIME, start=time_start, end=time_end),
            Query.range_query(field=DataField.VALUE, start=value_start, end=value_end),
        ]

    raise ValueError(f"unsupported workload: {name}")


def _apply_epoch_override(spec: WorkloadSpec, epochs: int | None) -> WorkloadSpec:
    epoch_count = _resolve_epoch_count(epochs, spec.epochs)
    if epoch_count == spec.epochs:
        return spec
    if spec.name == "stream_cycle_heavy":
        return replace(spec, epochs=epoch_count)

    query_rounds = list(spec.query_rounds[:epoch_count])
    if epoch_count > spec.epochs:
        batches = _make_workload_batches(epochs=epoch_count, records_per_epoch=spec.records_per_epoch)
        query_rounds.extend(
            _build_extra_query_round(spec.name, batches, index)
            for index in range(spec.epochs, epoch_count)
        )
    return replace(spec, epochs=epoch_count, query_rounds=query_rounds)


def _build_workload(name: str, *, epochs: int | None = None) -> WorkloadSpec:
    if name == "stream_cycle_heavy":
        return _apply_epoch_override(
            WorkloadSpec(
                name="stream_cycle_heavy",
                epochs=STREAM_CYCLE_HEAVY_EPOCHS,
                records_per_epoch=STREAM_CYCLE_HEAVY_BLOCK_SIZE,
                seal_size=STREAM_CYCLE_HEAVY_BLOCK_SIZE,
                bootstrap_structure=StructureType.MERKLE_BPLUS,
                query_rounds=[],
            ),
            epochs,
        )

    batch1 = _make_diverse_batch(batch_id=1, time_start=100, value_base=10.0, size=120)
    batch2 = _make_diverse_batch(batch_id=2, time_start=300, value_base=22.0, size=120)
    batch3 = _make_diverse_batch(batch_id=3, time_start=500, value_base=34.0, size=120)
    batch4 = _make_diverse_batch(batch_id=4, time_start=700, value_base=46.0, size=120)

    if name == "mixed":
        return _apply_epoch_override(
            WorkloadSpec(
                name="mixed",
                epochs=4,
                records_per_epoch=120,
                seal_size=120,
                bootstrap_structure=StructureType.MERKLE_TRIE,
                query_rounds=[
                [
                    Query.hash_prefix(prefix=batch1[0].hash[:2]),
                    Query.hash_prefix(prefix=batch1[1].hash[:4]),
                    Query.hash_prefix(prefix=batch1[7].hash[:3]),
                    Query.exact_match(field=DataField.FROM, value=batch1[0].from_addr),
                    Query.exact_match(field=DataField.TO, value=batch1[4].to_addr),
                    Query.exact_match(field=DataField.HASH, value=batch1[11].hash),
                ],
                [
                    Query.time_range_sum_value(start_time=batch1[0].time, end_time=batch2[-1].time),
                    Query.time_range_sum_value(
                        start_time=_slice_time_bounds(batch2, 10, 70)[0],
                        end_time=_slice_time_bounds(batch2, 10, 70)[1],
                    ),
                    Query.range_query(field=DataField.TIME, start=_slice_time_bounds(batch2, 15, 55)[0], end=_slice_time_bounds(batch2, 15, 55)[1]),
                    Query.range_query(field=DataField.VALUE, start=_slice_value_bounds(batch2, 25, 85, pad_before=2.0, pad_after=2.0)[0], end=_slice_value_bounds(batch2, 25, 85, pad_before=2.0, pad_after=2.0)[1]),
                    Query.exact_match(field=DataField.FROM, value=batch2[9].from_addr),
                ],
                [
                    Query.exact_match(field=DataField.FROM, value=batch3[6].from_addr),
                    Query.exact_match(field=DataField.TO, value=batch3[8].to_addr),
                    Query.exact_match(field=DataField.HASH, value=batch3[10].hash),
                    Query.range_query(field=DataField.TIME, start=_slice_time_bounds(batch3, 12, 68)[0], end=_slice_time_bounds(batch3, 12, 68)[1]),
                    Query.time_range_sum_value(start_time=batch3[0].time, end_time=batch4[-1].time),
                    Query.range_query(field=DataField.VALUE, start=_slice_value_bounds(batch3, 20, 95, pad_before=1.5, pad_after=1.5)[0], end=_slice_value_bounds(batch3, 20, 95, pad_before=1.5, pad_after=1.5)[1]),
                ],
                [
                    Query.time_range_sum_value(start_time=batch1[0].time, end_time=batch4[-1].time),
                    Query.hash_prefix(prefix=batch4[2].hash[:2]),
                    Query.range_query(field=DataField.TIME, start=_slice_time_bounds(batch4, 10, 100)[0], end=_slice_time_bounds(batch4, 10, 100)[1]),
                    Query.exact_match(field=DataField.FROM, value=batch4[3].from_addr),
                ],
                ],
            ),
            epochs,
        )

    if name == "prefix_heavy":
        return _apply_epoch_override(
            WorkloadSpec(
                name="prefix_heavy",
                epochs=4,
                records_per_epoch=120,
                seal_size=120,
                bootstrap_structure=StructureType.MERKLE_TRIE,
                query_rounds=[
                [
                    Query.hash_prefix(prefix=batch1[0].hash[:2]),
                    Query.hash_prefix(prefix=batch1[1].hash[:4]),
                    Query.hash_prefix(prefix=batch1[2].hash[:3]),
                    Query.hash_prefix(prefix=batch1[3].hash[:2]),
                    Query.exact_match(field=DataField.HASH, value=batch1[15].hash),
                ],
                [
                    Query.hash_prefix(prefix=batch2[0].hash[:2]),
                    Query.hash_prefix(prefix=batch2[1].hash[:4]),
                    Query.hash_prefix(prefix=batch2[6].hash[:3]),
                    Query.hash_prefix(prefix=batch2[9].hash[:2]),
                    Query.exact_match(field=DataField.HASH, value=batch2[15].hash),
                ],
                [
                    Query.hash_prefix(prefix=batch3[0].hash[:2]),
                    Query.hash_prefix(prefix=batch3[1].hash[:4]),
                    Query.hash_prefix(prefix=batch3[2].hash[:3]),
                    Query.hash_prefix(prefix=batch3[12].hash[:2]),
                    Query.exact_match(field=DataField.HASH, value=batch3[15].hash),
                ],
                [
                    Query.hash_prefix(prefix=batch4[0].hash[:2]),
                    Query.hash_prefix(prefix=batch4[1].hash[:4]),
                    Query.hash_prefix(prefix=batch4[2].hash[:3]),
                    Query.hash_prefix(prefix=batch4[8].hash[:2]),
                    Query.exact_match(field=DataField.HASH, value=batch4[15].hash),
                ],
                ],
            ),
            epochs,
        )

    if name == "analytics_heavy":
        return _apply_epoch_override(
            WorkloadSpec(
                name="analytics_heavy",
                epochs=4,
                records_per_epoch=120,
                seal_size=120,
                bootstrap_structure=StructureType.FENWICK_TREE,
                query_rounds=[
                [
                    Query.time_range_sum_value(
                        start_time=_slice_time_bounds(batch1, 0, 45)[0],
                        end_time=_slice_time_bounds(batch1, 0, 45)[1],
                    ),
                    Query.range_query(field=DataField.TIME, start=_slice_time_bounds(batch1, 10, 45)[0], end=_slice_time_bounds(batch1, 10, 45)[1]),
                    Query.range_query(field=DataField.VALUE, start=_slice_value_bounds(batch1, 15, 55, pad_before=1.0, pad_after=1.0)[0], end=_slice_value_bounds(batch1, 15, 55, pad_before=1.0, pad_after=1.0)[1]),
                ],
                [
                    Query.time_range_sum_value(start_time=batch1[0].time, end_time=batch2[-1].time),
                    Query.time_range_sum_value(
                        start_time=_slice_time_bounds(batch2, 5, 105)[0],
                        end_time=_slice_time_bounds(batch2, 5, 105)[1],
                    ),
                    Query.range_query(field=DataField.TIME, start=_slice_time_bounds(batch2, 18, 70)[0], end=_slice_time_bounds(batch2, 18, 70)[1]),
                    Query.range_query(field=DataField.VALUE, start=_slice_value_bounds(batch2, 20, 80, pad_before=1.0, pad_after=1.0)[0], end=_slice_value_bounds(batch2, 20, 80, pad_before=1.0, pad_after=1.0)[1]),
                ],
                [
                    Query.time_range_sum_value(start_time=batch2[12].time, end_time=batch3[100].time),
                    Query.time_range_sum_value(
                        start_time=_slice_time_bounds(batch3, 8, 75)[0],
                        end_time=_slice_time_bounds(batch3, 8, 75)[1],
                    ),
                    Query.range_query(field=DataField.TIME, start=_slice_time_bounds(batch3, 10, 60)[0], end=_slice_time_bounds(batch3, 10, 60)[1]),
                    Query.range_query(field=DataField.VALUE, start=_slice_value_bounds(batch3, 15, 85, pad_before=1.0, pad_after=1.0)[0], end=_slice_value_bounds(batch3, 15, 85, pad_before=1.0, pad_after=1.0)[1]),
                ],
                [
                    Query.time_range_sum_value(start_time=batch1[0].time, end_time=batch4[-1].time),
                    Query.time_range_sum_value(
                        start_time=_slice_time_bounds(batch4, 12, 118)[0],
                        end_time=_slice_time_bounds(batch4, 12, 118)[1],
                    ),
                    Query.range_query(field=DataField.TIME, start=_slice_time_bounds(batch4, 25, 90)[0], end=_slice_time_bounds(batch4, 25, 90)[1]),
                    Query.range_query(field=DataField.VALUE, start=_slice_value_bounds(batch4, 18, 100, pad_before=1.0, pad_after=1.0)[0], end=_slice_value_bounds(batch4, 18, 100, pad_before=1.0, pad_after=1.0)[1]),
                ],
                ],
            ),
            epochs,
        )

    raise ValueError(f"unsupported workload: {name}")


def _build_batches(spec: WorkloadSpec) -> List[List[DataRecord]]:
    return _make_workload_batches(epochs=spec.epochs, records_per_epoch=spec.records_per_epoch)


def _make_stream_block(block_id: int, *, block_size: int = 10_000) -> List[DataRecord]:
    return _make_diverse_batch(
        batch_id=block_id,
        time_start=0,
        value_base=10.0 + float((block_id % 9) * 11),
        size=block_size,
    )


def _build_stream_hotspot_schedule(total_epochs: int) -> List[str]:
    if total_epochs <= 0:
        return []
    stream = GaussianHotspotStream(total_steps=total_epochs, seed=f"stream_cycle:{total_epochs}")
    return [stream.dominant(step) for step in range(total_epochs)]


def _build_stream_hotspot_distributions(total_epochs: int) -> List[Dict[str, float]]:
    if total_epochs <= 0:
        return []
    stream = GaussianHotspotStream(total_steps=total_epochs, seed=f"stream_cycle:{total_epochs}")
    return [stream.distribution(step) for step in range(total_epochs)]


def _build_stream_query(
    pattern: str,
    sealed_epoch_records: List[List[DataRecord]],
    epoch_ids: List[int],
    query_index: int,
    *,
    hotspot_pattern: str | None = None,
    structure_by_epoch: Dict[int, StructureType] | None = None,
) -> Query:
    if not sealed_epoch_records:
        raise ValueError("sealed_epoch_records must not be empty")
    rng = _seeded_rng("stream_query", pattern, query_index, len(epoch_ids), epoch_ids[-1])
    qtype = _query_type_from_stream_pattern(pattern)
    compatible_epoch_ids: List[int] = []
    if pattern == hotspot_pattern and structure_by_epoch is not None:
        compatible_epoch_ids = _compatible_epoch_ids_for_query_type(
            epoch_ids=epoch_ids,
            structure_by_epoch=structure_by_epoch,
            qtype=qtype,
        )
    preferred_entries = _record_entries_for_epoch_ids(
        epoch_ids=epoch_ids,
        sealed_epoch_records=sealed_epoch_records,
        selected_epoch_ids=set(compatible_epoch_ids) if compatible_epoch_ids else None,
    )
    flat_entries = _record_entries_for_epoch_ids(
        epoch_ids=epoch_ids,
        sealed_epoch_records=sealed_epoch_records,
    )
    probe_epoch_id, probe = preferred_entries[rng.randrange(len(preferred_entries))]
    flat_records = [record for _, record in flat_entries]
    latest_epoch_records = sealed_epoch_records[-1]
    latest_probe = latest_epoch_records[rng.randrange(len(latest_epoch_records))]

    def _scope(anchor_epoch_id: int, **kwargs: object) -> EpochScope:
        compatible_scope = _build_compatible_epoch_scope(
            epoch_ids=epoch_ids,
            compatible_epoch_ids=compatible_epoch_ids,
            anchor_epoch_id=anchor_epoch_id,
            rng=rng,
        )
        if compatible_scope is not None:
            return compatible_scope
        return _build_stream_epoch_scope(
            epoch_ids=epoch_ids,
            anchor_epoch_id=anchor_epoch_id,
            rng=rng,
            **kwargs,
        )

    if pattern == "prefix":
        prefix_length = rng.randint(2, min(12, len(latest_probe.hash)))
        if rng.random() < 0.28:
            return Query.hash_prefix(
                prefix=_random_string(
                    rng,
                    min_len=prefix_length,
                    max_len=prefix_length,
                    alphabet=MISS_HASH_PREFIX_ALPHABET,
                ),
                epoch_scope=_scope(probe_epoch_id, scope_profile="prefix"),
            )
        anchor_epoch_id, anchor = preferred_entries[rng.randrange(len(preferred_entries))]
        return Query.hash_prefix(
            prefix=anchor.hash[:prefix_length],
            epoch_scope=_scope(anchor_epoch_id, scope_profile="prefix"),
        )
    if pattern == "agg":
        start_time, end_time = _aligned_time_window(
            records=flat_records,
            center_time=probe.time,
            rng=rng,
            local_window=LOCAL_AGG_WINDOW,
        )
        return Query.time_range_sum_value(
            start_time=start_time,
            end_time=end_time,
            epoch_scope=_scope(probe_epoch_id, prefer_global=True, scope_profile="agg"),
        )
    if pattern == "bool":
        if rng.random() < 0.15:
            record_id = f"miss-{rng.randrange(10**12):064d}"[-64:]
        else:
            record_id = probe.record_id
        return Query.bool_exists(
            record_id=record_id,
            epoch_scope=_scope(probe_epoch_id),
        )
    if pattern == "range":
        if rng.random() < 0.65:
            center = flat_records[rng.randrange(len(flat_records))].time
            start_time, end_time = _aligned_time_window(
                records=flat_records,
                center_time=center,
                rng=rng,
                local_window=LOCAL_TIME_RANGE_WINDOW,
            )
            return Query.range_query(
                field=DataField.TIME,
                start=start_time,
                end=end_time,
                epoch_scope=_scope(probe_epoch_id, prefer_global=True),
            )
        start_value, end_value = _aligned_value_window(probe, rng)
        return Query.range_query(
            field=DataField.VALUE,
            start=start_value,
            end=end_value,
            epoch_scope=_scope(probe_epoch_id),
        )
    if pattern == "exact":
        field = rng.choice((DataField.HASH, DataField.FROM, DataField.TO))
        value = probe.field_value(field)
        return Query.exact_match(
            field=field,
            value=value,
            epoch_scope=_scope(probe_epoch_id),
        )
    raise ValueError(f"unsupported stream query pattern: {pattern}")


def _build_epoch_query_plan(
    dominant: str,
    queries_per_block: int,
    distribution: Dict[str, float] | None = None,
) -> List[str]:
    rng = _seeded_rng("stream_query_plan", dominant, queries_per_block, _json_cell(distribution or {}))
    if distribution:
        return distribution_to_plan(distribution, count=queries_per_block, rng=rng)
    fallback_distribution = {pattern: 0.04 for pattern in STREAM_QUERY_PATTERNS}
    fallback_distribution[dominant] = 0.84
    return distribution_to_plan(fallback_distribution, count=queries_per_block, rng=rng)


def build_stream_cycle_fixture(
    *,
    epochs: int = STREAM_CYCLE_HEAVY_EPOCHS,
    blocks_per_epoch: int = STREAM_CYCLE_HEAVY_BLOCKS_PER_EPOCH,
    block_size: int = STREAM_CYCLE_HEAVY_BLOCK_SIZE,
    queries_per_block: int = STREAM_CYCLE_HEAVY_QUERIES_PER_BLOCK,
) -> StreamCycleFixture:
    """Prebuild the heavy stream workload so suite strategies share inputs."""
    total_blocks = epochs * blocks_per_epoch
    hotspot_schedule = _build_stream_hotspot_schedule(epochs)
    hotspot_distributions = _build_stream_hotspot_distributions(epochs)
    block_records = [
        _make_stream_block(block_id, block_size=block_size)
        for block_id in range(1, total_blocks + 1)
    ]
    query_plans: List[List[str]] = []
    for block_id in range(1, total_blocks + 1):
        logical_epoch_id = ((block_id - 1) // blocks_per_epoch) + 1
        dominant_query = hotspot_schedule[logical_epoch_id - 1]
        hotspot_distribution = hotspot_distributions[logical_epoch_id - 1]
        query_plans.append(
            _build_epoch_query_plan(dominant_query, queries_per_block, hotspot_distribution)
        )
    fixture_id = _stream_fixture_id(
        epochs=epochs,
        blocks_per_epoch=blocks_per_epoch,
        block_size=block_size,
        queries_per_block=queries_per_block,
        block_records=block_records,
        query_plans=query_plans,
        hotspot_schedule=hotspot_schedule,
    )
    return StreamCycleFixture(
        epochs=epochs,
        blocks_per_epoch=blocks_per_epoch,
        block_size=block_size,
        queries_per_block=queries_per_block,
        fixture_id=fixture_id,
        block_records=block_records,
        query_plans=query_plans,
        hotspot_schedule=hotspot_schedule,
        hotspot_distributions=hotspot_distributions,
    )


def _stream_fixture_id(
    *,
    epochs: int,
    blocks_per_epoch: int,
    block_size: int,
    queries_per_block: int,
    block_records: List[List[DataRecord]],
    query_plans: List[List[str]],
    hotspot_schedule: List[str],
) -> str:
    digest = hashlib.sha256()
    digest.update(f"{epochs}:{blocks_per_epoch}:{block_size}:{queries_per_block}".encode("utf-8"))
    digest.update("|".join(hotspot_schedule).encode("utf-8"))
    for block_id, records in enumerate(block_records, start=1):
        digest.update(str(block_id).encode("utf-8"))
        if records:
            sample_indexes = sorted({0, len(records) // 2, len(records) - 1})
            for index in sample_indexes:
                record = records[index]
                digest.update(record.record_id.encode("utf-8"))
                digest.update(str(record.time).encode("utf-8"))
                digest.update(str(record.value).encode("utf-8"))
    for plan in query_plans:
        digest.update(",".join(plan[: min(16, len(plan))]).encode("utf-8"))
        digest.update(",".join(plan[-min(16, len(plan)) :]).encode("utf-8"))
    return digest.hexdigest()[:16]


def _run_queries(system, queries: List[Query], chain: BlockchainAnchorSimulator) -> dict:
    query_latencies_ms: List[float] = []
    query_cpu_ms: List[float] = []
    proof_sizes: List[int] = []
    proof_cpu_ms: List[float] = []
    result_sizes: List[int] = []
    fallback_uses = 0
    structure_accesses = 0
    query_type_counts: Dict[str, int] = {}
    query_audit_anchor_ops = 0
    anchor_submit_latencies_ms: List[float] = []
    anchor_inclusion_latencies_ms: List[float] = []
    anchor_finality_latencies_ms: List[float] = []
    anchor_gas_used: List[int] = []
    anchor_calldata_bytes: List[int] = []

    verifier = QueryResultVerifier(system.query_engine.global_root_index)
    verify_ms_total = 0.0
    epoch_ids = system.query_engine.bridge.available_epochs()
    anchor_epoch_id = epoch_ids[-1] if epoch_ids else None

    for index, query in enumerate(queries, start=1):
        query = _limit_query_epoch_scope(
            query,
            epoch_ids=epoch_ids,
            anchor_epoch_id=anchor_epoch_id,
        )
        started = time.perf_counter()
        cpu_started = time.process_time()
        result = system.execute_query(query)
        latency_ms = (time.perf_counter() - started) * 1000.0
        query_cpu_elapsed_ms = (time.process_time() - cpu_started) * 1000.0
        proof_size, proof_cpu_elapsed_ms = _proof_size_and_cpu_ms(result)
        query_latencies_ms.append(latency_ms)
        query_cpu_ms.append(query_cpu_elapsed_ms)
        proof_sizes.append(proof_size)
        proof_cpu_ms.append(proof_cpu_elapsed_ms)
        result_sizes.append(len(result.records))
        fallback_count = int(result.metadata.get("fallback_count", 0))
        fallback_uses += fallback_count
        structure_accesses += _structure_access_count(result.metadata)
        query_type_counts[query.qtype.value] = query_type_counts.get(query.qtype.value, 0) + 1
        verify_started = time.perf_counter()
        report = verifier.verify(result)
        verify_elapsed_ms = (time.perf_counter() - verify_started) * 1000.0
        verify_ms_total += verify_elapsed_ms
        if not report.ok:
            raise RuntimeError(f"verification failed for query type {query.qtype.value}")
        if _should_log_query_execution(
            query_index=index,
            fallback_count=fallback_count,
            result_count=len(result.records),
            aggregate_value=result.aggregate_value,
            mode="batch",
        ):
            _log_query_summary(
                context=f"batch_query index={index}",
                query=query,
                result=result,
                query_latency_ms=latency_ms,
                verify_latency_ms=verify_elapsed_ms,
            )

        covered_epochs = list(result.metadata.get("covered_epochs", []))
        should_anchor_audit = fallback_count > 0 or proof_size > 12_000 or len(covered_epochs) > 2
        if should_anchor_audit:
            audit_receipt = chain.anchor_query_audit(
                audit_id=f"query-{query.qtype.value}-{index}-{len(chain.history()) + 1}",
                query_type=query.qtype.value,
                proof_bytes=proof_size,
                fallback_count=fallback_count,
                covered_epochs=covered_epochs,
                result_count=len(result.records),
            )
            query_audit_anchor_ops += 1
            anchor_submit_latencies_ms.append(audit_receipt.commitment.submit_latency_ms)
            anchor_inclusion_latencies_ms.append(audit_receipt.commitment.inclusion_latency_ms)
            anchor_finality_latencies_ms.append(audit_receipt.commitment.finality_latency_ms)
            anchor_gas_used.append(audit_receipt.commitment.gas_used)
            anchor_calldata_bytes.append(audit_receipt.commitment.calldata_bytes)

    return {
        "query_latencies_ms": query_latencies_ms,
        "query_cpu_ms": query_cpu_ms,
        "proof_sizes": proof_sizes,
        "proof_cpu_ms": proof_cpu_ms,
        "result_sizes": result_sizes,
        "fallback_uses": fallback_uses,
        "structure_accesses": structure_accesses,
        "verify_ms_total": verify_ms_total,
        "query_type_counts": query_type_counts,
        "query_audit_anchor_ops": query_audit_anchor_ops,
        "anchor_submit_latencies_ms": anchor_submit_latencies_ms,
        "anchor_inclusion_latencies_ms": anchor_inclusion_latencies_ms,
        "anchor_finality_latencies_ms": anchor_finality_latencies_ms,
        "anchor_gas_used": anchor_gas_used,
        "anchor_calldata_bytes": anchor_calldata_bytes,
    }


def _run_stream_cycle_benchmark(
    *,
    strategy: str,
    chain_profile: str,
    progress_callback: Callable[[str], None] | None = None,
    fixture: StreamCycleFixture | None = None,
    epochs: int | None = None,
) -> BenchmarkSummary:
    spec = _build_workload("stream_cycle_heavy", epochs=epochs)
    if fixture is not None and fixture.epochs != spec.epochs:
        raise ValueError(f"stream fixture epochs={fixture.epochs} does not match requested epochs={spec.epochs}")
    fixture = fixture or build_stream_cycle_fixture(epochs=spec.epochs)
    system = build_demo_system()
    chain = BlockchainAnchorSimulator(chain_profile=chain_profile)
    verifier = QueryResultVerifier(system.query_engine.global_root_index)
    blocks_per_epoch = fixture.blocks_per_epoch
    block_size = fixture.block_size
    queries_per_block = fixture.queries_per_block
    query_log_stride = 50
    total_blocks = len(fixture.block_records)
    queries_per_logical_epoch = blocks_per_epoch * queries_per_block
    fixed_structure = None if strategy == "adaptive" else StructureType(strategy)
    hotspot_schedule = fixture.hotspot_schedule

    block_progress: List[Dict[str, float]] = []
    epoch_storage_rows: List[Dict[str, float]] = []
    epoch_build_rows: List[Dict[str, float]] = []
    proof_rows: List[Dict[str, float]] = []
    hotspot_prediction_rows: List[Dict[str, object]] = []

    ingest_latencies_ms: List[float] = []
    epoch_build_ms: List[float] = []
    epoch_build_cpu_ms: List[float] = []
    query_latencies_ms: List[float] = []
    query_cpu_ms: List[float] = []
    proof_sizes: List[int] = []
    proof_cpu_ms: List[float] = []
    result_sizes: List[int] = []
    anchor_submit_latencies_ms: List[float] = []
    anchor_inclusion_latencies_ms: List[float] = []
    anchor_finality_latencies_ms: List[float] = []
    anchor_gas_used: List[int] = []
    anchor_calldata_bytes: List[int] = []
    query_type_counts: Dict[str, int] = {}
    chosen_structures: Dict[int, str] = {}
    sealed_block_records: List[List[DataRecord]] = []
    sealed_block_ids: List[int] = []
    structure_by_block_epoch: Dict[int, StructureType] = {}
    actual_hotspot_by_logical_epoch = {
        logical_epoch_id: _dominant_query_type_name_from_patterns(
            [
                pattern
                for plan in fixture.query_plans[
                    (logical_epoch_id - 1) * blocks_per_epoch : logical_epoch_id * blocks_per_epoch
                ]
                for pattern in plan
            ]
        )
        or _query_type_name_from_stream_pattern(hotspot_schedule[logical_epoch_id - 1])
        for logical_epoch_id in range(1, fixture.epochs + 1)
    }

    fallback_uses = 0
    structure_accesses = 0
    hotspot_prediction_matches = 0
    hotspot_prediction_evaluated = 0
    query_audit_anchor_ops = 0
    verify_ms_total = 0.0
    total_query_count = 0
    benchmark_wall_started = time.perf_counter()
    benchmark_cpu_started = time.process_time()
    current_logical_epoch_id = 0
    current_logical_structure = spec.bootstrap_structure
    current_hotspot_pattern = ""
    current_block_id = 0
    current_query_slot = 0
    _emit_progress(
        f"stream_cycle_heavy start strategy={strategy} chain={chain_profile} epochs={fixture.epochs} "
        f"blocks_per_epoch={blocks_per_epoch} block_size={block_size} queries_per_block={queries_per_block} "
        f"total_blocks={total_blocks} total_records={total_blocks * block_size} fixture_id={fixture.fixture_id}",
        progress_callback=progress_callback,
    )

    try:
        for block_id in range(1, total_blocks + 1):
            current_block_id = block_id
            current_query_slot = 0
            logical_epoch_id = ((block_id - 1) // blocks_per_epoch) + 1
            if logical_epoch_id != current_logical_epoch_id:
                current_logical_epoch_id = logical_epoch_id
                dominant_query = hotspot_schedule[logical_epoch_id - 1]
                current_hotspot_pattern = dominant_query
                recommendation = None
                if fixed_structure is not None:
                    current_logical_structure = fixed_structure
                elif logical_epoch_id == 1:
                    current_logical_structure = spec.bootstrap_structure
                else:
                    recommendation = system.recommend_next_epoch(recent_window=queries_per_logical_epoch)
                    current_logical_structure = recommendation.main_structure
                chosen_structures[logical_epoch_id] = current_logical_structure.value
                actual_hotspot = actual_hotspot_by_logical_epoch.get(logical_epoch_id, "")
                predicted_hotspot = (
                    recommendation.winning_query_type.value
                    if recommendation is not None and recommendation.winning_query_type is not None
                    else ""
                )
                prediction_available = bool(predicted_hotspot)
                prediction_match = prediction_available and predicted_hotspot == actual_hotspot
                if prediction_available:
                    hotspot_prediction_evaluated += 1
                    if prediction_match:
                        hotspot_prediction_matches += 1
                hotspot_prediction_rows.append(
                    {
                        "logical_epoch": float(logical_epoch_id),
                        "actual_hotspot": actual_hotspot,
                        "predicted_hotspot": predicted_hotspot,
                        "match": prediction_match,
                        "prediction_available": prediction_available,
                        "strategy": strategy,
                    }
                )
                _emit_progress(
                    f"logical_epoch={logical_epoch_id}/{fixture.epochs} main_structure={current_logical_structure.value} "
                    f"dominant_query={dominant_query} predicted_hotspot={predicted_hotspot or 'n/a'} "
                    f"actual_hotspot={actual_hotspot or 'n/a'}",
                    progress_callback=progress_callback,
                )

            block_records = fixture.block_records[block_id - 1]
            ingest_started = time.perf_counter()
            decision = system.ingest_epoch(
                epoch_id=block_id,
                records=block_records,
                main_structure=current_logical_structure,
                recent_window=queries_per_logical_epoch,
            )
            ingest_latencies_ms.append((time.perf_counter() - ingest_started) * 1000.0)

            sealed_block_records.append(block_records)
            sealed_block_ids.append(block_id)
            structure_by_block_epoch[block_id] = current_logical_structure

            manifest = system.query_engine.bridge.get_epoch(block_id)
            if manifest is None:
                raise RuntimeError(f"missing manifest for block {block_id}")
            storage = system.query_engine.get_epoch_storage(block_id)
            if storage is None:
                raise RuntimeError(f"missing epoch storage for block {block_id}")

            main_storage_bytes = _estimate_object_size_bytes(storage.main_structure)
            fallback_storage_bytes = _estimate_object_size_bytes(storage.fallback_structure)
            total_storage_bytes = main_storage_bytes + fallback_storage_bytes
            build_ms = float(manifest.metadata.get("epoch_build_ms", 0.0))
            build_cpu = float(manifest.metadata.get("epoch_build_cpu_ms", 0.0))
            epoch_build_ms.append(build_ms)
            epoch_build_cpu_ms.append(build_cpu)
            epoch_storage_rows.append(
                {
                    "epoch": float(block_id),
                    "logical_epoch": float(logical_epoch_id),
                    "main_storage_bytes": float(main_storage_bytes),
                    "fallback_storage_bytes": float(fallback_storage_bytes),
                    "total_storage_bytes": float(total_storage_bytes),
                }
            )
            epoch_build_rows.append(
                {
                    "epoch": float(block_id),
                    "logical_epoch": float(logical_epoch_id),
                    "epoch_build_ms": build_ms,
                    "epoch_build_cpu_ms": build_cpu,
                    "main_build_ms": float(manifest.metadata.get("main_build_ms", 0.0)),
                    "fallback_build_ms": float(manifest.metadata.get("fallback_build_ms", 0.0)),
                }
            )

            epoch_anchor = chain.anchor_epoch_manifest(
                manifest,
                system.query_engine.global_root_index.root_hash(),
                payload_bytes_hint=max(128, total_storage_bytes // 256),
                activity_score=1.0 + logical_epoch_id * 0.35,
            )
            anchor_submit_latencies_ms.append(epoch_anchor.commitment.submit_latency_ms)
            anchor_inclusion_latencies_ms.append(epoch_anchor.commitment.inclusion_latency_ms)
            anchor_finality_latencies_ms.append(epoch_anchor.commitment.finality_latency_ms)
            anchor_gas_used.append(epoch_anchor.commitment.gas_used)
            anchor_calldata_bytes.append(epoch_anchor.commitment.calldata_bytes)

            global_anchor = chain.anchor_global_root(
                system.query_engine.global_root_index.root_hash(),
                list(sealed_block_ids),
                payload_bytes_hint=max(96, total_storage_bytes // 512 + len(sealed_block_ids) * 8),
                activity_score=1.2 + logical_epoch_id * 0.4,
            )
            anchor_submit_latencies_ms.append(global_anchor.commitment.submit_latency_ms)
            anchor_inclusion_latencies_ms.append(global_anchor.commitment.inclusion_latency_ms)
            anchor_finality_latencies_ms.append(global_anchor.commitment.finality_latency_ms)
            anchor_gas_used.append(global_anchor.commitment.gas_used)
            anchor_calldata_bytes.append(global_anchor.commitment.calldata_bytes)
            _emit_progress(
                f"sealed block={block_id}/{total_blocks} logical_epoch={logical_epoch_id}/{fixture.epochs} "
                f"strategy={decision.chosen_main_structure.value} records={manifest.record_count} "
                f"main_root={manifest.main_root[:12]} fallback_root={manifest.fallback_root[:12]} "
                f"main_storage_bytes={main_storage_bytes:.0f} fallback_storage_bytes={fallback_storage_bytes:.0f} "
                f"build_ms={build_ms:.1f} total_queries={total_query_count}",
                progress_callback=progress_callback,
            )

            query_plan = fixture.query_plans[block_id - 1]
            for query_slot, pattern in enumerate(query_plan):
                current_query_slot = query_slot + 1
                query = _build_stream_query(
                    pattern,
                    sealed_block_records,
                    sealed_block_ids,
                    total_query_count + query_slot,
                    hotspot_pattern=current_hotspot_pattern,
                    structure_by_epoch=structure_by_block_epoch,
                )
                query = _limit_query_epoch_scope(
                    query,
                    epoch_ids=sealed_block_ids,
                    anchor_epoch_id=block_id,
                )
                query_started = time.perf_counter()
                query_cpu_started = time.process_time()
                result = system.execute_query(query)
                query_elapsed_ms = (time.perf_counter() - query_started) * 1000.0
                query_cpu_elapsed_ms = (time.process_time() - query_cpu_started) * 1000.0
                proof_size, proof_cpu_elapsed_ms = _proof_size_and_cpu_ms(result)
                verify_started = time.perf_counter()
                report = verifier.verify(result)
                verify_elapsed_ms = (time.perf_counter() - verify_started) * 1000.0
                if not report.ok:
                    raise RuntimeError(f"verification failed for stream query type {query.qtype.value}")

                query_latencies_ms.append(query_elapsed_ms)
                query_cpu_ms.append(query_cpu_elapsed_ms)
                proof_sizes.append(proof_size)
                proof_cpu_ms.append(proof_cpu_elapsed_ms)
                result_sizes.append(len(result.records))
                verify_ms_total += verify_elapsed_ms
                total_query_count += 1
                fallback_count = int(result.metadata.get("fallback_count", 0))
                fallback_uses += fallback_count
                structure_accesses += _structure_access_count(result.metadata)
                query_type_counts[query.qtype.value] = query_type_counts.get(query.qtype.value, 0) + 1
                if _should_log_query_execution(
                    query_index=total_query_count,
                    slot_index=query_slot + 1,
                    fallback_count=fallback_count,
                    result_count=len(result.records),
                    aggregate_value=result.aggregate_value,
                    mode="stream",
                ):
                    _log_query_summary(
                        context=(
                            f"stream_query block={block_id} logical_epoch={logical_epoch_id} "
                            f"slot={query_slot + 1} total_query={total_query_count} pattern={pattern}"
                        ),
                        query=query,
                        result=result,
                        query_latency_ms=query_elapsed_ms,
                        verify_latency_ms=verify_elapsed_ms,
                    )

                covered_epochs = list(result.metadata.get("covered_epochs", []))
                if fallback_count > 0 or proof_size > 12_000 or len(covered_epochs) > 2:
                    audit_receipt = chain.anchor_query_audit(
                        audit_id=f"stream-{query.qtype.value}-{block_id}-{total_query_count}-{len(chain.history()) + 1}",
                        query_type=query.qtype.value,
                        proof_bytes=proof_size,
                        fallback_count=fallback_count,
                        covered_epochs=covered_epochs,
                        result_count=len(result.records),
                    )
                    query_audit_anchor_ops += 1
                    anchor_submit_latencies_ms.append(audit_receipt.commitment.submit_latency_ms)
                    anchor_inclusion_latencies_ms.append(audit_receipt.commitment.inclusion_latency_ms)
                    anchor_finality_latencies_ms.append(audit_receipt.commitment.finality_latency_ms)
                    anchor_gas_used.append(audit_receipt.commitment.gas_used)
                    anchor_calldata_bytes.append(audit_receipt.commitment.calldata_bytes)

                proof_rows.append(
                    {
                        "query_index": float(total_query_count),
                        "block": float(block_id),
                        "logical_epoch": float(logical_epoch_id),
                        "proof_bytes": float(proof_size),
                        "proof_cpu_ms": proof_cpu_elapsed_ms,
                        "query_cpu_ms": query_cpu_elapsed_ms,
                    }
                )
                if (query_slot + 1) % query_log_stride == 0 or (query_slot + 1) == queries_per_block:
                    elapsed_s = (time.perf_counter() - benchmark_wall_started)
                    remaining_blocks = max(0, total_blocks - block_id)
                    remaining_queries_in_block = queries_per_block - (query_slot + 1)
                    estimated_queries_left = remaining_blocks * queries_per_block + remaining_queries_in_block
                    completed_queries = max(1, total_query_count)
                    eta_seconds = (elapsed_s / completed_queries) * estimated_queries_left
                    _emit_progress(
                        f"block={block_id}/{total_blocks} logical_epoch={logical_epoch_id}/{fixture.epochs} "
                        f"block_queries={query_slot + 1}/{queries_per_block} total_queries={total_query_count} "
                        f"mem_mb={_memory_usage_mb():.1f} eta_min={eta_seconds / 60.0:.1f}",
                        progress_callback=progress_callback,
                    )

            elapsed_wall_ms = (time.perf_counter() - benchmark_wall_started) * 1000.0
            elapsed_cpu_ms = (time.process_time() - benchmark_cpu_started) * 1000.0
            block_progress.append(
                {
                    "block": float(block_id),
                    "logical_epoch": float(logical_epoch_id),
                    "elapsed_wall_ms": elapsed_wall_ms,
                    "elapsed_cpu_ms": elapsed_cpu_ms,
                    "executed_queries": float(total_query_count),
                }
            )
            if block_id % 5 == 0 or block_id == total_blocks:
                elapsed_s = (time.perf_counter() - benchmark_wall_started)
                remaining_blocks = max(0, total_blocks - block_id)
                eta_seconds = (elapsed_s / max(1, block_id)) * remaining_blocks
                _emit_progress(
                    f"progress block={block_id}/{total_blocks} sealed_blocks={len(sealed_block_records)} "
                    f"queries={total_query_count} elapsed_s={elapsed_s:.1f} "
                    f"mem_mb={_memory_usage_mb():.1f} eta_min={eta_seconds / 60.0:.1f}",
                    progress_callback=progress_callback,
                )
    except MemoryError:
        BENCHMARK_LOGGER.exception(
            "memory overflow during stream_cycle_heavy benchmark "
            "strategy=%s chain=%s logical_epoch=%s/%s block=%s/%s block_query=%s/%s total_queries=%s mem_mb=%.1f",
            strategy,
            chain_profile,
            current_logical_epoch_id,
            fixture.epochs,
            current_block_id,
            total_blocks,
            current_query_slot,
            queries_per_block,
            total_query_count,
            _memory_usage_mb(),
        )
        raise

    final_main_storage_bytes = epoch_storage_rows[-1]["main_storage_bytes"] if epoch_storage_rows else 0.0
    final_fallback_storage_bytes = epoch_storage_rows[-1]["fallback_storage_bytes"] if epoch_storage_rows else 0.0
    final_storage_bytes = epoch_storage_rows[-1]["total_storage_bytes"] if epoch_storage_rows else 0.0
    cpu_time_total_ms = (time.process_time() - benchmark_cpu_started) * 1000.0
    _emit_progress(
        f"stream_cycle_heavy done strategy={strategy} chain={chain_profile} queries={total_query_count} "
        f"cpu_time_ms={cpu_time_total_ms:.1f} avg_query_ms={statistics.fmean(query_latencies_ms) if query_latencies_ms else 0.0:.3f}",
        progress_callback=progress_callback,
    )

    return BenchmarkSummary(
        strategy=strategy,
        workload=spec.name,
        chain_profile=chain_profile,
        block_count=total_blocks,
        epochs=fixture.epochs,
        total_records=total_blocks * block_size,
        total_queries=total_query_count,
        ingest_ms_total=sum(ingest_latencies_ms),
        query_ms_total=sum(query_latencies_ms),
        verify_ms_total=verify_ms_total,
        cpu_time_total_ms=cpu_time_total_ms,
        query_cpu_ms_total=sum(query_cpu_ms),
        build_cpu_ms_total=sum(epoch_build_cpu_ms),
        proof_cpu_ms_total=sum(proof_cpu_ms),
        avg_ingest_ms_per_epoch=statistics.fmean(ingest_latencies_ms) if ingest_latencies_ms else 0.0,
        avg_build_ms_per_epoch=statistics.fmean(epoch_build_ms) if epoch_build_ms else 0.0,
        avg_query_ms=statistics.fmean(query_latencies_ms) if query_latencies_ms else 0.0,
        p95_query_ms=_percentile(query_latencies_ms, 0.95),
        avg_proof_bytes=statistics.fmean(proof_sizes) if proof_sizes else 0.0,
        avg_result_count=statistics.fmean(result_sizes) if result_sizes else 0.0,
        avg_epoch_storage_bytes=statistics.fmean(row["total_storage_bytes"] for row in epoch_storage_rows) if epoch_storage_rows else 0.0,
        final_main_storage_bytes=final_main_storage_bytes,
        final_fallback_storage_bytes=final_fallback_storage_bytes,
        final_storage_bytes=final_storage_bytes,
        fallback_uses=fallback_uses,
        structure_accesses=structure_accesses,
        fallback_access_rate_percent=_fallback_access_rate_percent(fallback_uses, structure_accesses),
        hotspot_prediction_matches=hotspot_prediction_matches,
        hotspot_prediction_evaluated=hotspot_prediction_evaluated,
        hotspot_prediction_accuracy_percent=_hotspot_accuracy_percent(
            hotspot_prediction_matches,
            hotspot_prediction_evaluated,
        ),
        total_anchor_ops=len(chain.history()),
        avg_anchor_submit_ms=statistics.fmean(anchor_submit_latencies_ms) if anchor_submit_latencies_ms else 0.0,
        avg_anchor_inclusion_ms=statistics.fmean(anchor_inclusion_latencies_ms) if anchor_inclusion_latencies_ms else 0.0,
        avg_anchor_finality_ms=statistics.fmean(anchor_finality_latencies_ms) if anchor_finality_latencies_ms else 0.0,
        avg_anchor_gas=statistics.fmean(anchor_gas_used) if anchor_gas_used else 0.0,
        avg_anchor_calldata_bytes=statistics.fmean(anchor_calldata_bytes) if anchor_calldata_bytes else 0.0,
        chain_head_block=chain.chain_state().head_block,
        finalized_block=chain.chain_state().finalized_block,
        query_audit_anchor_ops=query_audit_anchor_ops,
        chosen_structures=chosen_structures,
        query_type_counts=query_type_counts,
        query_progress_series=_json_cell(block_progress),
        cpu_time_series=_json_cell(block_progress),
        storage_growth_series=_json_cell(epoch_storage_rows),
        build_time_series=_json_cell(epoch_build_rows),
        proof_overhead_series=_json_cell(proof_rows),
        hotspot_prediction_series=_json_cell(hotspot_prediction_rows),
        verification_ok=True,
    )


def run_benchmark(
    *,
    workload: str = "mixed",
    strategy: str = "adaptive",
    chain_profile: str = "local",
    epochs: int | None = None,
    progress_callback: Callable[[str], None] | None = None,
    stream_fixture: StreamCycleFixture | None = None,
) -> BenchmarkSummary:
    if workload == "stream_cycle_heavy":
        return _run_stream_cycle_benchmark(
            strategy=strategy,
            chain_profile=chain_profile,
            progress_callback=progress_callback,
            fixture=stream_fixture,
            epochs=epochs,
        )

    spec = _build_workload(workload, epochs=epochs)
    batches = _build_batches(spec)
    system = build_demo_system()
    chain = BlockchainAnchorSimulator(chain_profile=chain_profile)

    ingest_latencies_ms: List[float] = []
    query_latencies_ms: List[float] = []
    proof_sizes: List[int] = []
    proof_cpu_ms: List[float] = []
    result_sizes: List[int] = []
    anchor_submit_latencies_ms: List[float] = []
    anchor_inclusion_latencies_ms: List[float] = []
    anchor_finality_latencies_ms: List[float] = []
    anchor_gas_used: List[int] = []
    anchor_calldata_bytes: List[int] = []
    query_type_counts: Dict[str, int] = {}
    query_cpu_ms: List[float] = []
    epoch_build_ms: List[float] = []
    epoch_build_cpu_ms: List[float] = []
    epoch_storage_bytes: List[float] = []
    query_progress_rows: List[Dict[str, float]] = []
    epoch_storage_rows: List[Dict[str, float]] = []
    epoch_build_rows: List[Dict[str, float]] = []
    proof_rows: List[Dict[str, float]] = []
    hotspot_prediction_rows: List[Dict[str, object]] = []
    fallback_uses = 0
    structure_accesses = 0
    hotspot_prediction_matches = 0
    hotspot_prediction_evaluated = 0
    query_audit_anchor_ops = 0
    chosen_structures: Dict[int, str] = {}
    verify_ms_total = 0.0
    total_query_count = 0
    final_main_storage_bytes = 0.0
    final_fallback_storage_bytes = 0.0
    benchmark_wall_started = time.perf_counter()
    benchmark_cpu_started = time.process_time()
    _emit_progress(
        f"benchmark start workload={workload} strategy={strategy} chain={chain_profile} epochs={spec.epochs}",
        progress_callback=progress_callback,
    )

    fixed_structure = None
    if strategy != "adaptive":
        fixed_structure = StructureType(strategy)

    for index, batch in enumerate(batches):
        actual_hotspot = _dominant_query_type_name(spec.query_rounds[index])
        started = time.perf_counter()
        decisions = system.inject_metadata(
            batch,
            seal_size=spec.seal_size,
            main_structure=spec.bootstrap_structure if index == 0 and fixed_structure is None else fixed_structure,
            recent_window=len(spec.query_rounds[max(index - 1, 0)]),
        )
        ingest_latencies_ms.append((time.perf_counter() - started) * 1000.0)
        for decision in decisions:
            chosen_structures[decision.epoch_id] = decision.chosen_main_structure.value
            predicted_hotspot = (
                decision.recommendation.winning_query_type.value
                if decision.recommendation is not None and decision.recommendation.winning_query_type is not None
                else ""
            )
            prediction_available = bool(predicted_hotspot)
            prediction_match = prediction_available and predicted_hotspot == actual_hotspot
            if prediction_available:
                hotspot_prediction_evaluated += 1
                if prediction_match:
                    hotspot_prediction_matches += 1
            hotspot_prediction_rows.append(
                {
                    "epoch": float(decision.epoch_id),
                    "actual_hotspot": actual_hotspot,
                    "predicted_hotspot": predicted_hotspot,
                    "match": prediction_match,
                    "prediction_available": prediction_available,
                    "strategy": strategy,
                }
            )
            manifest = system.query_engine.bridge.get_epoch(decision.epoch_id)
            if manifest is None:
                raise RuntimeError(f"missing manifest for epoch {decision.epoch_id}")
            storage = system.query_engine.get_epoch_storage(decision.epoch_id)
            if storage is not None:
                main_storage_bytes = float(_estimate_object_size_bytes(storage.main_structure))
                fallback_storage_bytes = float(_estimate_object_size_bytes(storage.fallback_structure))
                total_storage_bytes = main_storage_bytes + fallback_storage_bytes
                epoch_storage_bytes.append(total_storage_bytes)
                final_main_storage_bytes = main_storage_bytes
                final_fallback_storage_bytes = fallback_storage_bytes
                epoch_storage_rows.append(
                    {
                        "epoch": float(decision.epoch_id),
                        "main_storage_bytes": main_storage_bytes,
                        "fallback_storage_bytes": fallback_storage_bytes,
                        "total_storage_bytes": total_storage_bytes,
                    }
                )
            epoch_build_ms.append(float(manifest.metadata.get("epoch_build_ms", 0.0)))
            epoch_build_cpu_ms.append(float(manifest.metadata.get("epoch_build_cpu_ms", 0.0)))
            epoch_build_rows.append(
                {
                    "epoch": float(decision.epoch_id),
                    "epoch_build_ms": float(manifest.metadata.get("epoch_build_ms", 0.0)),
                    "epoch_build_cpu_ms": float(manifest.metadata.get("epoch_build_cpu_ms", 0.0)),
                    "main_build_ms": float(manifest.metadata.get("main_build_ms", 0.0)),
                    "fallback_build_ms": float(manifest.metadata.get("fallback_build_ms", 0.0)),
                }
            )
            epoch_anchor = chain.anchor_epoch_manifest(
                manifest,
                system.query_engine.global_root_index.root_hash(),
                payload_bytes_hint=max(48, manifest.record_count * 3 + len(manifest.main_root) // 2),
                activity_score=1.0 + index * 0.2,
            )
            anchor_submit_latencies_ms.append(epoch_anchor.commitment.submit_latency_ms)
            anchor_inclusion_latencies_ms.append(epoch_anchor.commitment.inclusion_latency_ms)
            anchor_finality_latencies_ms.append(epoch_anchor.commitment.finality_latency_ms)
            anchor_gas_used.append(epoch_anchor.commitment.gas_used)
            anchor_calldata_bytes.append(epoch_anchor.commitment.calldata_bytes)
            _emit_progress(
                f"sealed epoch={decision.epoch_id}/{spec.epochs} strategy={decision.chosen_main_structure.value} "
                f"records={manifest.record_count} epoch_build_ms={float(manifest.metadata.get('epoch_build_ms', 0.0)):.1f}",
                progress_callback=progress_callback,
            )

        global_anchor = chain.anchor_global_root(
            system.query_engine.global_root_index.root_hash(),
            sorted(chosen_structures),
            payload_bytes_hint=len(chosen_structures) * 32 + sum(manifest.record_count for manifest in [system.query_engine.bridge.get_epoch(epoch_id) for epoch_id in sorted(chosen_structures)] if manifest is not None) // 4,
            activity_score=1.0 + len(chosen_structures) * 0.25,
        )
        anchor_submit_latencies_ms.append(global_anchor.commitment.submit_latency_ms)
        anchor_inclusion_latencies_ms.append(global_anchor.commitment.inclusion_latency_ms)
        anchor_finality_latencies_ms.append(global_anchor.commitment.finality_latency_ms)
        anchor_gas_used.append(global_anchor.commitment.gas_used)
        anchor_calldata_bytes.append(global_anchor.commitment.calldata_bytes)

        round_queries = _scope_hotspot_queries_to_compatible_epochs(
            spec.query_rounds[index],
            actual_hotspot=actual_hotspot,
            chosen_structures=chosen_structures,
            current_epoch_id=index + 1,
            rng=_seeded_rng("hotspot_scope", workload, strategy, index + 1),
        )
        round_metrics = _run_queries(system, round_queries, chain)
        for offset, (latency_ms, cpu_ms, proof_size, proof_cpu_elapsed_ms) in enumerate(
            zip(
                round_metrics["query_latencies_ms"],
                round_metrics["query_cpu_ms"],
                round_metrics["proof_sizes"],
                round_metrics["proof_cpu_ms"],
            ),
            start=1,
        ):
            total_query_count += 1
            elapsed_wall_ms = (time.perf_counter() - benchmark_wall_started) * 1000.0
            elapsed_cpu_ms = (time.process_time() - benchmark_cpu_started) * 1000.0
            query_progress_rows.append(
                {
                    "query_index": float(total_query_count),
                    "epoch": float(index + 1),
                    "elapsed_wall_ms": elapsed_wall_ms,
                    "elapsed_cpu_ms": elapsed_cpu_ms,
                    "executed_queries": float(total_query_count),
                    "query_latency_ms": float(latency_ms),
                }
            )
            proof_rows.append(
                {
                    "query_index": float(total_query_count),
                    "epoch": float(index + 1),
                    "proof_bytes": float(proof_size),
                    "proof_cpu_ms": float(proof_cpu_elapsed_ms),
                    "query_cpu_ms": float(cpu_ms),
                }
            )
        query_latencies_ms.extend(round_metrics["query_latencies_ms"])
        query_cpu_ms.extend(round_metrics["query_cpu_ms"])
        proof_cpu_ms.extend(round_metrics["proof_cpu_ms"])
        proof_sizes.extend(round_metrics["proof_sizes"])
        result_sizes.extend(round_metrics["result_sizes"])
        fallback_uses += int(round_metrics["fallback_uses"])
        structure_accesses += int(round_metrics["structure_accesses"])
        query_audit_anchor_ops += int(round_metrics["query_audit_anchor_ops"])
        verify_ms_total += float(round_metrics["verify_ms_total"])
        anchor_submit_latencies_ms.extend(round_metrics["anchor_submit_latencies_ms"])
        anchor_inclusion_latencies_ms.extend(round_metrics["anchor_inclusion_latencies_ms"])
        anchor_finality_latencies_ms.extend(round_metrics["anchor_finality_latencies_ms"])
        anchor_gas_used.extend(round_metrics["anchor_gas_used"])
        anchor_calldata_bytes.extend(round_metrics["anchor_calldata_bytes"])
        for key, value in round_metrics["query_type_counts"].items():
            query_type_counts[key] = query_type_counts.get(key, 0) + int(value)
        _emit_progress(
            f"query round epoch={index + 1}/{spec.epochs} queries={total_query_count} "
            f"elapsed_s={(time.perf_counter() - benchmark_wall_started):.1f}",
            progress_callback=progress_callback,
        )

    cpu_time_total_ms = (time.process_time() - benchmark_cpu_started) * 1000.0
    _emit_progress(
        f"benchmark done workload={workload} strategy={strategy} chain={chain_profile} "
        f"queries={total_query_count} cpu_time_ms={cpu_time_total_ms:.1f} "
        f"avg_query_ms={statistics.fmean(query_latencies_ms) if query_latencies_ms else 0.0:.3f}",
        progress_callback=progress_callback,
    )
    return BenchmarkSummary(
        strategy=strategy,
        workload=spec.name,
        chain_profile=chain_profile,
        block_count=spec.epochs,
        epochs=spec.epochs,
        total_records=spec.epochs * spec.records_per_epoch,
        total_queries=total_query_count,
        ingest_ms_total=sum(ingest_latencies_ms),
        query_ms_total=sum(query_latencies_ms),
        verify_ms_total=verify_ms_total,
        cpu_time_total_ms=cpu_time_total_ms,
        query_cpu_ms_total=sum(query_cpu_ms),
        build_cpu_ms_total=sum(epoch_build_cpu_ms),
        proof_cpu_ms_total=sum(proof_cpu_ms),
        avg_ingest_ms_per_epoch=statistics.fmean(ingest_latencies_ms) if ingest_latencies_ms else 0.0,
        avg_build_ms_per_epoch=statistics.fmean(epoch_build_ms) if epoch_build_ms else 0.0,
        avg_query_ms=statistics.fmean(query_latencies_ms) if query_latencies_ms else 0.0,
        p95_query_ms=_percentile(query_latencies_ms, 0.95),
        avg_proof_bytes=statistics.fmean(proof_sizes) if proof_sizes else 0.0,
        avg_result_count=statistics.fmean(result_sizes) if result_sizes else 0.0,
        avg_epoch_storage_bytes=statistics.fmean(epoch_storage_bytes) if epoch_storage_bytes else 0.0,
        final_main_storage_bytes=final_main_storage_bytes,
        final_fallback_storage_bytes=final_fallback_storage_bytes,
        final_storage_bytes=epoch_storage_bytes[-1] if epoch_storage_bytes else 0.0,
        fallback_uses=fallback_uses,
        structure_accesses=structure_accesses,
        fallback_access_rate_percent=_fallback_access_rate_percent(fallback_uses, structure_accesses),
        hotspot_prediction_matches=hotspot_prediction_matches,
        hotspot_prediction_evaluated=hotspot_prediction_evaluated,
        hotspot_prediction_accuracy_percent=_hotspot_accuracy_percent(
            hotspot_prediction_matches,
            hotspot_prediction_evaluated,
        ),
        total_anchor_ops=len(chain.history()),
        avg_anchor_submit_ms=statistics.fmean(anchor_submit_latencies_ms) if anchor_submit_latencies_ms else 0.0,
        avg_anchor_inclusion_ms=statistics.fmean(anchor_inclusion_latencies_ms) if anchor_inclusion_latencies_ms else 0.0,
        avg_anchor_finality_ms=statistics.fmean(anchor_finality_latencies_ms) if anchor_finality_latencies_ms else 0.0,
        avg_anchor_gas=statistics.fmean(anchor_gas_used) if anchor_gas_used else 0.0,
        avg_anchor_calldata_bytes=statistics.fmean(anchor_calldata_bytes) if anchor_calldata_bytes else 0.0,
        chain_head_block=chain.chain_state().head_block,
        finalized_block=chain.chain_state().finalized_block,
        query_audit_anchor_ops=query_audit_anchor_ops,
        chosen_structures=chosen_structures,
        query_type_counts=query_type_counts,
        query_progress_series=_json_cell(query_progress_rows),
        cpu_time_series=_json_cell(query_progress_rows),
        storage_growth_series=_json_cell(epoch_storage_rows),
        build_time_series=_json_cell(epoch_build_rows),
        proof_overhead_series=_json_cell(proof_rows),
        hotspot_prediction_series=_json_cell(hotspot_prediction_rows),
        verification_ok=True,
    )


def run_strategy_suite(
    *,
    workload: str = "mixed",
    chain_profile: str = "local",
    epochs: int | None = None,
) -> List[BenchmarkSummary]:
    strategies = [
        "adaptive",
        StructureType.MERKLE_BPLUS.value,
        StructureType.MERKLE_TRIE.value,
        StructureType.FENWICK_TREE.value,
        StructureType.AUTH_SET.value,
    ]
    stream_fixture = (
        build_stream_cycle_fixture(epochs=_resolve_epoch_count(epochs, STREAM_CYCLE_HEAVY_EPOCHS))
        if workload == "stream_cycle_heavy"
        else None
    )
    return [
        run_benchmark(
            workload=workload,
            strategy=strategy,
            chain_profile=chain_profile,
            epochs=epochs,
            stream_fixture=stream_fixture,
        )
        for strategy in strategies
    ]


def aggregate_benchmark_runs(summaries: Sequence[BenchmarkSummary]) -> BenchmarkAggregateSummary:
    if not summaries:
        raise ValueError("summaries must not be empty")
    strategy = summaries[0].strategy
    workload = summaries[0].workload
    chain_profile = summaries[0].chain_profile
    return BenchmarkAggregateSummary(
        strategy=strategy,
        workload=workload,
        chain_profile=chain_profile,
        repeats=len(summaries),
        avg_query_ms_mean=statistics.fmean(item.avg_query_ms for item in summaries),
        avg_query_ms_std=statistics.pstdev(item.avg_query_ms for item in summaries) if len(summaries) > 1 else 0.0,
        p95_query_ms_mean=statistics.fmean(item.p95_query_ms for item in summaries),
        avg_ingest_ms_per_epoch_mean=statistics.fmean(item.avg_ingest_ms_per_epoch for item in summaries),
        avg_build_ms_per_epoch_mean=statistics.fmean(item.avg_build_ms_per_epoch for item in summaries),
        avg_proof_bytes_mean=statistics.fmean(item.avg_proof_bytes for item in summaries),
        avg_epoch_storage_bytes_mean=statistics.fmean(item.avg_epoch_storage_bytes for item in summaries),
        fallback_access_rate_percent_mean=statistics.fmean(item.fallback_access_rate_percent for item in summaries),
        structure_accesses_mean=statistics.fmean(item.structure_accesses for item in summaries),
        hotspot_prediction_evaluated_mean=statistics.fmean(item.hotspot_prediction_evaluated for item in summaries),
        hotspot_prediction_accuracy_percent_mean=statistics.fmean(
            item.hotspot_prediction_accuracy_percent for item in summaries
        ),
        cpu_time_total_ms_mean=statistics.fmean(item.cpu_time_total_ms for item in summaries),
        avg_anchor_finality_ms_mean=statistics.fmean(item.avg_anchor_finality_ms for item in summaries),
        avg_anchor_gas_mean=statistics.fmean(item.avg_anchor_gas for item in summaries),
        avg_anchor_calldata_bytes_mean=statistics.fmean(item.avg_anchor_calldata_bytes for item in summaries),
        query_audit_anchor_ops_mean=statistics.fmean(item.query_audit_anchor_ops for item in summaries),
        verification_ok=all(item.verification_ok for item in summaries),
    )


def aggregate_to_text(summary: BenchmarkAggregateSummary) -> str:
    return (
        f"aggregate strategy={summary.strategy} workload={summary.workload} chain={summary.chain_profile} repeats={summary.repeats} "
        f"avg_query_ms_mean={summary.avg_query_ms_mean:.3f} avg_query_ms_std={summary.avg_query_ms_std:.3f} "
        f"p95_query_ms_mean={summary.p95_query_ms_mean:.3f} avg_ingest_ms_mean={summary.avg_ingest_ms_per_epoch_mean:.3f} "
        f"avg_build_ms_mean={summary.avg_build_ms_per_epoch_mean:.3f} avg_proof_bytes_mean={summary.avg_proof_bytes_mean:.1f} "
        f"avg_epoch_storage_bytes_mean={summary.avg_epoch_storage_bytes_mean:.1f} "
        f"fallback_access_rate_percent_mean={summary.fallback_access_rate_percent_mean:.2f} "
        f"structure_accesses_mean={summary.structure_accesses_mean:.1f} "
        f"hotspot_prediction_evaluated_mean={summary.hotspot_prediction_evaluated_mean:.1f} "
        f"hotspot_prediction_accuracy_percent_mean={summary.hotspot_prediction_accuracy_percent_mean:.2f} "
        f"cpu_time_total_ms_mean={summary.cpu_time_total_ms_mean:.1f} "
        f"avg_anchor_finality_ms_mean={summary.avg_anchor_finality_ms_mean:.1f} "
        f"avg_anchor_gas_mean={summary.avg_anchor_gas_mean:.1f} "
        f"avg_anchor_calldata_bytes_mean={summary.avg_anchor_calldata_bytes_mean:.1f} "
        f"query_audit_anchor_ops_mean={summary.query_audit_anchor_ops_mean:.1f} verification_ok={summary.verification_ok}"
    )


def benchmark_to_text(summary: BenchmarkSummary) -> str:
    return (
        f"strategy={summary.strategy} workload={summary.workload} chain={summary.chain_profile} epochs={summary.epochs} "
        f"records={summary.total_records} queries={summary.total_queries} "
        f"avg_ingest_ms={summary.avg_ingest_ms_per_epoch:.3f} avg_build_ms={summary.avg_build_ms_per_epoch:.3f} "
        f"avg_query_ms={summary.avg_query_ms:.3f} p95_query_ms={summary.p95_query_ms:.3f} "
        f"cpu_time_total_ms={summary.cpu_time_total_ms:.1f} avg_proof_bytes={summary.avg_proof_bytes:.1f} "
        f"avg_epoch_storage_bytes={summary.avg_epoch_storage_bytes:.1f} "
        f"fallback_uses={summary.fallback_uses} structure_accesses={summary.structure_accesses} "
        f"fallback_access_rate_percent={summary.fallback_access_rate_percent:.2f} "
        f"hotspot_prediction_accuracy_percent={summary.hotspot_prediction_accuracy_percent:.2f} "
        f"avg_anchor_submit_ms={summary.avg_anchor_submit_ms:.1f} "
        f"avg_anchor_finality_ms={summary.avg_anchor_finality_ms:.1f} avg_anchor_gas={summary.avg_anchor_gas:.1f} "
        f"avg_anchor_calldata_bytes={summary.avg_anchor_calldata_bytes:.1f} query_audit_anchor_ops={summary.query_audit_anchor_ops} "
        f"verification_ok={summary.verification_ok}"
    )


def _summary_row(summary: BenchmarkSummary) -> Dict[str, object]:
    row = asdict(summary)
    row["chosen_structures"] = _json_cell(summary.chosen_structures)
    row["query_type_counts"] = _json_cell(summary.query_type_counts)
    return row


def _aggregate_row(summary: BenchmarkAggregateSummary) -> Dict[str, object]:
    return asdict(summary)


def save_benchmark_results(summaries: Sequence[BenchmarkSummary], *, prefix: str = "benchmark") -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = _timestamp_suffix()
    target = RESULTS_DIR / f"{prefix}_{timestamp}.json"
    payload = [asdict(summary) for summary in summaries]
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def save_benchmark_csv(summaries: Sequence[BenchmarkSummary], *, prefix: str = "benchmark") -> Path:
    if not summaries:
        raise ValueError("summaries must not be empty")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    target = RESULTS_DIR / f"{prefix}_{_timestamp_suffix()}_summary.csv"
    fieldnames = list(_summary_row(summaries[0]).keys())
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(_summary_row(summary))
    return target


def save_aggregate_csv(
    summaries: Sequence[BenchmarkAggregateSummary],
    *,
    prefix: str = "benchmark",
) -> Path:
    if not summaries:
        raise ValueError("summaries must not be empty")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    target = RESULTS_DIR / f"{prefix}_{_timestamp_suffix()}_aggregate.csv"
    fieldnames = list(_aggregate_row(summaries[0]).keys())
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(_aggregate_row(summary))
    return target
