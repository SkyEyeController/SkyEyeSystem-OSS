from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import string
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from skyeye.core.models import DataField, DataRecord, Query, QueryType, StructureType
from skyeye.storage.base import LocalQueryResult
from skyeye.storage.factory import build_local_structure
from skyeye.storage.hashing import merkle_root_hex


RESULTS_DIR = Path("logs") / "no_fallback_latency"
PLOTS_DIR = RESULTS_DIR / "plots"

QUERY_TYPE_CHOICES = {
    "bool": QueryType.BOOL,
    "exact": QueryType.EXACT,
    "excat": QueryType.EXACT,
    "agg": QueryType.AGG_SUM,
    "range": QueryType.RANGE,
    "prefix": QueryType.PREFIX_HASH,
}
DEFAULT_QUERY_TYPES = ["bool", "exact", "agg", "range", "prefix"]

STRUCTURE_CHOICES = {
    "auth_set": StructureType.AUTH_SET,
    "merkle_bplus": StructureType.MERKLE_BPLUS,
    "merkle_trie": StructureType.MERKLE_TRIE,
    "fenwick_tree": StructureType.FENWICK_TREE,
}
DEFAULT_STRUCTURES = ["auth_set", "merkle_bplus", "merkle_trie", "fenwick_tree"]

HASH_ALPHABET = string.ascii_lowercase + string.digits
NAME_ALPHABET = string.ascii_letters


@dataclass(frozen=True)
class NoFallbackLatencyConfig:
    epochs: int = 30
    records_per_epoch: int = 400
    queries_per_epoch: int = 100
    seed: int = 20260430
    query_types: Sequence[str] = tuple(DEFAULT_QUERY_TYPES)
    structures: Sequence[str] = tuple(DEFAULT_STRUCTURES)


def _timestamp_suffix() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _random_string(rng: random.Random, *, min_len: int, max_len: int, alphabet: str) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(min_len, max_len)))


def _make_records(epoch_id: int, records_per_epoch: int, *, seed: int) -> List[DataRecord]:
    records: List[DataRecord] = []
    hot_senders = [
        _random_string(
            random.Random(f"{seed}:sender:{epoch_id}:{index}"),
            min_len=8,
            max_len=32,
            alphabet=NAME_ALPHABET,
        )
        for index in range(12)
    ]
    hot_receivers = [
        _random_string(
            random.Random(f"{seed}:receiver:{epoch_id}:{index}"),
            min_len=8,
            max_len=32,
            alphabet=NAME_ALPHABET,
        )
        for index in range(12)
    ]
    for index in range(records_per_epoch):
        rng = random.Random(f"{seed}:record:{epoch_id}:{index}")
        from_addr = hot_senders[rng.randrange(len(hot_senders))] if index % 5 < 3 else _random_string(
            rng,
            min_len=6,
            max_len=40,
            alphabet=NAME_ALPHABET,
        )
        to_addr = hot_receivers[rng.randrange(len(hot_receivers))] if index % 4 < 2 else _random_string(
            rng,
            min_len=6,
            max_len=40,
            alphabet=NAME_ALPHABET,
        )
        records.append(
            DataRecord(
                hash=_random_string(rng, min_len=12, max_len=16, alphabet=HASH_ALPHABET),
                time=epoch_id * records_per_epoch * 3 + index * 2 + rng.randint(0, 2),
                from_addr=from_addr,
                to_addr=to_addr,
                value=round(10.0 + epoch_id * 3.5 + (index % 97) * 1.25 + rng.random() * 8.0, 6),
            )
        )
    return records


def _query_type_name(qtype: QueryType) -> str:
    return {
        QueryType.BOOL: "bool",
        QueryType.EXACT: "exact",
        QueryType.AGG_SUM: "agg",
        QueryType.RANGE: "range",
        QueryType.PREFIX_HASH: "prefix",
    }[qtype]


def _make_query(qtype: QueryType, records: Sequence[DataRecord], rng: random.Random) -> Query:
    record = rng.choice(list(records))
    if qtype is QueryType.BOOL:
        if rng.random() < 0.18:
            return Query.bool_exists(record_id=_random_string(rng, min_len=64, max_len=64, alphabet=string.ascii_uppercase))
        return Query.bool_exists(record_id=record.record_id)

    if qtype is QueryType.EXACT:
        field = rng.choice((DataField.HASH, DataField.FROM, DataField.TO))
        return Query.exact_match(field=field, value=record.field_value(field))

    if qtype is QueryType.PREFIX_HASH:
        prefix_len = rng.randint(2, min(8, len(record.hash)))
        return Query.hash_prefix(prefix=record.hash[:prefix_len])

    if qtype is QueryType.RANGE:
        if rng.random() < 0.65:
            width = rng.randint(20, 220)
            return Query.range_query(field=DataField.TIME, start=max(0, record.time - width // 2), end=record.time + width // 2)
        delta = 8.0 + rng.random() * 60.0
        return Query.range_query(field=DataField.VALUE, start=max(0.0, record.value - delta / 2.0), end=record.value + delta / 2.0)

    if qtype is QueryType.AGG_SUM:
        width = rng.randint(80, 500)
        return Query.time_range_sum_value(start_time=max(0, record.time - width // 2), end_time=record.time + width // 2)

    raise ValueError(f"unsupported query type: {qtype.value}")


def _records_from_structure(structure: object) -> List[DataRecord]:
    return list(getattr(structure, "_records", []))


def _scan_records(records: Sequence[DataRecord], query: Query) -> tuple[List[DataRecord], bool | None, float | None]:
    if query.qtype is QueryType.BOOL:
        record_id = str(query.metadata.get("record_id", ""))
        matched = [record for record in records if record.record_id == record_id]
        return matched, bool(matched), None
    if query.qtype is QueryType.EXACT:
        return [record for record in records if record.field_value(query.target_field) == query.exact_value], None, None
    if query.qtype is QueryType.PREFIX_HASH:
        return [record for record in records if record.hash.startswith(query.prefix)], None, None
    if query.qtype is QueryType.RANGE:
        return [
            record
            for record in records
            if query.range_start <= record.field_value(query.target_field) <= query.range_end
        ], None, None
    if query.qtype is QueryType.AGG_SUM:
        matched = [record for record in records if query.range_start <= record.time <= query.range_end]
        return [], None, sum(record.value for record in matched)
    raise ValueError(f"unsupported query type: {query.qtype.value}")


def _force_fenwick_time_range(structure: object, query: Query) -> List[DataRecord] | None:
    if query.qtype is not QueryType.RANGE or query.target_field is not DataField.TIME:
        return None
    times = list(getattr(structure, "_times", []))
    buckets = list(getattr(structure, "_buckets", []))
    if not times or not buckets:
        return []
    matched: List[DataRecord] = []
    for bucket in buckets:
        if query.range_start <= bucket.time_value <= query.range_end:
            matched.extend(bucket.records)
    return matched


def _execute_without_fallback(structure: object, query: Query) -> tuple[LocalQueryResult, str]:
    if structure.supports_query(query):
        return structure.execute(query), "native"

    records = _records_from_structure(structure)
    matched: List[DataRecord]
    exists: bool | None
    aggregate_value: float | None
    if structure.structure_type is StructureType.FENWICK_TREE:
        time_range_matches = _force_fenwick_time_range(structure, query)
        if time_range_matches is not None:
            matched, exists, aggregate_value = time_range_matches, None, None
        else:
            matched, exists, aggregate_value = _scan_records(records, query)
    else:
        matched, exists, aggregate_value = _scan_records(records, query)

    proof_records = matched if query.qtype is not QueryType.AGG_SUM else [
        record
        for record in records
        if query.range_start <= record.time <= query.range_end
    ]
    proof = {
        "root": structure.root_hash(),
        "proof_type": "forced_no_fallback_scan",
        "structure_type": structure.structure_type.value,
        "query_type": query.qtype.value,
        "scanned_count": len(records),
        "matched_count": len(proof_records),
        "matched_root": merkle_root_hex(sorted(record.record_id for record in proof_records)),
    }
    return (
        LocalQueryResult(
            records=matched,
            exists=exists,
            aggregate_value=aggregate_value,
            structure_type=structure.structure_type,
            proof=proof,
        ),
        "forced_scan",
    )


def _proof_size_bytes(result: LocalQueryResult) -> int:
    return len(json.dumps(result.proof, default=str, sort_keys=True).encode("utf-8"))


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> Path:
    if not rows:
        raise ValueError("cannot write empty no-fallback latency csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_no_fallback_latency_experiment(config: NoFallbackLatencyConfig) -> Path:
    rows: List[Dict[str, object]] = []
    for query_name in config.query_types:
        if query_name not in QUERY_TYPE_CHOICES:
            raise ValueError(f"unsupported query type: {query_name}")
        qtype = QUERY_TYPE_CHOICES[query_name]
        canonical_query_name = _query_type_name(qtype)
        records_by_epoch = {
            epoch_id: _make_records(epoch_id, config.records_per_epoch, seed=config.seed)
            for epoch_id in range(1, config.epochs + 1)
        }

        for structure_name in config.structures:
            if structure_name not in STRUCTURE_CHOICES:
                raise ValueError(f"unsupported structure: {structure_name}")
            structure_type = STRUCTURE_CHOICES[structure_name]
            query_latencies: List[float] = []
            proof_sizes: List[int] = []
            result_counts: List[int] = []
            native_count = 0
            forced_count = 0
            build_latencies: List[float] = []

            for epoch_id, records in records_by_epoch.items():
                structure = build_local_structure(structure_type)
                build_started = time.perf_counter()
                structure.bulk_load(records)
                build_latencies.append((time.perf_counter() - build_started) * 1000.0)
                rng = random.Random(f"{config.seed}:query:{canonical_query_name}:{structure_name}:{epoch_id}")
                queries = [
                    _make_query(qtype, records, rng)
                    for _ in range(config.queries_per_epoch)
                ]
                for query in queries:
                    query_started = time.perf_counter()
                    result, execution_mode = _execute_without_fallback(structure, query)
                    query_latencies.append((time.perf_counter() - query_started) * 1000.0)
                    proof_sizes.append(_proof_size_bytes(result))
                    result_counts.append(len(result.records))
                    if execution_mode == "native":
                        native_count += 1
                    else:
                        forced_count += 1

            rows.append(
                {
                    "experiment": "no_fallback_fixed_query_latency",
                    "query_type": canonical_query_name,
                    "structure": structure_type.value,
                    "epochs": config.epochs,
                    "records_per_epoch": config.records_per_epoch,
                    "queries_per_epoch": config.queries_per_epoch,
                    "query_count": len(query_latencies),
                    "avg_query_ms": statistics.fmean(query_latencies) if query_latencies else 0.0,
                    "p95_query_ms": _percentile(query_latencies, 0.95),
                    "avg_build_ms_per_epoch": statistics.fmean(build_latencies) if build_latencies else 0.0,
                    "avg_proof_bytes": statistics.fmean(proof_sizes) if proof_sizes else 0.0,
                    "avg_result_count": statistics.fmean(result_counts) if result_counts else 0.0,
                    "native_query_count": native_count,
                    "forced_scan_query_count": forced_count,
                    "fallback_uses": 0,
                }
            )
    return _write_csv(RESULTS_DIR / f"no_fallback_fixed_query_latency_{_timestamp_suffix()}.csv", rows)


def plot_no_fallback_latency_csv(csv_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"cannot plot empty csv: {csv_path}")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    output = PLOTS_DIR / f"{csv_path.stem}_latency.png"
    query_types = sorted({row["query_type"] for row in rows})
    fig, axes = plt.subplots(len(query_types), 1, figsize=(12, 3.4 * len(query_types)))
    axes = axes if isinstance(axes, list) else list(getattr(axes, "flat", [axes]))
    for axis, query_type in zip(axes, query_types):
        subset = [row for row in rows if row["query_type"] == query_type]
        labels = [row["structure"] for row in subset]
        x = list(range(len(labels)))
        avg_values = [float(row["avg_query_ms"]) for row in subset]
        p95_values = [float(row["p95_query_ms"]) for row in subset]
        axis.bar(x, avg_values, label="Average latency")
        axis.plot(x, p95_values, marker="o", color="#2f2f2f", label="P95 latency")
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=18)
        axis.set_title(f"{query_type}: no-fallback fixed-query latency")
        axis.set_ylabel("ms")
        axis.grid(axis="y", alpha=0.2)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure fixed-query latency on each local ADS without using any fallback structure."
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--records-per-epoch", type=int, default=400)
    parser.add_argument("--queries-per-epoch", type=int, default=100)
    parser.add_argument(
        "--query-types",
        nargs="+",
        default=DEFAULT_QUERY_TYPES,
        choices=list(QUERY_TYPE_CHOICES),
        help="Fixed query types to evaluate.",
    )
    parser.add_argument(
        "--structures",
        nargs="+",
        default=DEFAULT_STRUCTURES,
        choices=list(STRUCTURE_CHOICES),
        help="Local ADS structures to evaluate.",
    )
    parser.add_argument("--seed", type=int, default=20260430)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    csv_path = run_no_fallback_latency_experiment(
        NoFallbackLatencyConfig(
            epochs=args.epochs,
            records_per_epoch=args.records_per_epoch,
            queries_per_epoch=args.queries_per_epoch,
            query_types=args.query_types,
            structures=args.structures,
            seed=args.seed,
        )
    )
    print("output:", csv_path)
    if not args.no_plot:
        print("output:", plot_no_fallback_latency_csv(csv_path))


if __name__ == "__main__":
    main()
