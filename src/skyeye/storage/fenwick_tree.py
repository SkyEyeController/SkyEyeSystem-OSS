from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Dict, List

from skyeye.core.models import DataRecord, Query, QueryType, StructureType
from skyeye.storage.base import LocalQueryResult
from skyeye.storage.hashing import merkle_root_hex, sha256_hex


@dataclass
class _FenwickBucket:
    time_value: int
    records: List[DataRecord]
    bucket_sum: float


class FenwickTreeIndex:
    structure_type = StructureType.FENWICK_TREE

    def __init__(self) -> None:
        self._records: List[DataRecord] = []
        self._times: List[int] = []
        self._buckets: List[_FenwickBucket] = []
        self._tree: List[float] = [0.0]  # 1-indexed Fenwick tree values
        self._tree_leaves: List[str] = []
        self._tree_root: str = merkle_root_hex([])
        self._tree_paths: List[List[Dict[str, str | int]]] = []

    def bulk_load(self, records: List[DataRecord]) -> None:
        self._records = list(records)
        grouped: Dict[int, List[DataRecord]] = {}
        for record in sorted(records, key=lambda item: (item.time, item.record_id)):
            grouped.setdefault(record.time, []).append(record)

        self._times = sorted(grouped)
        self._buckets = []
        bucket_sums: List[float] = []
        for time_value in self._times:
            bucket_records = grouped[time_value]
            bucket_sum = sum(record.value for record in bucket_records)
            self._buckets.append(
                _FenwickBucket(
                    time_value=time_value,
                    records=list(bucket_records),
                    bucket_sum=bucket_sum,
                )
            )
            bucket_sums.append(bucket_sum)

        self._tree = [0.0] * (len(bucket_sums) + 1)
        for index, bucket_sum in enumerate(bucket_sums, start=1):
            self._tree[index] += bucket_sum
            parent = index + self._lowbit(index)
            if parent < len(self._tree):
                self._tree[parent] += self._tree[index]

        self._tree_leaves = [
            self._tree_leaf_payload(index)
            for index in range(1, len(self._tree))
        ]
        self._tree_root, self._tree_paths = self._build_merkle_cache(self._tree_leaves)

    def root_hash(self) -> str:
        return self._tree_root

    def supports_query(self, query: Query) -> bool:
        return query.qtype is QueryType.AGG_SUM

    def execute(self, query: Query) -> LocalQueryResult:
        if not self._buckets:
            return LocalQueryResult(
                records=[],
                aggregate_value=0.0,
                structure_type=self.structure_type,
                proof={
                    "root": self.root_hash(),
                    "proof_type": "fenwick_sum",
                    "time_start": query.range_start,
                    "time_end": query.range_end,
                    "sum_value": 0.0,
                    "record_count": 0,
                    "left_prefix_index": 0,
                    "right_prefix_index": 0,
                    "left_accesses": [],
                    "right_accesses": [],
                },
            )

        start_time = int(query.range_start)
        end_time = int(query.range_end)
        right_prefix_index = bisect_right(self._times, end_time)
        left_prefix_index = bisect_left(self._times, start_time)

        right_prefix_sum = self._prefix_sum(right_prefix_index)
        left_prefix_sum = self._prefix_sum(left_prefix_index)
        sum_value = right_prefix_sum - left_prefix_sum

        return LocalQueryResult(
            records=[],
            aggregate_value=sum_value,
            structure_type=self.structure_type,
            proof={
                "root": self.root_hash(),
                "proof_type": "fenwick_sum",
                "time_start": start_time,
                "time_end": end_time,
                "sum_value": sum_value,
                "record_count": len(self._records),
                "left_prefix_index": left_prefix_index,
                "right_prefix_index": right_prefix_index,
                "left_accesses": self._build_access_proof(left_prefix_index),
                "right_accesses": self._build_access_proof(right_prefix_index),
            },
        )

    def _prefix_sum(self, index: int) -> float:
        total = 0.0
        current = index
        while current > 0:
            total += self._tree[current]
            current -= self._lowbit(current)
        return total

    def _build_access_proof(self, index: int) -> List[Dict[str, object]]:
        accesses: List[Dict[str, object]] = []
        current = index
        while current > 0:
            slot_start = current - self._lowbit(current) + 1
            slot_end = current
            accesses.append(
                {
                    "node_index": current,
                    "slot_start": slot_start,
                    "slot_end": slot_end,
                    "time_start": self._times[slot_start - 1],
                    "time_end": self._times[slot_end - 1],
                    "node_value": self._tree[current],
                    "node_leaf": self._tree_leaf_payload(current),
                    "bucket_commitments": self._bucket_commitments(slot_start, slot_end),
                    "node_path": [
                        dict(step)
                        for step in self._tree_paths[current - 1]
                    ],
                }
            )
            current -= self._lowbit(current)
        return accesses

    def _bucket_commitments(self, slot_start: int, slot_end: int) -> List[Dict[str, object]]:
        commitments: List[Dict[str, object]] = []
        for slot in range(slot_start, slot_end + 1):
            bucket = self._buckets[slot - 1]
            record_ids = sorted(record.record_id for record in bucket.records)
            commitments.append(
                {
                    "slot": slot,
                    "time": bucket.time_value,
                    "bucket_sum": bucket.bucket_sum,
                    "record_count": len(bucket.records),
                    "record_root": merkle_root_hex(record_ids),
                    "bucket_commitment": sha256_hex(
                        f"{slot}:{bucket.time_value}:{bucket.bucket_sum:.12f}:{merkle_root_hex(record_ids)}"
                    ),
                }
            )
        return commitments

    def _tree_leaf_payload(self, index: int) -> str:
        slot_start = index - self._lowbit(index) + 1
        slot_end = index
        if not self._times:
            time_start = "none"
            time_end = "none"
        else:
            time_start = str(self._times[slot_start - 1])
            time_end = str(self._times[slot_end - 1])
        return f"{index}:{slot_start}:{slot_end}:{time_start}:{time_end}:{self._tree[index]:.12f}"

    def _build_merkle_cache(self, leaves: List[str]) -> tuple[str, List[List[Dict[str, str | int]]]]:
        if not leaves:
            return merkle_root_hex([]), []

        paths: List[List[Dict[str, str | int]]] = [[] for _ in leaves]
        level_hashes = [sha256_hex(leaf) for leaf in leaves]
        level_groups = [[index] for index in range(len(leaves))]
        while len(level_hashes) > 1:
            next_hashes: List[str] = []
            next_groups: List[List[int]] = []
            level_size = len(level_hashes)
            for offset in range(0, level_size, 2):
                left_hash = level_hashes[offset]
                left_group = level_groups[offset]
                if offset + 1 < level_size:
                    right_hash = level_hashes[offset + 1]
                    right_group = level_groups[offset + 1]
                else:
                    right_hash = left_hash
                    right_group = []

                for leaf_index in left_group:
                    paths[leaf_index].append(
                        {
                            "sibling_hash": right_hash,
                            "sibling_side": "right",
                            "level_size": level_size,
                        }
                    )
                for leaf_index in right_group:
                    paths[leaf_index].append(
                        {
                            "sibling_hash": left_hash,
                            "sibling_side": "left",
                            "level_size": level_size,
                        }
                    )

                next_hashes.append(sha256_hex(left_hash + right_hash))
                next_groups.append(left_group + right_group)
            level_hashes = next_hashes
            level_groups = next_groups
        return level_hashes[0], paths

    @staticmethod
    def _lowbit(index: int) -> int:
        return index & -index
