from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from typing import Any, Dict, Generic, List, Optional, TypeVar, Union

from skyeye.core.models import DataField, DataRecord, Query, QueryType, StructureType
from skyeye.storage.base import LocalQueryResult
from skyeye.storage.hashing import merkle_path_hex, merkle_root_hex, sha256_hex, stable_dict_digest

KeyT = TypeVar("KeyT")


@dataclass
class _BPlusLeafNode(Generic[KeyT]):
    node_id: int
    keys: List[KeyT] = field(default_factory=list)
    buckets: List[List[DataRecord]] = field(default_factory=list)
    next_leaf: Optional["_BPlusLeafNode[KeyT]"] = None
    hash_value: str = ""

    @property
    def min_key(self) -> KeyT:
        return self.keys[0]

    def recompute_hash(self) -> str:
        bucket_hashes = [
            merkle_root_hex(sorted(record.record_id for record in bucket))
            for bucket in self.buckets
        ]
        next_leaf_id = self.next_leaf.node_id if self.next_leaf is not None else -1
        payload = f"leaf|{self.node_id}|{[str(key) for key in self.keys]}|{bucket_hashes}|{next_leaf_id}"
        self.hash_value = sha256_hex(payload)
        return self.hash_value


@dataclass
class _BPlusInternalNode(Generic[KeyT]):
    node_id: int
    keys: List[KeyT] = field(default_factory=list)
    children: List[Union["_BPlusInternalNode[KeyT]", _BPlusLeafNode[KeyT]]] = field(default_factory=list)
    hash_value: str = ""

    @property
    def min_key(self) -> KeyT:
        return self.children[0].min_key

    def recompute_hash(self) -> str:
        child_hashes = [child.hash_value for child in self.children]
        payload = f"internal|{self.node_id}|{[str(key) for key in self.keys]}|{child_hashes}"
        self.hash_value = sha256_hex(payload)
        return self.hash_value


_BPlusNode = Union[_BPlusLeafNode[KeyT], _BPlusInternalNode[KeyT]]


@dataclass
class _BPlusSearchResult(Generic[KeyT]):
    records: List[DataRecord]
    leaf_node_ids: List[int]
    path_proof: List[Dict[str, Any]]
    leaf_proof: List[Dict[str, Any]]


class _FieldBPlusTree(Generic[KeyT]):
    def __init__(self, order: int = 8) -> None:
        if order < 3:
            raise ValueError("b+ tree order must be at least 3")
        self.order = order
        self.root: Optional[_BPlusNode[KeyT]] = None
        self._first_leaf: Optional[_BPlusLeafNode[KeyT]] = None
        self._node_ids = count(1)

    def build(self, records: List[DataRecord], field: DataField) -> None:
        grouped: Dict[KeyT, List[DataRecord]] = {}
        for record in sorted(records, key=lambda item: (item.field_value(field), item.record_id)):
            key = record.field_value(field)
            grouped.setdefault(key, []).append(record)
        entries = list(grouped.items())
        if not entries:
            self.root = None
            self._first_leaf = None
            return

        leaves: List[_BPlusLeafNode[KeyT]] = []
        for index in range(0, len(entries), self.order):
            chunk = entries[index:index + self.order]
            leaf = _BPlusLeafNode(
                node_id=next(self._node_ids),
                keys=[key for key, _ in chunk],
                buckets=[bucket for _, bucket in chunk],
            )
            leaves.append(leaf)

        for left, right in zip(leaves, leaves[1:]):
            left.next_leaf = right
        for leaf in reversed(leaves):
            leaf.recompute_hash()
        self._first_leaf = leaves[0]

        current_level: List[_BPlusNode[KeyT]] = list(leaves)
        max_children = self.order + 1
        while len(current_level) > 1:
            next_level: List[_BPlusNode[KeyT]] = []
            for index in range(0, len(current_level), max_children):
                group = current_level[index:index + max_children]
                if len(group) == 1:
                    next_level.append(group[0])
                    continue
                internal = _BPlusInternalNode(
                    node_id=next(self._node_ids),
                    keys=[child.min_key for child in group[1:]],
                    children=group,
                )
                internal.recompute_hash()
                next_level.append(internal)
            current_level = next_level
        self.root = current_level[0]

    def root_hash(self) -> str:
        return self.root.hash_value if self.root is not None else sha256_hex("empty-bplus-tree")

    def exact_search(self, key: KeyT) -> _BPlusSearchResult[KeyT]:
        leaf, path = self._find_leaf(key)
        if leaf is None:
            return _BPlusSearchResult(
                records=[],
                leaf_node_ids=[],
                path_proof=[],
                leaf_proof=[],
            )
        matched: List[DataRecord] = []
        for stored_key, bucket in zip(leaf.keys, leaf.buckets):
            if stored_key == key:
                matched = list(bucket)
                break
        return _BPlusSearchResult(
            records=matched,
            leaf_node_ids=[leaf.node_id],
            path_proof=self._build_path_proof(path, key),
            leaf_proof=[self._leaf_snapshot(leaf)],
        )

    def range_search(self, start: KeyT, end: KeyT) -> _BPlusSearchResult[KeyT]:
        leaf, path = self._find_leaf(start)
        if leaf is None:
            return _BPlusSearchResult(
                records=[],
                leaf_node_ids=[],
                path_proof=[],
                leaf_proof=[],
            )

        records: List[DataRecord] = []
        visited_leaf_ids: List[int] = []
        leaf_proof: List[Dict[str, Any]] = []
        current = leaf
        while current is not None:
            visited_leaf_ids.append(current.node_id)
            leaf_proof.append(self._leaf_snapshot(current))
            for stored_key, bucket in zip(current.keys, current.buckets):
                if stored_key < start:
                    continue
                if stored_key > end:
                    return _BPlusSearchResult(
                        records=records,
                        leaf_node_ids=visited_leaf_ids,
                        path_proof=self._build_path_proof(path, start),
                        leaf_proof=leaf_proof,
                    )
                records.extend(bucket)
            current = current.next_leaf
        return _BPlusSearchResult(
            records=records,
            leaf_node_ids=visited_leaf_ids,
            path_proof=self._build_path_proof(path, start),
            leaf_proof=leaf_proof,
        )

    def _find_leaf(self, key: KeyT) -> tuple[Optional[_BPlusLeafNode[KeyT]], List[_BPlusInternalNode[KeyT]]]:
        if self.root is None:
            return None, []
        node = self.root
        path: List[_BPlusInternalNode[KeyT]] = []
        while isinstance(node, _BPlusInternalNode):
            path.append(node)
            child_index = 0
            while child_index < len(node.keys) and key >= node.keys[child_index]:
                child_index += 1
            node = node.children[child_index]
        return node, path

    def _build_path_proof(self, path: List[_BPlusInternalNode[KeyT]], key: KeyT) -> List[Dict[str, Any]]:
        proof: List[Dict[str, Any]] = []
        for node in path:
            child_index = 0
            while child_index < len(node.keys) and key >= node.keys[child_index]:
                child_index += 1
            proof.append(
                {
                    "node_id": node.node_id,
                    "node_hash": node.hash_value,
                    "separator_keys": [str(item) for item in node.keys],
                    "child_index": child_index,
                    "child_hashes": [child.hash_value for child in node.children],
                    "sibling_hashes": [
                        child.hash_value
                        for idx, child in enumerate(node.children)
                        if idx != child_index
                    ],
                }
            )
        return proof

    def _leaf_snapshot(self, leaf: _BPlusLeafNode[KeyT]) -> Dict[str, Any]:
        return {
            "node_id": leaf.node_id,
            "node_hash": leaf.hash_value,
            "keys": [str(key) for key in leaf.keys],
            "bucket_roots": [
                merkle_root_hex(sorted(record.record_id for record in bucket))
                for bucket in leaf.buckets
            ],
            "next_leaf_id": leaf.next_leaf.node_id if leaf.next_leaf is not None else None,
        }


class MerkleBPlusTreeIndex:
    structure_type = StructureType.MERKLE_BPLUS

    def __init__(self, order: int = 8) -> None:
        self.order = order
        self._records: List[DataRecord] = []
        self._record_index: Dict[str, DataRecord] = {}
        self._trees: Dict[DataField, _FieldBPlusTree[Any]] = {}
        self._sorted_record_ids: List[str] = []
        self._record_id_positions: Dict[str, int] = {}

    def bulk_load(self, records: List[DataRecord]) -> None:
        self._records = list(records)
        self._record_index = {record.record_id: record for record in records}
        self._sorted_record_ids = sorted(record.record_id for record in records)
        self._record_id_positions = {
            record_id: index
            for index, record_id in enumerate(self._sorted_record_ids)
        }
        self._trees = {}
        for field in DataField:
            tree = _FieldBPlusTree[Any](order=self.order)
            tree.build(records, field)
            self._trees[field] = tree

    def root_hash(self) -> str:
        return stable_dict_digest(
            [
                *((field.value, self._trees[field].root_hash()) for field in DataField),
                ("record_id_membership", self._record_id_root()),
            ]
        )

    def _record_id_root(self) -> str:
        return merkle_root_hex(self._sorted_record_ids)

    def supports_query(self, query: Query) -> bool:
        return query.qtype in {
            QueryType.BOOL,
            QueryType.EXACT,
            QueryType.RANGE,
            QueryType.AGG_SUM,
            QueryType.PREFIX_HASH,
        }

    def execute(self, query: Query) -> LocalQueryResult:
        if query.qtype is QueryType.BOOL:
            record_id = str(query.metadata.get("record_id", ""))
            match = self._record_index.get(record_id)
            matched = [match] if match is not None else []
            membership_path = []
            leaf_index = None
            if match is not None:
                leaf_index = self._record_id_positions[record_id]
                membership_path = merkle_path_hex(self._sorted_record_ids, leaf_index)
            return LocalQueryResult(
                records=matched,
                exists=match is not None,
                structure_type=self.structure_type,
                proof=self._proof(
                    proof_type="bool_membership",
                    records=matched,
                    query_summary={"record_id": record_id},
                    extra={
                        "lookup": "record_index",
                        "record_id_root": self._record_id_root(),
                        "matched_record_id": record_id if match is not None else None,
                        "leaf_index": leaf_index,
                        "membership_path": membership_path,
                    },
                ),
            )

        if query.qtype is QueryType.EXACT:
            search = self._trees[query.target_field].exact_search(query.exact_value)
            return LocalQueryResult(
                records=search.records,
                structure_type=self.structure_type,
                proof=self._proof(
                    proof_type="exact",
                    records=search.records,
                    query_summary={"field": query.target_field.value, "value": str(query.exact_value)},
                    extra={
                        "leaf_node_ids": search.leaf_node_ids,
                        "path_proof": search.path_proof,
                        "leaf_proof": search.leaf_proof,
                    },
                ),
            )

        if query.qtype is QueryType.RANGE:
            search = self._trees[query.target_field].range_search(query.range_start, query.range_end)
            return LocalQueryResult(
                records=search.records,
                structure_type=self.structure_type,
                proof=self._proof(
                    proof_type="range",
                    records=search.records,
                    query_summary={
                        "field": query.target_field.value,
                        "start": str(query.range_start),
                        "end": str(query.range_end),
                    },
                    extra={
                        "leaf_node_ids": search.leaf_node_ids,
                        "path_proof": search.path_proof,
                        "leaf_proof": search.leaf_proof,
                    },
                ),
            )

        if query.qtype is QueryType.AGG_SUM:
            search = self._trees[DataField.TIME].range_search(query.range_start, query.range_end)
            aggregate_value = sum(record.value for record in search.records)
            return LocalQueryResult(
                records=[],
                aggregate_value=aggregate_value,
                structure_type=self.structure_type,
                proof=self._proof(
                    proof_type="agg_sum_scan",
                    records=search.records,
                    query_summary={
                        "field": DataField.TIME.value,
                        "start": str(query.range_start),
                        "end": str(query.range_end),
                    },
                    extra={
                        "leaf_node_ids": search.leaf_node_ids,
                        "path_proof": search.path_proof,
                        "leaf_proof": search.leaf_proof,
                        "sum_value": aggregate_value,
                    },
                ),
            )

        # Prefix queries are not the optimized workload for the B+ tree; the
        # tree still supports them via a bounded hash-key range over the HASH
        # field, which gives us a real path/leaf proof instead of a full scan.
        if query.qtype is QueryType.PREFIX_HASH:
            range_end = f"{query.prefix}~"
            search = self._trees[DataField.HASH].range_search(query.prefix, range_end)
            matched = [record for record in search.records if record.hash.startswith(query.prefix)]
            return LocalQueryResult(
                records=matched,
                structure_type=self.structure_type,
                proof=self._proof(
                    proof_type="prefix_range",
                    records=matched,
                    query_summary={
                        "field": DataField.HASH.value,
                        "prefix": query.prefix,
                        "start": query.prefix,
                        "end": range_end,
                    },
                    extra={
                        "leaf_node_ids": search.leaf_node_ids,
                        "path_proof": search.path_proof,
                        "leaf_proof": search.leaf_proof,
                    },
                ),
            )

        raise ValueError(f"unsupported query type for merkle b+ index: {query.qtype.value}")

    def _proof(
        self,
        *,
        proof_type: str,
        records: List[DataRecord],
        query_summary: Dict[str, str],
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "root": self.root_hash(),
            "proof_type": proof_type,
            "query_summary": query_summary,
            "field_roots": {
                field.value: self._trees[field].root_hash()
                for field in DataField
            },
            "aux_roots": {
                "record_id_membership": self._record_id_root(),
            },
            "matched_root": merkle_root_hex(sorted(record.record_id for record in records)),
            "matched_count": len(records),
            "record_count": len(self._records),
        }
        if extra:
            payload.update(extra)
        return payload
