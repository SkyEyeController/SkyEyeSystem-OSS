from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from typing import Dict, List, Optional

from skyeye.core.models import DataRecord, Query, QueryType, StructureType
from skyeye.storage.base import LocalQueryResult
from skyeye.storage.hashing import merkle_root_hex, sha256_hex


@dataclass
class _TrieNode:
    node_id: int
    children: Dict[str, "_TrieNode"] = field(default_factory=dict)
    terminal_records: List[DataRecord] = field(default_factory=list)
    hash_value: str = ""

    def recompute_hash(self) -> str:
        child_items = sorted((label, child.hash_value) for label, child in self.children.items())
        terminal_root = merkle_root_hex(sorted(record.record_id for record in self.terminal_records))
        self.hash_value = sha256_hex(f"trie|{self.node_id}|{child_items}|{terminal_root}")
        return self.hash_value


class MerkleTrieIndex:
    structure_type = StructureType.MERKLE_TRIE

    def __init__(self) -> None:
        self._records: List[DataRecord] = []
        self._root = _TrieNode(node_id=0)
        self._node_ids = count(1)

    def bulk_load(self, records: List[DataRecord]) -> None:
        self._records = list(records)
        self._root = _TrieNode(node_id=0)
        self._node_ids = count(1)
        for record in records:
            self._insert(record)
        self._recompute_hashes(self._root)

    def root_hash(self) -> str:
        return self._root.hash_value

    def supports_query(self, query: Query) -> bool:
        return query.qtype is QueryType.PREFIX_HASH

    def execute(self, query: Query) -> LocalQueryResult:
        current = self._root
        path_nodes = [self._root]
        path_proof: List[Dict[str, object]] = []
        for char in query.prefix:
            path_proof.append(
                {
                    "node_id": current.node_id,
                    "node_hash": current.hash_value,
                    "edge": char,
                    "terminal_root": merkle_root_hex(sorted(record.record_id for record in current.terminal_records)),
                    "child_hashes": {
                        label: child.hash_value
                        for label, child in current.children.items()
                    },
                    "sibling_hashes": {
                        label: child.hash_value
                        for label, child in current.children.items()
                        if label != char
                    },
                }
            )
            child = current.children.get(char)
            if child is None:
                return LocalQueryResult(
                    records=[],
                    structure_type=self.structure_type,
                    proof={
                        "root": self.root_hash(),
                        "proof_type": "prefix_trie",
                        "prefix": query.prefix,
                        "matched_root": merkle_root_hex([]),
                        "matched_count": 0,
                        "path_proof": path_proof,
                        "record_count": len(self._records),
                    },
                )
            current = child
            path_nodes.append(current)

        matched = self._collect_subtree_records(current)
        return LocalQueryResult(
            records=matched,
            structure_type=self.structure_type,
            proof={
                "root": self.root_hash(),
                "proof_type": "prefix_trie",
                "prefix": query.prefix,
                "path_proof": path_proof,
                "prefix_node_id": current.node_id,
                "prefix_node_hash": current.hash_value,
                "prefix_node_terminal_root": merkle_root_hex(sorted(record.record_id for record in current.terminal_records)),
                "prefix_node_child_hashes": {
                    label: child.hash_value
                    for label, child in current.children.items()
                },
                "matched_root": merkle_root_hex(sorted(record.record_id for record in matched)),
                "matched_count": len(matched),
                "record_count": len(self._records),
            },
        )

    def _insert(self, record: DataRecord) -> None:
        current = self._root
        for char in record.hash:
            child = current.children.get(char)
            if child is None:
                child = _TrieNode(node_id=next(self._node_ids))
                current.children[char] = child
            current = child
        current.terminal_records.append(record)

    def _recompute_hashes(self, node: _TrieNode) -> str:
        for child in node.children.values():
            self._recompute_hashes(child)
        return node.recompute_hash()

    def _collect_subtree_records(self, node: _TrieNode) -> List[DataRecord]:
        records = list(node.terminal_records)
        for child in node.children.values():
            records.extend(self._collect_subtree_records(child))
        return records
