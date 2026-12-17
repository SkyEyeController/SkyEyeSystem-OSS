from __future__ import annotations

from skyeye.core.models import StructureType
from skyeye.storage.auth_set import AuthenticatedSetIndex
from skyeye.storage.fenwick_tree import FenwickTreeIndex
from skyeye.storage.linear_scan import LinearScanFallbackIndex
from skyeye.storage.merkle_bplus import MerkleBPlusTreeIndex
from skyeye.storage.merkle_trie import MerkleTrieIndex


def build_local_structure(structure_type: StructureType):
    if structure_type is StructureType.AUTH_SET:
        return AuthenticatedSetIndex()
    if structure_type is StructureType.MERKLE_BPLUS:
        return MerkleBPlusTreeIndex()
    if structure_type is StructureType.MERKLE_TRIE:
        return MerkleTrieIndex()
    if structure_type is StructureType.FENWICK_TREE:
        return FenwickTreeIndex()
    if structure_type is StructureType.LINEAR_SCAN:
        return LinearScanFallbackIndex()
    raise ValueError(f"unsupported structure type: {structure_type.value}")
