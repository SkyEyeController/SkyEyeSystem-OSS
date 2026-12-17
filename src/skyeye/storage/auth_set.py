from __future__ import annotations

from typing import List

from skyeye.core.models import DataRecord, Query, QueryType, StructureType
from skyeye.storage.base import LocalQueryResult
from skyeye.storage.hashing import merkle_path_hex, merkle_root_hex


class AuthenticatedSetIndex:
    structure_type = StructureType.AUTH_SET

    def __init__(self) -> None:
        self._records: List[DataRecord] = []
        self._sorted_record_ids: List[str] = []

    def bulk_load(self, records: List[DataRecord]) -> None:
        self._records = list(records)
        self._sorted_record_ids = sorted(record.record_id for record in records)

    def root_hash(self) -> str:
        return merkle_root_hex(self._sorted_record_ids)

    def supports_query(self, query: Query) -> bool:
        return query.qtype is QueryType.BOOL

    def execute(self, query: Query) -> LocalQueryResult:
        record_id = str(query.metadata.get("record_id", ""))
        match = next((record for record in self._records if record.record_id == record_id), None)
        matched = [match] if match else []
        position = self._sorted_record_ids.index(record_id) if match else None
        membership_path = (
            merkle_path_hex(self._sorted_record_ids, position)
            if position is not None
            else []
        )
        return LocalQueryResult(
            records=matched,
            exists=match is not None,
            structure_type=self.structure_type,
            proof={
                "root": self.root_hash(),
                "proof_type": "auth_set_membership",
                "record_id": record_id,
                "matched_record_id": match.record_id if match else None,
                "leaf_hash_input": match.record_id if match else None,
                "leaf_index": position,
                "membership_path": membership_path,
                "matched_root": merkle_root_hex(sorted(record.record_id for record in matched)),
                "matched_count": len(matched),
                "record_count": len(self._records),
            },
        )
