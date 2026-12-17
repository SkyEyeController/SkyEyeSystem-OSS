from __future__ import annotations

from typing import Any, Dict, List

from skyeye.core.models import DataField, DataRecord, Query, QueryType, StructureType
from skyeye.storage.base import LocalQueryResult
from skyeye.storage.hashing import merkle_path_hex, merkle_root_hex, sha256_hex


class LinearScanFallbackIndex:
    structure_type = StructureType.LINEAR_SCAN

    def __init__(self) -> None:
        self._records: List[DataRecord] = []
        self._sorted_record_ids: List[str] = []
        self._record_id_positions: Dict[str, int] = {}

    def bulk_load(self, records: List[DataRecord]) -> None:
        self._records = list(records)
        self._sorted_record_ids = sorted(record.record_id for record in records)
        self._record_id_positions = {
            record_id: index
            for index, record_id in enumerate(self._sorted_record_ids)
        }

    def root_hash(self) -> str:
        return merkle_root_hex(self._record_commitments())

    def supports_query(self, query: Query) -> bool:
        return query.qtype in {
            QueryType.BOOL,
            QueryType.EXACT,
            QueryType.PREFIX_HASH,
            QueryType.RANGE,
            QueryType.AGG_SUM,
        }

    def execute(self, query: Query) -> LocalQueryResult:
        matched: List[DataRecord] = []
        aggregate_value: float | None = None
        exists: bool | None = None

        if query.qtype is QueryType.BOOL:
            record_id = str(query.metadata.get("record_id", ""))
            matched = [record for record in self._records if record.record_id == record_id]
            exists = bool(matched)
        elif query.qtype is QueryType.EXACT:
            matched = [
                record
                for record in self._records
                if record.field_value(query.target_field) == query.exact_value
            ]
        elif query.qtype is QueryType.PREFIX_HASH:
            matched = [
                record
                for record in self._records
                if record.hash.startswith(query.prefix)
            ]
        elif query.qtype is QueryType.RANGE:
            matched = [
                record
                for record in self._records
                if query.range_start <= record.field_value(query.target_field) <= query.range_end
            ]
        elif query.qtype is QueryType.AGG_SUM:
            matched = [
                record
                for record in self._records
                if query.range_start <= record.time <= query.range_end
            ]
            aggregate_value = sum(record.value for record in matched)
        else:
            raise ValueError(f"unsupported query type for linear scan fallback: {query.qtype.value}")

        proof = self._proof(query=query, matched=matched)
        return LocalQueryResult(
            records=[] if query.qtype is QueryType.AGG_SUM else matched,
            aggregate_value=aggregate_value,
            exists=exists,
            structure_type=self.structure_type,
            proof=proof,
        )

    def _proof(self, *, query: Query, matched: List[DataRecord]) -> Dict[str, Any]:
        matched_ids = sorted(record.record_id for record in matched)
        proof: Dict[str, Any] = {
            "root": self.root_hash(),
            "proof_type": "linear_scan",
            "query_summary": self._query_summary(query),
            "record_count": len(self._records),
            "scanned_count": len(self._records),
            "matched_root": merkle_root_hex(matched_ids),
            "matched_count": len(matched),
            "scan_transcript_digest": self._scan_transcript_digest(query),
            "scan_commitments": self._scan_commitments(),
        }
        if query.qtype is QueryType.BOOL:
            matched_record_id = matched[0].record_id if matched else None
            proof.update(
                {
                    "matched_record_id": matched_record_id,
                    "leaf_index": self._record_id_positions.get(matched_record_id) if matched_record_id else None,
                    "membership_path": (
                        merkle_path_hex(self._sorted_record_ids, self._record_id_positions[matched_record_id])
                        if matched_record_id
                        else []
                    ),
                }
            )
        if query.qtype is QueryType.AGG_SUM:
            proof["sum_value"] = sum(record.value for record in matched)
        return proof

    def _record_commitments(self) -> List[str]:
        return [self._record_commitment(record) for record in self._records]

    def _scan_commitments(self) -> List[Dict[str, object]]:
        return [
            {
                "offset": index,
                "record_id": record.record_id,
                "commitment": self._record_commitment(record),
            }
            for index, record in enumerate(self._records)
        ]

    def _scan_transcript_digest(self, query: Query) -> str:
        digest = sha256_hex(str(self._query_summary(query)))
        for record in self._records:
            digest = sha256_hex(digest + self._record_commitment(record))
        return digest

    def _record_commitment(self, record: DataRecord) -> str:
        return sha256_hex(
            f"{record.record_id}|{record.hash}|{record.time}|{record.from_addr}|{record.to_addr}|{record.value:.12f}"
        )

    def _query_summary(self, query: Query) -> Dict[str, str]:
        summary = {"type": query.qtype.value}
        if query.qtype is QueryType.BOOL:
            summary["record_id"] = str(query.metadata.get("record_id", ""))
        if query.target_field is not None:
            summary["field"] = query.target_field.value
        if query.exact_value is not None:
            summary["value"] = str(query.exact_value)
        if query.prefix:
            summary["prefix"] = query.prefix
        if query.range_start is not None:
            summary["start"] = str(query.range_start)
        if query.range_end is not None:
            summary["end"] = str(query.range_end)
        if query.aggregate_field is not None:
            summary["aggregate_field"] = query.aggregate_field.value
        return summary
