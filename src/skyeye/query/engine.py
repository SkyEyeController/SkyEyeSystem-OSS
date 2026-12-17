from __future__ import annotations

import time
from typing import Dict, List

from skyeye.bridge.engine import CrossStructureBridge
from skyeye.core.models import (
    DataField,
    DataRecord,
    EpochManifest,
    ProofBundle,
    Query,
    QueryExecutionResult,
    QueryType,
    StructureType,
)
from skyeye.storage.base import EpochStorage, LocalQueryResult
from skyeye.storage.factory import build_local_structure
from skyeye.storage.global_root_index import GlobalRootIndex, manifest_snapshot


class DynamicQueryEngine:
    def __init__(self) -> None:
        self.bridge = CrossStructureBridge()
        self.global_root_index = GlobalRootIndex()
        self._epochs: Dict[int, EpochStorage] = {}

    def ingest_epoch(
        self,
        *,
        epoch_id: int,
        records: List[DataRecord],
        main_structure: StructureType,
        fallback_structure: StructureType = StructureType.LINEAR_SCAN,
    ) -> EpochManifest:
        main_index = build_local_structure(main_structure)
        fallback_index = build_local_structure(fallback_structure)
        main_build_started = time.perf_counter()
        main_build_cpu_started = time.process_time()
        main_index.bulk_load(records)
        main_build_ms = (time.perf_counter() - main_build_started) * 1000.0
        main_build_cpu_ms = (time.process_time() - main_build_cpu_started) * 1000.0
        fallback_build_started = time.perf_counter()
        fallback_build_cpu_started = time.process_time()
        fallback_index.bulk_load(records)
        fallback_build_ms = (time.perf_counter() - fallback_build_started) * 1000.0
        fallback_build_cpu_ms = (time.process_time() - fallback_build_cpu_started) * 1000.0
        manifest = EpochManifest(
            epoch_id=epoch_id,
            main_structure=main_structure,
            fallback_structure=fallback_structure,
            main_root=main_index.root_hash(),
            fallback_root=fallback_index.root_hash(),
            start_time=min((record.time for record in records), default=None),
            end_time=max((record.time for record in records), default=None),
            record_count=len(records),
            metadata={
                "version": 1,
                "main_structure": main_structure.value,
                "fallback_structure": fallback_structure.value,
                "parameters": {
                    "record_schema": ["hash", "time", "from", "to", "value"],
                    "fallback": self._fallback_metadata(fallback_structure),
                    "main": self._structure_metadata(main_structure),
                },
                "main_build_ms": main_build_ms,
                "main_build_cpu_ms": main_build_cpu_ms,
                "fallback_build_ms": fallback_build_ms,
                "fallback_build_cpu_ms": fallback_build_cpu_ms,
                "epoch_build_ms": main_build_ms + fallback_build_ms,
                "epoch_build_cpu_ms": main_build_cpu_ms + fallback_build_cpu_ms,
            },
        )
        self._epochs[epoch_id] = EpochStorage(
            manifest=manifest,
            main_structure=main_index,
            fallback_structure=fallback_index,
            records=list(records),
        )
        self.bridge.register_epoch(manifest)
        self.global_root_index.register(manifest)
        return manifest

    def _fallback_metadata(self, structure_type: StructureType) -> Dict[str, object]:
        if structure_type is StructureType.LINEAR_SCAN:
            return {
                "type": structure_type.value,
                "scan": "full_epoch_records",
                "proof": "linear_scan_transcript",
            }
        return self._structure_metadata(structure_type)

    def _structure_metadata(self, structure_type: StructureType) -> Dict[str, object]:
        if structure_type is StructureType.AUTH_SET:
            return {"type": structure_type.value, "key": "record_id", "leaf_encoding": "sha256(record_id)"}
        if structure_type is StructureType.MERKLE_BPLUS:
            return {"type": structure_type.value, "fields": ["hash", "time", "from", "to", "value"], "order": 8}
        if structure_type is StructureType.MERKLE_TRIE:
            return {"type": structure_type.value, "field": "hash", "radix": 16, "unit": "hex_char"}
        if structure_type is StructureType.FENWICK_TREE:
            return {"type": structure_type.value, "predicate_field": "time", "aggregate_field": "value", "bucket": "distinct_timestamp"}
        if structure_type is StructureType.LINEAR_SCAN:
            return {"type": structure_type.value, "scan": "full_epoch_records"}
        return {"type": structure_type.value}

    def _main_structure_supports_query(self, structure_type: StructureType, query: Query) -> bool:
        """Return whether a query is served by the epoch's optimized main ADS.

        Only the intended workload for each main ADS counts as a main-ADS hit.
        Other query types are routed through the deliberately weaker universal
        fallback path and counted as fallback use.
        """
        if structure_type is StructureType.AUTH_SET:
            return query.qtype is QueryType.BOOL
        if structure_type is StructureType.MERKLE_BPLUS:
            return query.qtype in {QueryType.EXACT, QueryType.RANGE}
        if structure_type is StructureType.MERKLE_TRIE:
            return query.qtype is QueryType.PREFIX_HASH
        if structure_type is StructureType.FENWICK_TREE:
            return query.qtype is QueryType.AGG_SUM
        return False

    def get_epoch_storage(self, epoch_id: int) -> EpochStorage | None:
        return self._epochs.get(epoch_id)

    def execute(self, query: Query) -> QueryExecutionResult:
        # Proof generation follows the paper's full-epoch coverage rule: every
        # epoch in scope contributes either a local ADS proof or a manifest-level
        # disjoint proof. Time pruning is therefore represented in the proof
        # instead of silently dropping epochs before verification.
        manifests = self.global_root_index.scoped_manifests(epoch_scope=query.epoch_scope)
        local_results: List[LocalQueryResult] = []
        hit_epochs: List[int] = []
        disjoint_epochs: List[int] = []
        for manifest in manifests:
            if self._manifest_disjoint(query, manifest):
                local_results.append(
                    LocalQueryResult(
                        records=[],
                        aggregate_value=0.0 if query.qtype is QueryType.AGG_SUM else None,
                        structure_type=manifest.main_structure,
                        proof=self._manifest_disjoint_proof(query, manifest),
                    )
                )
                disjoint_epochs.append(manifest.epoch_id)
                continue

            storage = self._epochs[manifest.epoch_id]
            # Route unsupported query types to the epoch's fallback index.
            main_supports_query = self._main_structure_supports_query(manifest.main_structure, query)
            structure = storage.main_structure if main_supports_query else storage.fallback_structure
            local = structure.execute(query)
            local.used_fallback = not main_supports_query
            status = self._local_status(query, local)
            local.proof = {
                "epoch_id": manifest.epoch_id,
                "status": status,
                "structure_type": local.structure_type.value,
                "used_fallback": local.used_fallback,
                "main_root": manifest.main_root,
                "fallback_root": manifest.fallback_root,
                "manifest": manifest_snapshot(manifest),
                "proof": local.proof,
            }
            local_results.append(local)
            matched_count = int(local.proof.get("matched_count", 0)) if isinstance(local.proof, dict) else 0
            if local.records or local.exists or local.aggregate_value is not None or matched_count > 0:
                hit_epochs.append(manifest.epoch_id)

        result = self._merge(query, manifests, local_results, hit_epochs, disjoint_epochs)
        return result

    def _manifest_disjoint(self, query: Query, manifest: EpochManifest) -> bool:
        if query.qtype not in {QueryType.RANGE, QueryType.AGG_SUM}:
            return False
        if query.target_field is not DataField.TIME:
            return False
        if manifest.start_time is None or manifest.end_time is None:
            return False
        return manifest.end_time < query.range_start or manifest.start_time > query.range_end

    def _manifest_disjoint_proof(self, query: Query, manifest: EpochManifest) -> Dict[str, object]:
        return {
            "epoch_id": manifest.epoch_id,
            "status": "disjoint",
            "structure_type": "manifest",
            "used_fallback": False,
            "main_root": manifest.main_root,
            "fallback_root": manifest.fallback_root,
            "manifest": manifest_snapshot(manifest),
            "proof": {
                "proof_type": "manifest_disjoint",
                "query_time_start": query.range_start,
                "query_time_end": query.range_end,
                "epoch_time_start": manifest.start_time,
                "epoch_time_end": manifest.end_time,
                "matched_root": "",
                "matched_count": 0,
                "sum_value": 0.0 if query.qtype is QueryType.AGG_SUM else None,
            },
        }

    def _local_status(self, query: Query, local: LocalQueryResult) -> str:
        if query.qtype is QueryType.AGG_SUM:
            return "agg"
        if local.records or local.exists:
            return "hit"
        matched_count = int(local.proof.get("matched_count", 0)) if isinstance(local.proof, dict) else 0
        return "hit" if matched_count > 0 else "empty"

    def _merge(
        self,
        query: Query,
        manifests: List[EpochManifest],
        local_results: List[LocalQueryResult],
        hit_epochs: List[int],
        disjoint_epochs: List[int],
    ) -> QueryExecutionResult:
        # ProofBundle keeps the layered proof layout explicit: one global proof
        # for epoch selection plus one local proof per selected epoch.
        proof = ProofBundle(
            global_epoch_proof=self.global_root_index.build_proof(manifests, reason=query.qtype.value),
            local_epoch_proofs=[result.proof for result in local_results],
            verification_root=self.global_root_index.root_hash(),
            metadata={"hit_epochs": hit_epochs, "disjoint_epochs": disjoint_epochs},
        )
        metadata = {
            "covered_epochs": [manifest.epoch_id for manifest in manifests],
            "hit_epochs": hit_epochs,
            "disjoint_epochs": disjoint_epochs,
            "local_structures": [
                result.proof.get("structure_type", result.structure_type.value)
                if isinstance(result.proof, dict)
                else result.structure_type.value
                for result in local_results
            ],
            "fallback_count": sum(1 for result in local_results if result.used_fallback),
            "epoch_statuses": {
                result.proof.get("epoch_id"): result.proof.get("status")
                for result in local_results
                if isinstance(result.proof, dict)
            },
        }

        if query.qtype is QueryType.BOOL:
            exists = any(result.exists for result in local_results)
            records = []
            record_origins: List[int] = []
            for result in local_results:
                records.extend(result.records)
            for manifest, result in zip(manifests, local_results):
                record_origins.extend([manifest.epoch_id] * len(result.records))
            metadata["record_origins"] = record_origins
            return QueryExecutionResult(query=query, exists=exists, records=records, proof=proof, metadata=metadata)

        if query.qtype in {QueryType.EXACT, QueryType.PREFIX_HASH, QueryType.RANGE}:
            records: List[DataRecord] = []
            record_origins: List[int] = []
            for manifest, result in zip(manifests, local_results):
                records.extend(result.records)
                record_origins.extend([manifest.epoch_id] * len(result.records))
            metadata["record_origins"] = record_origins
            return QueryExecutionResult(query=query, records=records, proof=proof, metadata=metadata)

        if query.qtype is QueryType.AGG_SUM:
            aggregate_value = sum(
                result.aggregate_value or 0.0
                for result in local_results
            )
            return QueryExecutionResult(
                query=query,
                records=[],
                aggregate_value=aggregate_value,
                proof=proof,
                metadata=metadata,
            )

        raise ValueError(f"unsupported query type: {query.qtype.value}")
