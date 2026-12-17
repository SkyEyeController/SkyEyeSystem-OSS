from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from skyeye.core.models import DataRecord
from skyeye.core.models import QueryExecutionResult, QueryType
from skyeye.storage.global_root_index import GlobalRootIndex, manifest_snapshot
from skyeye.storage.hashing import merkle_root_hex, sha256_hex, stable_dict_digest, verify_merkle_path_hex


@dataclass
class VerificationReport:
    ok: bool
    checks: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class QueryResultVerifier:
    def __init__(self, global_root_index: GlobalRootIndex) -> None:
        self.global_root_index = global_root_index

    def verify(self, result: QueryExecutionResult) -> VerificationReport:
        # This verifier checks the consistency of the current prototype proof
        # format. It is intentionally lighter than a production-grade ADS
        # verifier, but it already enforces the layered proof contract.
        report = VerificationReport(ok=True)
        proof = result.proof
        if proof is None:
            report.ok = False
            report.errors.append("missing proof bundle")
            return report

        expected_global_root = self.global_root_index.root_hash()
        if proof.verification_root != expected_global_root:
            report.ok = False
            report.errors.append("verification_root mismatch")
        else:
            report.checks.append("verification_root matches current global root")

        global_epoch_proof = proof.global_epoch_proof or {}
        if global_epoch_proof.get("root") != expected_global_root:
            report.ok = False
            report.errors.append("global epoch proof root mismatch")
        else:
            report.checks.append("global epoch proof root matches")

        covered_epochs = result.metadata.get("covered_epochs", [])
        expected_covered_epochs = [
            manifest.epoch_id
            for manifest in self.global_root_index.manifests()
            if result.query.epoch_scope.contains(manifest.epoch_id)
        ]
        if covered_epochs != expected_covered_epochs:
            report.ok = False
            report.errors.append("covered epoch list does not match query epoch scope")
        else:
            report.checks.append("covered epochs satisfy full epoch coverage")

        if global_epoch_proof.get("covered_epochs", []) != covered_epochs:
            report.ok = False
            report.errors.append("covered epoch list mismatch between result metadata and global proof")
        else:
            report.checks.append("covered epochs match global proof")

        self._verify_global_manifest_proof(global_epoch_proof, report)

        local_epoch_proofs = proof.local_epoch_proofs or []
        local_epoch_ids = [local_proof.get("epoch_id") for local_proof in local_epoch_proofs]
        if local_epoch_ids != covered_epochs:
            report.ok = False
            report.errors.append("local proof epochs do not exactly match covered epochs")
        else:
            report.checks.append("local proof epochs exactly match covered epochs")

        for local_proof in local_epoch_proofs:
            self._verify_local_proof(local_proof, report)

        self._verify_result_shape(result, report)
        return report

    def _verify_global_manifest_proof(self, global_epoch_proof: Dict[str, Any], report: VerificationReport) -> None:
        all_epoch_manifests = global_epoch_proof.get("all_epoch_manifests", {})
        actual_manifests = self.global_root_index.manifests()
        if len(all_epoch_manifests) != len(actual_manifests):
            report.ok = False
            report.errors.append("global proof does not carry every epoch manifest")
            return

        for manifest in actual_manifests:
            snapshot = all_epoch_manifests.get(manifest.epoch_id) or all_epoch_manifests.get(str(manifest.epoch_id))
            expected_snapshot = manifest_snapshot(manifest)
            if snapshot != expected_snapshot:
                report.ok = False
                report.errors.append(f"epoch {manifest.epoch_id} manifest snapshot mismatch")
            else:
                report.checks.append(f"epoch {manifest.epoch_id} manifest snapshot verifies")

    def _verify_local_proof(self, local_proof: Dict[str, Any], report: VerificationReport) -> None:
        epoch_id = local_proof.get("epoch_id")
        structure_type = local_proof.get("structure_type")
        used_fallback = local_proof.get("used_fallback", False)
        payload = local_proof.get("proof", {})
        status = local_proof.get("status")
        manifests = {manifest.epoch_id: manifest for manifest in self.global_root_index.manifests()}
        manifest = manifests.get(epoch_id)
        if manifest is None:
            report.ok = False
            report.errors.append(f"epoch {epoch_id} missing from global root index")
            return

        if local_proof.get("manifest") != manifest_snapshot(manifest):
            report.ok = False
            report.errors.append(f"epoch {epoch_id} local manifest snapshot mismatch")
        else:
            report.checks.append(f"epoch {epoch_id} local manifest snapshot verifies")

        if status == "disjoint":
            self._verify_manifest_disjoint(payload, epoch_id, report)
            return

        expected_root = manifest.fallback_root if used_fallback else manifest.main_root
        if payload.get("root") != expected_root:
            report.ok = False
            report.errors.append(f"epoch {epoch_id} local root mismatch for {structure_type}")
        else:
            report.checks.append(f"epoch {epoch_id} local root matches {structure_type}")

    def _verify_manifest_disjoint(self, payload: Dict[str, Any], epoch_id: int, report: VerificationReport) -> None:
        if payload.get("proof_type") != "manifest_disjoint":
            report.ok = False
            report.errors.append(f"epoch {epoch_id} disjoint proof has wrong proof_type")
            return
        q_start = payload.get("query_time_start")
        q_end = payload.get("query_time_end")
        e_start = payload.get("epoch_time_start")
        e_end = payload.get("epoch_time_end")
        if e_start is None or e_end is None or q_start is None or q_end is None:
            report.ok = False
            report.errors.append(f"epoch {epoch_id} disjoint proof is missing time bounds")
            return
        if e_end < q_start or e_start > q_end:
            report.checks.append(f"epoch {epoch_id} manifest disjoint time bounds verify")
        else:
            report.ok = False
            report.errors.append(f"epoch {epoch_id} manifest disjoint time bounds overlap query")

    def _verify_result_shape(self, result: QueryExecutionResult, report: VerificationReport) -> None:
        query = result.query
        self._verify_structure_proofs(result, report)
        if query.qtype is QueryType.BOOL:
            expected_exists = bool(result.records)
            if result.exists != expected_exists:
                report.ok = False
                report.errors.append("bool result.exists does not match returned records")
            else:
                report.checks.append("bool result existence flag matches returned records")
            self._verify_bool_membership_paths(result, report)
            self._verify_matched_counts(result, report)
            return

        if query.qtype is QueryType.AGG_SUM:
            local_epoch_proofs = result.proof.local_epoch_proofs if result.proof else []
            per_epoch_sums: List[float] = []
            for local_proof in local_epoch_proofs:
                payload = local_proof.get("proof", {})
                epoch_id = local_proof.get("epoch_id")
                if local_proof.get("status") == "disjoint":
                    per_epoch_sums.append(0.0)
                    report.checks.append(f"epoch {epoch_id} agg_sum disjoint contributes zero")
                    continue
                sum_value = payload.get("sum_value")
                if sum_value is None:
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} agg_sum proof is missing sum_value")
                else:
                    per_epoch_sums.append(float(sum_value))
                    report.checks.append(f"epoch {epoch_id} agg_sum proof carries sum_value")
            expected_total = sum(per_epoch_sums)
            if result.aggregate_value is None:
                report.ok = False
                report.errors.append("agg_sum missing aggregate_value")
            elif abs(result.aggregate_value - expected_total) > 1e-9:
                report.ok = False
                report.errors.append("agg_sum aggregate_value does not match per-epoch sums")
            else:
                report.checks.append("agg_sum aggregate_value matches per-epoch sums")
            return

        grouped_records = self._group_records_by_epoch(result)
        for local_proof in result.proof.local_epoch_proofs if result.proof else []:
            if local_proof.get("status") == "disjoint":
                continue
            payload = local_proof.get("proof", {})
            matched_root = payload.get("matched_root")
            epoch_id = local_proof.get("epoch_id")
            epoch_records = grouped_records.get(epoch_id, [])
            expected_root = merkle_root_hex(sorted(record.record_id for record in epoch_records))
            if matched_root != expected_root:
                report.ok = False
                report.errors.append(f"epoch {local_proof.get('epoch_id')} matched_root mismatch")
            else:
                report.checks.append(f"epoch {local_proof.get('epoch_id')} matched_root is internally consistent")
            if payload.get("matched_count") != len(epoch_records):
                report.ok = False
                report.errors.append(f"epoch {epoch_id} matched_count mismatch")
            else:
                report.checks.append(f"epoch {epoch_id} matched_count matches returned records")

    def _group_records_by_epoch(self, result: QueryExecutionResult) -> Dict[int, List[DataRecord]]:
        origins = result.metadata.get("record_origins", [])
        grouped: Dict[int, List[DataRecord]] = {}
        for origin, record in zip(origins, result.records):
            grouped.setdefault(origin, []).append(record)
        return grouped

    def _verify_matched_counts(self, result: QueryExecutionResult, report: VerificationReport) -> None:
        grouped_records = self._group_records_by_epoch(result)
        for local_proof in result.proof.local_epoch_proofs if result.proof else []:
            if local_proof.get("status") == "disjoint":
                continue
            epoch_id = local_proof.get("epoch_id")
            payload = local_proof.get("proof", {})
            epoch_records = grouped_records.get(epoch_id, [])
            expected_root = merkle_root_hex(sorted(record.record_id for record in epoch_records))
            if payload.get("matched_root") != expected_root:
                report.ok = False
                report.errors.append(f"epoch {epoch_id} matched_root mismatch")
            else:
                report.checks.append(f"epoch {epoch_id} matched_root is internally consistent")
            if payload.get("matched_count") != len(epoch_records):
                report.ok = False
                report.errors.append(f"epoch {epoch_id} matched_count mismatch")
            else:
                report.checks.append(f"epoch {epoch_id} matched_count matches returned records")

    def _verify_bool_membership_paths(self, result: QueryExecutionResult, report: VerificationReport) -> None:
        for local_proof in result.proof.local_epoch_proofs if result.proof else []:
            if local_proof.get("status") == "disjoint":
                continue
            payload = local_proof.get("proof", {})
            epoch_id = local_proof.get("epoch_id")
            proof_type = payload.get("proof_type")
            matched_record_id = payload.get("matched_record_id")
            membership_path = payload.get("membership_path")
            if proof_type == "auth_set_membership":
                root = payload.get("root")
                if matched_record_id is None:
                    report.checks.append(f"epoch {epoch_id} bool proof is a non-membership result")
                    continue
                if not isinstance(membership_path, list):
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} bool membership path missing")
                    continue
                if not verify_merkle_path_hex(str(matched_record_id), membership_path, str(root)):
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} bool membership path verification failed")
                else:
                    report.checks.append(f"epoch {epoch_id} bool membership path verifies against auth_set root")
            elif proof_type == "bool_membership":
                record_id_root = payload.get("record_id_root")
                if matched_record_id is None:
                    report.checks.append(f"epoch {epoch_id} bplus bool proof is a non-membership result")
                    continue
                if not isinstance(membership_path, list):
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} bplus bool membership path missing")
                    continue
                if not verify_merkle_path_hex(str(matched_record_id), membership_path, str(record_id_root)):
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} bplus bool membership path verification failed")
                else:
                    report.checks.append(f"epoch {epoch_id} bplus bool membership path verifies against auxiliary root")

    def _verify_structure_proofs(self, result: QueryExecutionResult, report: VerificationReport) -> None:
        for local_proof in result.proof.local_epoch_proofs if result.proof else []:
            if local_proof.get("status") == "disjoint":
                continue
            payload = local_proof.get("proof", {})
            proof_type = payload.get("proof_type")
            epoch_id = local_proof.get("epoch_id")
            if proof_type == "prefix_trie":
                self._verify_trie_path(payload, epoch_id, report)
            elif proof_type == "fenwick_sum":
                self._verify_fenwick_sum(payload, epoch_id, report)
            elif proof_type in {"exact", "range", "agg_sum_scan", "prefix_range", "bool_membership"}:
                self._verify_bplus_path(payload, epoch_id, report)
            elif proof_type == "linear_scan":
                self._verify_linear_scan(payload, epoch_id, report)

    def _verify_linear_scan(self, payload: Dict[str, Any], epoch_id: int, report: VerificationReport) -> None:
        commitments = payload.get("scan_commitments", [])
        commitment_values = [
            str(item.get("commitment", ""))
            for item in commitments
        ]
        expected_root = merkle_root_hex(commitment_values)
        if expected_root != payload.get("root"):
            report.ok = False
            report.errors.append(f"epoch {epoch_id} linear scan commitment root mismatch")
        else:
            report.checks.append(f"epoch {epoch_id} linear scan commitment root verifies")
        if payload.get("scanned_count") != payload.get("record_count"):
            report.ok = False
            report.errors.append(f"epoch {epoch_id} linear scan did not cover all records")
        else:
            report.checks.append(f"epoch {epoch_id} linear scan covers full epoch")
        if len(commitments) != int(payload.get("record_count", 0) or 0):
            report.ok = False
            report.errors.append(f"epoch {epoch_id} linear scan commitment count mismatch")
        else:
            report.checks.append(f"epoch {epoch_id} linear scan commitment count matches records")

    def _verify_trie_path(self, payload: Dict[str, Any], epoch_id: int, report: VerificationReport) -> None:
        path_proof = payload.get("path_proof", [])
        if not path_proof:
            report.checks.append(f"epoch {epoch_id} trie proof has empty traversal path")
            return

        for index, step in enumerate(path_proof):
            child_hashes = dict(step.get("child_hashes", {}))
            terminal_root = str(step.get("terminal_root", ""))
            expected_hash = sha256_hex(
                f"trie|{step.get('node_id')}|{sorted(child_hashes.items())}|{terminal_root}"
            )
            if expected_hash != step.get("node_hash"):
                report.ok = False
                report.errors.append(f"epoch {epoch_id} trie node hash mismatch at depth {index}")
            else:
                report.checks.append(f"epoch {epoch_id} trie node hash verifies at depth {index}")

            edge = step.get("edge")
            if index + 1 < len(path_proof):
                next_hash = path_proof[index + 1].get("node_hash")
                if child_hashes.get(edge) != next_hash:
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} trie edge linkage mismatch at depth {index}")
                else:
                    report.checks.append(f"epoch {epoch_id} trie edge linkage verifies at depth {index}")
            elif payload.get("matched_count", 0) == 0:
                if edge in child_hashes:
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} trie miss proof still contains traversed edge")
                else:
                    report.checks.append(f"epoch {epoch_id} trie miss proof confirms missing edge")
            else:
                prefix_node_hash = payload.get("prefix_node_hash")
                if child_hashes.get(edge) != prefix_node_hash:
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} trie prefix node linkage mismatch")
                else:
                    report.checks.append(f"epoch {epoch_id} trie prefix node linkage verifies")

        prefix_node_hash = payload.get("prefix_node_hash")
        if prefix_node_hash is not None:
            prefix_child_hashes = dict(payload.get("prefix_node_child_hashes", {}))
            prefix_terminal_root = str(payload.get("prefix_node_terminal_root", ""))
            expected_prefix_hash = sha256_hex(
                f"trie|{payload.get('prefix_node_id')}|{sorted(prefix_child_hashes.items())}|{prefix_terminal_root}"
            )
            if expected_prefix_hash != prefix_node_hash:
                report.ok = False
                report.errors.append(f"epoch {epoch_id} trie prefix node hash mismatch")
            else:
                report.checks.append(f"epoch {epoch_id} trie prefix node hash verifies")
        if path_proof[0].get("node_hash") != payload.get("root"):
            report.ok = False
            report.errors.append(f"epoch {epoch_id} trie root does not match path origin")
        else:
            report.checks.append(f"epoch {epoch_id} trie path origin matches local root")

    def _verify_fenwick_sum(self, payload: Dict[str, Any], epoch_id: int, report: VerificationReport) -> None:
        root = str(payload.get("root", ""))
        right_index = int(payload.get("right_prefix_index", 0) or 0)
        left_index = int(payload.get("left_prefix_index", 0) or 0)
        right_accesses = payload.get("right_accesses", [])
        left_accesses = payload.get("left_accesses", [])
        right_value = self._verify_fenwick_accesses(right_accesses, right_index, root, epoch_id, "right", report)
        left_value = self._verify_fenwick_accesses(left_accesses, left_index, root, epoch_id, "left", report)
        sum_value = float(payload.get("sum_value", 0.0) or 0.0)
        if abs(sum_value - (right_value - left_value)) > 1e-9:
            report.ok = False
            report.errors.append(f"epoch {epoch_id} fenwick sum_value mismatch")
        else:
            report.checks.append(f"epoch {epoch_id} fenwick sum_value matches prefix difference")

    def _verify_fenwick_accesses(
        self,
        accesses: List[Dict[str, Any]],
        prefix_index: int,
        root: str,
        epoch_id: int,
        side: str,
        report: VerificationReport,
    ) -> float:
        expected_index = prefix_index
        aggregate = 0.0
        for access in accesses:
            node_index = int(access.get("node_index", 0) or 0)
            slot_start = int(access.get("slot_start", 0) or 0)
            slot_end = int(access.get("slot_end", 0) or 0)
            node_value = float(access.get("node_value", 0.0) or 0.0)
            expected_lowbit = node_index & -node_index
            expected_slot_start = node_index - expected_lowbit + 1
            if node_index != expected_index:
                report.ok = False
                report.errors.append(f"epoch {epoch_id} fenwick {side} access order mismatch at node {node_index}")
            else:
                report.checks.append(f"epoch {epoch_id} fenwick {side} access order verifies at node {node_index}")
            if slot_start != expected_slot_start or slot_end != node_index:
                report.ok = False
                report.errors.append(f"epoch {epoch_id} fenwick {side} node range mismatch at node {node_index}")
            else:
                report.checks.append(f"epoch {epoch_id} fenwick {side} node range verifies at node {node_index}")

            node_leaf = str(access.get("node_leaf", ""))
            node_path = access.get("node_path", [])
            if not verify_merkle_path_hex(node_leaf, node_path, root):
                report.ok = False
                report.errors.append(f"epoch {epoch_id} fenwick {side} node path verification failed at node {node_index}")
            else:
                report.checks.append(f"epoch {epoch_id} fenwick {side} node path verifies at node {node_index}")

            aggregate += node_value
            expected_index -= expected_lowbit

        if expected_index != 0:
            report.ok = False
            report.errors.append(f"epoch {epoch_id} fenwick {side} prefix decomposition incomplete")
        elif prefix_index > 0:
            report.checks.append(f"epoch {epoch_id} fenwick {side} prefix decomposition completes")
        return aggregate

    def _verify_bplus_path(self, payload: Dict[str, Any], epoch_id: int, report: VerificationReport) -> None:
        field_roots = payload.get("field_roots", {})
        aux_roots = payload.get("aux_roots", {})
        if not field_roots:
            report.ok = False
            report.errors.append(f"epoch {epoch_id} bplus proof missing field_roots")
            return
        expected_root = stable_dict_digest(
            [
                *((str(field_name), str(field_root)) for field_name, field_root in field_roots.items()),
                *((str(aux_name), str(aux_root)) for aux_name, aux_root in aux_roots.items()),
            ]
        )
        if expected_root != payload.get("root"):
            report.ok = False
            report.errors.append(f"epoch {epoch_id} bplus structure root mismatch")
        else:
            report.checks.append(f"epoch {epoch_id} bplus structure root verifies")

        record_id_root = payload.get("record_id_root")
        if payload.get("proof_type") == "bool_membership":
            if aux_roots.get("record_id_membership") != record_id_root:
                report.ok = False
                report.errors.append(f"epoch {epoch_id} bplus bool auxiliary root mismatch")
            else:
                report.checks.append(f"epoch {epoch_id} bplus bool auxiliary root verifies")
            return

        leaf_proof = payload.get("leaf_proof", [])
        path_proof = payload.get("path_proof", [])
        if not leaf_proof:
            report.checks.append(f"epoch {epoch_id} bplus proof has no leaf traversal")
            return

        for index, leaf in enumerate(leaf_proof):
            next_leaf_id = leaf.get("next_leaf_id")
            encoded_next_leaf_id = next_leaf_id if next_leaf_id is not None else -1
            expected_leaf_hash = sha256_hex(
                f"leaf|{leaf.get('node_id')}|{leaf.get('keys', [])}|{leaf.get('bucket_roots', [])}|{encoded_next_leaf_id}"
            )
            if expected_leaf_hash != leaf.get("node_hash"):
                report.ok = False
                report.errors.append(f"epoch {epoch_id} bplus leaf hash mismatch for node {leaf.get('node_id')}")
            else:
                report.checks.append(f"epoch {epoch_id} bplus leaf hash verifies for node {leaf.get('node_id')}")
            if index + 1 < len(leaf_proof):
                expected_next_leaf = leaf_proof[index + 1].get("node_id")
                if next_leaf_id != expected_next_leaf:
                    report.ok = False
                    report.errors.append(f"epoch {epoch_id} bplus leaf chain mismatch at node {leaf.get('node_id')}")
                else:
                    report.checks.append(f"epoch {epoch_id} bplus leaf chain verifies at node {leaf.get('node_id')}")

        child_hash = leaf_proof[0].get("node_hash")
        for step in reversed(path_proof):
            child_index = int(step.get("child_index", -1))
            child_hashes = list(step.get("child_hashes", []))
            if child_index < 0 or child_index >= len(child_hashes):
                report.ok = False
                report.errors.append(f"epoch {epoch_id} bplus child_index out of bounds for node {step.get('node_id')}")
                return
            if child_hashes[child_index] != child_hash:
                report.ok = False
                report.errors.append(f"epoch {epoch_id} bplus child linkage mismatch for node {step.get('node_id')}")
            else:
                report.checks.append(f"epoch {epoch_id} bplus child linkage verifies for node {step.get('node_id')}")
            expected_node_hash = sha256_hex(
                f"internal|{step.get('node_id')}|{step.get('separator_keys', [])}|{child_hashes}"
            )
            if expected_node_hash != step.get("node_hash"):
                report.ok = False
                report.errors.append(f"epoch {epoch_id} bplus internal hash mismatch for node {step.get('node_id')}")
            else:
                report.checks.append(f"epoch {epoch_id} bplus internal hash verifies for node {step.get('node_id')}")
            child_hash = step.get("node_hash")

        query_summary = payload.get("query_summary", {})
        field_name = query_summary.get("field")
        if field_name is not None and path_proof:
            if field_roots.get(field_name) != path_proof[0].get("node_hash"):
                report.ok = False
                report.errors.append(f"epoch {epoch_id} bplus field root mismatch for field {field_name}")
            else:
                report.checks.append(f"epoch {epoch_id} bplus field root verifies for field {field_name}")
