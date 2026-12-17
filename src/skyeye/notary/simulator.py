from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from skyeye.core.models import EpochManifest
from skyeye.storage.global_root_index import manifest_commitment, metadata_digest
from skyeye.storage.hashing import sha256_hex


@dataclass(frozen=True)
class AnchorCommitment:
    anchor_type: str
    anchor_id: str
    payload_root: str
    tx_hash: str
    block_number: int
    confirmations: int
    gas_used: int
    calldata_bytes: int
    submit_latency_ms: float
    inclusion_latency_ms: float
    finality_latency_ms: float
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class AnchorReceipt:
    accepted: bool
    commitment: AnchorCommitment
    notes: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ChainState:
    chain_id: int
    head_block: int
    finalized_block: int
    total_transactions: int
    total_anchor_gas: int


@dataclass(frozen=True)
class ChainProfile:
    name: str
    chain_id: int
    base_block_time_ms: float
    confirmations_required: int
    base_submit_latency_ms: float
    gas_per_calldata_byte: int
    congestion_factor: float


CHAIN_PROFILES: Dict[str, ChainProfile] = {
    "local": ChainProfile(
        name="local",
        chain_id=1337,
        base_block_time_ms=1200.0,
        confirmations_required=2,
        base_submit_latency_ms=35.0,
        gas_per_calldata_byte=18,
        congestion_factor=1.0,
    ),
    "ethereum": ChainProfile(
        name="ethereum",
        chain_id=1,
        base_block_time_ms=12000.0,
        confirmations_required=2,
        base_submit_latency_ms=90.0,
        gas_per_calldata_byte=20,
        congestion_factor=1.3,
    ),
    "bsc": ChainProfile(
        name="bsc",
        chain_id=56,
        base_block_time_ms=3000.0,
        confirmations_required=2,
        base_submit_latency_ms=60.0,
        gas_per_calldata_byte=17,
        congestion_factor=1.1,
    ),
    "polygon": ChainProfile(
        name="polygon",
        chain_id=137,
        base_block_time_ms=2200.0,
        confirmations_required=5,
        base_submit_latency_ms=55.0,
        gas_per_calldata_byte=16,
        congestion_factor=1.2,
    ),
}


class BlockchainAnchorSimulator:
    """轻量的链上存证模拟器。

    该模拟器不依赖真实节点，而是用确定性的“提交-打包-确认”流程
    生成链上收据，用于把区块链锚定环节纳入性能评测。
    """

    def __init__(
        self,
        *,
        chain_profile: str = "local",
    ) -> None:
        profile = CHAIN_PROFILES.get(chain_profile)
        if profile is None:
            raise ValueError(f"unsupported chain profile: {chain_profile}")
        self.profile = profile
        self.chain_id = profile.chain_id
        self.base_block_time_ms = profile.base_block_time_ms
        self.confirmations_required = profile.confirmations_required
        self.base_submit_latency_ms = profile.base_submit_latency_ms
        self._head_block = 0
        self._finalized_block = 0
        self._nonce = 0
        self._commitments: List[AnchorCommitment] = []

    def anchor_epoch_manifest(
        self,
        manifest: EpochManifest,
        global_root: str,
        *,
        payload_bytes_hint: int = 0,
        activity_score: float = 1.0,
    ) -> AnchorReceipt:
        anchor_id = f"epoch-{manifest.epoch_id}"
        payload_root = sha256_hex(f"{manifest_commitment(manifest)}|{global_root}")
        metadata = {
            "epoch_id": manifest.epoch_id,
            "main_structure": manifest.main_structure.value,
            "fallback_structure": manifest.fallback_structure.value,
            "metadata_digest": metadata_digest(manifest.metadata),
            "global_root_at_anchor": global_root,
        }
        base_bytes = 96 + manifest.record_count * 2 + payload_bytes_hint
        commitment = self._commit(
            anchor_type="epoch_manifest",
            anchor_id=anchor_id,
            payload_root=payload_root,
            payload_bytes=max(96, base_bytes),
            activity_score=activity_score + manifest.record_count / 100.0,
            metadata=metadata,
        )
        return AnchorReceipt(accepted=True, commitment=commitment, notes=["epoch manifest anchored"])

    def anchor_global_root(
        self,
        global_root: str,
        related_epochs: List[int],
        *,
        payload_bytes_hint: int = 0,
        activity_score: float = 1.0,
    ) -> AnchorReceipt:
        anchor_id = f"global-root-{len(self._commitments) + 1}"
        payload_root = sha256_hex(global_root + "|" + ",".join(str(epoch_id) for epoch_id in related_epochs))
        metadata = {
            "global_root": global_root,
            "related_epochs": list(related_epochs),
        }
        base_bytes = 80 + len(related_epochs) * 24 + payload_bytes_hint
        commitment = self._commit(
            anchor_type="global_root",
            anchor_id=anchor_id,
            payload_root=payload_root,
            payload_bytes=max(80, base_bytes),
            activity_score=activity_score + len(related_epochs) * 0.35,
            metadata=metadata,
        )
        return AnchorReceipt(accepted=True, commitment=commitment, notes=["global root anchored"])

    def anchor_query_audit(
        self,
        *,
        audit_id: str,
        query_type: str,
        proof_bytes: int,
        fallback_count: int,
        covered_epochs: List[int],
        result_count: int,
    ) -> AnchorReceipt:
        payload_root = sha256_hex(
            "|".join(
                [
                    audit_id,
                    query_type,
                    str(proof_bytes),
                    str(fallback_count),
                    ",".join(str(epoch_id) for epoch_id in covered_epochs),
                    str(result_count),
                ]
            )
        )
        metadata = {
            "query_type": query_type,
            "proof_bytes": proof_bytes,
            "fallback_count": fallback_count,
            "covered_epochs": list(covered_epochs),
            "result_count": result_count,
        }
        payload_bytes = 72 + proof_bytes // 12 + len(covered_epochs) * 20 + result_count * 6
        activity_score = 1.0 + fallback_count * 1.1 + len(covered_epochs) * 0.25 + proof_bytes / 4096.0
        commitment = self._commit(
            anchor_type="query_audit",
            anchor_id=audit_id,
            payload_root=payload_root,
            payload_bytes=max(72, payload_bytes),
            activity_score=activity_score,
            metadata=metadata,
        )
        return AnchorReceipt(accepted=True, commitment=commitment, notes=["query audit anchored"])

    def history(self) -> List[AnchorCommitment]:
        return list(self._commitments)

    def chain_state(self) -> ChainState:
        return ChainState(
            chain_id=self.chain_id,
            head_block=self._head_block,
            finalized_block=self._finalized_block,
            total_transactions=len(self._commitments),
            total_anchor_gas=sum(item.gas_used for item in self._commitments),
        )

    def _commit(
        self,
        *,
        anchor_type: str,
        anchor_id: str,
        payload_root: str,
        payload_bytes: int,
        activity_score: float,
        metadata: Dict[str, object],
    ) -> AnchorCommitment:
        self._nonce += 1
        self._head_block += 1
        tx_hash = sha256_hex(f"{self.chain_id}|{self._nonce}|{anchor_type}|{anchor_id}|{payload_root}")
        calldata_bytes = max(32, payload_bytes)
        gas_used = 21_000 + calldata_bytes * self.profile.gas_per_calldata_byte + len(metadata) * 210
        gas_pressure = gas_used / 10_000.0
        submit_latency_ms = self.base_submit_latency_ms + self.profile.congestion_factor * (4.0 + gas_pressure + activity_score)
        inclusion_latency_ms = self.base_block_time_ms + self.profile.congestion_factor * (
            float((self._nonce * 13) % 125) + gas_pressure * 14.0 + activity_score * 22.0
        )
        finality_latency_ms = inclusion_latency_ms + self.confirmations_required * self.base_block_time_ms
        self._finalized_block = max(self._finalized_block, self._head_block - self.confirmations_required)

        commitment = AnchorCommitment(
            anchor_type=anchor_type,
            anchor_id=anchor_id,
            payload_root=payload_root,
            tx_hash=tx_hash,
            block_number=self._head_block,
            confirmations=self.confirmations_required,
            gas_used=gas_used,
            calldata_bytes=calldata_bytes,
            submit_latency_ms=submit_latency_ms,
            inclusion_latency_ms=inclusion_latency_ms,
            finality_latency_ms=finality_latency_ms,
            metadata=metadata,
        )
        self._commitments.append(commitment)
        return commitment
