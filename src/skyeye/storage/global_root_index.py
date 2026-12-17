from __future__ import annotations

import json
from typing import Dict, List

from skyeye.core.models import EpochManifest, EpochScope
from skyeye.storage.hashing import merkle_root_hex, sha256_hex


def metadata_digest(metadata: Dict[str, object]) -> str:
    return sha256_hex(json.dumps(metadata, default=str, sort_keys=True, separators=(",", ":")))


def manifest_commitment(manifest: EpochManifest) -> str:
    return sha256_hex(
        "|".join(
            [
                str(manifest.epoch_id),
                manifest.main_structure.value,
                manifest.fallback_structure.value,
                manifest.main_root,
                manifest.fallback_root,
                str(manifest.start_time),
                str(manifest.end_time),
                str(manifest.record_count),
                metadata_digest(manifest.metadata),
            ]
        )
    )


def manifest_snapshot(manifest: EpochManifest) -> Dict[str, object]:
    return {
        "epoch_id": manifest.epoch_id,
        "main_structure": manifest.main_structure.value,
        "fallback_structure": manifest.fallback_structure.value,
        "main_root": manifest.main_root,
        "fallback_root": manifest.fallback_root,
        "start_time": manifest.start_time,
        "end_time": manifest.end_time,
        "record_count": manifest.record_count,
        "metadata": dict(manifest.metadata),
        "metadata_digest": metadata_digest(manifest.metadata),
        "manifest": manifest_commitment(manifest),
    }


class GlobalRootIndex:
    def __init__(self) -> None:
        self._manifests: Dict[int, EpochManifest] = {}

    def register(self, manifest: EpochManifest) -> None:
        self._manifests[manifest.epoch_id] = manifest

    def manifests(self) -> List[EpochManifest]:
        return [self._manifests[epoch_id] for epoch_id in sorted(self._manifests)]

    def root_hash(self) -> str:
        return merkle_root_hex([manifest_commitment(manifest) for manifest in self.manifests()])

    def scoped_manifests(self, *, epoch_scope: EpochScope) -> List[EpochManifest]:
        return [
            manifest
            for manifest in self.manifests()
            if epoch_scope.contains(manifest.epoch_id)
        ]

    def build_proof(self, covered_manifests: List[EpochManifest], *, reason: str) -> Dict[str, object]:
        return {
            "root": self.root_hash(),
            "proof_type": "global_epoch_root_index",
            "reason": reason,
            "covered_epochs": [manifest.epoch_id for manifest in covered_manifests],
            "all_epoch_manifests": {
                manifest.epoch_id: manifest_snapshot(manifest)
                for manifest in self.manifests()
            },
            "covered_epoch_manifests": {
                manifest.epoch_id: manifest_snapshot(manifest)
                for manifest in covered_manifests
            },
        }
