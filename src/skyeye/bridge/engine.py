from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterable, List, Optional

from skyeye.core.models import EpochManifest


class CrossStructureBridge:
    """
    Lightweight epoch registry for the dynamic multi-structure prototype.

    Each epoch keeps its own local authenticated structures, while the bridge
    exposes a global view that the scheduler and query engine can use to reason
    about available epochs and their active roots.
    """

    def __init__(self, manifests: Optional[Iterable[EpochManifest]] = None) -> None:
        self._manifests: Dict[int, EpochManifest] = {}
        if manifests:
            for manifest in manifests:
                self.register_epoch(manifest)

    def register_epoch(self, manifest: EpochManifest) -> None:
        self._manifests[manifest.epoch_id] = replace(manifest)

    def available_epochs(self) -> List[int]:
        return sorted(self._manifests)

    def latest_manifest(self) -> Optional[EpochManifest]:
        if not self._manifests:
            return None
        return self._manifests[self.available_epochs()[-1]]

    def get_epoch(self, epoch_id: int) -> Optional[EpochManifest]:
        manifest = self._manifests.get(epoch_id)
        return replace(manifest) if manifest is not None else None

    def manifests(self) -> List[EpochManifest]:
        return [replace(self._manifests[epoch_id]) for epoch_id in self.available_epochs()]
