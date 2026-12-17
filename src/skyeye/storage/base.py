from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol

from skyeye.core.models import DataRecord, EpochManifest, Query, StructureType


@dataclass
class LocalQueryResult:
    records: List[DataRecord]
    proof: Dict[str, Any]
    structure_type: StructureType
    used_fallback: bool = False
    aggregate_value: float | None = None
    exists: bool | None = None


@dataclass
class EpochStorage:
    manifest: EpochManifest
    main_structure: "AuthenticatedStructure"
    fallback_structure: "AuthenticatedStructure"
    records: List[DataRecord]


class AuthenticatedStructure(Protocol):
    structure_type: StructureType

    def bulk_load(self, records: List[DataRecord]) -> None:
        ...

    def root_hash(self) -> str:
        ...

    def supports_query(self, query: Query) -> bool:
        ...

    def execute(self, query: Query) -> LocalQueryResult:
        ...
