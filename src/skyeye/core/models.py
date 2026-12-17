from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class QueryType(str, Enum):
    BOOL = "bool"
    EXACT = "exact"
    PREFIX_HASH = "prefix_hash"
    RANGE = "range"
    AGG_SUM = "agg_sum"


class DataField(str, Enum):
    HASH = "hash"
    TIME = "time"
    FROM = "from"
    TO = "to"
    VALUE = "value"


class StructureType(str, Enum):
    AUTH_SET = "auth_set"
    MERKLE_BPLUS = "merkle_bplus"
    MERKLE_TRIE = "merkle_trie"
    FENWICK_TREE = "fenwick_tree"
    LINEAR_SCAN = "linear_scan"
    GLOBAL_ROOT_INDEX = "global_root_index"


LOCAL_STRUCTURE_TYPES = {
    StructureType.AUTH_SET,
    StructureType.MERKLE_BPLUS,
    StructureType.MERKLE_TRIE,
    StructureType.FENWICK_TREE,
    StructureType.LINEAR_SCAN,
}


@dataclass(frozen=True)
class EpochScope:
    start_epoch: Optional[int] = None
    end_epoch: Optional[int] = None

    def contains(self, epoch_id: int) -> bool:
        if self.start_epoch is not None and epoch_id < self.start_epoch:
            return False
        if self.end_epoch is not None and epoch_id > self.end_epoch:
            return False
        return True


@dataclass(frozen=True)
class DataRecord:
    hash: str
    time: int
    from_addr: str
    to_addr: str
    value: float

    def as_tuple(self) -> tuple[str, int, str, str, float]:
        return (self.hash, self.time, self.from_addr, self.to_addr, self.value)

    @property
    def record_id(self) -> str:
        payload = f"{self.hash}|{self.time}|{self.from_addr}|{self.to_addr}|{self.value}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def field_value(self, field: DataField) -> Any:
        mapping = {
            DataField.HASH: self.hash,
            DataField.TIME: self.time,
            DataField.FROM: self.from_addr,
            DataField.TO: self.to_addr,
            DataField.VALUE: self.value,
        }
        return mapping[field]


@dataclass(frozen=True)
class Query:
    qtype: QueryType
    target_field: Optional[DataField] = None
    exact_value: Optional[Any] = None
    prefix: str = ""
    range_start: Optional[Any] = None
    range_end: Optional[Any] = None
    aggregate_field: Optional[DataField] = None
    epoch_scope: EpochScope = field(default_factory=EpochScope)
    issued_at: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Keep query validation close to the model so every caller follows the
        # same semantics, especially for the restricted agg_sum form.
        if self.qtype is QueryType.EXACT:
            if self.target_field is None or self.exact_value is None:
                raise ValueError("exact query requires target_field and exact_value")
        elif self.qtype is QueryType.PREFIX_HASH:
            if self.target_field not in (None, DataField.HASH):
                raise ValueError("hash prefix query only supports target_field=hash")
            if not self.prefix:
                raise ValueError("hash prefix query requires a non-empty prefix")
        elif self.qtype is QueryType.RANGE:
            if self.target_field is None:
                raise ValueError("range query requires target_field")
            if self.range_start is None or self.range_end is None:
                raise ValueError("range query requires range_start and range_end")
        elif self.qtype is QueryType.AGG_SUM:
            if self.target_field not in (None, DataField.TIME):
                raise ValueError("agg_sum currently only supports a time range predicate")
            if self.range_start is None or self.range_end is None:
                raise ValueError("agg_sum requires a time interval")
            if self.aggregate_field not in (None, DataField.VALUE):
                raise ValueError("agg_sum currently only supports aggregate_field=value")
    @classmethod
    def bool_exists(cls, *, record_id: str, epoch_scope: Optional[EpochScope] = None) -> "Query":
        return cls(
            qtype=QueryType.BOOL,
            epoch_scope=epoch_scope or EpochScope(),
            metadata={"record_id": record_id},
        )

    @classmethod
    def exact_match(
        cls,
        *,
        field: DataField,
        value: Any,
        epoch_scope: Optional[EpochScope] = None,
    ) -> "Query":
        return cls(
            qtype=QueryType.EXACT,
            target_field=field,
            exact_value=value,
            epoch_scope=epoch_scope or EpochScope(),
        )

    @classmethod
    def hash_prefix(
        cls,
        *,
        prefix: str,
        epoch_scope: Optional[EpochScope] = None,
    ) -> "Query":
        return cls(
            qtype=QueryType.PREFIX_HASH,
            target_field=DataField.HASH,
            prefix=prefix,
            epoch_scope=epoch_scope or EpochScope(),
        )

    @classmethod
    def range_query(
        cls,
        *,
        field: DataField,
        start: Any,
        end: Any,
        epoch_scope: Optional[EpochScope] = None,
    ) -> "Query":
        return cls(
            qtype=QueryType.RANGE,
            target_field=field,
            range_start=start,
            range_end=end,
            epoch_scope=epoch_scope or EpochScope(),
        )

    @classmethod
    def time_range_sum_value(
        cls,
        *,
        start_time: int,
        end_time: int,
        epoch_scope: Optional[EpochScope] = None,
    ) -> "Query":
        return cls(
            qtype=QueryType.AGG_SUM,
            target_field=DataField.TIME,
            range_start=start_time,
            range_end=end_time,
            aggregate_field=DataField.VALUE,
            epoch_scope=epoch_scope or EpochScope(),
        )


@dataclass
class HotnessForecast:
    epoch_hint: Optional[int]
    structure_scores: Dict[str, float]
    query_type_scores: Dict[str, float]
    extra: Dict[str, Any] = field(default_factory=dict)

    def top_query_type(self) -> Optional[QueryType]:
        # The scheduler only activates one main structure per epoch, so we
        # collapse the predicted distribution to the hottest query type here.
        if not self.query_type_scores:
            return None
        name, score = max(self.query_type_scores.items(), key=lambda kv: kv[1])
        if score <= 0:
            return None
        return QueryType(name)


@dataclass
class EpochManifest:
    epoch_id: int
    main_structure: StructureType
    fallback_structure: StructureType = StructureType.LINEAR_SCAN
    main_root: str = ""
    fallback_root: str = ""
    start_time: Optional[int] = None
    end_time: Optional[int] = None
    record_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProofBundle:
    global_epoch_proof: Any = None
    local_epoch_proofs: List[Any] = field(default_factory=list)
    verification_root: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryExecutionResult:
    query: Query
    records: List[DataRecord] = field(default_factory=list)
    exists: Optional[bool] = None
    aggregate_value: Optional[float] = None
    proof: Optional[ProofBundle] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
