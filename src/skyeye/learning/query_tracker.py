from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from skyeye.core.models import Query, QueryType, StructureType


@dataclass
class QueryTrace:
    epoch_id: int
    query: Query
    routed_structure: Optional[StructureType] = None
    hit_epochs: List[int] = field(default_factory=list)
    latency_ms: Optional[float] = None
    proof_size_bytes: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class QueryLearningTracker:
    def __init__(self) -> None:
        self._traces: List[QueryTrace] = []

    def record(
        self,
        *,
        epoch_id: int,
        query: Query,
        routed_structure: Optional[StructureType] = None,
        hit_epochs: Optional[List[int]] = None,
        latency_ms: Optional[float] = None,
        proof_size_bytes: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QueryTrace:
        trace = QueryTrace(
            epoch_id=epoch_id,
            query=query,
            routed_structure=routed_structure,
            hit_epochs=list(hit_epochs or []),
            latency_ms=latency_ms,
            proof_size_bytes=proof_size_bytes,
            metadata=dict(metadata or {}),
        )
        self._traces.append(trace)
        return trace

    def recent_queries(self, limit: Optional[int] = None) -> List[Query]:
        traces = self._traces if limit is None else self._traces[-limit:]
        return [trace.query for trace in traces]

    def recent_traces(self, limit: Optional[int] = None) -> List[QueryTrace]:
        return list(self._traces if limit is None else self._traces[-limit:])

    def queries_for_epoch(self, epoch_id: int) -> List[Query]:
        return [trace.query for trace in self._traces if trace.epoch_id == epoch_id]

    def epoch_distribution(self, epoch_id: int) -> Dict[str, float]:
        queries = self.queries_for_epoch(epoch_id)
        return self._distribution(queries)

    def rolling_distribution(self, window_size: int) -> Dict[str, float]:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        return self._distribution(self.recent_queries(window_size))

    def _distribution(self, queries: List[Query]) -> Dict[str, float]:
        if not queries:
            return {}
        counts = Counter(query.qtype.value for query in queries)
        total = float(len(queries))
        return {qtype.value: counts.get(qtype.value, 0) / total for qtype in QueryType}
