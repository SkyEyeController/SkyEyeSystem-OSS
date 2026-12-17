from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import List, Optional

from skyeye.core.models import DataRecord, Query, QueryExecutionResult, StructureType
from skyeye.learning.query_tracker import QueryLearningTracker
from skyeye.learning.structure_manager import StructureManager, StructureRecommendation
from skyeye.query.engine import DynamicQueryEngine


@dataclass
class EpochIngestionDecision:
    """单个 epoch 数据摄入后的决策结果。

    该结构用于把本轮真正采用的主结构、兜底结构以及推荐信息
    一并返回给上层调用方，便于后续审计与调试。
    """

    # epoch 的唯一标识，用于和写入清单、查询路由信息对齐。
    epoch_id: int
    # 本轮数据摄入最终采用的主认证数据结构（ADS）。
    chosen_main_structure: StructureType
    # 当主结构不支持查询类型时使用的兜底结构。
    fallback_structure: StructureType
    # 若本轮走了自适应推荐路径，则记录推荐详情；手动指定主结构时为 None。
    recommendation: Optional[StructureRecommendation] = None


class AdaptiveVerifiableQuerySystem:
    """自适应可验证查询系统。

    该类整合三类能力：
    1. 查询执行（query engine）
    2. 查询行为跟踪（tracker）
    3. 结构推荐（structure manager）

    整体目标是在保证查询正确性的前提下，根据历史负载动态选择更合适的 ADS。
    """

    def __init__(
        self,
        *,
        query_engine: Optional[DynamicQueryEngine] = None,
        tracker: Optional[QueryLearningTracker] = None,
        structure_manager: Optional[StructureManager] = None,
        default_main_structure: StructureType = StructureType.MERKLE_BPLUS,
    ) -> None:
        """初始化系统组件。

        - 若调用方未注入组件，则使用默认实现。
        - `default_main_structure` 会在“无历史查询”场景下作为初始主结构。
        """
        self.query_engine = query_engine or DynamicQueryEngine()
        self.tracker = tracker or QueryLearningTracker()
        self.structure_manager = structure_manager or StructureManager()
        self.default_main_structure = default_main_structure
        self._pending_records: List[DataRecord] = []
        self._next_epoch_id: int = 1

    def recommend_next_epoch(self, recent_window: Optional[int] = None) -> StructureRecommendation:
        """根据最近查询负载推荐下一轮 epoch 的结构组合。

        参数:
            recent_window: 仅考虑最近 N 条查询；为 None 时使用全部可用历史。

        返回:
            StructureRecommendation: 包含主结构、兜底结构以及激活/保留/停用建议。
        """
        # If there is no query history yet, the system starts from a stable
        # general-purpose default instead of pretending to have learned one.
        recent_queries = self.tracker.recent_queries(limit=recent_window)
        if not recent_queries:
            # 冷启动策略：没有历史时返回稳定默认值，避免“伪学习”导致不可信推荐。
            return StructureRecommendation(
                main_structure=self.default_main_structure,
                fallback_structure=StructureType.LINEAR_SCAN,
                winning_query_type=None,
                activate=[self.default_main_structure.value, StructureType.LINEAR_SCAN.value],
                keep=[self.default_main_structure.value, StructureType.LINEAR_SCAN.value],
                deactivate=sorted(
                    {
                        StructureType.AUTH_SET.value,
                        StructureType.MERKLE_BPLUS.value,
                        StructureType.MERKLE_TRIE.value,
                        StructureType.FENWICK_TREE.value,
                        StructureType.LINEAR_SCAN.value,
                    }
                    - {self.default_main_structure.value, StructureType.LINEAR_SCAN.value}
                ),
                reason={"mode": "default-no-history"},
            )
        # 有历史负载时，把查询序列交给结构管理器进行推荐。
        return self.structure_manager.recommend(recent_queries, self.query_engine.bridge)

    def ingest_epoch(
        self,
        *,
        epoch_id: int,
        records: List[DataRecord],
        main_structure: Optional[StructureType] = None,
        recent_window: Optional[int] = None,
    ) -> EpochIngestionDecision:
        """摄入一个 epoch 的记录，并确定本轮使用的数据结构。

        参数:
            epoch_id: 当前 epoch 编号。
            records: 待写入的原始数据记录。
            main_structure: 显式指定主结构；为 None 时走自适应推荐。
            recent_window: 自适应推荐时使用的历史窗口大小。

        返回:
            EpochIngestionDecision: 记录最终结构选择与可选推荐信息。
        """
        # Passing main_structure=None enables the adaptive path where the system
        # first predicts the next epoch workload and then picks the main ADS.
        recommendation = None
        chosen_main = main_structure
        if chosen_main is None:
            # 自适应路径：先预测下一轮负载，再决定主结构。
            recommendation = self.recommend_next_epoch(recent_window=recent_window)
            chosen_main = recommendation.main_structure
        # 写入查询引擎并生成 manifest，manifest 是系统内的“事实记录”。
        manifest = self.query_engine.ingest_epoch(
            epoch_id=epoch_id,
            records=records,
            main_structure=chosen_main,
            fallback_structure=StructureType.LINEAR_SCAN,
        )
        # 对外返回“本轮最终决策”，而不是仅返回底层 manifest，便于业务层消费。
        return EpochIngestionDecision(
            epoch_id=manifest.epoch_id,
            chosen_main_structure=manifest.main_structure,
            fallback_structure=manifest.fallback_structure,
            recommendation=recommendation,
        )

    def inject_metadata(
        self,
        records: List[DataRecord],
        *,
        seal_size: int = 100,
        main_structure: Optional[StructureType] = None,
        recent_window: Optional[int] = None,
        flush: bool = False,
    ) -> List[EpochIngestionDecision]:
        """
        Stream metadata records into the system. Every `seal_size` records, the
        current buffer is sealed into one epoch-local authenticated structure.

        This models the "dynamic block packing" workflow discussed for the
        prototype: metadata arrive continuously, and once the packing threshold
        is reached we materialize a new epoch structure using the latest
        workload-driven decision.
        """
        if seal_size <= 0:
            raise ValueError("seal_size must be positive")

        self._pending_records.extend(records)
        decisions: List[EpochIngestionDecision] = []

        while len(self._pending_records) >= seal_size:
            batch = self._pending_records[:seal_size]
            self._pending_records = self._pending_records[seal_size:]
            decisions.append(
                self.ingest_epoch(
                    epoch_id=self._next_epoch_id,
                    records=batch,
                    main_structure=main_structure,
                    recent_window=recent_window,
                )
            )
            self._next_epoch_id += 1
            # The explicit structure choice is only meant for the next sealed
            # structure in the stream, typically the first bootstrap epoch.
            main_structure = None

        if flush and self._pending_records:
            decisions.append(
                self.ingest_epoch(
                    epoch_id=self._next_epoch_id,
                    records=list(self._pending_records),
                    main_structure=main_structure,
                    recent_window=recent_window,
                )
            )
            self._pending_records.clear()
            self._next_epoch_id += 1

        return decisions

    @property
    def pending_record_count(self) -> int:
        return len(self._pending_records)

    def execute_query(
        self,
        query: Query,
        *,
        tracker_epoch_id: Optional[int] = None,
    ) -> QueryExecutionResult:
        """执行查询，并把本次路由与命中信息写入学习跟踪器。

        参数:
            query: 待执行查询对象。
            tracker_epoch_id: 可选的显式 epoch 编号；不传时从执行结果推断。

        返回:
            QueryExecutionResult: 查询结果及相关元数据。
        """
        query_started = time.perf_counter()
        result = self.query_engine.execute(query)
        query_latency_ms = (time.perf_counter() - query_started) * 1000.0
        proof_size_bytes = (
            len(json.dumps(result.proof, default=str, sort_keys=True).encode("utf-8"))
            if result.proof is not None
            else 0
        )
        # 读取查询执行过程中的关键元数据，用于后续学习与调优。
        covered_epochs = result.metadata.get("covered_epochs", [])
        routed_structures = result.metadata.get("local_structures", [])
        routed_structure = next(
            (structure for structure in routed_structures if structure != "manifest"),
            None,
        )
        fallback_count = int(result.metadata.get("fallback_count", 0))
        query.metadata.update(
            {
                "latency_ms": query_latency_ms,
                "proof_size_bytes": proof_size_bytes,
                "fallback_count": fallback_count,
                "covered_epoch_count": len(covered_epochs),
                "routed_structure": routed_structure or "",
                "used_gf_ads": fallback_count > 0,
            }
        )
        # The tracker stores workload observations for the learning module; it
        # does not affect query correctness, only future structure decisions.
        # 注意：该记录流程不参与当前结果计算，只影响未来结构推荐。
        self.tracker.record(
            epoch_id=tracker_epoch_id if tracker_epoch_id is not None else (covered_epochs[-1] if covered_epochs else 0),
            query=query,
            routed_structure=StructureType(routed_structure) if routed_structure else None,
            hit_epochs=result.metadata.get("hit_epochs", []),
            latency_ms=query_latency_ms,
            proof_size_bytes=proof_size_bytes,
            metadata={
                "covered_epochs": covered_epochs,
                "fallback_count": fallback_count,
            },
        )
        return result
