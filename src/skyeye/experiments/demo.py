from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from skyeye.core.models import DataField, DataRecord, Query, StructureType
from skyeye.learning.predictor import EmpiricalFrequencyPredictor
from skyeye.learning.structure_manager import StructureManager
from skyeye.query.verifier import QueryResultVerifier
from skyeye.system.prototype import AdaptiveVerifiableQuerySystem

LOG_PATH = Path("logs") / "demo.log"
LOGGER = logging.getLogger(__name__)


def configure_demo_log() -> None:
    logger = LOGGER
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)


SENDER_NAME_POOL = [
    "alice",
    "bob",
    "carol",
    "dave",
    "erin",
    "frank",
    "grace",
    "heidi",
    "ivan",
    "judy",
    "mallory",
    "niaj",
    "olivia",
    "peggy",
    "rupert",
    "sybil",
    "trent",
    "victor",
    "wendy",
    "yasmine",
    "zane",
]

RECEIVER_NAME_POOL = [
    "apollo",
    "atlas",
    "boreal",
    "cinder",
    "delta",
    "ember",
    "falcon",
    "gaia",
    "harbor",
    "iris",
    "jade",
    "kepler",
    "lumen",
    "mistral",
    "nova",
    "onyx",
    "phoenix",
    "quartz",
    "ripple",
    "solstice",
    "titan",
]


@dataclass
class EpochObservation:
    """单个 epoch 的观测结果，用于演示输出和调试追踪。

    这里记录的是“这个 epoch 实际采用了什么结构、包含多少数据、
    以及根哈希是什么”，方便后续核对系统是否按预期运行。
    """

    # epoch 的编号，和摄入、查询、审计过程保持一致。
    epoch_id: int
    # 主结构名称，表示该 epoch 正常查询所依赖的核心 ADS。
    main_structure: str
    # 兜底结构名称，当主结构不支持查询类型时使用。
    fallback_structure: str
    # 当前 epoch 实际封装的数据条数。
    record_count: int
    # 该 epoch 的起始时间戳。
    time_start: int | None
    # 该 epoch 的结束时间戳。
    time_end: int | None
    # 主结构对应的根哈希，用来验证封装结果是否一致。
    main_root: str
    # 兜底结构对应的根哈希，用来对照主结构的结果。
    fallback_root: str


@dataclass
class QueryObservation:
    """一次查询执行后的观测信息。

    该结构面向 demo 输出，重点记录查询类型、路由到哪些 epoch、
    返回了多少记录以及证明大小，用于展示可验证查询链路。
    """

    # 本轮查询属于哪一个演示阶段。
    round_name: str
    # 查询类型，例如 hash 前缀、范围查询、精确匹配等。
    query_type: str
    # 查询 proof 覆盖的 epoch 列表。
    covered_epochs: List[int]
    # 最终真正命中的 epoch 列表。
    hit_epochs: List[int]
    # 查询在各 epoch 内使用了哪些局部结构。
    local_structures: List[str]
    # 由于局部结构不匹配而回退到兜底结构的次数。
    fallback_count: int
    # 查询返回的记录数量。
    returned_record_count: int
    # 聚合类查询返回的总和；普通查询时可能为 None。
    aggregate_value: float | None
    # 证明体的字节大小，用于衡量可验证成本。
    proof_size_bytes: int


@dataclass
class DemoSummary:
    """demo 运行结束后汇总的整体结果。"""

    # 每个 epoch 最终选择的主结构。
    chosen_structures: Dict[int, str]
    # 各类型查询的出现次数统计。
    query_counts: Dict[str, int]
    # 最终跨 epoch 验证是否成功。
    verification_ok: bool
    # 全局根哈希，代表整个 demo 结束后的系统状态摘要。
    global_root: str
    # 每轮推荐过程的追踪信息。
    recommendation_trace: List[Dict[str, object]]
    # 运行过程中的文本时间线，便于按步骤阅读。
    timeline: List[str]
    # 各 epoch 的结构与时间观测。
    epoch_observations: List[EpochObservation]
    # 各次查询的详细观测。
    query_observations: List[QueryObservation]
    # 运行指标，例如证明大小、验证耗时等。
    metrics: Dict[str, float]


def build_demo_system() -> AdaptiveVerifiableQuerySystem:
    """构造 demo 使用的系统实例。

    这里显式注入一个确定性预测器，目的是让结构切换过程在每次运行时
    都尽量稳定，方便观察和讲解。
    """
    return AdaptiveVerifiableQuerySystem(
        structure_manager=StructureManager(predictor=EmpiricalFrequencyPredictor())
    )


def _format_distribution(distribution: Dict[str, float]) -> str:
    """把查询分布格式化成便于展示的一行文本。"""
    if not distribution:
        return "{}"
    ordered = sorted(distribution.items(), key=lambda kv: kv[1], reverse=True)
    return ", ".join(f"{name}={score:.3f}" for name, score in ordered)


def _proof_size_bytes(result) -> int:
    """计算查询证明体的序列化字节大小。"""
    if result.proof is None:
        return 0
    return len(json.dumps(result.proof, default=str, sort_keys=True).encode("utf-8"))


def _record_epoch_observation(system: AdaptiveVerifiableQuerySystem, epoch_id: int) -> EpochObservation:
    """从系统桥接层读取某个 epoch 的封装结果，并整理成观测对象。"""
    manifest = system.query_engine.bridge.get_epoch(epoch_id)
    if manifest is None:
        raise RuntimeError(f"epoch {epoch_id} missing after ingestion")
    return EpochObservation(
        epoch_id=manifest.epoch_id,
        main_structure=manifest.main_structure.value,
        fallback_structure=manifest.fallback_structure.value,
        record_count=manifest.record_count,
        time_start=manifest.start_time,
        time_end=manifest.end_time,
        main_root=manifest.main_root,
        fallback_root=manifest.fallback_root,
    )


def _log_injected_batch(epoch_id: int, records: List[DataRecord], main_structure: str) -> None:
    LOGGER.info(
        "Injected batch sealed as epoch=%s main_structure=%s record_count=%s",
        epoch_id,
        main_structure,
        len(records),
    )
    for index, record in enumerate(records, start=1):
        LOGGER.info(
            "  injected_record idx=%s epoch=%s record_id=%s hash=%s time=%s from=%s to=%s value=%s",
            index,
            epoch_id,
            record.record_id,
            record.hash,
            record.time,
            record.from_addr,
            record.to_addr,
            record.value,
        )


def _log_query_result(round_name: str, query: Query, result) -> None:
    LOGGER.info(
        "Query round=%s qtype=%s target_field=%s exact_value=%s prefix=%s range=[%s,%s] aggregate_field=%s",
        round_name,
        query.qtype.value,
        query.target_field.value if query.target_field else None,
        query.exact_value,
        query.prefix,
        query.range_start,
        query.range_end,
        query.aggregate_field.value if query.aggregate_field else None,
    )
    LOGGER.info(
        "  query_result covered_epochs=%s hit_epochs=%s local_structures=%s fallback_count=%s returned_record_count=%s aggregate_value=%s proof_size_bytes=%s",
        result.metadata.get("covered_epochs", []),
        result.metadata.get("hit_epochs", []),
        result.metadata.get("local_structures", []),
        result.metadata.get("fallback_count", 0),
        len(result.records),
        result.aggregate_value,
        _proof_size_bytes(result),
    )
    for index, record in enumerate(result.records, start=1):
        LOGGER.info(
            "    result_record idx=%s record_id=%s hash=%s time=%s from=%s to=%s value=%s",
            index,
            record.record_id,
            record.hash,
            record.time,
            record.from_addr,
            record.to_addr,
            record.value,
        )


def _make_batch(
    *,
    batch_id: int,
    hash_prefix: str,
    time_start: int,
    dominant_sender: str,
    dominant_to: str,
    value_base: float,
    size: int = 100,
) -> List[DataRecord]:
    """生成一批演示用数据记录。

    该函数通过控制发送方、接收方和值分布，制造出有明显规律的负载，
    这样后续的结构推荐与查询效果更容易观察。
    """
    records: List[DataRecord] = []
    sender_variants = [
        dominant_sender,
        dominant_sender,
        dominant_sender,
        f"{dominant_sender}_ops",
        f"{dominant_sender}_lab",
        *SENDER_NAME_POOL,
    ]
    receiver_variants = [
        dominant_to,
        dominant_to,
        f"{dominant_to}_vault",
        f"{dominant_to}_desk",
        *RECEIVER_NAME_POOL,
    ]
    hash_prefix_variants = [
        hash_prefix,
        f"{hash_prefix}{batch_id:x}",
        f"{hash_prefix}x",
        f"{hash_prefix}z",
        f"{hash_prefix}{(batch_id + 3) % 10}",
    ]
    for index in range(size):
        # 热点名称保留高频出现，同时混入更真实的长尾账户与团队别名。
        if index % 5 in (0, 1):
            sender = dominant_sender
        elif index % 11 == 0:
            sender = f"{dominant_sender}_squad_{index % 3}"
        else:
            sender = sender_variants[(batch_id * 7 + index * 3) % len(sender_variants)]

        if index % 4 == 0:
            receiver = dominant_to
        elif index % 9 == 0:
            receiver = f"{dominant_to}_cluster_{index % 4}"
        else:
            receiver = receiver_variants[(batch_id * 5 + index * 2) % len(receiver_variants)]

        # 同一个 batch 内也保留多种相关 hash 前缀，便于演示粗粒度和细粒度前缀查询。
        prefix = hash_prefix_variants[index % len(hash_prefix_variants)]
        suffix = f"{batch_id:02d}{index:04d}{(index * 13 + batch_id) % 17:x}"

        # 值字段增加阶梯、抖动和周期项，让范围查询更像真实业务波动。
        value = value_base + float((index * 7) % 37) + float((index % 6) * 1.5) + float(batch_id * 0.75)
        records.append(
            DataRecord(
                hash=f"{prefix}{suffix}",
                time=time_start + index,
                from_addr=sender,
                to_addr=receiver,
                value=value,
            )
        )
    return records


def _run_query_round(
    *,
    system: AdaptiveVerifiableQuerySystem,
    queries: List[Query],
    query_counts: Dict[str, int],
    timeline: List[str],
    recommendation_trace: List[Dict[str, object]],
    query_observations: List[QueryObservation],
    target_epoch: int,
    recent_window: int,
    round_name: str,
) -> StructureType:
    """执行一轮查询，并根据结果更新学习分布和推荐记录。"""
    for query in queries:
        # 实际执行查询，系统内部会根据历史与结构路由返回结果。
        result = system.execute_query(query)
        query_counts[query.qtype.value] = query_counts.get(query.qtype.value, 0) + 1
        if result.proof is None:
            raise RuntimeError("demo query unexpectedly returned no proof")
        _log_query_result(round_name, query, result)
        query_observations.append(
            QueryObservation(
                round_name=round_name,
                query_type=query.qtype.value,
                covered_epochs=list(result.metadata.get("covered_epochs", [])),
                hit_epochs=list(result.metadata.get("hit_epochs", [])),
                local_structures=list(result.metadata.get("local_structures", [])),
                fallback_count=int(result.metadata.get("fallback_count", 0)),
                returned_record_count=len(result.records),
                aggregate_value=result.aggregate_value,
                proof_size_bytes=_proof_size_bytes(result),
            )
        )

    # 用最近窗口内的查询统计来观察当前学习到的偏好分布。
    distribution = system.tracker.rolling_distribution(window_size=recent_window)
    timeline.append(
        f"after query round for epoch {target_epoch}, learned query distribution = "
        + _format_distribution(distribution)
    )

    # 让结构管理器基于当前查询习惯给出下一 epoch 的结构推荐。
    recommendation = system.recommend_next_epoch(recent_window=recent_window)
    recommendation_trace.append(
        {
            "target_epoch": target_epoch,
            "winning_query_type": recommendation.winning_query_type.value if recommendation.winning_query_type else None,
            "main_structure": recommendation.main_structure.value,
            "query_type_scores": recommendation.reason.get("query_type_scores", {}),
        }
    )
    timeline.append(
        # 这里把推荐结论写成一句可读文本，方便 demo 输出直接展示。
        f"decision for epoch {target_epoch}: winning query type = "
        f"{recommendation.winning_query_type.value if recommendation.winning_query_type else 'none'}, "
        f"switch main structure to {recommendation.main_structure.value}"
    )
    return recommendation.main_structure


def run_demo_workload() -> DemoSummary:
    """运行完整的 demo 工作负载。

    整体流程分为四个 epoch：先写入数据，再执行一轮查询，随后根据
    查询分布决定下一轮的主结构。这样既能展示封装过程，也能展示
    自适应结构切换过程。
    """
    system = build_demo_system()
    chosen_structures: Dict[int, str] = {}
    recommendation_trace: List[Dict[str, object]] = []
    timeline: List[str] = []
    query_counts: Dict[str, int] = {}
    epoch_observations: List[EpochObservation] = []
    query_observations: List[QueryObservation] = []

    batch1 = _make_batch(
        batch_id=1,
        hash_prefix="ab",
        time_start=100,
        dominant_sender="alice",
        dominant_to="bob",
        value_base=10.0,
    )
    # 第一轮使用固定结构，作为系统冷启动阶段的基线。
    decision_epoch_1 = system.inject_metadata(
        batch1,
        seal_size=100,
        main_structure=StructureType.MERKLE_TRIE,
    )[0]
    _log_injected_batch(decision_epoch_1.epoch_id, batch1, decision_epoch_1.chosen_main_structure.value)
    chosen_structures[decision_epoch_1.epoch_id] = decision_epoch_1.chosen_main_structure.value
    epoch_observations.append(_record_epoch_observation(system, decision_epoch_1.epoch_id))
    timeline.append(
        "received 100 metadata records, sealed epoch 1 with fixed main structure merkle_trie"
    )

    # 第一轮查询偏向前缀与精确匹配，用来训练初始查询偏好。
    round_1_queries = [
        Query.hash_prefix(prefix=batch1[0].hash[:2]),
        Query.hash_prefix(prefix=batch1[1].hash[:2]),
        Query.hash_prefix(prefix=batch1[1].hash[:4]),
        Query.hash_prefix(prefix=batch1[3].hash[:3]),
        Query.exact_match(field=DataField.FROM, value="alice"),
        Query.exact_match(field=DataField.TO, value="bob"),
    ]
    epoch_2_structure = _run_query_round(
        system=system,
        queries=round_1_queries,
        query_counts=query_counts,
        timeline=timeline,
        recommendation_trace=recommendation_trace,
        query_observations=query_observations,
        target_epoch=2,
        recent_window=len(round_1_queries),
        round_name="round_1_prefix_exact",
    )

    batch2 = _make_batch(
        batch_id=2,
        hash_prefix="cd",
        time_start=300,
        dominant_sender="carol",
        dominant_to="dave",
        value_base=20.0,
    )
    # 第二个 epoch 不再手动指定结构，而是由推荐器决定。
    decision_epoch_2 = system.inject_metadata(
        batch2,
        seal_size=100,
        main_structure=None,
        recent_window=len(round_1_queries),
    )[0]
    _log_injected_batch(decision_epoch_2.epoch_id, batch2, decision_epoch_2.chosen_main_structure.value)
    chosen_structures[decision_epoch_2.epoch_id] = decision_epoch_2.chosen_main_structure.value
    epoch_observations.append(_record_epoch_observation(system, decision_epoch_2.epoch_id))
    timeline.append(
        f"received 100 metadata records, sealed epoch 2 with learned main structure {decision_epoch_2.chosen_main_structure.value}"
    )

    # 第二轮查询偏向聚合和时间区间，测试系统对分析型负载的适应能力。
    round_2_queries = [
        Query.time_range_sum_value(start_time=100, end_time=399),
        Query.time_range_sum_value(start_time=120, end_time=380),
        Query.time_range_sum_value(start_time=300, end_time=399),
        Query.time_range_sum_value(start_time=310, end_time=360),
        Query.time_range_sum_value(start_time=100, end_time=220),
        Query.range_query(field=DataField.TIME, start=305, end=320),
    ]
    epoch_3_structure = _run_query_round(
        system=system,
        queries=round_2_queries,
        query_counts=query_counts,
        timeline=timeline,
        recommendation_trace=recommendation_trace,
        query_observations=query_observations,
        target_epoch=3,
        recent_window=len(round_2_queries),
        round_name="round_2_agg_heavy",
    )

    batch3 = _make_batch(
        batch_id=3,
        hash_prefix="ef",
        time_start=500,
        dominant_sender="erin",
        dominant_to="frank",
        value_base=30.0,
    )
    # 第三个 epoch 继续走自适应结构选择，观察推荐是否随负载变化。
    decision_epoch_3 = system.inject_metadata(
        batch3,
        seal_size=100,
        main_structure=None,
        recent_window=len(round_2_queries),
    )[0]
    _log_injected_batch(decision_epoch_3.epoch_id, batch3, decision_epoch_3.chosen_main_structure.value)
    chosen_structures[decision_epoch_3.epoch_id] = decision_epoch_3.chosen_main_structure.value
    epoch_observations.append(_record_epoch_observation(system, decision_epoch_3.epoch_id))
    timeline.append(
        f"received 100 metadata records, sealed epoch 3 with learned main structure {decision_epoch_3.chosen_main_structure.value}"
    )

    # 第三轮查询混合精确与范围查询，用来验证系统在混合负载下的表现。
    round_3_queries = [
        Query.exact_match(field=DataField.FROM, value="erin"),
        Query.exact_match(field=DataField.TO, value="frank"),
        Query.exact_match(field=DataField.HASH, value=batch3[10].hash),
        Query.range_query(field=DataField.TIME, start=520, end=560),
        Query.range_query(field=DataField.VALUE, start=40.0, end=55.0),
        Query.exact_match(field=DataField.FROM, value="alice"),
    ]
    epoch_4_structure = _run_query_round(
        system=system,
        queries=round_3_queries,
        query_counts=query_counts,
        timeline=timeline,
        recommendation_trace=recommendation_trace,
        query_observations=query_observations,
        target_epoch=4,
        recent_window=len(round_3_queries),
        round_name="round_3_exact_range",
    )

    batch4 = _make_batch(
        batch_id=4,
        hash_prefix="gh",
        time_start=700,
        dominant_sender="grace",
        dominant_to="heidi",
        value_base=40.0,
    )
    # 最后一个 epoch 仍沿用推荐器输出，形成完整的闭环演示。
    decision_epoch_4 = system.inject_metadata(
        batch4,
        seal_size=100,
        main_structure=None,
        recent_window=len(round_3_queries),
    )[0]
    _log_injected_batch(decision_epoch_4.epoch_id, batch4, decision_epoch_4.chosen_main_structure.value)
    chosen_structures[decision_epoch_4.epoch_id] = decision_epoch_4.chosen_main_structure.value
    epoch_observations.append(_record_epoch_observation(system, decision_epoch_4.epoch_id))
    timeline.append(
        f"received 100 metadata records, sealed epoch 4 with learned main structure {decision_epoch_4.chosen_main_structure.value}"
    )

    # 跨 epoch 查询用于验证全局索引与证明链路是否仍然一致可用。
    cross_epoch_query = Query.time_range_sum_value(start_time=100, end_time=800)
    cross_epoch_result = system.execute_query(cross_epoch_query)
    query_counts[cross_epoch_query.qtype.value] = query_counts.get(cross_epoch_query.qtype.value, 0) + 1
    _log_query_result("round_4_cross_epoch_validation", cross_epoch_query, cross_epoch_result)
    query_observations.append(
        QueryObservation(
            round_name="round_4_cross_epoch_validation",
            query_type=cross_epoch_query.qtype.value,
            covered_epochs=list(cross_epoch_result.metadata.get("covered_epochs", [])),
            hit_epochs=list(cross_epoch_result.metadata.get("hit_epochs", [])),
            local_structures=list(cross_epoch_result.metadata.get("local_structures", [])),
            fallback_count=int(cross_epoch_result.metadata.get("fallback_count", 0)),
            returned_record_count=len(cross_epoch_result.records),
            aggregate_value=cross_epoch_result.aggregate_value,
            proof_size_bytes=_proof_size_bytes(cross_epoch_result),
        )
    )
    verifier = QueryResultVerifier(system.query_engine.global_root_index)
    # 通过独立验证器检查查询结果，确保 demo 不是“只看返回值正确”。
    verify_started = time.perf_counter()
    report = verifier.verify(cross_epoch_result)
    verify_elapsed_ms = (time.perf_counter() - verify_started) * 1000.0
    timeline.append(
        f"cross-epoch agg_sum query verified successfully = {report.ok}"
    )
    LOGGER.info(
        "Verification cross_epoch_query ok=%s checks=%s errors=%s elapsed_ms=%.3f global_root=%s",
        report.ok,
        len(report.checks),
        len(report.errors),
        verify_elapsed_ms,
        system.query_engine.global_root_index.root_hash(),
    )

    total_queries = sum(query_counts.values())
    total_fallbacks = sum(observation.fallback_count for observation in query_observations)
    # 平均证明大小和验证耗时是 demo 最直观的两个性能指标。
    average_proof_size = (
        sum(observation.proof_size_bytes for observation in query_observations) / len(query_observations)
        if query_observations else 0.0
    )
    metrics = {
        "epoch_count": float(len(epoch_observations)),
        "total_queries": float(total_queries),
        "total_fallback_uses": float(total_fallbacks),
        "average_proof_size_bytes": average_proof_size,
        "cross_epoch_verify_ms": verify_elapsed_ms,
        "pending_record_count": float(system.pending_record_count),
    }

    return DemoSummary(
        chosen_structures=chosen_structures,
        query_counts=query_counts,
        verification_ok=report.ok,
        global_root=system.query_engine.global_root_index.root_hash(),
        recommendation_trace=recommendation_trace,
        timeline=timeline,
        epoch_observations=epoch_observations,
        query_observations=query_observations,
        metrics=metrics,
    )
