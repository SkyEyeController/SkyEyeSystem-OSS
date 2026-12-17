# SkyEyeSystem 架构与代码导读

系统将一批记录封装为一个 **epoch**。每个 epoch 各自选择一种主认证数据结构（ADS），同时保存一份支持全部查询的线性扫描索引。查询可以跨越使用不同主结构的 epoch，调用方只需提交一个 [`Query`](../src/skyeye/core/models.py)。

```mermaid
flowchart TD
    W["写入一批记录"] --> S["为新 epoch 选择主结构"]
    S --> E["构建主结构与线性扫描索引"]
    E --> G["登记 epoch 清单，计算全局根"]
    Q["Query"] --> R["按 epoch 范围逐个路由"]
    G --> R
    R --> D["时间不相交，直接使用清单"]
    R --> M["类型匹配，查询主结构"]
    R --> F["类型不匹配，线性扫描"]
    D --> P["合并结果与证明"]
    M --> P
    F --> P
    P --> V["调用方执行验证"]
    G --> V
    P -.-> T["记录查询类型与执行成本"]
    T -.-> S
```

## 跟踪一次跨 epoch 查询

在仓库根目录运行 `python src/run_demo.py`。[演示程序](../src/skyeye/experiments/demo.py)写入四批各 100 条记录，最后对时间闭区间 `[100, 800]` 内的 `value` 求和。下面是这次查询和验证的核心调用，其中 `system` 是已写入四批数据的实例。

```python
from skyeye.core.models import Query
from skyeye.query.verifier import QueryResultVerifier

query = Query.time_range_sum_value(start_time=100, end_time=800)
result = system.execute_query(query)
report = QueryResultVerifier(system.query_engine.global_root_index).verify(result)
```

[`DynamicQueryEngine.execute()`](../src/skyeye/query/engine.py) 先按 `epoch_scope` 选出所有已登记且在范围内的 epoch，默认覆盖全部。随后按查询类型逐个路由。

| epoch | 主结构 | 本次实际执行 | 原因 |
| --- | --- | --- | --- |
| 1、2 | Merkle Trie | `linear_scan` | 主结构用于哈希前缀查询 |
| 3 | Fenwick Tree | `fenwick_tree` | 两个前缀和之差给出区间和 |
| 4 | Merkle B+ Tree | `linear_scan` | 主结构用于精确和范围查询 |

这次查询的 `result.aggregate_value` 为 `19402.0`，`result.records` 为空。可从 `result.metadata` 读取覆盖范围 `covered_epochs`、各批次的实际执行路径 `local_structures` 和回退次数 `fallback_count`（本例为 3）。`report.ok` 表示这次验证是否通过，失败原因见 `report.errors`。

### 路由规则

对以时间为条件的 `range` 和 `agg_sum`，引擎先检查批次的最早和最晚时间。若两个区间不相交，便生成 `disjoint` 证明，保留该 epoch 的覆盖记录且无需访问索引。比如演示第二轮查询 `[300, 399]` 时，时间范围为 `[100, 199]` 的 epoch 1 对总和贡献 0。

其余情况由 `_main_structure_supports_query()` 决定执行路径。

| 查询构造方法 | 语义 | 可直接执行的主结构 |
| --- | --- | --- |
| `Query.bool_exists` | 根据完整记录的 `record_id` 判断是否存在 | [认证集合](../src/skyeye/storage/auth_set.py) |
| `Query.exact_match` | 指定字段等值匹配 | [Merkle B+ Tree](../src/skyeye/storage/merkle_bplus.py) |
| `Query.range_query` | 指定字段闭区间匹配 | [Merkle B+ Tree](../src/skyeye/storage/merkle_bplus.py) |
| `Query.hash_prefix` | 哈希字符串前缀匹配 | [Merkle Trie](../src/skyeye/storage/merkle_trie.py) |
| `Query.time_range_sum_value` | 按时间闭区间对金额字段 `value` 求和 | [Fenwick Tree](../src/skyeye/storage/fenwick_tree.py) |

只有查询类型与主结构不匹配时，系统才使用[线性扫描](../src/skyeye/storage/linear_scan.py)。主结构查无记录时会直接返回空结果。每个回退批次的证明都包含逐条记录的承诺值，证明体积随批次记录数增长。

## 新批次如何选择主结构

[`AdaptiveVerifiableQuerySystem`](../src/skyeye/system/prototype.py) 提供两种写入方式。`ingest_epoch()` 直接写入一个指定编号的批次。`inject_metadata()` 先缓冲记录，达到 `seal_size` 后自动分批，`flush=True` 可封装尾批。还在缓冲区的记录对查询不可见。

写入时可以显式指定主结构。自动选择时，无历史查询的默认主结构是 Merkle B+ Tree。演示显式把首批设为 Merkle Trie，后续批次走自动选择。

1. [查询跟踪器](../src/skyeye/learning/query_tracker.py)记录查询类型、执行时间、证明大小和回退情况。`recent_window` 限制参与推荐的最近查询条数。
2. [预测器](../src/skyeye/learning/predictor.py)估计五类查询的占比。演示直接使用经验频率。使用 PatchTST 时，模型按窗口处理查询历史。如果预测失败，`ResilientPredictor` 改用经验频率。
3. [结构管理器](../src/skyeye/learning/structure_manager.py)用近期频率校正预测，按查询类型占比加权各结构的收益，再扣除维护成本。当前结构得分为正且与最高分相差不超过 0.02 时沿用当前结构。所有得分都不为正时选择 Merkle B+ Tree。

可在 `recommend_next_epoch().reason` 中查看校正后的分布 `effective_query_type_scores` 和各结构的得分 `cost_aware_utilities`。推荐只影响下一批写入，已封装的历史批次保留各自的结构。

## 验证时信任什么

[全局根索引](../src/skyeye/storage/global_root_index.py)按 epoch 编号排序，将每份清单（manifest）的摘要作为 Merkle 树的叶子。清单绑定两种结构及其根、时间范围、记录数和元数据摘要。元数据包含实测构建耗时，因此相同输入在不同运行中也可能产生不同的全局根。

[`QueryResultVerifier`](../src/skyeye/query/verifier.py) 依赖调用方提供的**当前全局根索引**。它对照索引核对全局根、全部清单快照和查询范围内的局部证明列表，再按证明类型检查路径、承诺值或不相交时间边界，最后核对返回记录或分批求和结果。新增批次会改变全局根，使用更新后的索引验证旧结果可能失败。

当前实现有三项边界需要考虑。

- 全局证明携带全部批次的清单，即使查询只选了一个 epoch。验证器也需要本地清单，单独持有一个根哈希不足以运行这套验证流程。
- 线性扫描验证会重算承诺根并核对扫描数量，无法仅凭承诺值重新执行所有筛选条件。空结果的证明也未全面覆盖严格的非成员证明。验证通过表示通过了原型已有的一致性检查。
- [链上锚定模拟器](../src/skyeye/notary/simulator.py)为实验生成交易回执、耗时与费用估计。它不连接真实区块链节点，也不为验证器提供外部信任根。
