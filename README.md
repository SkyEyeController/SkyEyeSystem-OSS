# SkyEyeSystem

[![Tests](https://github.com/SkyEyeController/SkyEyeSystem-OSS/actions/workflows/ci.yml/badge.svg)](https://github.com/SkyEyeController/SkyEyeSystem-OSS/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**面向链下数据的自适应可验证查询原型** · Adaptive verifiable queries over off-chain records

[快速运行](#快速运行) · [Python 示例](examples/cross_epoch.py) · [架构与验证](docs/ARCHITECTURE.md) · [实验指南](docs/PERFORMANCE_EVAL.md) · [历史图表与数据](artifacts/README.md)

如果一段时间内用户主要按哈希前缀查交易，随后又频繁按时间求和，应该给新数据建什么索引？当一次查询跨越多批数据时，怎样检查每一批都得到了处理？

SkyEyeSystem 把记录按批次（epoch）封装。每批选择一种主认证数据结构，同时保留线性扫描作为通用回退。查询会返回结果和证明，验证器对照本地可信的全局根索引，检查批次覆盖、清单、局部证明与汇总结果。

这是一个毕业设计研究原型。数据和索引保存在内存中，链上存证由本地模拟器完成。运行演示无需区块链节点、密钥、GPU 或外部数据集。

## 快速运行

使用 Python 3.10 或更新版本。演示和基础基准测试只用标准库。

```bash
git clone https://github.com/SkyEyeController/SkyEyeSystem-OSS.git
cd SkyEyeSystem-OSS
python src/run_demo.py
```

演示写入 4 批共 400 条记录，执行 19 次查询。最后一次对时间区间 `[100, 800]` 求和，输出末尾应包含以下内容。

```text
queries: 19
cross-epoch sum: 19402.0
routes: linear_scan, linear_scan, fenwick_tree, linear_scan
verification_ok: True
```

为什么会用三次线性扫描？前两批主要处理哈希前缀，第四批主要处理精确和范围查询。只有第三批建了适合求和的 Fenwick Tree。加上 `--json` 可查看每次查询访问了哪些批次、哪些批次命中，以及证明大小。

## 比较五种策略

```bash
python src/run_benchmark.py --workload mixed --strategy suite --chain-profile local --epochs 2 --suite-workers 1 --save-csv
```

这条命令顺序运行一个自适应策略和四个固定策略。每种策略处理 240 条记录、11 次查询。先看每行的 `verification_ok`，再比较查询耗时、证明大小和回退比例。CSV 和日志保存在当前工作目录的 `logs/` 下。

| 主结构 | 优先处理的查询 | Python 接口 |
| --- | --- | --- |
| 认证集合 | 记录是否存在 | `Query.bool_exists` |
| Merkle B+ Tree | 字段精确匹配、闭区间查询 | `Query.exact_match`、`Query.range_query` |
| Merkle Trie | 哈希前缀 | `Query.hash_prefix` |
| Fenwick Tree | 时间区间内的金额总和 | `Query.time_range_sum_value` |

演示和上述基准测试使用经验频率预测查询分布。要比较 PatchTST 和经验频率，请看[预测实验](docs/PERFORMANCE_EVAL.md#预测实验)。

## 从 Python 调用

在虚拟环境中安装后，可使用 `skyeye` 包和 `skyeye-demo`、`skyeye-benchmark` 命令。

```bash
python -m pip install -e .
python examples/cross_epoch.py
```

[完整示例](examples/cross_epoch.py)为两批记录分别构建 Fenwick Tree 和 Merkle Trie。查询和验证只需三步。

```python
from skyeye import Query, QueryResultVerifier

query = Query.time_range_sum_value(start_time=11, end_time=20)
result = system.execute_query(query)
report = QueryResultVerifier(system.query_engine.global_root_index).verify(result)
```

示例中的两条区间内记录分别为 `4.0` 和 `3.0`，验证后的总和为 `7.0`。验证器依赖当前全局根索引。严格非成员证明、单凭根哈希独立验证及真实链上部署超出当前实现范围，详见[验证边界](docs/ARCHITECTURE.md#验证时信任什么)。

## 历史实验

下图展示 30、50 和 80 个 epoch 的三组历史运行。每组上行表示新批次采用的主结构，下行表示当期出现最多的查询类型。观察颜色切换的位置，可以看到索引选择对热点变化的响应。

![三组流式实验中各批次的主结构与实际查询热点](artifacts/figures/figure8_structure_selection_timeline.png)

[原始 CSV 和绘图方法](artifacts/README.md) · [工作负载与指标定义](docs/PERFORMANCE_EVAL.md)

## 开发与许可

- 核心实现位于 [src/skyeye](src/skyeye/)，论文绘图脚本位于 [scripts](scripts/)。运行 `python -m unittest discover -s tests -v` 检查修改，详见[贡献指南](CONTRIBUTING.md)。
- SkyEyeSystem 采用 [Apache License 2.0](LICENSE)。[第三方说明](THIRD_PARTY.md)列出 PatchTST 来源、许可证和本项目的修改。
