# 实验指南

所有命令从仓库根目录执行。演示和基准测试使用生成的记录与查询，无需下载数据。历史结果和新实验分开存放，参见[实验归档](../artifacts/README.md)。

## 选择入口

| 目标 | 命令 | 依赖 |
| --- | --- | --- |
| 看四批数据的路由和验证过程 | `python src/run_demo.py --json` | 标准库 |
| 对比五种调度策略 | `python src/run_benchmark.py --chain-profile local --suite-workers 1` | 标准库 |
| 检查正常结果与篡改结果 | `python src/run_chapter5_experiments.py --experiment correctness --no-plot` | 标准库 |
| 导出比较图 | `python src/run_benchmark.py --chain-profile local --plot` | `.[plot]` |
| 对比两种预测器 | `python src/run_chapter5_experiments.py --experiment prediction --no-plot` | `.[predict]` |

按需在虚拟环境中运行 `python -m pip install -e ".[plot]"` 或 `python -m pip install -e ".[predict]"`。完整训练和绘图环境可用 `python -m pip install -r requirements.txt` 安装。

## 基准测试

先顺序执行两次小规模对比，检查验证状态与导出结果。

```bash
python src/run_benchmark.py --workload mixed --strategy suite --chain-profile local --epochs 2 --suite-workers 1 --repeat 2 --save-json --save-csv
```

输出位于当前目录的 `logs/`。JSON 保存各次运行，`*_summary.csv` 每次运行一行，`*_aggregate.csv` 每个策略一行。后者只在重复运行并导出 CSV 时生成。默认重置 `benchmark_run.log`，传入 `--append-log` 可追加日志。演示独立写入 `demo.log`。

| 参数 | 说明 |
| --- | --- |
| `--workload` | `mixed`、`prefix_heavy`、`analytics_heavy` 默认都是 4 批，每批 120 条记录。流式负载见下节。 |
| `--strategy` | `adaptive` 使用经验频率和成本估计为新批次选主结构。另有 `auth_set`、`merkle_bplus`、`merkle_trie`、`fenwick_tree` 四种固定主结构。默认 `suite` 依次汇报全部五种策略。 |
| `--chain-profile` | 默认 `ethereum`，还可选 `local`、`bsc`、`polygon`。全部是[模拟参数](../src/skyeye/notary/simulator.py)，无需连接 RPC 或提交交易。 |
| `--suite-workers` | 默认 0，最多同时运行五个策略。设为 1 可减少并行竞争和内存占用。 |
| `--plot` | 同时写入 CSV 和 `logs/plots/` 下的比较图。 |

已有结果可直接绘图。下面的命令读取归档的 30 批实验。

```bash
python src/plot_benchmark.py --csv artifacts/benchmarks/benchmark_stream_cycle_heavy_20260502_075154_summary.csv --output-dir logs/plots
```

### 流式负载

`stream_cycle_heavy` 默认生成 120 个 epoch，每批 10,000 条记录、100 次查询。多进程运行时内存开销较大。先用一批检查环境，再按需要扩大规模。

```bash
python src/run_benchmark.py --workload stream_cycle_heavy --strategy adaptive --chain-profile local --epochs 1 --save-csv
```

[分进程脚本](../src/run_benchmark_split_suite.py)逐个启动策略，将中间结果留在 `logs/split_suite_parts/`。它默认复用已有结果。更换代码、重复次数或其他配置后，可以用 `--no-resume` 强制重跑。

```bash
python src/run_benchmark_split_suite.py --workload mixed --epochs 2 --chain-profile local --strategies adaptive merkle_bplus --no-resume --no-plot
```

### 怎样解释结果

- `verification_ok` 表示本轮查询均通过原型验证器。基准测试遇到验证失败会中止。验证的信任假设见[架构导读](ARCHITECTURE.md#验证时信任什么)。
- `avg_query_ms`、`p95_query_ms` 统计 `execute_query()` 的墙钟耗时，包括生成证明与记录查询特征。验证时间另计为 `verify_ms_total`。
- `avg_proof_bytes` 沿用实验代码的 `json.dumps(proof, default=str, sort_keys=True)` UTF-8 长度估计。证明对象会转成字符串，未定义网络传输编码。
- `fallback_access_rate_percent` 的分母为实际访问结构的批次数，排除时间不相交的批次。第五章实验的 `gf_ads_usage_rate` 以全部覆盖批次为分母，取值 0 至 1。两列不能直接对照。
- `avg_epoch_storage_bytes` 通过遍历 Python 对象估算，与磁盘占用和进程峰值内存不同。Windows 缺少 `resource` 时，流式进度中的 `mem_mb` 显示为 `nan`。
- `hotspot_prediction_accuracy_percent` 只统计产生预测的批次。若 `hotspot_prediction_evaluated` 为 0，说明没有可评估预测。
- `avg_anchor_*` 是模拟耗时、费用或数据量。它们不能用于估计真实公链的当前手续费。

**比较范围。** 基准生成器最多让一次查询覆盖 30 个连续批次。热点查询会参考各策略已选的索引调整目标记录或批次范围。即使输入记录和查询类型计划相同，最终查询也可能不同。第五章的若干实验还将策略名写入随机种子。使用这些结果时应保留工作负载、策略、实际查询分布和并发设置，避免把差异全部归因于索引本身。

## 分组实验

[run_chapter5_experiments.py](../src/run_chapter5_experiments.py) 保留毕业设计第五章的实验分组。结果写入 `logs/chapter5/`，图片位于其 `plots/` 子目录。加 `--no-plot` 可仅生成 CSV。

| `--experiment` | 内容 |
| --- | --- |
| `correctness` | 正常结果、篡改记录、遗漏记录或批次证明、旧根、篡改聚合值与清单元数据。检查 `matches_expected`。 |
| `ads-mapping` | 五类查询热点与固定索引。历史标签 `gf_ads` 和 `fixed_merkle_bplus` 目前都指定 B+ 树为主结构。 |
| `fixed-query-latency` | 单独测量指定查询类型和主结构。该组需要显式选择。 |
| `dynamic`、`history` | 热点迁移与历史访问范围对策略的影响。 |
| `proof-scaling` | 批次数从 5 增至 100 时，全局证明、局部证明与结果大小的变化。 |
| `prediction` | 预测下一窗口的查询分布，保存逐步预测和实际分布。 |

缩小参数可检查 `all` 覆盖的六组实验。若未安装 PyTorch，涉及 PatchTST 的策略可能走经验频率回退。

```bash
python src/run_chapter5_experiments.py --experiment all --single-epochs 2 --dynamic-phase-epochs 1 --records-per-epoch 120 --proof-scale-records-per-epoch 100 --queries-per-epoch 5 --no-plot
```

[单独的无回退延迟脚本](../src/run_no_fallback_latency_experiment.py)跳过系统路由。部分不匹配的结构会直接扫描记录，输出用于分析局部执行路径。

## 预测实验

```bash
python -m pip install -e ".[predict]"
python src/run_chapter5_experiments.py --experiment prediction --no-plot
```

[预测器](../src/skyeye/learning/predictor.py)默认加载随项目提供的窗口分布权重，使用 CPU。每个窗口最多 40 次查询，输入最近 64 个窗口，特征包括五类查询占比、回退比例、平均时延和证明大小。读取 CSV 时检查 `forecast_meta`。只有 `mode` 为 `patchtst-self-supervised` 且 `fallback_used` 为 `false` 时才使用了模型推理。模型不可用会产生警告，并由经验频率接管。分享 CSV 前可移除其中的本机权重路径。

### 从合成数据试跑训练

下例生成 1,600 个新窗口，训练一个 epoch，用于检查数据读取、训练和权重保存。它与归档权重的训练规模不同。训练入口在[上游代码目录](../src/skyeye/learning/PatchTST_self_supervised/)，相关修改见[第三方说明](../THIRD_PARTY.md)。

```bash
python -m pip install -e ".[train]"
python scripts/generate_query_hotness_dataset.py --windows 1600 --output logs/queries.csv
python src/skyeye/learning/PatchTST_self_supervised/patchtst_supervised.py --dset bridge_queryhot --root_path logs --data_path queries.csv --context_points 64 --target_points 1 --patch_len 16 --stride 8 --n_heads 4 --n_epochs 1 --num_workers 0 --batch_size 32 --scaler none --revin 0
```

当前目录下的 `saved_models/` 保存训练权重，`temp/` 保存临时检查点。新权重不会自动覆盖随项目提供的文件。可调用 `skyeye.learning.build_patchtst_predictor(checkpoint_path=...)` 指定与模型配置匹配的可信权重。
