# 历史实验归档

这里保留毕业设计阶段的实验材料。新运行的基准测试默认写入 `logs/`，不会替换这些历史文件。

## 流式工作负载

五份汇总 CSV 均使用 `stream_cycle_heavy`、`local` 链模拟参数，包含自适应策略和四个固定策略。每个 epoch 有 10,000 条记录和 100 次查询。表中数量均按单一策略计算。

| 运行时间标记 | epoch | 记录 / 查询 | 用途 |
| --- | ---: | ---: | --- |
| [20260430_173257](benchmarks/benchmark_stream_cycle_heavy_20260430_173257_summary.csv) | 30 | 300,000 / 3,000 | 较早运行 |
| [20260502_005550](benchmarks/benchmark_stream_cycle_heavy_20260502_005550_summary.csv) | 50 | 500,000 / 5,000 | 较早运行 |
| [20260502_075154](benchmarks/benchmark_stream_cycle_heavy_20260502_075154_summary.csv) | 30 | 300,000 / 3,000 | 默认绘图输入 |
| [20260502_094003](benchmarks/benchmark_stream_cycle_heavy_20260502_094003_summary.csv) | 50 | 500,000 / 5,000 | 默认绘图输入 |
| [20260502_182620](benchmarks/benchmark_stream_cycle_heavy_20260502_182620_summary.csv) | 80 | 800,000 / 8,000 | 默认绘图输入 |

[benchmarks](benchmarks/) 中的同名前缀 PNG 对应各次运行。[figures](figures/) 中保留整理后的单图与组合图。历史数据没有完整记录运行机器、环境和每次使用的代码版本，无法据此承诺复现相同耗时，或仅凭 `adaptive` 标签判定当时加载了哪个预测模型。

## 从归档数据重绘

在仓库根目录执行。默认输入由 [figure_paths.py](../scripts/figure_paths.py) 统一指定，使用 `--output` 将新图另存到日志目录。某些脚本默认会将图片写回 `artifacts/figures/`。

```bash
python -m pip install -e ".[plot]"
python scripts/plot_structure_selection_timeline.py --output logs/timeline.png
python scripts/plot_epoch_query_latency.py --output logs/query-latency.png
python scripts/plot_epoch_proof_size.py --output logs/proof-size.png
python scripts/plot_epoch_fallback_rate.py --output logs/fallback-rate.png
```

中文图表需要系统提供可用的中文字体。旧脚本的图号曾发生变化，建议按指标名称选脚本。要为单个 CSV 生成通用比较图，可按[实验指南](../docs/PERFORMANCE_EVAL.md)使用 `skyeye-plot`。

## 预测数据

[query_hotness_gaussian.csv](workloads/query_hotness_gaussian.csv) 是归档的合成窗口序列。当前[生成器](../scripts/generate_query_hotness_dataset.py)可生成同列结构的新样本，默认参数生成的内容与该文件不同。每行包含日期、五类查询占比、回退比例和两项代价特征。合成数据中的 `avg_latency_ms` 与 `avg_proof_bytes` 是归一化模拟特征，不能用作实测延迟或线上传输字节数。
