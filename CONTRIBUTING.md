# 参与开发

推荐使用 Python 3.10 以上的独立虚拟环境。在仓库根目录运行 `python -m venv .venv`，Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活，Linux 和 macOS 用 `source .venv/bin/activate`。

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/cross_epoch.py
```

[自动测试](.github/workflows/ci.yml)还会从安装包运行命令行入口，并检查 Windows 和 Linux 上的多进程策略对比。按需安装 `.[plot]`、`.[predict]` 或 `.[train]`，详见[实验指南](docs/PERFORMANCE_EVAL.md)。

## 代码位置

- 新增查询或索引时，检查 [查询模型](src/skyeye/core/models.py)、[索引工厂](src/skyeye/storage/factory.py)、[路由](src/skyeye/query/engine.py)和[验证器](src/skyeye/query/verifier.py)。为正常结果、空结果和不完整证明补充可复现用例。
- 调整调度时，说明预测输入、成本计算和切换条件是否变化。性能对比请附工作负载、参数、环境和原始摘要，并标明实际使用的预测器。
- 命令行逻辑在 [cli](src/skyeye/cli/)，原有 `src/run_*.py` 脚本可从源码目录直接启动。导入库时应避免创建或截断日志。

提交问题时，请提供可运行的最小示例、Python 版本、操作系统、期望结果和实际输出。请去掉个人路径和敏感数据。生成物写入 `logs/`，保留 [artifacts](artifacts/) 中的原始记录。修改第三方代码时同步更新[来源说明](THIRD_PARTY.md)。
