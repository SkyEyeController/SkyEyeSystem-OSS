# 第三方软件与实验材料

## PatchTST

[PatchTST_self_supervised](src/skyeye/learning/PatchTST_self_supervised/) 基于 [yuqinie98/PatchTST 的自监督实现](https://github.com/yuqinie98/PatchTST/tree/204c21efe0b39603ad6e2ca640ef5896646ab1a9/PatchTST_self_supervised)。上游代码按 [Apache License 2.0](src/skyeye/learning/PatchTST_self_supervised/LICENSE) 分发。参考文献为 Nie、Nguyen、Sinthong 和 Kalagnanam 的 [A Time Series is Worth 64 Words](https://arxiv.org/abs/2211.14730)。

与上述参考版本相比，以下文件包含 SkyEyeSystem 的修改。

| 文件 | 变化 |
| --- | --- |
| `datautils.py` | 接入 `bridge_queryhot` 数据集 |
| `patchtst_supervised.py` | 增加自定义训练数据路径和切分参数 |
| `src/callback/scheduler.py` | 调整学习率调度器的兼容性 |
| `src/data/pred_dataset.py` | 适配时间字段转换 |

## 项目材料

[实验目录](artifacts/)中的图表、基准数据、合成工作负载，以及 [learning](src/skyeye/learning/) 下的窗口预测权重来自 SkyEyeSystem 原仓库。它们与上游 PatchTST 代码的来源不同。上游许可证只适用于相应第三方代码。

SkyEyeSystem 的原创代码、随附模型权重和实验材料按 [Apache License 2.0](LICENSE) 发布。第三方软件保留其原始著作权声明与许可，详见 [NOTICE](NOTICE)。
