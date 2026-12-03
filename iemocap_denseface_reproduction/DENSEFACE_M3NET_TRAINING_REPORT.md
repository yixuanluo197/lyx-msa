# IEMOCAP DenseFace 342 M³Net Baseline 训练报告

C100 和 DenseFace 均从新初始化训练。两组共享 Canonical Train／Validation、文本和音频、话语时间顺序、说话人、标签与观察掩码。两组仅改变视觉值与视觉投影输入维度。每组运行 3 个固定种子、80 轮，Validation Weighted-F1 同分时取最早轮次。选模评分覆盖全部 646 条 Validation 已知标签，视觉输入保持共同掩码。 [训练配置](../downstream_v2/protocol.json) · [对齐审计](OFFICIAL_FEATURE_ALIGNMENT_AUDIT.md)

配对使用相同 Seed 和原始初始化规则。原构造器先初始化视觉投影，再初始化部分共享层；输入宽度改变会消耗不同的随机数，因此两组共享层的初始权重没有逐参数锁定。

模型保留 GRU、说话人嵌入、低频超图、高频图与 concat_DHT 融合。使用 Adam（lr 0.0001，weight decay 0.00003）、batch size 16、类加权 NLL、dropout 0.5。M³Net 的共同缺失掩码沿用 V2。

| 视觉 | Seed | 最佳轮 | Validation 选模 W-F1 | 共同 Validation W-F1 | 原生 Test W-F1 | 最佳权重 SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| c100 | 20261203 | 77 | 58.997 | 59.149 | 57.795 | `093ca7fc889957acba53a3bde9bd1fb86a7faea8baf4ea8bd8a1140a1cd75b23` |
| c100 | 20261204 | 71 | 58.708 | 59.120 | 58.779 | `3d88b9a895b6a7225b22ad62f22141a61e30ecb6dfc31b3c1baccafbed7785cc` |
| c100 | 20261205 | 73 | 56.056 | 55.769 | 58.509 | `d3a5f5333709346e1363b8139021179fd57898d865ea95e7b4b3a640be7856da` |
| denseface | 20261203 | 77 | 57.139 | 57.400 | 60.594 | `8a1094f31195723c8cecca04bcdae10afeae9d3f5b02e1cf2222ca067665a3b7` |
| denseface | 20261204 | 80 | 65.079 | 65.458 | 63.101 | `32debc12767abb498b4198cdfbe4b120ce80428151d82dab4b036342989cf228` |
| denseface | 20261205 | 74 | 59.178 | 60.075 | 58.576 | `56e8c3192c9e8390aaaad0e6b25db77780d8a3efd7f8d59c244ea28d985528d4` |

权重、配置和逐轮日志的 SHA-256 见产物清单。实验目录保留最后一轮权重和最佳权重。 [运行产物 SHA-256](DENSEFACE_ARTIFACT_SHA256.json) · [完整指标](IEMOCAP_ALL_ROLE_METRICS.csv)
