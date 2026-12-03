# IEMOCAP DenseFace 342 CMERC 训练报告

C100 和 DenseFace 均从新初始化训练。两组共享 Canonical Train／Validation、文本和音频、话语时间顺序、说话人、标签与观察掩码。两组仅改变视觉值与视觉投影输入维度。每组运行 3 个固定种子、80 轮，Validation Weighted-F1 同分时取最早轮次。选模评分覆盖全部 646 条 Validation 已知标签，视觉输入保持共同掩码。 [训练配置](../downstream_v2/protocol.json) · [对齐审计](OFFICIAL_FEATURE_ALIGNMENT_AUDIT.md)

配对使用相同 Seed 和原始初始化规则。原构造器先初始化视觉投影，再初始化部分共享层；输入宽度改变会消耗不同的随机数，因此两组共享层的初始权重没有逐参数锁定。

每组使用对应视觉和种子的本轮 M³Net 最佳权重逐对话重算 Train Difficulty。CMERC 主网络独立初始化，沿用课程学习、五路原始训练对照、HSCL 与置信约束。12 个新权重统一锁定后才读取 Test 标签。

| 视觉 | Seed | 最佳轮 | Validation 选模 W-F1 | 共同 Validation W-F1 | 原生 Test W-F1 | 最佳权重 SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| c100 | 20261203 | 64 | 59.749 | 60.009 | 59.543 | `20dba6d70d953302fcae0bce80c864646fa3ad2737344167a1b5947fae547e21` |
| c100 | 20261204 | 77 | 58.928 | 61.172 | 58.181 | `2dd8a853a16ed439982b6feae575e8a22bf79dc9eb3ff880ce88342835a4b432` |
| c100 | 20261205 | 64 | 61.148 | 61.649 | 59.281 | `8f4a28a2f44a7ebcb508aaffc54fef6f9f3fe3d5663fbc6b2fe914c8e7ad392a` |
| denseface | 20261203 | 79 | 63.212 | 63.625 | 60.452 | `7454309e58373e48339570bfa64433bda01baa5d3997edbf3049e2f622690851` |
| denseface | 20261204 | 79 | 62.493 | 63.254 | 61.906 | `dfa189402faad8503a530297bacd785036b9e79a33f1302c8adf5ba18b3c24e7` |
| denseface | 20261205 | 77 | 59.722 | 59.744 | 58.751 | `53741d43951d46110a1092bac88a1329e3b8c8743fa6495ca2a99044242c274d` |

权重、配置和逐轮日志的 SHA-256 见产物清单。实验目录保留最后一轮权重和最佳权重。 [运行产物 SHA-256](DENSEFACE_ARTIFACT_SHA256.json) · [完整指标](IEMOCAP_ALL_ROLE_METRICS.csv)
