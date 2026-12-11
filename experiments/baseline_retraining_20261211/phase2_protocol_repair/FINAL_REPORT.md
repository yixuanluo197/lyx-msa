# Phase 2：协议修复与单 Seed Validation Pilot

VALIDATION_PILOT_SINGLE_SEED_NOT_FINAL_CLAIM

8/8 个预设任务完成；IEMOCAP 每任务 80 轮、MELD 每任务 40 轮，Seed=20261203。发布前核验完整 epoch、真实 Smoke、选模最早 argmax、实际配置、源码锁、输入签名、Teacher lineage 及日志哈希。Checkpoint 字节签名核验：True。未加载其张量。

训练源码 Commit：`ee2640af020ef862f43ca5bc3755e840a5e1e333`；SOURCE_LOCK SHA-256：`4f3d782e4ac65c19cbfeb5e83632f3ac4240e4b42c0d3f06b6790011672c968a`。

## 监督修复与固定输入

IEMOCAP Train 保留 5163 个上下文位置，仅 5112 个已知标签参与监督；Validation 保留 647 个位置，646 个标签评价。51 条 Train 未知标签不再映射成类别 0；分类、CC、MSCL、CSCL、Train-only Difficulty 均使用 Canonical known-label mask。全部辅助视图诊断 unknown eligible=0；Difficulty unknown supervised=0。MELD Train/Validation 为 9989/1109。输入限定 IEMOCAP D 全重建，MELD MinMax B + COSMIC 文本 + DenseFace V0；未使用官方特征值。

## Validation 结果

| Dataset | Model | Loss | Epoch | W-F1 % | Macro-F1 % | Acc % | ECE % | NLL | Δ历史 W-F1 pp | Δ新 Legacy pp |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP | m3net | weighted_nll | 26 | 69.8594 | 69.2109 | 69.6594 | 6.8450 | 0.763873 | +2.3507 | NA |
| IEMOCAP | cmerc | weighted_nll | 69 | 70.3641 | 68.5552 | 70.4334 | 13.0228 | 0.907240 | -0.4204 | NA |
| MELD | m3net | legacy | 9 | 63.9582 | 50.3179 | 65.1939 | 21.1528 | 1.182155 | -0.1306 | +0.0000 |
| MELD | cmerc | legacy | 9 | 63.9831 | 50.7593 | 65.1037 | 17.1463 | 1.137716 | +0.2325 | +0.0000 |
| MELD | m3net | ce | 40 | 64.5625 | 54.4266 | 65.1939 | 28.2607 | 2.657540 | +0.4737 | +0.6043 |
| MELD | cmerc | ce | 14 | 63.3876 | 47.9555 | 65.1037 | 20.1449 | 1.496180 | -0.3630 | -0.5955 |
| MELD | m3net | focal | 14 | 63.6925 | 52.2614 | 63.8413 | 10.2276 | 1.126875 | -0.3963 | -0.2657 |
| MELD | cmerc | focal | 17 | 64.1298 | 52.1361 | 65.0135 | 16.3870 | 1.232618 | +0.3792 | +0.1467 |

MELD 下一阶段共同候选为 **ce**；预先规定的两模型 Validation Weighted-F1 等权均值分别为 legacy=63.9707%、ce=63.9750%、focal=63.9112%。仅该均值用于选择；Macro-F1、Accuracy、ECE、NLL 不参与选模。精确并列时依次优先 CE、Focal、Legacy。

## 核心科研判断

CE按预设均值规则成为暂定共同候选，但对Legacy仅高 **0.0043874个百分点**，不能据此宣称有可靠增益。M³Net的CE提高0.6043个百分点，CMERC的CE下降0.5955个百分点，二者几乎抵消；CMERC本轮最好为标准Focal。M³Net CE所选点ECE/NLL明显更差，置信度质量没有随分类分数改善。IEMOCAP仅M³Net相对历史同Seed上升，CMERC下降0.4204个百分点。完整取舍、梯度尺度和后续边界见 [RESEARCH_INTERPRETATION.md](RESEARCH_INTERPRETATION.md)。

## 训练健康性与下一阶段

全部分类和辅助目标 raw/scaled loss、对全部可训练参数的 raw/scaled 梯度范数均有限；共 1400 个 epoch/component 聚合记录，其中零 raw-gradient 批次数合计 0（跨 component 计数，并非唯一 batch 数）。零梯度本身可能来自无有效对比对或 hinge 未激活，须结合支持数判读，不将其自动解释为损失失效。完整均值/范围及正负支持见诊断 CSV。

工程上具备下一阶段 Validation 学习率搜索的前提：完整训练、可复现选模、未知标签排除和对应 Teacher 冻结均通过。本阶段没有搜索学习率；共同损失候选仅由本轮单 Seed 选出，不能据此断言跨 Seed 最优。CC/MSCL/CSCL 权重保持原值，当前结果不足以授权改权重。BN、未打包 BiGRU、Padding、发布顺序和 Dropout 保持原协议。

## 验证与入口范围

本轮新增回归测试及既有指标测试共93项通过，8组修复后真实Smoke全部通过；400轮训练、20份成功执行记录、41个实际项目模块和2493个外部依赖文件路径均通过来源复核。原工作区分支、状态及已有13个未提交文件哈希保持不变。

已修复协议位于新增 `baseline_protocol_repair` 入口；历史训练入口保留原行为用于复核，后续训练必须沿用修复入口。源码快照包含当时未提交且未被训练入口导入的汇总脚本版本，完整内容和Git状态已冻结；最终汇总器另以publication_code_sha256签名。

## 解释范围

本报告仅基于 Train/Validation 汇总及既有 Phase 1 Validation 元数据。没有 Test 前向、Test 标签读取或 Test 选模。历史五 Seed Clean Test 未被重算或用于本阶段判断。所有历史特征、权重、结果保持原位。单 Seed 无均值±标准差或统计显著性声明；下一阶段需先固定候选协议，再独立比较学习率。本阶段结束，不自动启动下一阶段。
