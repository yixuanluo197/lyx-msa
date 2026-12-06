# LYX 正式三模态干扰 Validation 结果

**冻结资产技术验收通过，情绪标签保持性为 `PENDING_HUMAN_REVIEW`。** IEMOCAP 和 MELD 的 M³Net、CMERC 五个 Seed 共生成 **170,550** 条正式配对预测。TA、TV、AV、TAV 先在两库的 Seed 20261203 上完成实际联合前向，再扩展至全部冻结 Seed。当前正式 Corrupted 监督准入数为 **0**。 [验收记录](JOINT_INFERENCE_ACCEPTANCE.md) · [冻结来源与归档校验](DATA_SOURCE_MANIFEST.json)

## 主条件覆盖

| 数据集 | 主条件 | 技术通过 / 尝试话语 | 独立版本 | 全 Validation 覆盖 |
| --- | --- | ---: | ---: | ---: |
| IEMOCAP | mild | 240 / 240 | 341 | 37.1% |
| IEMOCAP | pitch_p1 | 579 / 605 | 579 | 89.5% |
| IEMOCAP | pitch_m1 | 569 / 605 | 569 | 87.9% |
| IEMOCAP | timbre_mild | 363 / 605 | 363 | 56.1% |
| IEMOCAP | occlusion_20 | 600 / 600 | 600 | 92.7% |
| IEMOCAP | blur_sigma2 | 600 / 600 | 600 | 92.7% |
| MELD | mild | 329 / 329 | 433 | 29.7% |
| MELD | pitch_p1 | 1015 / 1073 | 1015 | 91.5% |
| MELD | pitch_m1 | 1005 / 1073 | 1005 | 90.6% |
| MELD | timbre_mild | 497 / 1073 | 497 | 44.8% |
| MELD | occlusion_20 | 421 / 421 | 421 | 38.0% |
| MELD | blur_sigma2 | 421 / 421 | 421 | 38.0% |

Mild、Strong、四个带方向的 Pitch、两档 Timbre、三档遮挡和三档模糊各自汇报。每个条件在对应完整有效队列上评分，话语内版本等权，随后话语等权。Strength 或方向分开统计。文本中完全相同的 Mild 与 Strong 输入可共享物理版本。本次发生在冻结视频轨迹的 64×64 灰度裁剪上的视觉操作保留原视频容器和音轨。 [全部条件五 Seed 汇总](SINGLE_MODALITY_SUMMARY.csv) · [样本和真实 K](SAMPLE_COVERAGE_AND_K.csv)

## 三模态共同有效配对

| 数据集 | Canonical Validation | 三个主锚点技术覆盖交集 | 首 Seed 验收话语 | 联合通过话语 | Dialogue 数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | 647 | 211 | 10 | 211 | 12 |
| MELD | 1109 | 147 | 10 | 147 | 68 |

联合用同一组 Mild、Pitch +1、遮挡 20% 物理编辑。T、A、V 同队列比较复用完全相同的组件版本和 Clean 预测。MELD 音频按输入依赖更新整段 Dialogue 的 BiGRU 后，才进行下游单模态或联合前向。 [同队列组合汇总](JOINT_MODALITY_SUMMARY.csv) · [同话语同版本差值](MATCHED_CONTRASTS.csv)

![三模态共同配对队列的预测响应](RESPONSE_COMPARISON.svg)

## 审核状态

两库各条件使用原标签核对身份。所有 Corrupted 记录的标签保持性仍待两位审阅者核验，组合需整体审核。未拟合 E2。E1-Corrupted 只使用冻结 Clean-E1 参数作为迁移诊断。本轮使用 Canonical Validation。 [预测响应分解](PREDICTION_RESPONSE_ANALYSIS.md) · [QC 和拒绝原因](QC_AUDIT.md)

在保有签名 Validation 归档的仓库中，可运行 `python -m formal_modality_interference.report` 复算本目录。统计程序从本地签名回执读取配对预测并公开聚合表。 [执行协议与源码](../../formal_modality_interference/protocol.json)
