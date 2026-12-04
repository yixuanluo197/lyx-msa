# 统一原始特征重建第一阶段验收

**`READY_FOR_UNIFIED_CLEAN_GENERATION`。** 两套 COSMIC 文本模型完成微调、选模和冻结。原四条音频／视觉链通过资产、配置、环境和 SHA-256 复核。文本六个阶段验收分片均通过 Canonical 话语逐键复核、维度、`float32`、有限值、有效性及对话样本逐位重复推理。 [六链复核](SIX_PIPELINE_FREEZE_AUDIT.md) · [权重及文本分片验收清单](COSMIC_CHECKPOINT_SHA256.json)

| 数据集 | 完成轮次 | 最佳轮次 | Validation Accuracy | 第一阶段文本分片 |
|---|---:|---:|---:|---:|
| IEMOCAP | 30 | 26 | 50.6% | 3 |
| MELD | 30 | 3 | 63.9% | 3 |

统一配方的逐话语接口为 IEMOCAP `4 × 1024 / 1582 / 100` 和 MELD `4 × 1024 / 300 / 342`，顺序为文本、音频、视觉。第一阶段文本采同一条冻结推理入口，保留原话语键、顺序和有效性。IEMOCAP 的 52 条未知标签在原位输出文本特征并屏蔽监督。Test 标签未参与训练、选模或导出。 [Canonical 验收](CANONICAL_SPLIT_ALIGNMENT.md) · [IEMOCAP 训练](IEMOCAP_COSMIC_ROBERTA_TRAINING.md) · [MELD 训练](MELD_COSMIC_ROBERTA_TRAINING.md)

两套任务权重是从 Meta 基础权重经 COSMIC 官方脚本重新微调得到的 LYX 版本。Canonical 的输入路径、监督掩码及调度步数依据本项目实际样本确定。IEMOCAP C100 与 MELD 自训练 DenseNet 沿用上一阶段登记的重建配方。后续统一 Clean 生成应复用本清单的冻结权重、源输入绑定和处理配置。 [统一原始输入配方](../UNIFIED_RAW_FEATURE_PIPELINE.md)

本次产物限于第一阶段的六个文本分片及六链验收。最终 18 份统一 Clean 分片、M³Net、CMERC 和原始输入干扰属于后续阶段。
