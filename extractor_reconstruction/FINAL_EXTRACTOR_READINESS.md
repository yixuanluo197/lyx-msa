# 正式特征生成就绪决定

本报告保留 `b365cd0` 发布时的预备验收记录。正式权重已冻结，18 个完整分片于 2026-11-30 20:03:27 UTC 产出并完成复核。 [最终训练就绪结论](FINAL_TRAINING_READINESS.md) · [全量生成报告](FEATURE_GENERATION_REPORT.md)

当时六个组合的联合工程 smoke 已完成。两库的正式 Fairseq 权重和 MELD 新上下文音频链需通过共同样本复验，随后才可生成完整划分。 [联合验收](CLEAN_FEATURE_SMOKE_TEST.md) · [资源估算](COMPUTE_RESOURCE_ESTIMATE.md)

2026-11-30 17:09 UTC 上传前核验时，IEMOCAP RoBERTa 完成 3,840/4,800 次更新，MELD RoBERTa 完成 4,680/9,390 次更新，MELD 音频仍在拟合 Train-only 选择器。正式生成队列处于等待最终小样本收据阶段。仓库提供实现、环境入口和 SHA-256 清单。数据、权重、运行日志及生成的 NPZ 由实验环境保存。

| 数据集 | 模态 | 使用方案 | `b365cd0` 发布时的状态 |
| --- | --- | --- | --- |
| IEMOCAP | 文本 | Meta Fairseq RoBERTa-Large + COSMIC GPT-2 BPE，Canonical 六类微调，24–21 层 BOS | 正式任务拟合进行中 |
| MELD | 文本 | 同架构和上游预处理，Canonical 七类独立微调，24–21 层 BOS | 正式任务拟合进行中 |
| IEMOCAP | 音频 | audEERING OpenSMILE 标准 IS10，单声道 16 kHz PCM16 | 1,582 维流程可冻结，等待联合门控 |
| MELD | 音频 | IS13 ComParE 6,373、Train-only 新缩放与 L2-SVM 选出的 1,611 个坐标、新 BiGRU 300 维 | 正式选择器和新 BiGRU 拟合进行中 |
| IEMOCAP | 视觉 | YuNet、FER+ ONNX 分类前 1024 维嵌入与固定 342 维投影，逐原 AVI 时窗识别目标说话人 | 固定面板规则通过 Train 证据检查并通过两角色接口验收 |
| MELD | 视觉 | 同一 FER+ 编码器和投影，逐话语 MP4 跟踪人脸，按嘴部和音轨同步匹配发言者 | 替代链已实现和小样本验收，无法确认时标记缺失 |

下载资产包括 Meta RoBERTa-Large 归档和模型、COSMIC 的 GPT-2 配置及词典、audEERING OpenSMILE 与完整官方配置树、ONNX Model Zoo FER+ 八分类模型和 OpenCV Zoo YuNet。生成资产包括 FER+ 分类前导出图、固定投影和音频小拟合权重。文件级 SHA-256 和来源均已记录。 [资产清单](EXTRACTOR_ASSET_MANIFEST.csv)

MELD 原 `audio_weights_emotion.hdf5` 只能随原 1,611 维坐标复用。正式方案用新选择器和与之匹配的新 BiGRU，保留老 Keras 掩码和循环门语义。两库视觉使用 FER+ 同任务公开模型作为替代，作者原 DenseFace 权重和 342 维特征空间仍未恢复。 [音频实现](AUDIO_EXTRACTOR_IMPLEMENTATION.md) · [视觉实现](VISUAL_EXTRACTOR_IMPLEMENTATION.md)

统一正式接口为分角色 NPZ，模型数据以 float32 输出，文本每条四路 1,024 维，音频 IEMOCAP 1,582、MELD 300，视觉每条 342 维。按 Canonical Dialogue、原始 Utterance ID 和原始开始时间对齐。有效位和缺失原因单独保存，MELD 原始媒体缺两条的事实保留。推理前保存权重、配置、输入和格式的 SHA-256。 [接口规格](FEATURE_INTERFACE_SPEC.json)

生成门控要求同一套正式权重通过 Train/Validation 前向、重复性、完整 ID、维度和时间对齐核验。正式特征按六条链发布，由联合登记器验证 18 份分片。Canonical Split 和公开缓存保持原状态。本轮没有执行 Test 标签驱动的工作、输入干扰、M³Net 或 CMERC 训练。

全量生成入口等待两套文本权重、本地 MELD 音频最终验收和视觉验收，并校验六条链的权重、输入与最终小样本收据。监督会话 `lyx_feature_generation` 的运行阶段写入 `features_reconstructed/logs/formal/generation_state.log`。正式集合的 `feature_manifest.json` 已报告 `mode=full`、`status=complete` 和 18 个分片。 [全量运行入口](run_full_generation.sh) · [正式特征清单](FEATURE_MANIFEST.json)
