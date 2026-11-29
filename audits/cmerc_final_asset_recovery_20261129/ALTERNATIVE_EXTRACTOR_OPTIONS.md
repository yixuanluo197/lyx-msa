# 公开替代提取器与适用条件

本表供需要从原始输入开展后续实验时选择新方案。替代资产的下载地址、校验值和身份见候选清单。对新特征空间重新拟合的 CMERC 使用独立结果标识，并沿用已冻结的 Canonical Split。 [候选清单](RECOVERED_ASSETS.csv) · [固定划分](../../canonical_split/CANONICAL_SPLIT_PROTOCOL.md)

| 数据集 / 模态 | 可用公开替代与推荐用法 | 更换后是否重训 CMERC |
| --- | --- | --- |
| IEMOCAP / 文本 | 用官方 RoBERTa-Large 基础权重初始化新文本链。可按 COSMIC 结构保留最后四层、BOS、各 1024 维，冻结新 checkpoint、实际 tokenizer 和输入文本版本。可在 Train 拟合、Validation 选模后冻结任务编码器 | **是**。沿用宽度和层索引仍会产生新的向量空间 |
| MELD / 文本 | 同上，独立指定 MELD 的新模型和文本版本。明确 ASCII 策略，按话语 ID 固定实际输入 | **是**。尤其需要重新生成四路训练与验证向量 |
| IEMOCAP / 音频 | 最接近接口的参考是 audEERING IS10 或 IS10 compatibility 配方。若优先建立容易审计的新多模态流水线，可选择 Meta wav2vec2-base 并冻结提取器 | **是**。同为 1582 维的候选配方也需按新特征处理，除非先通过严格的原始 clean parity |
| MELD / 音频 | 首选已具项目实现先例的 Meta wav2vec2-base，固定原 WAV 的解码、单声道和采样率、帧有效区间和池化。也可用公开 ComParE 基础配方建立新声学特征，并在 Train 拟合新的选择规则 | **是**。新声学向量绕过旧 BiGRU 的 1611 维输入契约，新选择器也不应直接接入该 HDF5 |
| IEMOCAP / 视觉 | 可选作者公开的 HSEmotion/EmotiEffLib EfficientNet-B0 FER 权重及嵌入接口。固定说话人、采样、裁剪、缺脸与归并规则 | **是**。按实际嵌入维度配置新输入，完整话语向量重新生成 |
| MELD / 视觉 | 同上，另固定多人物对话的说话人脸匹配和失败处理。若只需要公开的 FER+ 参照，可用 ONNX Model Zoo 的 8 类模型，记录输出为表情 logits | **是**。FER+ 任务相同仍无法提供旧 342 维接口的原语义 |

RoBERTa-Large 基础模型在上一轮已经确认可取，本轮沿用其来源记录。旧 Plan B 的文本与音频方法可作工程参考。其运行采用历史角色边界，历史权重和结果在新划分下需要单独追查训练暴露。 [COSMIC 提取脚本](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction) · [前一轮文本审计](../cmerc_feature_extractor_20261129/TEXT_EXTRACTOR_AUDIT.md) · [Plan B 方法记录](../../experiments/xp_caldist_behavioral_calibration/plan_b_raw_input_pilot/20261120T143131Z/BASELINE_REPORT.md)

公开的 EmoBERTa-Large 和 Hartmann RoBERTa-Large 可作同架构备选。EmoBERTa 模型卡列出 MELD 和 IEMOCAP，两个外部模型都需要核对训练暴露后才适合用于该协议。若缺可核验证据，首选从已知基础模型建立独立文本链。 [EmoBERTa 固定版本](https://huggingface.co/tae898/emoberta-large/tree/8934b68e8b0d9fc3cd961cc7e7605533c7081e59) · [Hartmann 固定版本](https://huggingface.co/j-hartmann/emotion-english-roberta-large/tree/ab319b8cfc7ca91478e74bce639ed8b8e0927d0c)

wav2vec2-base 使用 Meta 公开模型的固定版本。项目现有缓存已与发布方的 LFS SHA-256 对上。HSEmotion 权重使用作者公开的 FER 模型，候选 16 MB 文件已流式核对 SHA-256，审计过程未载入模型。视觉替代中的 ONNX FER+ 归属为另一发布者的模型。 [Meta 模型卡](https://huggingface.co/facebook/wav2vec2-base/tree/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8) · [HSEmotion 嵌入接口](https://github.com/av-savchenko/hsemotion) · [EmotiEffLib 固定权重](https://github.com/sb-ai-lab/EmotiEffLib/blob/8de2d590c5d6174cd6c381848db64da54daff46f/models/affectnet_emotions/enet_b0_8_best_vgaf.pt) · [公开 ONNX FER+](https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/tree/4d016bfebdb4122b1f37511c5a9d40b5c87054a8)

若将新特征作为后续正式实验，先固定实际编码器、原始输入版本、预处理、输出维度、对齐、缺失策略及 SHA-256。之后先完成新 clean baseline 的训练、验证选模和模型冻结，再由原始输入干扰进入同一提取链。新链引用的是所选公开模型及新的训练协议。
