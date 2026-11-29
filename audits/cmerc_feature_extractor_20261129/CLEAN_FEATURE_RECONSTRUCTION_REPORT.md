# 干净特征重建报告

原始输入的完整重建要求冻结且可归属的提取器、原始输入处理、对应话语的发布特征。当前完成了参考特征形状和 dtype 核验，以及 MELD 选后音频缓存的冻结后半链复跑。范围限定为 Canonical Train / Validation。共享 pickle 需要反序列化容器，检查程序只索引 ID、原文和指定特征槽位，未查阅 Test 标签字段或计算 Test 指标。 [冻结划分](../../canonical_split/canonical_split_manifest.json) · [参考向量统计](FEATURE_DIMENSION_SUMMARY.csv)

## 原始输入重建状态

| 数据集 | 模态 | 已核验参考形状和 dtype | 整链状态 | 阻断项 |
| --- | --- | --- | --- | --- |
| IEMOCAP | 文本 | 每条四路 `[1024]`，float32 | 未运行 | 实际微调权重、历史 Fairseq 及资产绑定 |
| MELD | 文本 | 每条四路 `[1024]`，float32 | 未运行 | 实际微调权重、历史 Fairseq 和精确原文版本 |
| IEMOCAP | 音频 | 每条 `[1582]`，float32 | 未运行 | 原 OpenSMILE 版本及配置、PCM 切段和标准化 |
| MELD | 音频 | 每条 `[300]`，float32 | 仅 1611→300 已运行 | 原始 PCM 前端、6373 列到选后 1611 的映射及拟合参数 |
| IEMOCAP | 视觉 | 每条 `[342]`，float64 | 未运行 | 绑定到官方产物的权重、帧、人脸和话语级聚合配置 |
| MELD | 视觉 | 每条 `[342]`，float64 / float32 | 未运行 | 原权重和精确处理链、缺失帧与零向量规则 |

各项从原始文本、音频、视频起算的 MAE、RMSE、最大绝对误差、余弦相似度和逐话语一致率均为 **未测得**。PKL 字节相同和向量形状一致属于来源及接口证据。

## MELD 冻结子链实测

输入是 MELD 发布的 emotion 选后 1611 维缓存，调用原 Keras HDF5 BiGRU 的 `utter` 隐层。CPU 推理覆盖 Canonical Validation 的 114 个 Dialogue 和 1,109 条真实话语。另按 Dialogue 和 Utterance ID 直接核对，1,109 条发布的 MELD `audio_emotion.pkl` 参考行与 CMERC pickle 中的音频参考行全部逐元素相等。两次使用同一份冻结权重，实际比较的参考与输出均为 float32，形状为 `[1109,300]`，误差聚合用 float64。HDF5 元数据为 Keras 2.2.0，两次运行均在 TensorFlow/Keras 2.14.0 中执行。 [权重、输入与运行证据](AUDIO_EXTRACTOR_AUDIT.md)

| mask 执行语义 | MAE | RMSE | 最大绝对误差 | 平均余弦 | 逐话语一致率 |
| --- | ---: | ---: | ---: | ---: | --- |
| TensorFlow/Keras 2.14.0 `Bidirectional` 默认 | 0.0004138386 | 0.01946793 | 0.9999994 | 0.999999999999991，1,108 条有定义 | 容差内 1,108/1,109，严格相等 0/1,109 |
| 在 2.14.0 环境实现上游 Keras 2.2.0 的逐方向 mask 保留前态及反向复序 | 4.1258e-8 | 8.6376e-8 | 1.5348e-6 | 0.9999999999999908，1,109 条有定义 | 容差内 1,109/1,109，严格相等 0/1,109 |

容差为 `atol=rtol=1e-5`，每条话语的全部坐标都满足才算一致。现代默认下唯一超差的真实行是 Dev 原始 `110/7`，全局 Dialogue 1149。1611 维缓存全零，现代实现输出全零。官方 300 维参考非零，分别保留前一句的前向半向量和后一句的反向半向量，符合旧版 mask 语义。在相同权重下复现此语义后，真实行及 2,653 个 padding 位置均在该容差内。真实话语指标排除了 padding。现有证据只覆盖选后缓存→300 维，原始 WAV→1611 仍未重建。 [Keras 2.2.0 双向层](https://github.com/keras-team/keras/blob/2.2.0/keras/layers/wrappers.py#L487-L515) · [TensorFlow 后端 mask](https://github.com/keras-team/keras/blob/2.2.0/keras/backend/tensorflow_backend.py#L2909-L2925)

## 后续整链重建的验收

1. 为干净原始输入记录数据集、Canonical role、Dialogue ID、Utterance ID、文本版本或媒体位置，以及原提取代码、权重和配置的 SHA-256。
2. 冻结提取器与统计量，按原路径推理。对齐每条话语的流和时间顺序，分别记录发布特征存储 dtype 与下游 float32 dtype。
3. 逐坐标计算候选减参考的差值，汇总绝对值均值、均方根和最大绝对值。以话语为单位统计余弦和一致率，零范数单列，真实话语与 padding 分开。文本的 T1–T4 分层比较。数值容差在运行前冻结，同时保留严格相等率。
4. 全量记录失败行、缺失输入和处理策略，通过整链 clean 验收后才可用同一接口替换干扰后的流。 [最终决定](FINAL_READINESS_DECISION.md)
