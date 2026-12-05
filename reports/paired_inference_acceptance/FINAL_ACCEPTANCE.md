# LYX Clean/Corrupted 配对推理准入验收

**整体结论 FAIL，暂不进入三模态正式干扰 Pilot。** MELD 的两个视频编辑均使指定目标失去冻结视觉有效性。V 和 TAV 因缺少有效的目标话语配对，在下游推理前被拦截。

## 正式 Test 指标和资产

两库的 Clean Test 分类、分类别 F1 和置信度校准表已经完成。Corrupted Test 均标为 N/A。全部结果来自题定的原 Validation-selected 权重、签名预测及 Canonical Test 真值。IEMOCAP D 和 MELD MinMax B 各校验五个 Seed 的 M³Net 和 CMERC，共 20 个权重、训练配置及对应特征来源。执行前核验远端 main 为 2d7477e，交接提交 d0c3c40 是其祖先。 [Test 指标表](../baseline_metrics_tables/TABLES.md) · [Test 指标与数据来源审计](../baseline_metrics_tables/METRIC_AND_DATA_AUDIT.md)

## Clean 原始输入重放

每库选择一个 Validation 对话。文本、音频、视觉均从原始输入重提取。使用各自原 Validation 批次和对话内完整时序，同批其他对话沿用其冻结特征。两库各五 Seed 的 M³Net 和 CMERC 全部复现归档的预测类别。

| 数据集 | 对话话语数 | 文本特征最大绝对差 | 音频特征最大绝对差 | 视觉特征最大绝对差 | log-softmax 最大绝对差 | 概率最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IEMOCAP | 24 | 0 | 0 | 0 | 1.91e−6 | 2.57e−7 |
| MELD | 11 | 0 | 5.07e−7 | 1.19e−7 | 7.15e−7 | 1.14e−7 |

预设绝对容差分别为文本 1e−4、音频 2e−5、视觉 1e−5、log-softmax 5e−4、概率 1e−4，预测类别和掩码要求完全一致。MELD 音视频和下游推理误差处于 FP32 重放量级，归档缺少逐算子输出，具体误差来源未定位。 [预设验收协议](../../paired_inference/validation_protocol.json) · [逐模型和逐 Seed 证据](ACCEPTANCE_EVIDENCE.json)

## 配对及上下文

| 数据集 | T | A | V | TAV |
| --- | --- | --- | --- | --- |
| IEMOCAP | 通过，24 条 | 通过，24 条 | 通过，24 条 | 通过，24 条 |
| MELD | 通过，11 条 | 通过，11 条 | 拒绝，0 个有效目标 | 拒绝，0 个有效目标 |

通过的六个条件覆盖两个模型和五个 Seed，共 60 份配对输出。Clean/Corrupted 的原始话语键、说话人、时间、标签、评价掩码和下游权重一致。非目标模态的特征指纹逐项相同。IEMOCAP 的视频模糊保留逐位相同的解码音轨，并只更新目标话语的视觉特征。全部 logits、Softmax 概率、预测类别、最大置信度、真实标签和输入清单摘要留在本地。

**MELD BiGRU 重计算通过。** 音频改动只重新提取源索引 4 的 ComParE 描述符，另外 10 条描述符逐位复用。使用原来 1,611 个坐标、Train-only MinMax、冻结 BiGRU 和 33 步右侧填充重新编码完整对话的 11 条话语。10 条未改动的上下文话语的 300 维向量也发生变化。T/A 和 V/TAV 准入判定相互独立。首次合并时，无关视觉条件的拒绝误触发了 T/A 的检查。该入口已修正并增加回归测试。

## MELD 视觉缺失

Test 的重建视觉分片有 1,034/2,610 条有效向量，历史下游共同可用性掩码保留 1,008 条。任何包含视觉的 V、TV、AV、TAV 评价均须同时满足 Clean 和 Corrupted 视觉有效且标签已知，未观察到的人脸始终保留缺失语义。Test 的相应 Corrupted 条件尚未运行，实际配对样本数为 N/A。 [Test 分情绪覆盖表](../baseline_metrics_tables/MELD_TEST_VISUAL_BY_CLASS.csv) · [Test 分对话覆盖表](../baseline_metrics_tables/MELD_TEST_VISUAL_BY_DIALOGUE.csv)

Validation 的 MELD 对话 1134 有 9/11 条 Clean 视觉有效。固定的两个编辑各降至 8/11，其中失效行都是目标索引 4。交集的 8 条属于未改动话语，两个条件均未用它们代替有效目标。

- 高斯模糊 sigma=1 的容器封装使 AAC 解码后的 PCM 长度从 1,032,192 字节变为 1,040,384 字节。该样本未通过纯视觉输入 QC，不能据此分离模糊的影响。
- 独立亮度 0.015 样本保留逐位相同的解码 PCM。目标候选的音画同步得分从 0.2450 降至 0.0742，触发 INSUFFICIENT_AUDIOVISUAL_SYNC 并记录 NO_VERIFIED_SPEAKER_SHOT。原人脸身份和同步阈值继续生效。
- 建议先在 [视觉入口](../../paired_inference/visual.py) 增加编码前后的视频时间戳、采样帧和说话人轨迹对照。用保留音轨和时间基的无编辑容器对照定位偏移，再用预先登记的 Validation 目标核验 V 和 TAV，分别记录通过和拒绝比例。

[验收证据](ACCEPTANCE_EVIDENCE.json) · [配对接口与复现命令](../../paired_inference/README.md) · [输入清单格式](../../paired_inference/manifest.schema.json)
