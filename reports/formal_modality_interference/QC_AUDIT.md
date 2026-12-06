# 数据、输入与推理 QC

## 检查范围

- 逐条锁定 Dataset、Dialogue、Utterance、Source Index、继承标签、模型、Seed、条件和组件哈希。单模态下游归档必须与通过对应上游 QC 的资产索引完全相符。联合四组按同话语锁定物理组件。
- 报告程序逐条重算 Softmax 与 logits 的一致性、JS 与冻结 E1 输出，检查概率有限和归一。下游模型执行保留原批次及对话上下文，签名回执记录的 PyTorch 为 `1.13.1+cu117`。正式五 Seed 的 Clean 概率重放最大误差为 **3.839e-07**，log 概率最大误差为 **3.815e-06**。配对 Clean Top-1 要求一致。
- 文本遵守冻结 POS、可见 ADJ、BPE 与位置长度。音频按方向、目标 F0 或共振峰分别核验，在相同 PCM 约束下运行。视觉使用原有效人脸轨迹和对应 64×64 裁剪。各条件保留非目标模态及目标影响范围之外的特征。 IEMOCAP 的 Clean 及各编辑轮各重复前向 600 条轨迹。MELD 在冻结的 16 帧批次边界上，对 Clean 和各编辑轮分别重复核验 12 条等间距抽取的话语。两库的编辑像素均按全队列逐版本重放。
- MELD 的音频组件以一个目标原始描述符替换组成完整对话，复用已有冻结 L2、MinMax 与 33 步 BiGRU。联合装配把这个完整音频特征上下文与同话语文本和视觉输入一起送入模型。首 Seed 小样本和正式联合阶段分别独立重放 **10** 和 **147** 个不同 Pitch +1 目标的全 Dialogue BiGRU，两阶段和签名单模态音频的最大绝对差分别为 **1.043e-06** 和 **1.222e-06**。单模态阶段记录 **59,718** 个有效同行特征位置的绝对变化大于 1e−6。 物理输入和预测档案的 SHA-256 由清单绑定。 [模型与归档来源](DATA_SOURCE_MANIFEST.json) · [联合检查范围](JOINT_INFERENCE_ACCEPTANCE.md)

## 上游拒绝

| 数据集 | 条件 | 尝试后仍为 K=0 的话语 | 拒绝记录按原因计数 |
| --- | --- | ---: | --- |
| IEMOCAP | mild | 0 | `{"no_observable_adjective": 406, "unknown_label": 1}` |
| IEMOCAP | strong | 0 | `{"no_observable_adjective": 406, "unknown_label": 1}` |
| IEMOCAP | pitch_p1 | 26 | `{"excess_clean_clipping": 8, "excessive_headroom_attenuation": 1, "pitch_outside_target_tolerance": 25, "silent_or_very_low_level": 33, "unknown_label": 1}` |
| IEMOCAP | pitch_m1 | 36 | `{"excess_clean_clipping": 8, "excessive_headroom_attenuation": 2, "pitch_outside_target_tolerance": 34, "silent_or_very_low_level": 33, "unknown_label": 1}` |
| IEMOCAP | pitch_p2 | 39 | `{"excess_clean_clipping": 8, "excessive_headroom_attenuation": 1, "pitch_outside_target_tolerance": 38, "silent_or_very_low_level": 33, "unknown_label": 1}` |
| IEMOCAP | pitch_m2 | 44 | `{"excess_clean_clipping": 8, "excessive_headroom_attenuation": 2, "pitch_outside_target_tolerance": 42, "silent_or_very_low_level": 33, "unknown_label": 1}` |
| IEMOCAP | timbre_mild | 242 | `{"excess_clean_clipping": 8, "silent_or_very_low_level": 33, "timbre_f0_not_preserved": 59, "timbre_formant_shift_unverified": 183, "unknown_label": 1}` |
| IEMOCAP | timbre_strong | 166 | `{"excess_clean_clipping": 8, "silent_or_very_low_level": 33, "timbre_f0_not_preserved": 76, "timbre_formant_shift_unverified": 90, "unknown_label": 1}` |
| MELD | mild | 0 | `{"no_observable_adjective": 780}` |
| MELD | strong | 0 | `{"no_observable_adjective": 780}` |
| MELD | pitch_p1 | 58 | `{"decoded_duration_under_80_percent_of_annotated": 1, "duration_below_300_ms": 20, "insufficient_clean_voicing": 12, "missing_signed_original_audio": 1, "pitch_outside_target_tolerance": 58, "silent_or_very_low_level": 2}` |
| MELD | pitch_m1 | 68 | `{"decoded_duration_under_80_percent_of_annotated": 1, "duration_below_300_ms": 20, "insufficient_clean_voicing": 12, "missing_signed_original_audio": 1, "pitch_outside_target_tolerance": 68, "silent_or_very_low_level": 2}` |
| MELD | pitch_p2 | 96 | `{"decoded_duration_under_80_percent_of_annotated": 1, "duration_below_300_ms": 20, "insufficient_clean_voicing": 12, "missing_signed_original_audio": 1, "pitch_outside_target_tolerance": 96, "silent_or_very_low_level": 2}` |
| MELD | pitch_m2 | 90 | `{"decoded_duration_under_80_percent_of_annotated": 1, "duration_below_300_ms": 20, "insufficient_clean_voicing": 12, "missing_signed_original_audio": 1, "pitch_outside_target_tolerance": 90, "silent_or_very_low_level": 2}` |
| MELD | timbre_mild | 576 | `{"decoded_duration_under_80_percent_of_annotated": 1, "duration_below_300_ms": 20, "insufficient_clean_voicing": 12, "missing_signed_original_audio": 1, "silent_or_very_low_level": 2, "timbre_f0_not_preserved": 179, "timbre_formant_shift_unverified": 397}` |
| MELD | timbre_strong | 473 | `{"decoded_duration_under_80_percent_of_annotated": 1, "duration_below_300_ms": 20, "insufficient_clean_voicing": 12, "missing_signed_original_audio": 1, "silent_or_very_low_level": 2, "timbre_f0_not_preserved": 218, "timbre_formant_shift_unverified": 255}` |

同一话语有多个候选时，一项候选被拒后仍可保留其他通过版本。各条件按 Canonical Validation 的全体话语记 K=0 和覆盖率。尝试数统计有编辑记录的话语，排除原因包含编辑前的可用性不足和编辑后的拒绝。 [完整覆盖和 K](SAMPLE_COVERAGE_AND_K.csv)

## 标签

Corrupted 继承标签仅用于对齐，标签保持尚待人工审核。未审核样本可作无监督的响应描述，当前监督准入为 0。
