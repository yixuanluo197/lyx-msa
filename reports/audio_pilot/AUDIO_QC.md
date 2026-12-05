# IEMOCAP 与 MELD 原始音频质量检查

各库选取 50 条通过 Clean 签名、已知标签和原始波形 QC 的 Validation 话语。IEMOCAP 覆盖 12 个 Dialogue、6 个情绪类别，MELD 覆盖 50 个 Dialogue、7 个情绪类别。Clean 候选筛查额外排除了 IEMOCAP 7 条低能量音频，以及 MELD 4 条短于 300 ms 和 1 条有效浊音帧不足的音频。锁定话语后，在每条上分别尝试全部 11 个条件。 [IEMOCAP 原始来源](QC_IEMOCAP_SOURCE_RECEIPT.json) · [MELD 原始来源](QC_MELD_SOURCE_RECEIPT.json)

| 音频条件 | 参数 | IEMOCAP 波形 QC 通过 | MELD 波形 QC 通过 |
| --- | --- | ---: | ---: |
| Pitch | −1 / +1 半音 | 48 / 46 | 47 / 46 |
| Pitch | −2 / +2 半音 | 48 / 48 | 46 / 44 |
| Pitch | −3 / +3 半音 | 45 / 46 | 45 / 44 |
| Timbre | 1.05 共振峰比率 | 26 | 16 |
| Timbre | 1.12 共振峰比率 | 36 | 28 |
| Noise | 30 / 20 / 10 dB | 50 / 50 / 50 | 50 / 50 / 50 |
| 合计 | 每库 550 个编辑 | 493 | 466 |

响应比较以每项对照实际共有的话语为分母。表中计数是波形 QC，通过冻结特征复算的最终数量另有独立收据。 [IEMOCAP 逐条件 QC](QC_IEMOCAP.csv) · [MELD 逐条件 QC](QC_MELD.csv)

## 变化是否符合预期

- Pitch 通过版本的分条件 F0 中位变化落在目标附近。六档通过样本的组中位共振峰比率约为 0.99–1.00。每个样本仍可能有偏差。Waveform 收据同时记录余量增益和较大共振峰漂移的标记。
- Timbre 通过版本的 F0 中位偏差接近 0 半音。轻度的 F1–F3 实测中位比率约 1.03，较强约 1.06–1.07。名义 1.05 和 1.12 是处理参数。F0 漂移或未能验证共振峰移动的候选退出推理。
- Noise 三个条件量化后都通过 0.25 dB SNR 容差。噪声强度按同一话语、同一实现的三个 SNR 评估。SNR 相对于应用同样余量增益的 Clean 波形计算。

两库的 1,100 个编辑 WAV 全部复开验证文件 SHA-256 和 PCM 数据，保存为 16 kHz 单声道 PCM16，与对应 Clean 的样本数完全相同，无削波。固定 Praat 合成随机数后，每库 Pitch、Timbre、Noise 各抽一个最终归档版本逐位重放通过。最初未显式设定 Praat 合成随机数的预检输出已隔离，最终推理采用固定 Seed 后生成的版本。 [IEMOCAP PCM 验证](QC_IEMOCAP_WAVEFORM_VERIFICATION.json) · [MELD PCM 验证](QC_MELD_WAVEFORM_VERIFICATION.json) · [Praat 6.1.38 无声段合成实现](https://github.com/praat/praat/blob/v6.1.38/fon/Manipulation.cpp#L338-L362)

## 冻结音频特征与上下文验收

IEMOCAP 的 493 个通过版本既通过 IS10 冻结链，又只改变目标话语的 1,582 维音频向量。Clean 特征与签名基准逐位相同。

MELD 的 466 个通过版本均通过冻结 ComParE、L2、MinMax 和 33 步 BiGRU 链。每个版本只重提目标话语的 6,373 维描述符，其他话语的描述符逐位复用，再完整重算 Dialogue。466 个版本均使同对话至少一条其他话语的 300 维向量变化。跨版本共观察到 5,234 个上下文同行变动，按最大绝对差大于 1e-6 判定。独立单对话推理与批处理的最大绝对差为 5.96e-7，Clean 重放与冻结归档最大绝对差为 4.62e-7。全部有效性掩码一致。 [IEMOCAP 特征收据](QC_IEMOCAP_FEATURE_RECEIPT.json) · [MELD 特征收据](QC_MELD_FEATURE_RECEIPT.json)

## 听审状态

两份双人审核表各有 550 行。可辨认性、情绪标签保持性、可能新增的反向情绪及过度失真仍需试听。原始标签和上下文只用于审查，不用模型翻转替代审核结论。当前双人已审为 0。 [双人试听填写方式](../../audio_pilot/README.md#双人试听审核)
