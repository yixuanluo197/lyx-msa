# MELD 音频 Scaler 最终决策

**采用 MinMax 作为新的 LYX 重建方案。** 本轮仅在 Train 和 Validation 运行。下游分数均为 Validation W-F1（百分数），`±` 为五个 Seed 的样本标准差。

1. **数值分布。** 以不依赖坐标身份的合并距离衡量，Validation 从 0.648337 变为 0.150522，MinMax 更接近发布缓存。
2. **音频单模态。** 固定 Ridge 从 36.67% 到 34.81%，BiGRU 自带分类头从 38.34% 到 27.51%。是否采用由下游配对结果决定。
3. **M³Net。** 61.42 ± 0.91 → 64.17 ± 0.36，平均分提高，配对平均变化 +2.75 个百分点（5/5 个 Seed 改善）。
4. **CMERC。** 61.55 ± 1.36 → 64.55 ± 0.66，平均分提高，配对平均变化 +3.00 个百分点（5/5 个 Seed 改善）。
5. **距官方缓存的差距。** M³Net 从 3.45 到 0.70，CMERC 从 3.38 到 0.39 个百分点。
6. **冻结决策。** B 达到事前设置的两种下游模型均稳定改善的标准。 A 和 B 的权重、坐标及验收证据各自保留。

L2 选列来自论文路线，双向 GRU 结构由发布 HDF5 验证。Scaler、L2 的具体索引及两套配套权重属于 LYX 重建。结论基于固定的 1,611 个坐标、单个音频训练 Seed 和五个下游 Seed。后续配对实验应让 Clean 和 Corrupted 使用同一套选定的冻结前端和编码器。 [原论文](https://aclanthology.org/P19-1050.pdf#page=6) · [历史 HDF5 验证](../meld_audio_official_recovery/MELD_ORIGINAL_BIGRU_REPLAY.md) · [固定配方与决策规则](PROTOCOL.json)
