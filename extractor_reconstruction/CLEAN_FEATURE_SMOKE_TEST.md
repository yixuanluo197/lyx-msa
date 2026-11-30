# Clean Feature 小样本验收

共同样本为 Canonical Train 与 Validation 中各两个 Dialogue，合计 8 个 Dialogue、227 条真实话语。源样本清单 SHA-256 为 `132de4c5cbca15e36243326e2cf117b0d6cebc52334dd91cd1b2267f48312453`。三条链分别读相同身份、时窗和话语顺序。抽样保留完整 Dialogue，避免切断 MELD 音频的 BiGRU 上下文。 [统一读取接口](feature_store.py)

| 数据集 | 角色 | 话语 | 文本 float32 | 音频 float32 | 视觉 float32 |
| --- | --- | ---: | --- | --- | --- |
| IEMOCAP | Train | 80 | 80 × 4 × 1024 | 80 × 1582 | 80 × 342 |
| IEMOCAP | Validation | 108 | 108 × 4 × 1024 | 108 × 1582 | 108 × 342 |
| MELD | Train | 21 | 21 × 4 × 1024 | 21 × 300 | 21 × 342 |
| MELD | Validation | 18 | 18 × 4 × 1024 | 18 × 300 | 18 × 342 |

12 个初始小样本文件均通过 float32、维度、有限数值和精确 ID/顺序核对。同一 Dialogue 内统一记录时间索引和原始发布行号。联合加载按角色返回同一帧序的四个文本张量、音频、视觉和发言人 one-hot。负向用例分别验证了调换 ID、NaN、原因缺失和未冻结 Test 调用会被拒绝。全量原始清单有 21,141 条，Test 角色记录不含标签键。 [分片校验](collect_features.py) · [接口规格](FEATURE_INTERFACE_SPEC.json)

## 运行证据和边界

- 文本通用权重的 227 条首次前向在相同批次逐元素重复。两个小拟合任务均完成优化器更新、Validation 选模和任务权重重载，每库两条真实 Validation 话语的四路表示可复跑。通用权重与发布缓存按原始行号对齐后，小样本 Validation 的四路余弦中位数为 IEMOCAP 0.780、MELD 0.546。正式任务权重需要在同一批 227 条上再验收。 [文本实现](TEXT_EXTRACTOR_IMPLEMENTATION.md)
- IEMOCAP 标准及兼容 IS10 在 328 条 Train WAV 上实测同维不同字段。标准版输出与公开参考之间的 MAE 为 30.94，兼容版为 32.78，说明仍有配置、坐标或缩放差异。MELD 小样本已完整重建 WAV 解码、选列与 BiGRU 路径，Validation 重跑逐元素一致。正式运行环境和相同代码在备用 V100 完成真实 Train/Validation 两轮 smoke，训练缺音频行 `125/3` 的前后向掩码延续和重复性均通过检查。正式 Train-only 选择器与新 BiGRU 另有独立收据。 [音频实现](AUDIO_EXTRACTOR_IMPLEMENTATION.md)
- 固定配置的 342 维视觉有效数为 IEMOCAP Train 63/80、Validation 92/108 和 MELD Train 19/21、Validation 11/18。12 条抽查包括缺失条目，独立重跑逐元素一致。IEMOCAP 左右面板依据独立 Train 证据，剩余无稳定轨迹或多人歧义行明确标记。MELD 音画同步不足的行同样使用 `valid=false`。新视觉与公开 DenseFace 已按 ID 对照。有效且官方参考非零的行上，两库验证集坐标余弦相似度中位数约为 0.019 和 0.017，只用于说明新旧坐标差异。 [视觉实现](VISUAL_EXTRACTOR_IMPLEMENTATION.md)

本次素材全部为干净输入。接口按原始文本字符串、音频文件和视频时窗调用提取器，支持用同一 ID 对应另一份合法输入文件。在本轮约束下实际替换后的输入没有执行。完整特征发布取决于正式权重和共用冻结收据。 [最终就绪决定](FINAL_EXTRACTOR_READINESS.md)
