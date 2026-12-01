# CMERC V2 提取器冻结和正式生成条件

**六条提取链均已冻结，权重、配置和小样本复跑已通过核验。** 可以使用登记的配方安排另一次全量生成。本轮只生成了验收样本。正式批处理需以新清单组装六条链、写入独立 V2 目录并验收全部分片。原 V1 全量脚本预期 IEMOCAP 视觉为 342 维，无法直接作为 V2 批量入口。

| 数据集 | 模态 | 冻结方案 | 每话语 float32 形状 |
|---|---|---|---|
| IEMOCAP | 文本 | 已核验的 V2 COSMIC 式 RoBERTa-Large，四层 BOS | `[4, 1024]` |
| IEMOCAP | 音频 | openSMILE 3.0.2 发布包的标准 IS10，16 kHz 单声道 PCM | `[1582]` |
| IEMOCAP | 视觉 | 48×48 原生 Conv3D、最大池化、CMN 式全连接读出 | `[100]` |
| MELD | 文本 | 已核验的 V2 COSMIC 式 RoBERTa-Large，四层 BOS | `[4, 1024]` |
| MELD | 音频 | IS13 ComParE → Train-only StandardScaler＋L2 选择 → 新上下文 BiGRU | `[300]` |
| MELD | 视觉 | FER+ 八类 DenseNet-BC100 k12，冻结说话人匹配，原生池化读出 | `[342]` |

两个文本模型复用 V2 权重和历史复跑收据，本轮逐文件重验权重、配置和 tokenizer。IEMOCAP 音频按 CMERC 发布的 1582 维接口落地，保留 M³Net 附录的 IS13 差异。MELD 原 1611 维选择器仍未找到。新 StandardScaler 选坐标和新 BiGRU 成对冻结，Validation weighted F1 为 38.74%，MinMax 对照为 36.60%。 [音频决定](AUDIO_FINAL_RECIPE_DECISION.md) · [文本复跑证据](../text/SMOKE_EVIDENCE.json)

IEMOCAP 的 100 维与 512 维各完成两组分辨率对照，每组每个宽度训练 12 轮。主方案选择 48×48、100 维，以 CMN 读出证据、参数量和验证结果共同决策。该方案的 Validation Accuracy 为 18.27%，低于 Train 多数类参照的 26.63%，且 `hap` 类 F1 为 0。四个候选的小样本都可逐字节重复。正式 V2 特征采用实际的 100 维，后续模型需要显式设置视觉输入宽度。 [IEMOCAP 训练报告](IEMOCAP_3DCNN_TRAINING_REPORT.md)

MELD DenseFace 用 FER+ Train 拟合。按排除 Train 重复像素后的 FER+ Validation macro-F1 选择第 24 轮，macro-F1 为 62.19%，Accuracy 为 83.06%。原视频从匹配到 342 维输出两次独立复跑逐字节一致。配套说话人匹配器在独立 24 条片段中拒绝两条已知误接受，接受 11 条、拒绝 13 条。通过的 11 条均严格匹配，六个登记角色的覆盖上限为 Train 8306/9989、Validation 953/1109。正式生成应报告实际覆盖率与各缺失原因。 [MELD 训练报告](MELD_DENSENET_TRAINING_REPORT.md) · [说话人匹配报告](MELD_SPEAKER_MATCHING_CORRECTION.md)

## 批处理和训练交接

1. 在实验环境中对本轮冻结清单执行 `python -B extractor_reconstruction_v2/formal/verify_freeze.py --require-ready extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json`。本次核验通过 85 项资产。GitHub 保存代码、配置、收据与 SHA-256，运行目录保存模型、日志和媒体。
2. 批量入口按 Canonical Dialogue 和 Utterance 顺序写三种模态。MELD 的冻结匹配入口已通过 4 项单元测试，并以最终清单校验完整 Train/Validation 元数据顺序和话语数，每个集合实际复跑一条接受、一条拒绝的视频。Test 只接收无标签元数据进行冻结前向，本轮仅用合成 Test 元数据测试门槛。 [冻结匹配入口](speaker/inference.py)
3. 输出全部 18 个分片后，核验 ID、顺序、形状、有限值、有效性、输入与分片哈希。保留 `valid` 和 `missing_reason`，无效行可用零向量占位。正式训练入口应明确使用这些标记，并消费 IEMOCAP 的 100 维视觉接口。

本轮确认的是提取器冻结与样本级可重复性。完整 V2 特征及训练入口验收尚未完成，因此当前仍未达到 M³Net／CMERC 正式训练条件。 [冻结资产清单](V2_EXTRACTOR_FREEZE_MANIFEST.json)
