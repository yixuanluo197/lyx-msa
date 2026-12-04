# MinMax 候选 BiGRU 训练报告

本候选只改变 1,611 个已签名列的缩放。选列和顺序完全复用 StandardScaler 组的 L2-SVM 产物。按 Canonical Train 的 9,988 条有效话语逐列计算极值，采用 float32 的 `(x - min) / (max - min)`。

本批没有常数列，预先固定的常数列分母为 1。1,108 条有效 Validation 话语中，有 79 个元素低于 0、185 个元素高于 1，占全部元素 0.01479%，涉及 11.10% 的有效话语。实际极值为 -0.509297 和 5.881423。保留这些值。两组划分的 MinMax 输入都没有有效话语全零，缺失和填充位置仍为全零。 [端点和掩码收据](MELD_MINMAX_FIT_RECEIPT.json)

使用原实验服务器 biggpu 的同一张健康 V100（宿主 GPU 7），保留模型工厂、每方向 150 单元、门激活、Masking(0)、33 步右侧 Padding、Utterance ID 排序、分类头和遮罩损失。训练固定 Seed 67137、每批 16 个对话、FP32、Adam 0.001、10 轮。模型独立初始化，未加载 A 权重或官方 HDF5。Validation W-F1 最高的最早一轮用于冻结。 [拟合收据](evidence/minmax_encoder_fit.json)

## 每轮结果

Train 损失为与 A 一致的批均值。Validation 损失对有效话语交叉熵求均值。

| 轮次 | Train 损失 | Validation 损失 | Validation Accuracy | Validation W-F1 | Validation Macro-F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.59714 | 1.61932 | 42.33% | 25.18% | 8.50% |
| 2 | 1.55236 | 1.63565 | 42.33% | 25.18% | 8.50% |
| 3 | 1.53537 | 1.66356 | 42.33% | 25.18% | 8.50% |
| 4 | 1.53591 | 1.58990 | 42.33% | 25.18% | 8.50% |
| 5 | 1.52397 | 1.60053 | 42.33% | 25.18% | 8.50% |
| 6 | 1.51878 | 1.59639 | 42.33% | 25.18% | 8.50% |
| 7 | 1.51892 | 1.57478 | 42.33% | 25.18% | 8.50% |
| 8 | 1.50544 | 1.58989 | 42.24% | 25.17% | 8.50% |
| 9 | 1.51034 | 1.58125 | 42.33% | 25.19% | 8.50% |
| 10 | 1.50432 | 1.55546 | 43.32% | 27.51% | 10.63% |

第 10 轮选中。独立 CPU 重放的七类指标如下，全部基于同一批 1,108 条有效 Validation 音频。

| 情绪 | Precision | Recall | F1 | 样本数 |
| --- | ---: | ---: | ---: | ---: |
| neutral | 43.37% | 99.79% | 60.47% | 469 |
| surprise | 50.00% | 1.33% | 2.60% | 150 |
| fear | 0.00% | 0.00% | 0.00% | 40 |
| sadness | 0.00% | 0.00% | 0.00% | 111 |
| joy | 0.00% | 0.00% | 0.00% | 163 |
| disgust | 0.00% | 0.00% | 0.00% | 22 |
| anger | 43.48% | 6.54% | 11.36% | 153 |

按同一冻结权重分别提取两次 Train 和 Validation 的 utter 特征。两个 300 维分片均逐位可重现，各保留一条显式缺失话语。另用 Train 125 和 Validation 1149 的原始片段及其等价 PCM WAV 核验，6,373 维描述符及整段对话的 300 维向量、掩码和缺失原因逐位相等。 [输出与权重清单](MELD_MINMAX_AUDIO_FEATURE_MANIFEST.json) · [等价媒体核验](evidence/minmax_wav_equivalence.json)

原训练 GPU 重放的 1,108 个分类 ID 与 CPU 按原话语顺序逐一相等。scikit-learn CPU 与 GPU 软件环境中，W-F1、Macro-F1 和 neutral F1 的浮点舍入差异最多 1.11e-16。复验以逐话语分类 ID 为准。 [CPU 分片及逐话语分类核验](evidence/minmax_export.json) · [GPU 重放收据](evidence/minmax_validation_gpu_replay.json)

训练入口为 `candidate.py` 的 `fit-scaler` 和 `fit-encoder`。复验和正式导出使用 `candidate_replay.py`。先在原 GPU 环境生成分类 ID 收据，再在 CPU 环境通过 `--gpu-receipt` 校验并输出特征。 [重放实现](candidate_replay.py)

候选模块的 waveform 命令使用相同的冻结权重和 Scaler，支持输入 Canonical 对话的原始媒体，或接收带预期原始 SHA-256 和新 WAV SHA-256 的覆盖清单。任何音频替换均重算整段对话。所有拟合和核验限定 Train 与 Validation。 [实现](candidate.py)
