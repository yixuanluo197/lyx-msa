# MELD 音频选择器与 BiGRU 重建

## 上游可确认的接口

MELD 论文 §4.1 报告用 OpenSMILE IS13 提取 6,373 维话语级声学描述符，并通过带 L2 惩罚的 SVM 做特征选择。固定版本的官方 README 同样写 L2 特征选择。作者早期在 Issue #4 说明曾使用 PCA，另有 Issue #11 询问能否发布原始配置和选列索引。公开材料没有给出可重放到已发布 1,611 维情绪坐标的字段映射、标准化参数或 PCA 矩阵。对上游 `e8cedf2` 树和正式特征/模型发布包的检查找到了缓存与推理模型。 [MELD 论文](https://aclanthology.org/P19-1050.pdf#page=6)、[官方 README](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L143-L164)、[作者 PCA 回复](https://github.com/declare-lab/MELD/issues/4#issuecomment-435673097)、[配置和选列询问](https://github.com/declare-lab/MELD/issues/11)、[官方特征和模型发布包](https://huggingface.co/datasets/declare-lab/MELD/blob/main/MELD.Features.Models.tar.gz)

| 已核验资产 | SHA-256 |
| --- | --- |
| 上游正式特征和模型压缩包 | `59131c6904ab1272912c6ebec7873524e6f90bce842b333bc27f02411718b2c3` |
| 原始 1,611 维情绪坐标 | `0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e` |
| 原始 contextual `audio_emotion.pkl` | `1507cb7a8b78d58ece92d5e31fba85fddd219efd490407a8e566985be6eeca73` |
| `audio_weights_emotion.hdf5` | `2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da` |

上游 HDF5 的实际输入是最长 33 步的 1,611 维对话序列，前后向各 150 单元，使用 `tanh`、`hard_sigmoid`、`reset_after=False` 和旧 Keras `Masking(0)` 语义。对话内按数值 Utterance ID 排序后运行原 BiGRU，再按键回对齐 Canonical 顺序。缓存中存在 ID 空洞，直接按行位置拼接会错位。 [上游数据与推理代码](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/data_helpers.py#L66-L115)

本轮按真实发布的 1,611 维输入重放旧 HDF5，Train 9,989/9,989、Validation 1,109/1,109 的 300 维行通过 `atol=rtol=1e-5`，最大绝对误差分别为 `1.67e-6` 和 `1.40e-6`。上游发布的 300 维缓存与 CMERC 的对应音频槽逐话语完全相等。

## 原 1,611 维坐标的验证

只在 Canonical Train 的 9,985 条共同有效话语上为每个发布坐标拟合轴和仿射变换，再到 Validation 的 1,108 条共同有效话语检验。`atol=rtol=1e-5`。原始列轴匹配允许任意重排及每列独立仿射缩放，因此比要求某个固定 L2 选列次序更宽松。PCA 候选先在 Train 上拟合 StandardScaler 与 1,611 维随机化 PCA，再使用相同的轴匹配和仿射诊断。

| 可疑生产方式 | 最佳轴的 Train 中位绝对 Pearson | Validation 通过的坐标 | Validation 通过的话语 | Validation RMSE | Validation 平均余弦 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ComParE 原始列重排 + 独立仿射 | 0.90669 | 0/1,611 | 0/1,108 | 0.11655 | 0.97359 |
| 标准化 PCA + 轴重排及独立仿射 | 0.35411 | 0/1,611 | 0/1,108 | 0.18398 | 0.93362 |

原始列匹配最大 Train 绝对 Pearson 为 0.99885，1,611 个发布坐标的最佳匹配只用了 1,567 个不同原始列。PCA 匹配最大为 0.76592，只用了 79 个不同主轴。这些结果排除在当前 ComParE 输入上直接复用旧 HDF5。历史 OpenSMILE 配置、字段细节、预处理和拟合策略仍可能影响历史坐标。高余弦只能说明方向接近，不能验证 1,611 个坐标的数值语义。

标准化 PCA 使用 9,988 条有效 Train 样本，随机化 SVD 的 seed 为 `67137`，`iterated_power=3`、`n_oversamples=24`，未白化，解释方差之和为 95.87%。该 1,611 维投影另配新训练的 BiGRU。旧 HDF5 从未接受任何 PCA、L2 或其他推断坐标。

## Validation 分类与分布诊断

配套 BiGRU 的现有分类头在同一 1,108 条有效 Validation 话语上评分。原始 300 维缓存及三个重建候选还采用统一的 Ridge 线性诊断，使用相同的 9,985 条共同有效 Train 话语拟合每组 StandardScaler 和 `alpha=1.0` RidgeClassifier。下表为百分数。这是音频单模态诊断，M³Net 与 CMERC 的三模态受控比较另行报告。

| 评分方式 | 300 维来源 | Acc | W-F1 | Macro-F1 | neutral | surprise | fear | sadness | joy | disgust | anger |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge | 官方缓存 | 43.23 | 36.93 | 20.00 | 61.53 | 18.52 | 0.00 | 1.69 | 17.99 | 0.00 | 40.31 |
| Ridge | StandardScaler/L2 + 配套 BiGRU | 39.17 | 34.50 | 18.54 | 59.07 | 21.05 | 0.00 | 8.82 | 13.95 | 0.00 | 26.87 |
| Ridge | MinMax/L2 + 配套 BiGRU | 44.22 | 33.84 | 16.63 | 62.10 | 7.69 | 0.00 | 1.72 | 15.62 | 0.00 | 29.25 |
| Ridge | StandardScaler/PCA + 配套 BiGRU | 39.89 | 35.46 | 19.69 | 58.39 | 20.55 | 0.00 | 9.38 | 21.25 | 0.00 | 28.24 |
| BiGRU 分类头 | StandardScaler/L2 | 43.05 | **38.74** | **22.92** | 61.23 | 19.85 | 4.55 | 14.29 | 20.37 | 0.00 | 40.15 |
| BiGRU 分类头 | MinMax/L2 | 44.13 | 36.60 | 19.12 | 63.12 | 18.60 | 0.00 | 0.00 | 18.70 | 0.00 | 33.43 |
| BiGRU 分类头 | StandardScaler/PCA | 41.61 | 37.29 | 21.66 | 58.72 | 19.43 | 0.00 | 14.49 | 23.34 | 0.00 | 35.60 |

PCA 配套 BiGRU 使用 FP32、CPU TensorFlow 2.14.0、Adam `1e-3`、每批 16 个对话、seed `67137` 训练 10 轮。第 1 轮获得最高 Validation W-F1。训练损失从 1.671 降至 0.00850，末轮 Validation W-F1 降到 35.59%，显示该候选较早过拟合。PCA 在固定 Ridge 诊断下比 Standard/L2 高 0.96 个百分点。保留 Standard/L2 配套链基于自己的既定 Validation W-F1 指标，以及项目在无法恢复历史坐标时优先沿用现有完整音频链的约束。三个重建候选的 `disgust` F1 都为零。

| Validation 300 维来源 | 全集均值 | 全集标准差 | 全集平均 L2 范数 | 全零行 | 共同有效 RMSE | 共同有效平均余弦 | 对应坐标中位 Pearson |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方缓存 | 0.0019 | 0.6412 | 11.0937 | 0 | 0.0000 | 1.0000 | 1.0000 |
| StandardScaler/L2 | -0.0160 | 0.6327 | 10.8804 | 1 | 0.8992 | 0.0055 | -0.0040 |
| MinMax/L2 | -0.0060 | 0.6942 | 12.0129 | 1 | 0.9208 | 0.0514 | 0.0029 |
| StandardScaler/PCA | 0.0054 | 0.6147 | 10.5932 | 1 | 0.8957 | -0.0157 | -0.0042 |

不同检查点学习不同坐标基，表中的逐坐标比较用于标记生产链变化，性能比较看分类结果。全部特征为有限值。三条重建链的无源行在显式置零以前都会获得传播的 GRU 输出，Standard/L2 的 Validation 该行范数为 10.11，置零后范数为 0，并保留 `missing_audio_source`。历史缓存对应 Validation 行有非零值，不能从发布的 300 维非零比例推断原始音频覆盖率。

## 原始 WAV 与冻结链的接口

使用已有冻结的音频生成器，分别取 Train 对话 `125` 和 Validation 对话 `1149` 中的 utterance `0`，从原始公开 MP4 解码为 16 kHz、单声道、PCM16 little-endian WAV。再将该 WAV 用作同一条链的输入，没有修改声音内容。ComParE 6,373 维逐元素相等，匹配选择器和 BiGRU 后 300 维全对话序列逐元素相等。两条对话的有效率分别为 8/9 和 9/10，`valid` 和 `missing_reason` 在 WAV 和 MP4 输入下完全一致。零占位由缺失标记区分。运行收据为 `meld_audio_wav_check/WAV_EQUIVALENCE.json`，生成与验证代码见 [meld_audio_wav_check.py](meld_audio_wav_check.py)。

| 角色 | 原始 MP4 SHA-256 | 对应 PCM WAV SHA-256 |
| --- | --- | --- |
| Train | `b15d9de70ead023470b20594956e0bffdf177e47c16a2b4f576cb997187ac2ad` | `0c6406b05c162f8fa29f2fa9d94a41d68cd51eef3e6d41d20ab66f566e5be83c` |
| Validation | `a95f691d6f8804d06141f77312b77a8271bed8a10c707a8c46f16a50d6f4ff91` | `e70cbe70ea30ed91e7f06235dc144f773a96d9b921e5898ef50e5d27e0e1e6de` |

## 冻结链的配套约束

发布缓存的 300 维是原始 1,611 维序列与旧 HDF5 的配套输出，可以作为对照。LYX 原始输入链使用冻结的 ComParE IS13、Canonical Train 拟合的 StandardScaler、七个 `C=0.01` 的 L2 平方合页线性分类目标选择 1,611 坐标，以及在这些坐标上独立训练并由 Validation W-F1 选定的双向 GRU。旧 HDF5 仅用于重放原坐标。配套两套链均保留每方向 150 单元的 BiGRU 骨架。历史分类头用于描述各重建候选的自身表现，固定的独立 Ridge 诊断用于统一比较不同 300 维表示。

LYX 固定 audEERING 官方 Linux v3.0.2 发布包，二进制自报 3.0.1，配置为 `IS13_ComParE.conf`。FFmpeg 7.0.2 统一音频到 16 kHz 单声道 PCM16。发布的原始历史执行版本和 PCM 数值路线仍未知。 [openSMILE 发布](https://github.com/audeering/opensmile/releases/tag/v3.0.2)、[ComParE 配置](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS13_ComParE.conf)

| 冻结资产 | SHA-256 |
| --- | --- |
| `IS13_ComParE.conf` | `c3550ca81e7d7c32194e05b61c9a36427b302832e29cc894cc24706c44de51f2` |
| `SMILExtract` | `17518da14793554b3a524f06340d4d7b79914d60d6aac261ea0d7175fe862b4e` |
| FFmpeg | `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99` |
| ComParE Fields（6373 列顺序） | `a34ab231ba418263fe385d9cf18aa2d5ef2227a4a55a3e8e761debe319a9c3bb` |
| StandardScaler 和 L2 选列 | `23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9` |
| 与该坐标配套的新 BiGRU | `1d24ac319a6e4408dc1e9bc030ec51028a02ece442fd6c99e513bfb5b4e11311` |
| 配套 Train/Validation 拟合收据 | `ed0d5a976b33c117b204f38448258548d2baf12f23a7d0cf8aad33c7ac72347a` |
| Canonical Train `[9989,300]` float32 | `0d8c5de96bc8a18dee5ea69416bf8345ffded12f9c3e9db899c5711f9b2ce82c` |
| Canonical Validation `[1109,300]` float32 | `330929045bf895e15247731cf44b5f30945411d1c2f82703b63666d712a6a08c` |

Train 与 Validation 分片各有一条 `missing_audio_source`。历史发布的 1,611 维坐标在 Train 有三条全零行，在 Validation 有一条。Train 的三条与本地缺源话语互斥，Validation 正好重合。所有 11,098 条话语均保留对话 ID、Utterance ID、话语索引、`valid`、`missing_reason`、输入哈希。历史 Keras 对被 mask 的步可能保留上下文状态。LYX 同样阻止被 mask 的步更新状态，同时将其输出行显式置零并保留无效标记。上游模型缺少一个可从新 WAV 产生原坐标的步骤，因此新音频正式生产继续依赖重建的配套选择器和 BiGRU。

## 复查入口

在现有 `multimodalerc310` 环境下运行以下命令，输出目录使用尚未创建的路径。

```bash
CUDA_VISIBLE_DEVICES='' TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1 \
  OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python -B \
  -m audio_visual_reconstruction.meld_audio --epochs 10 \
  --output features_reconstructed_v2/av_rebuild_20261204/meld_audio_retry
CUDA_VISIBLE_DEVICES='' TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  python -B -m audio_visual_reconstruction.meld_audio_wav_check \
  --output features_reconstructed_v2/av_rebuild_20261204/meld_audio_wav_check_retry
```

| 独立收据 | SHA-256 |
| --- | --- |
| `meld_audio/RESULTS.json` | `934482b04df87077195fbe6a6caaf0d2fc7029bc84197c585a424d22f3476fa2` |
| `meld_audio/coordinate_probe.json` | `fc4466800a01ef033f76974dcda834fcd2e15a1b99f36b976c9aa482c593c6bb` |
| `meld_audio/pca_selector.npz` | `ef55c84920562a1d2fbb3654d248e28ba3c62dd40b98dfc97d141565a0afac50` |
| `meld_audio/pca_encoder.npz` | `2b50328cc1161df60cecd21ce2ca72cde4db09a386cc279eb6e7b7dfe78e7443` |
| `meld_audio_wav_check/WAV_EQUIVALENCE.json` | `d36c8b43484922d838e3e0cc68749f9226575bd9c1eda8ba300d25b9753e53ce` |

冻结原始媒体入口使用同一版 openSMILE、选择器和上下文 BiGRU。给定 `--media-overrides` 时，以 JSON 列表提供 `dialogue_id`、`utterance_id`、`path`、`sha256` 和 `expected_original_sha256`。该入口以完整对话重新执行上下文编码，可以用 `--dialogue` 限制为指定对话。Test 入口要求冻结的媒体许可及 Validation 收据摘要。Validation 对话 1149 的 10 条话语完成正式入口重跑，原 MP4 与等价 PCM WAV 得到逐位一致的 300 维话语向量。另从原始媒体完整复跑全部 1,109 条 Validation，话语键、标记、输入 SHA-256 和向量与历史签名分片逐位相同。

```bash
CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  python -B -m audio_visual_reconstruction.meld_audio_apply \
  --role validation --dialogue 1149 --output /path/to/new/validation.npz
```

[完整候选结果](evidence/meld_audio/SELECTOR_AND_BIGRU_VALIDATION.json) · [原始 WAV 等价核验](evidence/meld_audio/WAV_EQUIVALENCE.json) · [冻结入口实际运行](evidence/meld_audio/EXECUTABLE_VALIDATION.json) · [全量 Validation 重跑](evidence/meld_audio/FULL_VALIDATION_PARITY.json)
