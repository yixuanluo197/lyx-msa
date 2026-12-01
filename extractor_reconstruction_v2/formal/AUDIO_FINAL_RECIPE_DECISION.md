# V2 音频最终配方

IEMOCAP 的目标是复现 CMERC 实际发布链的声学接口。正式选择标准 **IS10_paraling、1582 维**。旧发布缓存的生产二进制、列语义与重采样细节仍无完整证据。MELD 从原始媒体走 **IS13-ComParE、Train-only 选择和独立训练的 BiGRU**。历史 BiGRU 只适用于作者发布的原 1611 维情绪坐标。 [配方协议](audio/RECIPE_PROTOCOL.json) · [V2 来源调查](../AUDIO_PIPELINE_V2.md)

## IEMOCAP 配方

M³Net Appendix A 写 IEMOCAP 用 IS13，MELD 用 IS10。M³Net 与 CMERC 的实际代码为 IEMOCAP 指定 IS10 1582 维，MELD 接收 300 维。源追踪表明三个下游的 IEMOCAP 发布缓存同源，MMGCN §4.2 也明确写 IS10。综合发布资产、加载器与上游方法，V2 以标准 IS10 作为发布接口路线。IS13 保留为对照论文附录的独立 6373 维候选。 [M³Net 附录 §A](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf#page=1) · [M³Net 真实入口](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L325-L327) · [CMERC 入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf#page=5)

固定版为 openSMILE 公布的 v3.0.2 Linux 包（可执行文件内部自报 3.0.1）及 FFmpeg 7.0.2。音轨映射为首条音轨，16 kHz 单声道 PCM16、bitexact，按原话语单独提取。标准 IS10 列名序列 SHA-256 为 `17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c`。此前两份 IS10 语义有差别。与发布缓存按现有列位做诊断，标准 IS10 Train/Validation MAE 23.99/30.70，兼容版 24.36/33.19。历史列顺序无法从这组数值推断。本次 IEMOCAP 音频无拟合参数。 [前序三配方实测](../audio/SMOKE_RESULTS.json) · [openSMILE 发布](https://github.com/audeering/opensmile/releases/tag/v3.0.2)

## MELD 选择器与模型

重新检查 MELD 发布仓库与本地对应归档，只有选后 emotion/sentiment 缓存、后续网络与训练消费脚本。没有 6373 到 1611 的历史选择索引、投影矩阵或 scaler。MELD 原论文描述 IS13-ComParE 与 L2 特征选择，作者 Issue #4 则将旧 1611 维缓存称为 PCA。V2 早期对配套缓存和旧 HDF5 做过 35/35 行数值复核。V2 正式配方从原媒体重新提取选后表示，因此选择器与 BiGRU 均作为新模型配对。 [MELD.Features.Models](https://huggingface.co/datasets/declare-lab/MELD/blob/main/MELD.Features.Models.tar.gz) · [MELD §4.1](https://arxiv.org/pdf/1810.02508v5#page=6) · [官方缓存说明](https://github.com/declare-lab/MELD/issues/4#issuecomment-435673097)

候选为 StandardScaler ＋ L2 与 MinMaxScaler ＋ L2。每个 scaler 都只在 Canonical Train 有音频的行拟合。L2 为七个 one-vs-rest、单位偏置同样正则化、squared hinge 和 `C=0.01`。使用权重行跨类别 L2 范数选前 1611 列，输出保留原列索引升序，排序相同则取较小索引。Standard 使用哈希已知的 Train-only 选择器。MinMax 从相同 Train 缓存重新计算，对验证坐标保留可能出现的越界值，SciPy primal 优化 2265 次迭代，最大绝对梯度为 `4.22e-5`。两次 BiGRU 均从相同随机种子重新初始化。 [选择器](audio/fit_selector.py) · [训练器](audio/train_candidate.py)

两套方案固定 Canonical Train 9989 行中有音频的 9988 行参与监督，Canonical Validation 1109 行中有音频的 1108 行用于选模。对话在拟合和验收中完全互斥。相同配置为 `seed=67137`、Adam `lr=0.001`、batch size 16 和 10 epochs。BiGRU 每向 150 隐层，输出 300 维。训练继承固定的旧版 hard-sigmoid 门和方向状态传播语义。两者均用 Validation weighted F1 选最高轮，平分取较早轮。比较配方时同分取已有来源记录的 Standard，再次冻结对应新权重。模型选择指标来自独立音频分类头。 [协议](audio/RECIPE_PROTOCOL.json)

| Canonical Validation 候选 | 最佳 Epoch | Weighted F1 | Accuracy | 选定 |
| --- | ---: | ---: | ---: | --- |
| StandardScaler ＋ L2 ＋ 每向 150 维 BiGRU | 4 | 0.387413 | 0.430505 | 是 |
| MinMaxScaler ＋ L2 ＋ 每向 150 维 BiGRU | 4 | 0.366045 | 0.441336 | 否 |

两种选择器共享 640 个选定列。V2 Standard 的十轮 Validation weighted F1 及相同编码器参数与 V1 逐位相同。本轮是在隔离路径完成的独立训练，存档另含分类头。正式采用 StandardScaler、其 1611 列与本轮重新训练的配套 BiGRU。记录两套候选的完整逐轮指标、命令和退出状态。 [Standard 训练收据](audio/receipts/standard_training.json) · [MinMax 训练收据](audio/receipts/minmax_training.json) · [MinMax 拟合收据](audio/receipts/minmax_selector.json)

## 冻结和重复提取

从原始媒体每条话语分别两次重新解码和提取。验证程序核验 Canonical 输入索引、每条输入媒体 SHA-256、FFmpeg、openSMILE、其配置及依赖、声学列名顺序和 MELD 选择器与权重绑定。MELD 使用冻结后的 TensorFlow CPU 前向计算，每条对话保持原始话语顺序。四组结果皆为有限 `float32`，两次原始特征和最终特征均逐位相同。 [冻结收据](audio/receipts/AUDIO_FREEZE_RECEIPT.json)

| 数据集 | 角色 | 形状 | 有效行 | 两次最终输出逐位一致 |
| --- | --- | --- | ---: | --- |
| IEMOCAP | Train | `53 × 1582` | 53/53 | 是 |
| IEMOCAP | Validation | `50 × 1582` | 50/50 | 是 |
| MELD | Train | `21 × 300` | 21/21 | 是 |
| MELD | Validation | `18 × 300` | 18/18 | 是 |

正式生成时沿用共享解码器的 `valid`、`missing_reason` 和 `source_sha256`。缺失源、解码失败、超时、声学运算失败保留原话语位置，零向量占位需与 `valid=false` 同时消费。MELD 的 BiGRU 以布尔掩码跳过无效输入，导出时保留缺失标记。验收样本中四组均有原始音频，缺失路径的来源可查阅共享解码器和完整 MELD 训练收据。 [共享解码器](../../extractor_reconstruction/audio/pipeline.py) · [冻结验证程序](audio/verify_frozen.py)

## 运行记录与后续入口

两次 BiGRU 在 `biggpu` 宿主机物理 GPU 2（`GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4`）上依序完成，TensorFlow 2.20 与 Keras 3.12 启用显存增长。MinMax 的 CPU 拟合、两个候选训练和重复提取均成功退出。运行副本在 `features_reconstructed_v2/formal/audio/runs_20261201/`，服务器副本在 `~/lyx_extractor_reconstruction_20261201/audio/`。 [训练启动器](audio/launch_big_gpu.sh)

| 资产 | V2 运行目录内相对路径 | SHA-256 |
| --- | --- | --- |
| 正式 MELD Standard 选择器 | `standard_selector/selector_1611.npz` | `23f95604a7794c035c02daa77c6e93dbf7ee5ea3b93e66a12ed5c4f1acf69af9` |
| 正式 MELD Standard BiGRU 与训练分类头 | `standard/encoder.npz` | `1d24ac319a6e4408dc1e9bc030ec51028a02ece442fd6c99e513bfb5b4e11311` |
| 比较用 MinMax 选择器 | `minmax_selector/selector_1611.npz` | `a8922350eb5af560a979d37a13c3d9494983632a95dc96e989171eaac169a552` |
| 比较用 MinMax BiGRU 与训练分类头 | `minmax/encoder.npz` | `3f7f562872d98b74c03860e1ff791dd6f8c7bd04d28765b208332cf6acaf897f` |

复核可在仓库根目录指定独立工作目录，`audio_python` 设为具备 TensorFlow 2.14.0 和 `imageio_ffmpeg` 的 Python，`ffmpeg` 设为冻结收据所列 SHA-256 对应的 FFmpeg 二进制。

```bash
runs=features_reconstructed_v2/formal/audio/runs_20261201
engine=features_reconstructed/assets/audio
CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
PYTHONPATH=extractor_reconstruction "$audio_python" -B \
  extractor_reconstruction_v2/formal/audio/verify_frozen.py \
  --manifest features_reconstructed/train_validation_input_manifest.jsonl \
  --release "$engine/opensmile-3.0.2-linux-x86_64" \
  --engine-receipt "$engine/open_smile_assets.json" --ffmpeg "$ffmpeg" \
  --runs "$runs" --output "$runs/repeat_verification_recheck"
```

两条 V2 音频链具备正式冻结条件。全量提取仍由统一 V2 入口在六条链全部验收后启动。本轮只运行 Canonical Train 和 Validation，未拟合或提取 Test。
