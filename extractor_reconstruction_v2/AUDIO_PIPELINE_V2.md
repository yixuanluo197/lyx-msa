# 音频方法级重建

IEMOCAP 的发布缓存有较强的 **IS10 家族**证据，具体生产环境与后处理仍未知。MELD 的 **原 1611 维 → 原 BiGRU → 300 维**尾段可复核，原始音轨到旧 1611 维坐标的映射尚未恢复。本轮验证方法候选，不放行正式生成。 [候选配置](audio/CANDIDATE_RECIPES.json) · [小样本证据](audio/SMOKE_RESULTS.json)

## 论文叙述、消费代码和发布资产

| 对象 | IEMOCAP | MELD |
| --- | --- | --- |
| CMERC §3.2 | openSMILE，未给数据集级配置 | 同左 |
| M³Net 正文及附录 §A | 沿用预提取特征，附录列 IS13 | 附录列 IS10 |
| M³Net 与 CMERC 实际模型入口 | IS10 = 1582 | MELD_audio = 300 |
| 两库共享发布资产及上游 | IEMOCAP_features.pkl 槽 4，每话语 1582 维。共享文件和 MMGCN §4.2 的 IS10 记述相互支持 | MELD_features_raw1.pkl 槽 4，每话语 300 维。发布值可与 MELD 原情绪缓存及其上下文编码器对齐 |

M³Net 作者确认使用预提取特征。CMERC/M³Net 发布文件与 MMGCN 共享资产的完整哈希关系已有核验，本轮再次哈希本地两份发布特征。较老的 Poria IEMOCAP 归档在相同话语键上保存 100 维音频。CMN 方法另报告 IS13-ComParE 后学习投影至 100 维，支持区分历史接口。CMERC 1582 维的生成参数仍需独立证据。 [CMERC §3.2](https://doi.org/10.1145/3664647.3681515) · [M³Net §4.2](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.pdf#page=6) · [M³Net 附录](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf#page=1) · [M³Net 作者说明](https://github.com/feiyuchen7/M3NET/issues/4#issuecomment-1722689346) · [M³Net 维度](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L343) · [CMERC 维度](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf#page=5) · [Poria 归档](https://github.com/soujanyaporia/multimodal-sentiment-analysis/blob/974b29475d889e65ff44f638ac03a8a08452ac45/dataset/iemocap/raw/IEMOCAP_features_raw.pkl.zip) · [CMN 论文](https://aclanthology.org/N18-1193.pdf) · [来源审计](../audits/cmerc_feature_extractor_20261129/AUDIO_EXTRACTOR_AUDIT.md)

## IEMOCAP 与 MELD 前端实测

V2 直接运行同一官方 Linux openSMILE v3.0.2 归档中的标准 IS10、IS10 compat 和 IS13-ComParE。包内可执行文件自报 3.0.1。读取 Canonical 已切句 IEMOCAP WAV、MELD 话语 MP4 的首条音轨，用经哈希验证的 FFmpeg 7.0.2 解码至 16 kHz、单声道 PCM16，按话语计算 functionals。前端版本、重采样、解码和混音是本次重建选项。历史生产版本、数据预处理、有序字段、静音门限及外部归一化仍需证据。 [openSMILE 官方发布](https://github.com/audeering/opensmile/releases/tag/v3.0.2) · [IEMOCAP 原论文](https://sail.usc.edu/iemocap/Busso_2008_iemocap.pdf) · [V1 工具及哈希](../extractor_reconstruction/EXTRACTOR_ASSET_MANIFEST.csv)

| 官方配置 | 输出坐标数 | IEMOCAP Train/Validation 成功数 | MELD Train/Validation 成功数 | 列名序列 SHA-256 |
| --- | ---: | ---: | ---: | --- |
| IS10_paraling.conf | 1582 | 53/50 | 21/18 | `17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c` |
| IS10_paraling_compat.conf | 1582 | 53/50 | 21/18 | `4494c8bf8fb393755f1b6316f4f42fc9db539b9d2b863400435c757e000c155a` |
| IS13_ComParE.conf | 6373 | 53/50 | 21/18 | `a34ab231ba418263fe385d9cf18aa2d5ef2227a4a55a3e8e761debe319a9c3bb` |

IEMOCAP 两个 IS10 版本的字段和数值语义有差异。与发布缓存按话语及现有列位置做只读诊断，标准版 Train/Validation MAE 为 23.99/30.70，compat 为 24.36/33.19。该比较不能确认历史列位置。方法级默认候选依据上游证据为标准 IS10。附录 IS13 保留为独立 6373 维候选。 [字段与数值证据](audio/SMOKE_RESULTS.json)

MELD 作者 arXiv v5 §4.1 明确描述 IS13-ComParE 的 6373 维及 L2 特征选择，并举例 SVM。ACL 版保留 6373 维和 L2 描述。早期 v1 写有 30 Hz、100 ms 窗、语音强度阈值和语音 Z 标准化，发布缓存实际使用的历史参数仍未知。附录列出的 IS10 在公开配方实测输出 1582 个特征，尺寸本身不能界定 300 维生成过程。 [MELD v5](https://arxiv.org/pdf/1810.02508v5#page=6) · [MELD ACL §4.1](https://aclanthology.org/P19-1050.pdf#page=6) · [MELD v1 §5.1.2](https://arxiv.org/pdf/1810.02508v1#page=8)

本轮对 DialogueRNN 作者发布归档中的 MELD_features_raw.pkl 也进行逐话语比对。其 300 维槽 4 与 CMERC 在 Canonical Train 9,989/9,989 行、Validation 1,109/1,109 行逐项相等。归档 SHA-256 为 `d18ac50b658267a9b17c3b61c5ff409764c94af8cb43b626c48ea43aa447b6b0`，MELD 成员为 `33e7579ef7061ddaf8f97a4e207f0ddd60e0ba811a95eb095a2f02e50c16a03f`。这一发布谱系证据未使用 Test，仍不能确定选择器参数。 [DialogueRNN 作者归档](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/DialogueRNN/DialogueRNN_features.zip)

## MELD 选后坐标与原始 BiGRU

官方 emotion 文件是 1611 维，另有 1422 维 sentiment 文件，两者对应不同任务及权重。作者 Issue #4 称 emotion 选后缓存用 PCA，与论文/README 的 L2/SVM 描述有差异。Features.Models 包含选后缓存和原 HDF5，未附 6373 到 1611 的有序字段、索引、投影及 scaler。 [官方下载](https://huggingface.co/datasets/declare-lab/MELD/blob/main/MELD.Features.Models.tar.gz) · [官方特征说明](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L143-L164) · [作者对 PCA 的说明](https://github.com/declare-lab/MELD/issues/4#issuecomment-435673097) · [配置及选择器询问](https://github.com/declare-lab/MELD/issues/11)

对已有选后缓存只算校验统计。排除 Train 的 3 条及 Validation 的 1 条全零行后，两者各自所有 1611 列都达到最小约 0 和最大约 1，且没有列均值在 `1e-6` 内接近 0。固定均匀取 200 列，在发布 Train 样本上非对角绝对相关系数中位数为 0.06747，88.29% 大于 0.01。该观测与在同一已发布 Train 样本上拟合、直接输出中心化 PCA 得分的解释不一致。逐列线性缩放也不会改变绝对相关性。外部数据拟合、非线性处理、重选坐标或其他来源仍有可能。两组都覆盖约 [0,1] 提示可能存在分组缩放或截断，具体拟合域及操作未知。 [缓存统计](audio/SMOKE_RESULTS.json)

官方 `audio_weights_emotion.hdf5` 元数据为 Keras 2.2.0。其 `utter` 层在 33 步内用 `Masking(0)`、两个方向各 150 单元的 GRU 和 `hard_sigmoid` 门，拼接出 300 维，配置为 `reset_after=False`。官方库后续有 bcLSTM 命名和 BiLSTM 构造器，缓存导出使用历史权重中的 `utter`。本轮只将 SHA-256 固定的正式旧 1611 维坐标按原始话语 ID 排序并补零后输入该层。 [原导出代码](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/baseline.py#L232-L248) · [对话整理](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/data_helpers.py#L74-L115) · [Keras 2.2.0 方向处理](https://github.com/keras-team/keras/blob/2.2.0/keras/layers/wrappers.py#L487-L515)

| Canonical 固定小样本 | MELD 官方 300 维缓存与 CMERC 发布值逐项相等 | 现代 wrapper 容差内 | 旧版方向状态保留后容差内 | 后者最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| Train 2 对话 / 23 话语 | 23/23 | 23/23 | 23/23 | 7.15e−7 |
| Validation 2 对话 / 12 话语 | 12/12 | 11/12 | 12/12 | 8.61e−7 |

容差为 `atol=rtol=1e-5`，要求一条话语的所有坐标都通过。Validation 用 Canonical 1149/7（Dev 110/7）验证旧 mask 行为。该行的原输入全零，原 300 维缓存保留各自扫描方向的上一状态。现代 wrapper 默认把该行置零，恢复旧行为后通过。Train 的媒体缺失样本 125/3 在发布 1611 缓存里仍有非零坐标。历史缓存和当前媒体可用性需单独查验。 [小样本收据](audio/SMOKE_RESULTS.json) · [既有完整 Validation 验证](../audits/cmerc_feature_extractor_20261129/AUDIO_EXTRACTOR_AUDIT.md)

## 新方法候选与选模边界

可下载的原 HDF5 只用于配套发布坐标。原选择器未恢复时，V2 候选采用 IS13-ComParE → Train 有效行拟合的 MinMaxScaler → Train 标注行拟合的 L2 one-vs-rest 线性 SVM 排序 → 新 1611 坐标。MinMax 的依据是发布缓存观测，拟合域固定为 Canonical Train。常数 `C=0.01` 是继承自 V1 的工程初值，`clip=False` 保留越界诊断。V2 候选用 21 条有效 Train、4 个类别拟合，再变换 18 条 Validation，Train 输出在 [0,1] 内，Validation 有 4,137/28,998 个坐标越界。Validation 标签未参与，这份参数仅用于验证接口。 [候选配置](audio/CANDIDATE_RECIPES.json) · [小样本实现](audio/smoke.py)

新坐标需要按上述 BiGRU 结构重训 300 维 readout。正式选择候选前应预注册 MinMax 截断策略、L2 排序常数及 Train-only 缩放 PCA 备选，再仅凭 Validation 的固定目标选择。V1 的 StandardScaler、选择器和 BiGRU 保留为独立资产。本轮未训练新 BiGRU、未用 Test，正式音频生成尚未获准。

## 运行与资产

小样本仅接受固定 SHA-256 的 Canonical Train/Validation 输入索引、现有只读 openSMILE/FFmpeg 工具与已核验的 MELD 归档内容。按每个角色前 1 个 IEMOCAP 对话、前 2 个 MELD 对话测前端。原 HDF5 验证每个角色的第 1 个 Canonical 对话及事先已知的媒体缺失对话。原缓存统计仅使用已发布的 Train/Validation 坐标。输出位于独立的 `features_reconstructed_v2/audio/`。

```bash
python_bin=/home/yangbin/miniconda3/envs/multimodalerc310/bin/python
engine=features_reconstructed/assets/audio
ffmpeg=$("$python_bin" -B -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  "$python_bin" -B extractor_reconstruction_v2/audio/smoke.py \
  --manifest features_reconstructed/train_validation_input_manifest.jsonl \
  --release "$engine/opensmile-3.0.2-linux-x86_64" --engine-receipt "$engine/open_smile_assets.json" \
  --ffmpeg "$ffmpeg" --meld-assets /path/to/MELD.Features.Models \
  --output features_reconstructed_v2/audio/replay
```

| 下载资产或记录 | SHA-256 |
| --- | --- |
| openSMILE 官方归档 v3.0.2 | `416da04a28fde4c7a3fc624bc7aa49901870e39b365b4c64e04e9923564938b9` |
| MELD 官方 Features.Models 归档 | `59131c6904ab1272912c6ebec7873524e6f90bce842b333bc27f02411718b2c3` |
| MELD 正式旧 emotion HDF5 | `2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da` |
| MELD 配套 1611 维 emotion 缓存 | `0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e` |
| V2 汇总收据 | `eb43ede2fe160f4732bd6d7ef604bb171adc990e6a88e4c18a4692019446a13a` |
