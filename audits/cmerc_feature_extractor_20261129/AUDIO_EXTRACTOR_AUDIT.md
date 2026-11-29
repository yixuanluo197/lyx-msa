# 音频特征提取器来源审计

**IEMOCAP 的发布音频是 1,582 维 float32，MELD 是 300 维 float32。** 两者的文献均指向 openSMILE。IEMOCAP 的 IS10 家族有共享资产、上游论文和消费者命名支持，具体生成配置仍未知。MELD 的 300 维已定位到 MELD 官方 emotion 权重的上下文 BiGRU 输出，可从发布的已选 1,611 维缓存复核。两个数据集的原始音轨到 CMERC 参考向量仍缺完整生产链。

## CMERC 论文、代码及资产

| 证据 | IEMOCAP | MELD |
| --- | --- | --- |
| CMERC 论文 §3.2 | 采用 openSMILE。未给数据集级配置、软件版本、分段或列顺序 | 同左 |
| 固定官方训练代码 | `IS10=1582`，IEMOCAP 分支使用该宽度 | `MELD_audio=300`，非 IEMOCAP 分支使用该宽度 |
| 固定官方 loader | 从 `IEMOCAP_features.pkl` 零基槽位 4 读取 `videoAudio`，转为 `FloatTensor` | 从 `MELD_features_raw1.pkl` 零基槽位 4 读取 `videoAudio`，转为 `FloatTensor` |
| 现有发布资产 | `(话语数, 1582)` float32，每话语一行 | `(话语数, 300)` float32，每话语一行，内部已包含对话上下文 |

下载入口是 CMERC README 指向的四文件 Dropbox 发布包。训练入口读取已生成数组，模型内 `linear_a` 和批处理时的右填充属于消费过程。公开仓库的固定树中没有 WAV 解码、openSMILE 生产配置、特征选择器或序列化脚本。M³Net 官方代码使用同一输入宽度和命名。 [CMERC 论文](https://doi.org/10.1145/3664647.3681515) · [发布入口](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23) · [官方音频维度](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/train_cm.py#L495-L498) · [IEMOCAP loader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L9-L49) · [MELD loader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L59-L99) · [M³Net 维度代码](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/train.py#L340-L343)

本轮直接核对 MMGCN 固定提交 `85732d984f70c1c84dd47c81aa97f1271397b899` 的两个 Git blob，两者分别与本地 CMERC 对应 pickle 全文件 SHA-256 一致。2026-11-16 的项目审计另已记录 CMERC 和 M³Net 的官方 Dropbox 归档与本地冻结数据逐文件一致。共享 pickle 可以界定发布目标的文件身份，仍需独立的原始处理记录才能确认生产参数。 [MMGCN 固定树](https://github.com/hujingwen6666/MMGCN/tree/85732d984f70c1c84dd47c81aa97f1271397b899) · [上游发布资产前序审计](../../experiments/xp_caldist_behavioral_calibration/xp04_random_feature_behavior_calibration/raw_data_pilot/20261116T174410Z/UPSTREAM_FEATURE_PROVENANCE.md)

## IEMOCAP 的 IS10 / IS13

MMGCN 原论文 §4.2 明确写 openSMILE 的 IS10，训练代码也把共享 IEMOCAP 资产标为 `IS10:1582`。M³Net 正文 §4.2 写沿用预提取特征，官方补充材料 §A 却列 IEMOCAP 为 IS13、MELD 为 IS10。M³Net 作者在 Issue #4 说明使用了预提取特征，没有自行执行该提取。综合共享文件身份与 MMGCN 的独立文献证据，IS10 为更有依据的 IEMOCAP 配置家族，仍保留 M³Net 附录冲突。准确版本、配置及参数状态为 **UNKNOWN**。 [MMGCN §4.2](https://aclanthology.org/2021.acl-long.440.pdf#page=5) · [MMGCN 输入定义](https://github.com/hujingwen6666/MMGCN/blob/85732d984f70c1c84dd47c81aa97f1271397b899/train.py#L333-L334) · [M³Net 主文](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.pdf#page=6) · [M³Net 附录](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Chen_Multivariate_Multi-Frequency_and_CVPR_2023_supplemental.pdf#page=1) · [作者说明](https://github.com/feiyuchen7/M3NET/issues/4#issuecomment-1722689346)

| 属性 | 已确认或仍缺失 |
| --- | --- |
| 配置候选及话语统计 | 官方 IS10 参考配置包括低级描述符、delta、分段统计函数、起音与持续时间等。非兼容 IS10、`IS10_paraling_compat.conf` 和 emobase2010 都有 1582 维变体，均保留为参考候选。兼容选项与极值位置归一化可改变输出数值。 |
| 采样率和声道 | IEMOCAP 原数据库论文说明录制用 48 kHz 并按说话轮切段。历史本地 6 个 XP04 Validation 候选 WAV 头均为 16 kHz、单声道、PCM16。原生产者采用的 WAV 字节、切段、声道处理、重采样、静音处理均未锁定。 |
| 历史软件 | 未获得原二进制/版本、递归 include、命令、有序字段、外部标准化统计或任何另行池化的原实现。 |
| 当前软件候选 | 本地 `opensmile` Python 分发版 2.6.0，`libSMILEapi.so` 静态 banner 为 3.0.1，库 SHA-256 为 `7d708bd3e02ec29d1fdc94e8b60595a65052d6f955b96bb7c88b181d65d81231`。Python 默认 IS10 指向 compat 家族，尚无证据关联原 producer。 |

目前只有发布行的存储形状和上游配置家族得到支持。原始 WAV→1582 的逐话语重建未执行，误差和一致率未测量。 [openSMILE 官方特征说明](https://github.com/audeering/opensmile/blob/v3.0.2/doc/sphinx/get-started.rst) · [兼容配置](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS10_paraling_compat.conf) · [IEMOCAP 原论文](https://sail.usc.edu/iemocap/Busso_2008_iemocap.pdf#page=10) · [历史配置与版本审计](../../experiments/xp_caldist_behavioral_calibration/xp04_random_feature_behavior_calibration/raw_data_pilot/20261117T014409Z/OPENSMILE_CONFIG_VERSION_COMPARISON.md) · [历史 IEMOCAP 来源调查](../../experiments/xp_caldist_behavioral_calibration/xp04_random_feature_behavior_calibration/raw_data_pilot/20261117T014409Z/IEMOCAP_IS10_RECOVERY.md)

## MELD 的 300 维来源

1. **前端声学统计。** MELD 作者 arXiv v5 §4.1 明确写 IS13-ComParE 的 6373 维声学 descriptors/functionals，并描述用 SVM 类稀疏估计器作 L2 特征选择。ACL 终稿仍描述 6373 和 L2 选择，省略配置名。v1 §5.1.2 另记载 30 Hz、100 ms 滑窗、语音强度阈值和 voice Z-standardization。这些是历史版本的论文描述，最终发布缓存实际使用的配置、窗长、阈值及统计量仍待证实。M³Net 附录所写 MELD IS10 与原数据集 v5 的记述有冲突。 [MELD v1](https://arxiv.org/pdf/1810.02508v1#page=8) · [MELD v5](https://arxiv.org/pdf/1810.02508v5#page=6) · [MELD ACL 版](https://aclanthology.org/P19-1050.pdf#page=6)
2. **选择后缓存。** MELD 官方包提供 `audio_embeddings_feature_selection_emotion.pkl` 的 1611 维 emotion 缓存，以及独立的 1422 维 sentiment 缓存。当前 README 写 L2/SVM，作者在 Issue #4 对 emotion 缓存另称 PCA，均未提供原始有序字段、selector、PCA 矩阵或 scaler。原权重模型从 1611 维起步，归档未找到 6373→1611 所需的生产资产。 [MELD 官方文件说明](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L143-L164) · [作者早期回复](https://github.com/declare-lab/MELD/issues/4#issuecomment-435673097) · [索引询问记录](https://github.com/declare-lab/MELD/issues/11) · [过往 selector 调查](../../experiments/xp_caldist_behavioral_calibration/xp04_random_feature_behavior_calibration/raw_data_pilot/20261117T014409Z/MELD_AUDIO_SELECTOR_RECOVERY.md)
3. **上下文输出。** `audio_weights_emotion.hdf5` 自带 Keras 2.2.0 / TensorFlow 配置和原权重。它接收排序后右填充到 33 步的 1611 维整段对话，使用 `Masking(0)` 和单层双向 GRU 各 150 单元，`utter` 层拼接为每时间步 300 维。GRU 用 tanh、hard sigmoid、`reset_after=False`。官方仓库将模型族称为 bcLSTM，实际 HDF5 的 emotion 层由 GRU 组成。当前仓库网络工厂定义的两层 BiLSTM 与这个 HDF5 不同，发布脚本的 `utter` 导出步骤仍直接指向原模型内的同名层。 [原导出代码](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/baseline.py#L232-L248) · [原对话和 padding 处理](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/data_helpers.py#L74-L115) · [原权重静态解析](../../experiments/xp_caldist_behavioral_calibration/xp04_random_feature_behavior_calibration/raw_data_pilot/20261117T010744Z/BC_LSTM_RECOVERY_REPORT.md)

2026-11-17 旧核验将官方 `audio_emotion.pkl` 的 13,708 条真实话语与 d043b3ec… 版 CMERC/XP04 基础包逐话语对齐，300 维逐项完全相同。本轮复核了该基础包 SHA-256 和原官方参考缓存 SHA-256。可据此将下面的官方参考缓存对齐结果关联到同一 CMERC 数值目标。旧核验的 24 行末端重建未覆盖全部 Validation，本轮扩大为 Canonical Validation 的全部 114 个完整 Dialogue。 [历史精确对照](../../experiments/xp_caldist_behavioral_calibration/xp04_random_feature_behavior_calibration/raw_data_pilot/20261117T010744Z/AUDIO_300D_PARITY_REPORT.md)

### 本轮复核的实际范围

只使用官方选后缓存和已冻结的原 emotion HDF5。验证前核对输入缓存、参考缓存、权重、官方 dev CSV、Canonical Split 的 SHA-256。以 Canonical MELD Validation 原 ID 顺序选出 114 个 Dialogue，验证其完整域和值域映射，按 `Utterance_ID` 数值排序，右填充至 33 步。输入缓存 float64，模型输入 `(114,33,1611)` float32。以 TensorFlow/Keras 2.14.0 CPU 运行 `utter` 前向，`compile=False`、`trainable=False`、`training=False`，六组已加载权重与 HDF5 原数组逐项相同。只消费无标签缓存的 Validation 字典和 dev 的 ID 列，未执行官方附带 Test 评价的 `test_model()`，未运行 CMERC。

| 只比较 1,109 条真实话语，输出/参考均为 `(1109,300)` float32 | Keras 2.14 直接加载 | 复核 Keras 2.2.0 mask 语义 |
| --- | ---: | ---: |
| MAE | 4.13838596e−4 | 4.12579878e−8 |
| RMSE | 1.94679312e−2 | 8.63756585e−8 |
| 最大绝对误差 | 9.99999404e−1 | 1.53481960e−6 |
| 平均余弦，排除任一方零范数 | 0.999999999999991 | 0.9999999999999908 |
| 余弦未定义行 | 1 | 0 |
| 逐话语容差一致，全部 300 维满足 `atol=rtol=1e-5` | 1108/1109（99.9098%） | 1109/1109（100%） |
| 逐话语严格逐项相等 | 0/1109 | 0/1109 |

现代直接加载的唯一容差差异是原 dev Dialogue 110／Utterance 7（CMERC 1149），其上游 1611 维是本轮 Validation 唯一全零真实输入，现代 wrapper 将 mask 行输出置零。官方缓存该行前 150 维逐项等于上一行前向状态，后 150 维逐项等于下一行反向状态。Keras 2.2.0 的源码表明它分别调用正、反向 RNN，沿各自扫描方向保留上一状态，再反转反向输出并拼接。因此第二列用同一 HDF5 中已冻结的正反向 GRU，保留 Masking(0) 条件，仅在内存改回这一旧版输出语义，未更改参数或重写缓存。实现对应于两方向 `zero_output_for_mask=False`，分别带同一 `any(input != 0)` 掩码调用，然后翻转反向的时间轴并在特征轴拼接。该兼容性复核使用现代 TensorFlow 执行引擎，原 TensorFlow 具体版本未知。单列统计的 2653 个 padding 行在现代默认下最大误差约 1，恢复旧语义后最大绝对误差 1.07474625e−6，2653/2653 通过同一容差。 [Keras 2.2.0 双向 wrapper](https://github.com/keras-team/keras/blob/2.2.0/keras/layers/wrappers.py#L487-L515) · [Keras 2.2.0 TensorFlow mask 分支](https://github.com/keras-team/keras/blob/2.2.0/keras/backend/tensorflow_backend.py#L2909-L2925)

历史本地媒体审计的 24 条候选原 dev 片段为 AAC、48 kHz、5.1 六声道。发布数据其他批次的音轨属性可能不同。现有证据仍无法确认原音轨解码器、对齐/截取、混音、重采样、幅度阈值、丢失音频策略、openSMILE 二进制/递归配置、6373 列顺序、选择器及外部标准化。已验收的是缓存 1611→300，原始 WAV→1611→300 的误差和一致率仍为 **未测量**。 [历史原始音轨与门槛报告](../../experiments/xp_caldist_behavioral_calibration/xp04_random_feature_behavior_calibration/raw_data_pilot/20261117T014409Z/MELD_CLEAN_PARITY_REPORT.md)

### 复核执行摘要

实际命令从 `/data2/yb/paper/lyx-msa` 启动，每次以 heredoc 输入短脚本，现有环境读取文件后只向标准输出打印聚合 JSON。两路推理分别运行，以下保留其共同输入的构造和唯一区别。

```bash
CUDA_VISIBLE_DEVICES='' TF_CPP_MIN_LOG_LEVEL=3 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
  /home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B -
```

```python
# x 使用官方 selected pickle [1] 的 dev 字典，以真实 (Dialogue_ID, Utterance_ID)
# 逐话语键取向量，按冻结 split 的 Dialogue 顺序、Utterance_ID 升序组装。
# 每段对话右补零至 33 步，float32，另建只覆盖实际话语的 real_rows 掩码。
# target 使用官方 audio_emotion pickle [1]，同序堆叠成 (114, 33, 300)。
import keras
import numpy as np
import tensorflow as tf

model = keras.models.load_model(weight_path, compile=False)
model.trainable = False
utter = model.get_layer("utter")
encoder = keras.Model(model.input, utter.output)
encoder.trainable = False
modern = encoder(x, training=False).numpy()

# 第二路保持 HDF5 原权重，在 TensorFlow 2.14 实现已确认的旧版 mask 行为。
forward = utter.forward_layer
backward = utter.backward_layer
forward.zero_output_for_mask = backward.zero_output_for_mask = False
mask = tf.constant(np.any(x != 0, axis=-1))
older_mask_semantics = tf.concat(
    [forward(x, mask=mask, training=False),
     tf.reverse(backward(x, mask=mask, training=False), axis=[1])],
    axis=-1,
).numpy()
# 两路分别按 real_rows 选取实际话语，与 target 同一行逐项比较。
```

MAE、RMSE 和最大绝对误差在全部被比较的标量上用 float64 累计。余弦按话语算后取均值，排除零范数对并报数量。逐话语率要求该行所有维度满足 `abs(actual − target) ≤ 1e-5 + 1e-5 × abs(target)`。对现代 wrapper 的 1108 条容差内话语单独统计可见 MAE 4.12569514e−8、RMSE 8.63724325e−8、最大绝对误差 1.53481960e−6。主表仍用完整 1109 条真实话语作为分母。两路都未读取 WAV、未跑 openSMILE、未执行原 Keras 2.2 环境、未加载情绪标签。

## 关键资产 SHA-256

音频缓存和权重本地目录为 `/data2/yb/OpenDataLab___MELD/raw/MELD/MELD.Features.Models/`。归档 `MELD.Features.Models.tar.gz` 在该目录的父目录。官方 dev CSV 本地固定在 `/data2/yb/paper/feature_sources/mmalign_20261017/dev_sent_emo.csv`。 [MELD 官方归档下载入口](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L196-L210)

| 资产 | SHA-256 |
| --- | --- |
| CMERC `IEMOCAP_features.pkl` / MMGCN 对应 Git blob | `ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3` |
| CMERC `MELD_features_raw1.pkl` / MMGCN 对应 Git blob | `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0` |
| `MELD.Features.Models.tar.gz` | `59131c6904ab1272912c6ebec7873524e6f90bce842b333bc27f02411718b2c3` |
| `features/audio_embeddings_feature_selection_emotion.pkl` | `0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e` |
| `features/audio_emotion.pkl` | `1507cb7a8b78d58ece92d5e31fba85fddd219efd490407a8e566985be6eeca73` |
| `models/audio_weights_emotion.hdf5` | `2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da` |
| Canonical Split manifest | `f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2` |
| MELD 固定 dev CSV | `2e89c6f8aa182d6f62f8c6331aece905ac7273ca4999660bfb5213e1d0370c1c` |
| Keras 2.2.0 旧双向 wrapper 源码 [raw](https://raw.githubusercontent.com/keras-team/keras/2.2.0/keras/layers/wrappers.py) | `8490c72a07ac2d9d3c3a419739b8da98f1da323d254e27646e0c5c0f0eb4c2b9` |
| Keras 2.2.0 旧 TensorFlow 后端源码 [raw](https://raw.githubusercontent.com/keras-team/keras/2.2.0/keras/backend/tensorflow_backend.py) | `6e8e78ed6246a6704f9c0ccb7198ba37a458b9dbab2a59f8f08115eeb7c461d2` |
| openSMILE v3.0.2 参考 [IS10](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS10_paraling.conf) | `797eb7c3b912540cb5f8f8d5963151a706a60c00b50de5706a77f1976b96e0f5` |
| openSMILE v3.0.2 参考 [IS10 compat](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS10_paraling_compat.conf) | `75e28f7ad5de545fa68b9e392aa3def37f10aa8e8c4e736883ab8a14dd107973` |
| openSMILE v3.0.2 参考 [IS13](https://github.com/audeering/opensmile/blob/v3.0.2/config/is09-13/IS13_ComParE.conf) | `c3550ca81e7d7c32194e05b61c9a36427b302832e29cc894cc24706c44de51f2` |

**音频干扰准备状态为阻断。** IEMOCAP 需取得真实 IS10 生产命令及配套配置、前处理和字段。MELD 需先取得原 WAV→1611 的解码/声学和选择资产，再用已核验上下文编码器验证整链。后续若仅替换指定话语，应在完整对话中重算上下文，然后从真实行按固定 ID 取目标向量，未干扰模态及非目标话语复用参考特征。本轮执行的只有音频来源审计与无标签 Validation 的缓存后半链复核。
