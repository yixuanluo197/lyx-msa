# MELD 原始 BiGRU 发布时间权重重放

发布的 `audio_weights_emotion.hdf5` 用原配 1,611 维缓存重放了 Canonical Train 的 **9,989/9,989** 条和 Validation 的 **1,109/1,109** 条 300 维特征。TensorFlow 历史语义兼容重放和独立 NumPy GRU 递推都逐元素通过 `atol=rtol=1e-5`。以 Canonical Dialogue 和 Utterance ID 对齐后，发布的 300 维缓存与 CMERC 音频槽的 `float32` 值逐元素相等。此结果验证历史 BiGRU 产物从发布坐标到 300 维的最后一步。原始 WAV 链还需要恢复能生成这些坐标的上游变换。 [原始资产](https://huggingface.co/datasets/declare-lab/MELD/blob/main/MELD.Features.Models.tar.gz) · [完整重放收据](evidence/replay_receipt.json)

## 历史计算语义

HDF5 属性记录 Keras 2.2.0 和 TensorFlow。输入为 `[B,33,1611]`，先执行 `Masking(0)`。按整数 Utterance ID 排序，每个对话右补零到 33 步。一个双向 GRU 每方向 150 单元，`tanh` 候选激活、`hard_sigmoid` 门、`reset_after=False`、`implementation=1`、输入 dropout `0.5`、循环 dropout `0.0`。按原时间轴对齐反向输出，再拼接两个方向，得到 `utter` 层的 `[B,33,300]`。 [固定上游数据准备](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/data_helpers.py#L74-L115) · [Keras 2.2.0 GRU](https://github.com/keras-team/keras/blob/2.2.0/keras/layers/recurrent.py#L1300-L1402)

独立实现用 `clip(0.2*x+0.5,0,1)` 计算门激活。候选状态在循环矩阵乘法前乘重置门，掩码步沿两个方向各自保留前一步状态与输出。TensorFlow 2.14.0 的默认 Bidirectional 包装会将掩码步输出置零，重放时直接调用两个方向并拼接，以匹配 Keras 2.2.0。Train 有 3 条历史输入全零行，其中 2 条输出仍含对话上下文。Validation 有 1 条历史全零输入，输出同样非零。重放保留这些历史值，并另存输入有效性。 [旧 Keras 遮罩计算](https://github.com/keras-team/keras/blob/2.2.0/keras/backend/tensorflow_backend.py#L2818-L2844) · [旧 Keras 激活定义](https://github.com/keras-team/keras/blob/2.2.0/keras/backend/tensorflow_backend.py#L3312-L3331)

`utter` 后的历史训练头为逐话语 `Dense(150, relu) → Dropout(0.1) → Dense(7, softmax)`。编译配置记录 temporal sample weighting、categorical cross-entropy 和 Adam，学习率 `0.001`、β₁ `0.9`、β₂ `0.999`、ε `1e-7`、decay `0`、AMSGrad 关闭。HDF5 中的 Adam 迭代计数为 396。原始 BiGRU 的批大小、总训练轮数、随机种子和检查点选择规则缺少可核验证据。 [HDF5 配置与重放收据](evidence/replay_receipt.json)

固定提交 `e8cedf2` 的 `get_audio_model()` 定义两层每方向 300 单元的 BiLSTM。它的音频训练入口使用 Adadelta、批大小 50、最多 100 轮、Validation Loss 保存最优和耐心 10 轮。发布 HDF5 的 BiGRU 与 Adam 配置证明这段公开训练入口对应另一套模型。该文件的导出入口从既有检查点提取 `utter` 层，重放验证了发布权重与缓存的对应关系。 [固定上游训练与导出入口](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/baseline.py#L83-L101) · [训练及导出](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/baseline.py#L205-L239)

## 逐话语核验结果

| Canonical 角色 | 对话数 | 300 维话语通过数 | TensorFlow 最大绝对误差 | 独立 NumPy 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,038 | 9,989 / 9,989 | `1.6540e-6` | `2.0862e-6` |
| Validation | 114 | 1,109 / 1,109 | `1.4007e-6` | `1.3709e-6` |

角色成员、原始话语编号和取位均通过签名 Canonical Train／Validation 原始声学分片及发布缓存交叉核验。共享 pickle 容器会一起反序列化，代码只索引 Train／Validation 的键和特征。Test 特征没有进入重放或输出，未读取 Test 标签字段。本重放以发布 SHA-256 绑定 HDF5 和历史输入，不提供将任意同宽向量输入旧 HDF5 的入口。 [重放代码](replay.py)

| 输入资产 | SHA-256 |
| --- | --- |
| `audio_embeddings_feature_selection_emotion.pkl` | `0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e` |
| `audio_weights_emotion.hdf5` | `2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da` |
| `audio_emotion.pkl` | `1507cb7a8b78d58ece92d5e31fba85fddd219efd490407a8e566985be6eeca73` |
| CMERC `MELD_features_raw1.pkl` | `d043b3ec1813c8917e2067af01e933ff0892d33d19d93595098aaf88c4b200b0` |

在已有 TensorFlow 2.14.0 CPU 环境、与项目记录一致的资产路径下执行。

```bash
CUDA_VISIBLE_DEVICES=-1 TF_ENABLE_ONEDNN_OPTS=0 \
  TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1 OPENBLAS_NUM_THREADS=3 \
  python -uB -m meld_audio_official_recovery.replay --output /path/to/new/replay
```

本次的数值收据和两份重放分片保存在 `features_reconstructed_v2/meld_audio_official_recovery_20261204/replay/`。公开收据记录每份分片的 SHA-256。 [原始 BiGRU 收据](evidence/replay_receipt.json)
