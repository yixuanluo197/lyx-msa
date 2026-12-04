# MELD 音频生产链差异审计

本轮只重建 MELD 音频。`82cc74a` 的 COSMIC RoBERTa、DenseFace、Canonical Split、M³Net 与 CMERC 核心代码继续作为下游对照的固定输入和实现。对照只在 Canonical Train 和 Validation 上运行。

## 论文、发布模型和 LYX 实现

| 环节 | 原文或官方发布可验证的证据 | `82cc74a` 音频 | 本轮最小 L2 路线 |
| --- | --- | --- | --- |
| 声学前端 | ACL 最终版 §4.1 报告 openSMILE 和 6,373 维，早期版本及其引用的声学方法明确给出 IS13 ComParE | audEERING v3.0.2 官方包与标准 `IS13_ComParE.conf` | 同一程序、配置、字段顺序与 SHA-256 |
| PCM | 发布资料未确定实际生产的 FFmpeg 版本、重采样器及混音命令 | FFmpeg 7.0.2，16 kHz 单声道有符号 PCM16 | 原样沿用 |
| 选择器 | ACL §4.1 与固定提交 README 记载 L2-SVM，情绪输入为 1,611 维。早期 Issue #4 回复提及 PCA | Canonical Train StandardScaler、七类 L2 平方合页，`C=0.01`，按系数汇总排序选择 1,611 列，再按原列索引排列 | 同一已签名选择器及对应数据范围，训练新的配套权重 |
| 语音序列 | `data_helpers.py` 按原始数值 Utterance ID 排序，发布 HDF5 输入为 `33×1611` 且使用全零遮罩 | 按 Canonical 存储顺序打包到 Train 24 步、Validation 23 步 | 恢复原始数值话语 ID 顺序，右侧零填充到 33 步，按键还原 Canonical 输出顺序 |
| 话语编码 | `audio_weights_emotion.hdf5` 的 `utter` 为单层双向 GRU，前后各 150 单元 | 保留 GRU 核心门函数，训练使用简化分类头 | 按发布权重配置恢复门函数、GRU 输入 Dropout 和逐话语训练头。冻结时取 300 维 `utter` |
| 资格与缺失 | Keras 遮罩冻结循环状态，历史 300 维缓存中对应原始零输入有时仍保留上下文表示 | 下游接口另存 `valid`，原音频缺失输出零占位 | 保留圈内上下文语义和同一套有效位，两臂用相同缺失处理 |

固定提交的公开 `baseline.py` 所构造的音频模型是两层双向 LSTM，源码还使用不同的优化器及训练预算。已发布 HDF5 的序列化配置才给出这份 300 维生产链的实际网络、激活函数、优化器和层名。论文、早期 PCA 回复、公开训练入口与发布权重分别作为各环节证据。 [ACL 最终版](https://aclanthology.org/P19-1050.pdf#page=6) · [固定 README](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L143-L164) · [官方数据打包源码](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/data_helpers.py#L66-L115) · [官方模型源码](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/baseline.py#L83-L101) · [发布权重重放](MELD_ORIGINAL_BIGRU_REPLAY.md)

HDF5 保存了逐步分类交叉熵和时间维样本权重模式。重建按实际存在的有效音频步对损失求平均。历史训练时传入的样本权重和旧 Keras 对输出遮罩与权重的联合平均方式无法从已发布产物确定，当前做法记为 LYX 的训练实现。 [训练配方与收据](MELD_L2_SELECTOR_RECONSTRUCTION.md)

## 固定三模态对照

- 官方缓存对照使用已发布 MELD 300 维音频，新路线用 WAV 经过同一前端和已签名 L2 坐标，再使用本轮配套权重。二者使用同一套 COSMIC 文本、重建 DenseFace、原始对话和话语标签。音频可用性取两臂共同有效的交集，两臂保留全部话语位置。
- 下游沿用 `82cc74a` 的 C 组和 D 组协议，二者仅在音频来源有别。MELD Train 1,038 个对话、9,989 条话语，Validation 114 个对话、1,109 条话语。五个 Seed 为 `20261203` 至 `20261207`，两种模型均运行官方兼容的 40 轮和已登记的训练参数，按 Validation Weighted-F1 选模。每个 CMERC 的 Train Difficulty 从同组、同 Seed 的新 M³Net 最佳权重重算。
- 额外音频单模态诊断在同一批共同有效的话语上为各组拟合同一线性分类器。发布缓存重放用于核验历史表示。历史选择器从 WAV 生成的对照结果须以通过同坐标 Validation 门槛为先决条件。

控制组和最小路线都以只包含 MELD 的 Train／Validation 输入清单启动。清单没有可读取的 Test 文件路径。本轮训练与报告未执行 Test 前向或指标计算。 [固定前向与训练](../audio_visual_reconstruction/downstream.py) · [输入与评分核验](compare.py)

在项目 CUDA PyTorch 环境下，分别为 C 组和 D 组提供音频分片目录。C 组传已有 `full_generation/MELD/audio` 的 Train 和 Validation，用于建立与重建音频相同的可用性遮罩，组内真实输入由固定训练器选取发布缓存。D 组传本轮导出的最小 L2 分片。两组使用相同视觉目录。

```bash
python -B -m meld_audio_official_recovery.validation \
  --audio-train "$audio_dir/train.npz" --audio-validation "$audio_dir/validation.npz" \
  --visual-train "$visual_dir/train.npz" --visual-validation "$visual_dir/validation.npz" \
  --aligned "$run_dir/aligned"
for phase in smoke m3net difficulty cmerc pretest; do
  python -B -m audio_visual_reconstruction.downstream_schedule "$phase" \
    --root "$run_dir" --aligned "$run_dir/aligned" --datasets MELD --arms "$arm" --gpus "$gpu_first" "$gpu_second"
done
date -u +%FT%TZ > "$run_dir/VALIDATION_COMPLETED_AT"
```

## 冻结条件

从原始 WAV 到 300 维的固定入口须同时核验前端哈希、1,611 维坐标签名、匹配的 BiGRU 权重、对话内顺序、固定填充、有效位和输出重放。等价 PCM 输入检查这些处理对同一内容的一致性。后续修改话语音频时，保持 Utterance ID 并重算整个对话，因为双向 GRU 会将这条话语的变化传播到上下文。 [最小重建与 WAV 接口](MELD_L2_SELECTOR_RECONSTRUCTION.md)
