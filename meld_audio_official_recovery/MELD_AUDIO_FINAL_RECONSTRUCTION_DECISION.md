# MELD 音频原方法恢复决策

选择已发布文献的 **IS13 ComParE 6373 → L2-SVM 选列 1611 → 上下文双向 GRU 150+150 → 300 维** 路线。历史生产权重和最小重建权重分别配套各自的 1,611 维坐标。

## A · 历史发布链恢复情况

原始 1,611 维选择器仍未恢复。缺的是可供重新提取 WAV 的原始字段映射、列索引及顺序、缩放参数及拟合范围。可公开取得的 1,611 维情绪缓存和 `audio_weights_emotion.hdf5` 构成可靠的历史重放链。按 Canonical 话语键核对，Train 9,989 条及 Validation 1,109 条的 300 维输出均通过 `atol=rtol=1e-5`。直接将本轮 L2 选列按位置核对时，Validation 0/1,611 列通过同一阈值。因此，旧权重按已验证方式配套使用发布缓存，原始 WAV 入口由分支 B 提供。 [选择器查找](MELD_ORIGINAL_SELECTOR_RECOVERY.md) · [HDF5 独立重放](MELD_ORIGINAL_BIGRU_REPLAY.md) · [按键坐标复验](evidence/COORDINATE_RECHECK.json)

正式 ACL 论文和最终固定版本 README 采用 L2-SVM 说明。2018 年作者 Issue 提及 PCA，本轮将其留作历史证据。两份发布坐标在各自有效话语上的每列范围均为 `[0,1]`，但仅凭这个范围无法恢复历史拟合方式。 [ACL 最终版](https://aclanthology.org/P19-1050.pdf#page=6) · [最终版本 README](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L143-L164) · [作者早期回复](https://github.com/declare-lab/MELD/issues/4#issuecomment-435673097)

## B · WAV 最小重建与参数归属

- **来自论文和发布模型。** IS13 ComParE 的 6,373 维话语级描述符，L2-SVM 选择 1,611 列，双向 GRU 每方向 150 单元，`tanh`、Keras 2.2.0 `hard_sigmoid`、`reset_after=False`、`Masking(0)`、33 步右侧补零、原始数值 Utterance ID 顺序。恢复发布模型的训练分类头，正式输出读取分类头之前的 300 维 `utter`。
- **LYX 已冻结参数。** 使用目前已核验的 openSMILE v3.0.2 包与 FFmpeg 7.0.2 的 16 kHz 单声道 PCM16 流程。StandardScaler 只在 Canonical Train 拟合，沿用 `C=0.01` 的 L2 平方合页选列及原列索引顺序。选择器训练参数与原作者历史参数仍无法确认为同一套。
- **必要的权重重建。** 用固定 L2 坐标和新训练的配套 BiGRU 保留完整原始架构。固定一套训练预算，Validation 选择最佳权重。历史训练的 seed、批次、轮数和具体选模历史未公开。 [L2 重建与 WAV 接口](MELD_L2_SELECTOR_RECONSTRUCTION.md) · [差异审计](MELD_AUDIO_PIPELINE_DIFFERENCE_AUDIT.md)

## Validation 证据

<!-- RESULTS_START -->
以下为 Validation W-F1。音频单模态使用相同的固定 Ridge 对照。下游两组共享五个 Seed，`±` 表示样本标准差。

| 音频来源 | 音频单模态 | M³Net | CMERC |
| --- | ---: | ---: | ---: |
| 官方 300 维缓存 | 37.46% | 64.87% ± 0.42 | 64.93% ± 0.53 |
| 最小 L2→新 BiGRU | 36.67% | 61.42% ± 0.91 | 61.55% ± 1.36 |
| 历史选择器从 WAV 恢复 | 未恢复 | 未恢复 | 未恢复 |

最小重建的 BiGRU 自带分类头在 1,108 条有效 Validation 话语上得到 **38.34%** W-F1。该分数与表中的统一 Ridge 对照分别记录。

所有下游模型在 Train 训练、按 Validation W-F1 选模并独立重放。CMERC 每个 Seed 均通过对应新 M³Net 重新计算 Train Difficulty。本轮没有运行 Test。 [完整逐 Seed 与配对结果](MELD_AUDIO_VALIDATION_COMPARISON.csv)
<!-- RESULTS_END -->

## Clean 与 Corrupted 的同一生产链

两类输入都用同一套已签名的前端、L2 选择器和配套 BiGRU，输入由原始 Dialogue ID、Utterance ID 和 SHA-256 登记。替换任一 WAV 后用相同规则重算整段对话，保留原始键、各话语的有效位和缺失原因。数值核验与范围见验收收据。 [冻结清单](MELD_AUDIO_FINAL_MANIFEST.json)

复跑固定 TensorFlow CPU 双线程。从原始媒体完整复跑 Train 的 9,989 条和 Validation 的 1,109 条，特征值、话语键、掩码及输入 SHA-256 均与下游使用的分片逐位相同，整份 NPZ 摘要也相同。单线程诊断与冻结双线程导出相比，Train、Validation 的特征最大绝对差分别为 `9.80e-6` 和 `2.53e-6`。 [全量重跑收据](evidence/FULL_RAW_TRAIN_VALIDATION_PARITY.json) · [跨线程诊断](evidence/FULL_RAW_CROSS_THREAD_DIAGNOSTIC.json)
