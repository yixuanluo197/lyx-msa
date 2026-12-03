# V2 下游训练输入验收

实验输入固定于发布提交 `ccee80b`。下游入口校验发布清单 SHA-256 `bc4df148bd613ef9146096a69aaf6846ab46749ca029ec9576461d770ed5ee78`，然后由发布加载器复核 Canonical SHA-256、预检索引及每个特征分片的实际字节哈希。Train 和 Validation 监督来自单独封存的 Train／Validation 专用索引。 [V2 发布清单](../extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json) · [下游张量适配器](data.py)

## 输入契约

| 数据集 | 文本 | 音频 | 视觉 | 说话人槽位 |
|---|---|---:|---:|---:|
| IEMOCAP | 四层 1024 维 | 1,582 | 100 | 2 |
| MELD | 四层 1024 维 | 300 | 342 | 9 |

- 全部特征保持 float32。文本按原发布顺序组成 `[T,B,4,1024]`，同时提供四个 `[T,B,1024]` 的视图。音频、视觉和 `qmask` 都采用时间优先布局。
- `qmask` 对真实话语保留独立的一位有效说话人槽。IEMOCAP 保留原有 M／F 编码，MELD 沿用已验收索引中的对话内说话人槽位。布尔 `umask[B,T]` 只表示真实位置或填充位置。
- 原载入的 NumPy 掩码先与逐话语 `valid` 和 `missing_reason` 完整相互校验，再显式将无效位置物化为零并构造独立布尔 `modality_valid[B,T]`。设备搬运同时移动特征和布尔掩码。模态缺失的真实话语仍在 `umask` 内，原 Dialogue ID、Utterance ID、话语序号、时间边界、输入哈希及缺失原因继续随批次传递。
- 监督使用独立的 `label_mask[B,T]`。未知标签和填充行的目标均为 `-1`。真实的未知标签话语仍参与时间建模，带有标签的视觉缺失话语仍参与监督。
- 该适配器定义输入隔离。无效投影、图消息及融合路径的排除由独立的模型适配与测试证据覆盖。 [V2 加载器](../extractor_reconstruction_v2/full_generation/training_inputs.py)

## Train／Validation 实读

本轮把所有 Train 和 Validation 对话按 Canonical 顺序逐批转换并搬运到 CPU。实测检查了张量维度、有限值、时间单调性、顺序、说话人唯一性、填充、无效特征精确零值、以及目标范围与独立监督掩码。

| 数据集／角色 | 对话 | 话语 | 文本有效 | 音频有效 | 视觉有效 | 未知监督 | 已知标签且视觉缺失 |
|---|---:|---:|---:|---:|---:|---:|---:|
| IEMOCAP Train | 108 | 5,163 | 5,163 | 5,163 | 4,845 | 51 | 315 |
| IEMOCAP Validation | 12 | 647 | 647 | 647 | 592 | 1 | 54 |
| MELD Train | 1,038 | 9,989 | 9,989 | 9,988 | 4,012 | 0 | 5,977 |
| MELD Validation | 114 | 1,109 | 1,109 | 1,108 | 445 | 0 | 664 |

每个批次都确认 `qmask` 的一位有效行与 `umask` 一致，模型输入中的模态掩码和监督掩码在填充位置均关闭。每条真实话语仍位于签名索引的时间顺序。IEMOCAP 的 120 份 Train／Validation 原始情绪标注和 MELD 的两份官方 Train／Validation CSV 由最终评测所用的同一原始标签解析逻辑独立重读。其按键对齐后的目标向量与已签署的 Train／Validation 目标逐项一致。

## Test 访问隔离

抽取和训练共享的是无标签的 Test 索引及特征分片。普通数据加载入口在 Test 返回全关闭的 `label_mask`，批次只有 `-1` 占位目标。接口审计检查了该无标签索引的 IEMOCAP 31 对话／1,623 话语和 MELD 280 对话／2,610 话语，未打开任何 Test 标签文件。

最终评测采用独立的 `load_final_test_labels`。它先校验外部提供的最终锁 SHA-256、发布及 Canonical SHA-256，以及两个模型、两个数据集、三个固定种子的 12 个验证集选模收据和 checkpoint 字节。每个收据均须明确 `validation_weighted_f1` 及训练／选模期间 `test_labels_read=false`。核验后才按签名 Test 话语键读取真实标签，创建评测专用掩码并登记标签源 SHA-256。已实际验证错误锁在标签作业被调用前失败。

IEMOCAP 评测标签来自原始 `EmoEvaluation` 文件，沿用 Train／Validation 使用的六类顺序，范围外情绪以 `-1` 标识。MELD 使用受签名转录 SHA-256 约束的官方 Test CSV，以原始 Dialogue ID 及 Utterance ID 查找，再按签名全局 ID 和时间顺序返回。若 CSV 在实验服务器使用独立部署路径，备用路径也必须通过同一上游 SHA-256；仓库提交不包含原始标签文件。 [Canonical 划分](../canonical_split/CANONICAL_SPLIT_PROTOCOL.md) · [原始标签解析定义](../extractor_reconstruction/prepare_inputs.py)

## 正式训练前的单种子 GPU 验收

种子 20261203 在 biggpu 对两个数据集和两个模型各执行一个实际 Train 优化步及有界 Validation 前向。四次有效反向的参数梯度均有限且至少有一项非零。该验收使用正式输入维度、已固定的缺失适配和原损失。

| 模型／数据集 | Train 话语 | Validation 有标签话语 | 非零有限梯度 | 收据 SHA-256 |
|---|---:|---:|---|---|
| cmerc／IEMOCAP | 740 | 646 | 通过 | `e59f7e4789dafada39f6993f9e5a06a7eaed7107e7ffaeb52e92a21a0a9b1a93` |
| cmerc／MELD | 168 | 368 | 通过 | `d9cdee1aaf2c3f0ca14eef082e7c163c16e9f0e43ddd2a8aba8310cf288c5a35` |
| m3net／IEMOCAP | 740 | 646 | 通过 | `63bf56573b40cc14525f915355e8d23b27c9857d54bc47e01c010ef7f7afcf65` |
| m3net／MELD | 168 | 368 | 通过 | `0a2d81e231571e905eff8a6e307afe5bfa8698f695183892151d601855b06e9b` |

新运行目录保留了初次远程依赖漏传的退出日志。补齐 Canonical 校验模块后，四个验收任务重新启动且正常结束。最早的失败均发生在模型和样本加载之前。 [GPU 启动器](launch_biggpu.sh) · [单步验收入口](run.py)
