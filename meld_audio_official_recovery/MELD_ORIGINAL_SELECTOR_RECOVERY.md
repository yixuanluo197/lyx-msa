# MELD 原始 1,611 维音频选择器恢复

**原始 1,611 维选择器未恢复。** 作者发布的 1,611 维向量、300 维向量及其配套 HDF5 均已定位并核对摘要。已知 1,611 维缓存的向量位置顺序和话语键。仍缺每个位置对应的原始 ComParE 字段、选择器或投影参数、缩放参数及其拟合清单。当前能复核从官方选后缓存到官方 300 维的计算，原始 WAV 到同一选后坐标的路径尚未恢复。 [发布包](https://huggingface.co/datasets/declare-lab/MELD/blob/main/MELD.Features.Models.tar.gz) · [上游资产清单](evidence/upstream_selector_inventory.json)

## 论文和作者记录

| 证据 | 可确认的信息 |
|---|---|
| Poria 等 2017 年论文 §3.1.2，MELD 最终版 §4.1 的前端参考 | 指定 OpenSMILE IS13-ComParE，提取 6,373 维话语描述符。输入音频归一化的描述针对该早期实验，无法据此复原正式 MELD 缓存的具体工具版本、PCM 解码或选后缩放参数。 |
| MELD 的 2018 年预印本 v1 §5.1.2 | 指定 IS13-ComParE 和 6,373 维，描述语音强度处理及 z-standardization。该节未给出 6,373→1,611 的变换参数。 |
| 作者 2018 年 11 月回复 Issue #4 | 就同名情绪缓存提及 PCA，未给出 PCA 拟合样本、中心点、投影矩阵或坐标顺序。 |
| 2019 年预印本 v5 §4.1、ACL 最终版 §4.1 与固定仓库 README | v5 明确同时写出 IS13-ComParE 和 L2 选择。最终版写出 6,373 维及 L2 特征选择，以 SVM 为例。固定 README 将情绪 1,611 维及情感 1,422 维缓存描述为 OpenSMILE 后经 L2-SVM 选择。该 README 句子于 2019 年 5 月 21 日加入。 |
| Issue #11 和 #12 | #11 请求配置及特征索引，公开回复没有给出该资产。#12 直接询问自有 WAV 的提取代码，作者建议使用 openSMILE 与 scikit-learn，未发布旧选择器。 |

[2017 论文 §3.1.2](https://aclanthology.org/P17-1081.pdf#page=3) · [MELD v1 §5.1.2](https://arxiv.org/pdf/1810.02508v1#page=8) · [Issue #4 作者回复](https://github.com/declare-lab/MELD/issues/4#issuecomment-435673097) · [MELD v5 §4.1](https://arxiv.org/pdf/1810.02508v5#page=6) · [MELD 最终版 §4.1](https://aclanthology.org/P19-1050.pdf#page=6) · [固定 README](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/README.md#L143-L164) · [README 变更](https://github.com/declare-lab/MELD/commit/5f9be7226e1abfa41449c2266f650da16f236a08) · [Issue #11](https://github.com/declare-lab/MELD/issues/11) · [Issue #12 作者回复](https://github.com/declare-lab/MELD/issues/12#issuecomment-522201886)

论文优先的重建用 L2-SVM。PCA 的历史答复保留为来源差异，现有证据无法判定哪套预处理参数生成了已发布缓存。

## 官方资产和源码检索

官方仓库 `e8cedf27` 的公开两条分支可达 164 个提交，出现 50 个不同路径。检查了 15 个不同的历史 Python 文件版本、README 的 L2 变更、GitHub Release 与 Tag，以及作者的多模态代码汇总库中的 MELD 副本。公开脚本从 1,611 维 pickle 开始，按数值 Utterance ID 排序并对短对话右补零。还检查了未合并的 Keras 兼容 PR #24 的两个 notebook 源代码单元，能看到加载选后特征的入口。本轮在这些来源没有找到 6,373 维原始中间文件、原列索引、SVM 参数、Scaler 参数、原拟合样本清单或 PCA 投影矩阵。 [官方入口](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/data_helpers.py#L66-L115) · [作者代码汇总库](https://github.com/declare-lab/multimodal-deep-learning/tree/111b401d867c14a1dcd930fd2b2ab58a5eca3f70/MELD) · [兼容 PR](https://github.com/declare-lab/MELD/pull/24/files) · [可重复核对的清单](evidence/upstream_selector_inventory.json)

旧训练代码也有不同版本。2018 年早期公开脚本使用 100 单元 GRU，固定提交的公开音频模型入口是两层每方向 300 单元的 BiLSTM。随包 HDF5 的序列化模型记录实际待复放的单层双向 GRU，每方向 150 单元，输入为 33×1,611，含 Keras 2.2.0 的 `Masking(0)`。历史训练结构及优化器以 HDF5 元数据为直接证据。 [早期公开脚本](https://github.com/declare-lab/MELD/blob/ab68f9e62be472c42531a6ddc117660d20ec7cbb/model_multimodal.py#L63-L91) · [固定公开训练脚本](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/baseline/baseline.py#L83-L101) · [原 BiGRU 重放](MELD_ORIGINAL_BIGRU_REPLAY.md)

本地正式发布包 SHA-256 与作者镜像指针相同。逐成员查看归档，计有 6 个模型文件、13 个 pickle 格式文件、1 个 README 及目录条目。两个情绪特征 pickle 分别存选后的 1,611 维数据和 300 维上下文输出。HDF5 存模型权重、模型结构和优化器配置。前三者的 SHA-256 可用于检查本地副本。 [数据主页](https://affective-meld.github.io/) · [正式包及摘要](https://huggingface.co/datasets/declare-lab/MELD/blob/main/MELD.Features.Models.tar.gz) · [逐成员清单](evidence/upstream_selector_inventory.json)

| 资产 | SHA-256 |
|---|---|
| `MELD.Features.Models.tar.gz` | `59131c6904ab1272912c6ebec7873524e6f90bce842b333bc27f02411718b2c3` |
| `audio_embeddings_feature_selection_emotion.pkl` | `0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e` |
| `audio_emotion.pkl` | `1507cb7a8b78d58ece92d5e31fba85fddd219efd490407a8e566985be6eeca73` |
| `audio_weights_emotion.hdf5` | `2f5a006d853ea6b2e2a7b40750005963e6dd59f16b1072c468e702c84632b2da` |

## 从 Train、Validation 实测能确认的范围

以 Canonical Dialogue ID 和 Utterance ID 对齐，核验 Train 9,989 条、Validation 1,109 条。发布缓存含 3 条 Train、1 条 Validation 的零向量。去除这些占位后，Train 和 Validation **各自的 1,611 列均取到 0 和 1**，容差为 `1e-12`。仅由一条话语达到 1 的列数分别为 1,519 和 1,546。这个分布与分组做区间缩放相容。准确变换、原始端点和拟合范围仍无法确定。Validation 的极值仅用于审计，未用于拟合任何变换。读取程序在第三字典的第一个键之前停止。 [复查代码](evidence/upstream_endpoint_probe.py) · [逐角色端点收据](evidence/upstream_endpoint_probe.json)

`82cc74a` 的坐标审计曾用 Train 的 9,985 条双方有效话语尝试从当前 ComParE 输入建立坐标映射，并以同一映射验证 Validation。逐列重排加独立仿射校准得到 **0/1,611 列**、**0/1,108 条**通过 `atol=rtol=1e-5`，RMSE 为 0.11655。审计用的标准化 PCA 候选同样是 **0/1,611 列**、**0/1,108 条**通过，RMSE 为 0.18398。结果说明当前两个推断变换都达不到旧权重所需的数值一致。 [已冻结的坐标对照收据](../audio_visual_reconstruction/evidence/meld_audio/SELECTOR_AND_BIGRU_VALIDATION.json)

可以用已发布的 1,611 维数据运行旧 HDF5，作为 **A 的官方缓存对照**。从 WAV 接入这套权重仍需可追溯的字段顺序和预处理变换，并在同一 Train／Validation 话语键上重放发布坐标。当前使用配套新权重的 **B 最小 L2 路线**提供从 WAV 到 300 维的生产接口。 [原权重重放](MELD_ORIGINAL_BIGRU_REPLAY.md) · [最小 L2 重建](MELD_L2_SELECTOR_RECONSTRUCTION.md)
