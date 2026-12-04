# LYX RoBERTa 与 CMERC 官方音视频逐话语对齐

IEMOCAP 和 MELD 的六个 Canonical 数据分片均已通过对齐。A 组使用 CMERC 发布的三模态缓存。B 组只替换文本张量，使用 `7a87f7b` 的冻结 RoBERTa-Large 四层 BOS 输出。同一分片内两组共享原发布的音频和视觉数组、说话人编码、标签、话语位置和分组顺序。逐话语比对通过。 [预处理代码](data.py) · [源文件及逐分片哈希](HYBRID_FEATURE_MANIFEST.json) · [LYX 文本训练与冻结清单](../unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json)

| 数据集 | 角色 | Dialogue | Utterance | 恢复发布顺序后改变总行位置 | 对话内改序行 | 官方音频全零 | 官方视觉全零 |
|---|---|---:|---:|---:|---:|---:|---:|
| IEMOCAP | Train | 108 | 5,163 | 5,161 | 176 | 0 | 19 |
| IEMOCAP | Validation | 12 | 647 | 28 | 28 | 0 | 2 |
| IEMOCAP | Test | 31 | 1,623 | 1,623 | 14 | 0 | 58 |
| MELD | Train | 1,038 | 9,989 | 87 | 87 | 1 | 3,407 |
| MELD | Validation | 114 | 1,109 | 8 | 8 | 0 | 95 |
| MELD | Test | 280 | 2,610 | 9 | 9 | 0 | 258 |

「改变总行位置」对比官方训练遍历和 LYX 文本分片的 Canonical 遍历，包含 Dialogue 顺序变化。「对话内改序行」仅比较同一 Dialogue 的官方原始话语索引和 Canonical 时间排序。两库每个角色的五字段键均互斥、无重复，分片保留全部原话语。三个角色的成员与已冻结的 Canonical 划分一致。 [Canonical 数据划分](../canonical_split/CANONICAL_SPLIT_PROTOCOL.md)

## 逐话语键和音视频出处

- 以 `Dataset / Split / Dialogue ID / Utterance ID / Source Utterance Index` 为键，将来自 LYX BOS 分片的每一行定位到官方缓存。先核验原始话语 ID、Source Utterance Index、说话人编码与文本源哈希，再按官方 `trainVid`／`testVid` 遍历及每个 Dialogue 的原始话语顺序排列。Validation 使用发布的 `validIds` 顺序，与 `901e1dd` 的 IEMOCAP 兼容组一致。文件中同时保留 Canonical 原位置、源位置和时间戳。已对 LYX 文本重排执行逆排列，逐字节还原源数组。
- IEMOCAP 逐对话重核对原始转写文件 SHA-256。MELD 的官方 RoBERTa 和原始档案在每条话语的说话人向量及缓存句子上精确一致。LYX 文本的原文、规范化文本和源文件哈希逐行与冻结的无标签输入索引相符。两套 MELD 句子来源在字符和部分措辞上有历史差异，A/B 比较覆盖文本来源相关的全部差异。公开的句子和说话人组合可在同一对话内重复，因此用实际话语 ID 和源索引消除歧义。
- IEMOCAP 的音频／视觉来自 `IEMOCAP_features.pkl` 的槽 4／5，维度为 1582／342。MELD 来自 `MELD_features_raw1.pkl` 的槽 4／5，维度为 300／342。库存音频为 float32。视觉按原档案保留数值，IEMOCAP 为 float64，MELD 原数据按对话混用 float64 和 float32，分别为 1,377 和 55 个 Dialogue。验证每个官方视觉数值转为模型入口 float32 后均精确相等。两组文本均为 `[N,4,1024] float32`，原始缓存全零观测保留，并另记全零标志。 [官方 loader](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L7-L108)
- IEMOCAP A 组与 `901e1dd` 的历史对齐载入张量逐项精确一致。核验覆盖 Train、Validation 和无标签 Test 的三模态值、说话人、话语键及掩码。两库 A/B 也重新逐对话载入，核验了除文本来源外共享的值和训练输入。两库每个角色的一个完整小批按原 collate 核验了 qmask、umask、三模态输入维度和 dtype。

## 标签与 Test 保护

IEMOCAP Train 使用官方缓存的 5,163 条监督标签，原始转写记录中的 51 条 `xxx` 在该缓存内对应 `hap`。复用 `901e1dd` 的共同验证选模口径时，屏蔽 Validation 的 1 条未知原始标签，保留原行和上下文，评分分母为 646。MELD 的 Train 和 Validation 所有缓存标签与 Canonical 标注逐话语相符，分别为 9,989 和 1,109 条监督。A/B 在各自两个数据集使用一致的标签策略。

六个对齐分片已读回校验，Test 分片均无目标字段。官方 pickle 含多个角色，共用容器的整体校验和反序列化用于恢复特征与身份，标签值的逐话语查询限于 Train/Validation。Test 目标读取由最终 checkpoint 选择锁显式授权。以无效锁和不存在的档案路径测试过，入口在接触档案前拒绝读取。

## 本地执行与校验摘要

运行根目录为 `features_reconstructed_v2/hybrid_text_20261204/`。Stage 1 文本及收据来自 `biggpu:~/lyx_cosmic_official_20261204/text_stage1/full/`，原验证总收据也已同步和重哈希。调用项目的单卡实验环境：

```bash
/data2/yb/conda_envs/cmerc-xp-repro/bin/python -B -m hybrid_feature_reproduction.data \
  --publish-manifest hybrid_feature_reproduction/HYBRID_FEATURE_MANIFEST.json
```

文件 `HYBRID_FEATURE_MANIFEST.json` 拥有原发布档案、LYX 文本模型和分片、构建代码以及六个本地对齐分片的 SHA-256。登记清单 SHA-256 为 `aa1c64cd27ecbf1b9a7ddd1cfdc9486e1bb7181197fff7f1f9ea0e8a5357bf9c`。
