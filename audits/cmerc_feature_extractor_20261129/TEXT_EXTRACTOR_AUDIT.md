# 文本提取器来源审计

**IEMOCAP、MELD 的文本 Clean Reconstruction 均为 `NOT_RUN_MISSING_ORIGINAL_ENCODER`。** 已定位 COSMIC 的 RoBERTa-Large 原始提取程序和它要求的两套任务权重路径。官方预提取特征可获取，但两个数据集各自的原始 `checkpoint_best.pt` 与生产环境目前均未找到可核实版本。无重提取样本，逐话语数值指标为 NA。

## 论文、源码与特征的对应关系

| 证据 | 可确认的内容 |
| --- | --- |
| CMERC 论文 §3.2，第 3 页 | 引 Ghosal 等 [9]，使用 RoBERTa 最后四层并叙述 Layer Normalization 和平均操作。文中未列实际任务权重、字典或 Fairseq 版本。 |
| M³Net 论文 §4.2，第 6 页 | 文本采用先按情绪分类微调的 RoBERTa-Large，最后四层归一化后平均，模型文本宽度 1024。 |
| COSMIC 论文 §3.2，第 3 页 | 以话语情绪分类微调 RoBERTa-Large，24 层、16 个注意力头、宽度 1024。使用首个特殊 token 最后四层的表示。 |
| COSMIC 提取脚本 | 两数据集分别加载任务 `checkpoint_best.pt`。每个话语在每层取 token index 0，依次保存四路 NumPy 向量。 |
| CMERC 发布实现 | IEMOCAP、MELD 从独立的 RoBERTa pickle 读取四路特征，分别位于零基槽 2–5、3–6。主模型处理这四路输入，README 默认示例为 BN 后平均。 |

来源见 [CMERC 论文](https://doi.org/10.1145/3664647.3681515) · [M³Net 论文](https://openaccess.thecvf.com/content/CVPR2023/papers/Chen_Multivariate_Multi-Frequency_and_Multimodal_Rethinking_Graph_Neural_Networks_for_Emotion_CVPR_2023_paper.pdf#page=6) · [COSMIC 论文](https://aclanthology.org/2020.findings-emnlp.224.pdf#page=3) · [CMERC 数据加载](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L7-L50) · [MELD 数据加载](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/dataloader.py#L59-L100)。

### 权重与分词

- 基础初始化是 Facebook AI（现 Meta）的 Fairseq `roberta.large/model.pt`。官方归档可访问，本轮 HEAD 返回 HTTP 200，报告长度 655,283,069 字节。COSMIC 在 IEMOCAP 和 MELD 上各有一套 `sentence_prediction` 微调脚本，分别为六类和七类，训练脚本设最多 30 轮并按准确率选最佳。其提取脚本各自从 `checkpoints/iemocap/` 或 `checkpoints/meld/` 加载 `checkpoint_best.pt`，`data_name_or_path` 为各自的 `*-bin`，随后调用 `eval()`。基础包权重和两套任务微调权重的身份不同。 [Fairseq 基础归档](https://dl.fbaipublicfiles.com/fairseq/models/roberta.large.tar.gz) · [IEMOCAP 微调源码](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_iemocap.sh#L7-L32) · [MELD 微调源码](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_meld.sh#L7-L32)
- 参考预处理是 GPT-2 byte-level BPE（`encoder.json`、`vocab.bpe`）和 Fairseq `dict.txt`。微调入口指定首 token 0、分隔 token 2、`max_positions=512` 和 `shorten_method=truncate`。提取入口调用 `roberta.encode` 和 `collate_tokens(..., pad_idx=1)`。历史运行实际加载的 BPE/字典哈希、Fairseq/依赖版本和超长输入处理无确认记录。当前可见提取源码没有显式截断，训练截断参数不能直接当作生产提取行为。 [IEMOCAP 预处理源码](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_preprocess_iemocap.sh#L1-L31) · [MELD 预处理源码](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_preprocess_meld.sh#L1-L24)
- 参考 IEMOCAP 将存档话语字符串直接传给 tokenizer。参考 MELD 先以 ASCII 的 `errors='ignore'` 移除非 ASCII 字符。每个话语独立分词。同一 Dialogue 的话语只是一起 padding 成批，没有拼为长上下文。两个脚本都取 `feat[-1]`、`feat[-2]`、`feat[-3]`、`feat[-4]` 中的 `[:, 0, :]`，即 COSMIC 论文所称的 CLS 表示在 Fairseq RoBERTa 上的首个 BOS 位置。每路为 1024 维。 [IEMOCAP 提取源码](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_iemocap.py#L6-L29) · [MELD 提取源码](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_meld.py#L6-L30)

### 归一化及模型接口

COSMIC 提取脚本将四层 BOS 数组逐层保存。提取脚本未在写入前应用额外的 LayerNorm、BatchNorm 或四层平均。CMERC 与 M³Net 载入四路特征后，在各自下游 forward 中设有 LN、BN 和 LN2 分支，再沿四路求均值。CMERC 的论文描述使用 LN，公开 README 的两数据集运行命令指定 `--norm BN`。应以具体 checkpoint 的下游配置运行模型，并在下游归一化之前逐层比较原始四路特征。 [CMERC 归一化定义](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model_cm.py#L565-L574) · [forward 归一化与平均](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/model_cm.py#L720-L744) · [公开运行配置](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L85-L105)

存储接口每话语是四个 1024 维向量。单个 Dialogue 的每路表示为 `[N, 1024]`，四路可按层堆叠为 `[N, 4, 1024]`；已归档实际特征统计记录这四路都是 `float32`。CMERC 构造 batch 时逐路保留，转为 FloatTensor 后用四路输入。基础包另存较早的文本表示，但此运行链的 RoBERTa 文本输入取上述四路。 [M³Net 预提取数据说明](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/README.md#L13-L27) · [M³Net 原始 loader](https://github.com/feiyuchen7/M3NET/blob/4d0fa88cd4f92c72b053527e877763f54e29ccb2/dataloader.py#L7-L67) · [本地特征统计](../../experiments/xp04_calidist_behavioral_confidence_calibration/data_provenance_audit/20261110T055604Z/modality_feature_statistics.csv)

## 预提取特征及 checkpoint 可得性

| 资源 | 本轮核验与可用性 |
| --- | --- |
| CMERC 官方 Dropbox `ERC_features.zip` | 本地保存的官方归档提供两套文本和两套基础模态 pickle。文本源可直接从官方特征链接获取或使用已校验归档。 |
| COSMIC 官方 Drive `erc-training.zip` | 本轮 HTTP Range 206 复核 ZIP64 中央目录，归档总字节 5,488,532,347，36 个条目中无任务 checkpoint 命名文件。两个文本成员的长度、CRC 和解压后 SHA-256 分别与 CMERC 成员相同。 |
| Meta Fairseq `roberta.large.tar.gz` | 可访问的基础预训练模型，COSMIC 将它指定为任务微调的初始化。 |
| CMERC/M³Net 评估 checkpoint | README 将它们用于下游对话情感识别，原始 RoBERTa 提取权重路径属于 COSMIC 的数据集独立训练。 |
| COSMIC 两套任务 `checkpoint_best.pt` | 固定 Git tree 未跟踪文件，公开 releases 无资产，公开仓库 issue 搜索未发现对应链接。已检查本地 LYX、复现目录、特征目录和 Hugging Face 缓存的该文件名，未定位可确认的实际原始任务权重。 |

本地另有公开预训练 RoBERTa 和后来另建的 LYX 微调权重。历史框架对齐记录里使用 Fairseq v0.9.0 的诊断仅证明那个诊断配置。权重来源、微调目标和参数由各自的记录约束，无法补齐上述两套生产权重和历史版本。 [CMERC 特征发布](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L31) · [COSMIC 特征发布](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/README.md#L9-L20) · [原始 COSMIC 特征下载](https://drive.google.com/file/d/1TQYQYCoPtdXN2rQ1mR2jisjUztmOzfZr/view) · [历史本地盘点](../../experiments/xp_caldist_behavioral_calibration/xp04_random_feature_behavior_calibration/raw_data_pilot/20261117T053929Z/provenance/local_weight_asset_audit.json) · [历史兼容性审计](../../experiments/xp_caldist_behavioral_calibration/formal_fivefold_fiveseed/20261122T172717Z_formal_paraphrase_reliability/TEXT_ENCODER_COMPATIBILITY_AUDIT.md)

本轮对两个 COSMIC 文本成员使用限定 HTTP Range，流式解 DEFLATE 后校验字节总数、ZIP CRC32 和 SHA-256。IEMOCAP 为 124,438,886 字节、CRC32 `c5e7cb82`。MELD 为 229,654,413 字节、CRC32 `6e6c53de`。两个成员的解压 SHA-256 分别与 CMERC 同名文件相等，完整摘要见下表。ZIP 尾部 131,072 字节的 SHA-256 为 `548623e44abfddfd0204fd130cb4538950d9c92fe5b6a75ee086d5456b14e97e`。归档比对仅处理原始字节，无 pickle 反序列化或标签字段访问。两个发布包提供相同的文本数据，历史训练 run、实际模型文件和环境仍需独立证据。 [官方 COSMIC 归档](https://drive.google.com/file/d/1TQYQYCoPtdXN2rQ1mR2jisjUztmOzfZr/view)

## 文件指纹

COSMIC 下表源码和 tokenizer 文件均取得固定提交的 HTTP 200 响应，SHA-256 与本地同提交副本相同。两个发布特征文件为 CMERC 原始归档中的独立文本成员。

| 文件 | SHA-256 |
| --- | --- |
| `iemocap_features_roberta.pkl` | `4bd60c581a5b7c70e217e18439f741b191605fbd6f2cf4dc1a6dcb7fcaa18f06` |
| `meld_features_roberta.pkl` | `58b2bdadc2eaec6abb40ac0cb3ffa3f31e929d636ece8197aecf1ca373a92951` |
| COSMIC `roberta_feature_extract_iemocap.py` | `f995e79b32182416330903056354a9a73ece111cd2c88c285800abda33d08481` |
| COSMIC `roberta_feature_extract_meld.py` | `733e109e72ed22b7ca34a8ca488b30229c8e17d6c3f95b3828646f2469f5f5d4` |
| COSMIC `encoder.json` | `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` |
| COSMIC `vocab.bpe` | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
| COSMIC `dict.txt` | `2c31c5b236661067fe8626775eb995ef5fe808ac87d2ad4a6ddbef68550f5cc6` |

## Canonical Train / Validation 原文对齐

| 数据集和文本来源 | Train 与归档一致 | Validation 与归档一致 |
| --- | ---: | ---: |
| IEMOCAP 原始转录 | 5,163 / 5,163 | 647 / 647 |
| MELD 官方固定提交 CSV，逐字 | 7,295 / 9,989 | 800 / 1,109 |
| MELD 官方固定提交 CSV，两侧采用 COSMIC 的 ASCII ignore | 9,986 / 9,989 | 1,108 / 1,109 |
| MELD OpenDataLab 本地 CSV 镜像，逐字 | 9,988 / 9,989 | 1,109 / 1,109 |

两份 MELD CSV 的话语 ID 均与归档对应。固定 GitHub CSV 经 ASCII 处理后的差异在 Train 473/3、761/2、761/3 和 Dev 26/8（全局 Dialogue 1065）。OpenDataLab 镜像的逐字差异在 Train 556/6。比对只确认原文身份，不构成模型特征重建。原始输入版本应在提取前确认，字符串差异不能归因于 tokenizer 或模型。 [MELD 固定元数据](https://github.com/declare-lab/MELD/tree/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD) · [原始文本对齐的历史记录](../../experiments/xp04_calidist_behavioral_confidence_calibration/data_provenance_audit/20261110T055604Z/RAW_TEXT_AUDIT.md) · [当前固定划分](../../canonical_split/CANONICAL_SPLIT_PROTOCOL.md)

## 文本重建与干扰准入

两数据集均无可追溯的原始冻结 encoder，因此未启动分词、clean 推理或与预提取特征的数值比较。发布特征可继续作为冻结下游模型 clean 输入。文本原始输入干扰需要先恢复两套任务权重、实际 Fairseq/Tokenizer 环境及原始文本处理记录。随后在 Canonical Split 的非 Test 话语上按 `(Dialogue ID, Utterance ID)` 配对，对每路 1024 维原始输出核对形状、dtype、MAE、RMSE、最大绝对误差、余弦与逐话语一致率，再判定可否进入干扰阶段。
