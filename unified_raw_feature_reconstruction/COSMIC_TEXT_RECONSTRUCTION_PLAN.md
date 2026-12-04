# IEMOCAP 与 MELD 的 COSMIC 文本重建方案

最终文本链以固定版本 **COSMIC 的 Fairseq 训练入口和四层 BOS 提取逻辑** 为主。两库分别从 Meta 的 RoBERTa-Large 基础权重拟合。新任务权重由 Canonical Train 训练、Canonical Validation Accuracy 选出，保存为各自的 `checkpoint_best.pt`。已有 LYX V2 文本模型用于前置验收和历史比较。COSMIC 原作者的两套任务权重仍缺经核验的发布件。本轮只核查资产、命令解析、划分和已存在的二进制数据。 [COSMIC 官方说明](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/README.md) · [COSMIC 论文 §3.2](https://aclanthology.org/2020.findings-emnlp.224.pdf#page=3) · [历史缺失资产审计](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md)

## 资产和可运行性

本机 COSMIC 仓库为 `6128ca20e9c736605cce7e99d5d95db0356c35f5`。在已存在的隔离环境（Python 3.10.13、PyTorch 1.13.1+cu117、Fairseq 0.12.2、Hydra 1.0.7、OmegaConf 2.0.6）下，两套原始训练参数经 Fairseq parser 解析通过。`train.py --help`、`fairseq_cli.preprocess --help` 和 `multiprocessing_bpe_encoder --help` 均返回 0，四个原始 Bash 脚本均通过 `bash -n`。这次核验未运行拟合、权重推理或全量生成。历史生产 Fairseq 的准确版本仍未知。 [COSMIC 固定源码](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction) · [Fairseq 0.12.2 发布](https://pypi.org/project/fairseq/0.12.2/) · [现有隔离环境构建](../extractor_reconstruction/text/bootstrap_env.sh)

| 资产 | 实读证据和最终用途 |
|---|---|
| Meta `roberta.large.tar.gz` 与解包 `model.pt` | 官方端点本轮 HEAD 返回 200、655,283,069 字节。已读取本地两文件 SHA-256，保留同一份基座分别初始化两个数据集。 [官方下载](https://dl.fbaipublicfiles.com/fairseq/models/roberta.large.tar.gz) |
| `encoder.json`、`vocab.bpe`、`dict.txt` | 固定 COSMIC 源与本地发布副本一致。训练与冻结推理使用明确的本地文件路径，避免 Fairseq 默认缓存或重新下载造成漂移。 [发布目录](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction) |
| `roberta_init_iemocap.py`、`roberta_init_meld.py` | 可作为数据格式参考。原脚本读取历史 pickle 并会同时写 Test 标签。正式流程只对签名 Train／Validation 输入做 keyed 导出，沿用上游六类、七类任务格式。 [IEMOCAP 原文件](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_init_iemocap.py) · [MELD 原文件](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_init_meld.py) |
| `roberta_preprocess_iemocap.sh`、`roberta_preprocess_meld.sh` | 原脚本遍历 Train、Valid、Test 生成 BPE，再只 binarize Train／Valid。前者还在线下载资源。正式运行保留原 BPE 模块和 `fairseq-preprocess`，用小包装把预处理限制到 Train／Valid，并使用已校验的本地资源。 [IEMOCAP 原文件](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_preprocess_iemocap.sh) · [MELD 原文件](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_preprocess_meld.sh) |
| 两套 `roberta_train_*.sh` 和 `train.py` | `train.py` 是官方转发 Fairseq CLI 的入口，可在隔离环境直接调用。两个 shell 需要先准备数据与运行目录，参数化硬编码的设备、路径和更新数。其余核心参数和训练流程沿用原文件，不以 LYX 历史微调包装替代。 [IEMOCAP 训练](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_iemocap.sh) · [MELD 训练](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_meld.sh) |
| 两套 `roberta_feature_extract_*.py` | 已取得原源码。按原目录运行需两套任务权重和相应字典。原入口把标签写进结果 pickle，并固定覆盖输出文件。统一链保留其四层提取核心，改为 keyed、无标签的输入与新目录输出。 [IEMOCAP 原文件](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_iemocap.py) · [MELD 原文件](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_meld.py) |
| 原作者 `checkpoints/{iemocap,meld}/checkpoint_best.pt` | 固定源码树与已审计公开归档均没有可确认的两套原任务权重。COSMIC 和 CMERC 发布的同名四层特征字节一致，CMERC 下游权重也属于其他模型。计划产出的是本项目通过 COSMIC 方法新拟合的两套任务权重。 [发布缓存来源审计](../audits/cmerc_feature_extractor_20261129/TEXT_EXTRACTOR_AUDIT.md) |
| 本地 V2 两套紧凑 `model.pt` | 已重新哈希并与发布收据相符。分别来自 LYX 先前用 Fairseq CLI 拟合后选择的第 26 轮与第 3 轮。用于已知输出对照，可继续复现 V2，最终路线优先实际运行 COSMIC 上游入口。 [V2 文本复核](../extractor_reconstruction_v2/TEXT_PIPELINE_REVIEW.md) |

| 实读资产 | SHA-256 |
|---|---|
| Meta 基座归档 | `df81bda888a7ecaad29daec091e4c2bc034a21af558a5c341a96c8d2b04c7235` |
| Meta 基座 `model.pt` | `cd20a511b2f1ad1efc68b6e0d47c7a9bd611becf26b24f04f3378848e3c03801` |
| COSMIC `encoder.json` | `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783` |
| COSMIC `vocab.bpe` | `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5` |
| COSMIC `dict.txt` | `2c31c5b236661067fe8626775eb995ef5fe808ac87d2ad4a6ddbef68550f5cc6` |
| IEMOCAP / MELD V2 紧凑权重 | `dbaaed147376439ae4e60ee4c93c0ee4567f00dc9a68b98df61e9681a58fe8bf` / `3b71c63d0e15e40d2fc4b813958928868d50e1201e802fc8d98a4d810db83349` |
| IEMOCAP / MELD 原训练 shell | `6f818931875b96904aea9822d58123ed99411cceb0ee5eadaf8a3e7d96ac74bc` / `a0224f410d31365a85be59ef672aee7b4486b1a28dd19d9904faa407db40a6dc` |
| 原 `train.py` / BPE 编码器 | `4d394f3c0b873cb5fdd920d4e43837abc8a8179f699d484c914c8544d570a655` / `f5ab4e88436726981f191a45a5b862ea05ec8788efa3050cf3680189f338059d` |
| IEMOCAP / MELD 初始化 Python | `06b576af65c97a08eddfaedf828b44d91570bb3e754204056c401c2931f8ce1b` / `f05a4e0e156c730a0a495d80590fa9f65aa620e86bb98036ac4206d4efe14cfd` |
| IEMOCAP / MELD 原预处理 shell | `c59402f0282665da34793dfca41cc24e4908fea1b3eede7bf27549eebe5021f7` / `df5cadbf97dfb9447413f7f92038a2530c80d6bc9fe5bdaf862d369b3717c673` |
| IEMOCAP / MELD 原提取 Python | `f995e79b32182416330903056354a9a73ece111cd2c88c285800abda33d08481` / `733e109e72ed22b7ca34a8ca488b30229c8e17d6c3f95b3828646f2469f5f5d4` |

## Canonical 和 binarized 对齐

实读固定 COSMIC 的 `iemocap/iemocap.pkl` 与 `meld/meld.pkl`，其 Train、Valid、Test 的对话清单与 Canonical 各角色**成员及顺序均完全一致**，六份话语数也一致。其源文件 SHA-256 为 `85f15be1fbd8678e0dd443a11ac609615f0e990cc0ca1551fdf86f98b9e6067f`（IEMOCAP）和 `3713dab8c0b1d3ae4bb40251599fc6aff687cad1c2468e2f4b50554705a260f8`（MELD）。实际 Canonical 清单 SHA-256 为 `f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2`。本轮仅用源包 Test 角色 ID 与话语计数做结构核验，未查询其 Test 监督。固定源码树中没有原作者 `*-bin` 目录、`.bin/.idx` 或任务 `checkpoint_best.pt`。 [固定划分](../canonical_split/CANONICAL_SPLIT_PROTOCOL.md) · [COSMIC 数据源目录](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction)

| 数据集 | Train 对话／话语／有监督话语 | Validation 对话／话语／有监督话语 | Test 对话／话语 |
|---|---:|---:|---:|
| IEMOCAP | 108／5,163／5,112 | 12／647／646 | 31／1,623 |
| MELD | 1,038／9,989／9,989 | 114／1,109／1,109 | 280／2,610 |

以签名 Train／Validation 原始清单的 `source_utterance_index` 做逐话语 join 已核实：

- 两库所有已知情绪标签与 COSMIC 一致。IEMOCAP 原始 Train 51 条、Validation 1 条 `xxx` 在 COSMIC 监督缓存中为类 0，即 `hap`。冻结的原始标签政策排除这 52 条的监督，推理保留其话语和键。MELD 已知标签完整。 [IEMOCAP 官方数据对齐审计](../official_iemocap_reproduction/OFFICIAL_THREE_MODALITY_FEATURE_AUDIT.md)
- IEMOCAP 5,163／647 条原文与 COSMIC 逐字相同。MELD 固定发布 CSV 的原文与历史缓存逐字匹配 7,295／800 条，经同样换行处理及 ASCII ignore 后匹配 9,986／1,108 条。剩余 4 条继续使用固定原始 CSV，保留差异记录。读入的 Train／Validation 原始清单 SHA-256 为 `6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09`。已签名原始清单相对历史缓存的对话内位置变化为 IEMOCAP 176／28 条和 MELD 87／8 条。顺序字段的差异要通过 ID 追溯，不能按同一下标拼接。 [既有原文差异清单](../audits/cmerc_feature_extractor_20261129/TEXT_EXTRACTOR_AUDIT.md#canonical-train--validation-原文对齐) · [MELD 原始 CSV 固定版本](https://github.com/declare-lab/MELD/tree/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD)
- 实读旧 LYX 正式 `prepared_root/<dataset>/formal/data-bin` 的 mmap 记录，输入和标签计数与上表有监督列逐项相等，Train／Valid 全部准备文件与原收据哈希一致。这些二进制属于 LYX 历史准备件。新方案使用带行序号与原始键的 sidecar，预处理后可追溯每条 `.idx` 到原始行，并冻结分类头索引与原情绪 ID 的映射。Fairseq 标签词典按符号顺序编码，分类头索引不能直接解释为 Canonical 整数标签。 [现有 LYX 预处理和训练实现](../extractor_reconstruction/text/run.py)

## 正式执行路线

1. **导出监督 rows。** 在独立新工作目录以 Canonical 清单、原始文本来源和唯一 `(dataset, dialogue_id, utterance_id)` 的交集构建 Train／Valid。导出有监督的 `train.input0`、`train.label`、`valid.input0`、`valid.label` 及独立行索引和输入 SHA-256。键、行数、互斥角色、来源文本版本和标签词典均需复核。严禁给训练目录或选模逻辑提供 Test 标签。
2. **用上游 Fairseq 做预处理。** 行内 CR/LF 折成空格，按冻结规则处理两端空白。IEMOCAP 保留 Unicode，MELD 延续 COSMIC 的 ASCII ignore。沿用原 `multiprocessing_bpe_encoder` 的 `--keep-empty` 和原 `fairseq-preprocess --only-source`，输入以固定 `dict.txt` 写 `{iemocap,meld}-bin/input0`，监督写相应的 `label` 子目录。输入及两库标签词典、`.bin/.idx`、词表都要哈希。词典从 Train 构建，Valid 不更新词汇表。
3. **运行上游训练核心。** 从固定工作区调用 `roberta_train_iemocap.sh` 或 `roberta_train_meld.sh` 的最小兼容副本及原 `train.py`。只显式适配基座、data-bin、独立保存路径、可用 GPU、实际 batch 迭代数、日志和已锁定 Seed。用生成的 Fairseq 迭代器核验实际更新次数及恢复条件，再冻结多项式调度和 warmup。历史本地单卡数据的 4,800／288 和 9,390／563 可用于核对，不作新流程的默认实测结论。
4. **冻结每库最佳模型。** 使用 30 epoch 和 Validation Accuracy 的上游目标，保存所选 `checkpoint_best.pt`、有效训练参数、逐轮日志、最佳轮次、输入/字典/环境/源码/补丁 SHA-256，以及用于重复推理的固定资产。如需紧凑推理包，验证与完整最佳权重的四层输出一致并保留映射。由封存清单绑定最后上线的 checkpoint 与推理入口。下一阶段先用 Train／Validation 小批完成 tokenizer、加载、后向及四层前向重复性验收，再安排后续完整执行。

| 参数 | IEMOCAP | MELD |
|---|---:|---:|
| 模型及分类头 | RoBERTa-Large／6 类 | RoBERTa-Large／7 类 |
| 原脚本上限与最佳指标 | 30 epoch／Validation Accuracy | 30 epoch／Validation Accuracy |
| 原 LR／dropout | 1e-6／0.2 | 1e-5／0.1 |
| 原写死更新数／warmup | 4,840／290 | 9,364／562 |
| 两库共同的原训练参数 | 8 句微批、累积 4、5,000 tokens、512 位置、注意力 dropout 0.1、Adam `(0.9,0.98)`、epsilon 1e-6、weight decay 0.1、多项式衰减 | 同左 |

参数依据是两套 COSMIC 原 shell，论文给出任务微调、24 层、宽度 1024 与最后四层首 token 的方法。实际训练更新次数、显式 Seed、单卡配置、环境镜像、输入换行处理、MELD 原始文本版本及推理精度属于 LYX 要冻结的运行选择。 [论文 §3.2](https://aclanthology.org/2020.findings-emnlp.224.pdf#page=3) · [IEMOCAP 原训练参数](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_iemocap.sh) · [MELD 原训练参数](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_train_meld.sh)

## 统一推理

每条话语独立分词，按固定排布组成批次。加载同一库专属、已封存的任务最佳权重和词表，调用 `RobertaModel.from_pretrained(..., checkpoint_file='checkpoint_best.pt', data_name_or_path=...)`。显式固定 GPT-2 BPE 两个文件的本地路径，执行 `eval()` 与推理模式。用 `roberta.encode` 编码 BOS 0、EOS 2，`collate_tokens(..., pad_idx=1)`。项目统一限制 512 位置并保留结束 EOS，记下超长截断；官方提取脚本自身无显式截断。调用 `extract_features(..., return_all_hiddens=True)`，按 `[-1,-2,-3,-4]` 依次读取每层 `[:,0,:]`，输出 `float32 [N,4,1024]`。每层只保存 BOS 向量，归一化与四层平均由下游配置执行。CMERC 论文描述 LayerNorm，公开脚本选择 BN。 [IEMOCAP 上游 BOS 提取](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_iemocap.py) · [MELD 上游 BOS 提取](https://github.com/declare-lab/conv-emotion/blob/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction/roberta_feature_extract_meld.py) · [CMERC 文本输入处理](../extractor_reconstruction_v2/TEXT_PIPELINE_REVIEW.md)

Clean 与 Corrupted 由同一入口接收不同版本的原文，共享数据集模型及参数、文本规则、BPE 文件、字典、截断和空文本处理、设备及精度、批次分配和话语键。稳定保存 `utterance_index`、`valid`、`missing_reason`、原始与实际输入版本 SHA-256。空字符串有可追溯原文时按统一规则保留 BOS/EOS，缺失源字段用共同的无效策略记录，禁止悄悄丢行。冻结后检查相同输入重复输出一致、空与超长边界可追溯、两种输入路径使用完全相同的资产清单。Test 特征只能在冻结后由无标签入口生成。在独立的 Train／Validation 参考对比中，可按键逐层报告形状、MAE、RMSE、余弦及缺失标记，官方四层缓存只用于这类审计。当前未生成统一路线的新文本权重或干净特征。 [V2 四层重复性收据](../extractor_reconstruction_v2/full_generation/text/TEXT_FORWARD_VERIFICATION.json)
