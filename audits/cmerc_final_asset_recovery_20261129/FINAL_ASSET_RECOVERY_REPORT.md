# CMERC 三模态缺失资产定向恢复报告

日期 2026-11-29。本轮只复查原始任务 RoBERTa 权重、OpenSMILE 实际生产配置和 MELD 选择器，以及 DenseFace 权重和话语级处理。上一轮已核验的特征包、Meta 基础 RoBERTa 权重和 MELD 1611→300 冻结后半链继续引用原证据。 [上一轮来源审计](../cmerc_feature_extractor_20261129/FEATURE_EXTRACTOR_SOURCE_AUDIT.md) · [上一轮音频重建](../cmerc_feature_extractor_20261129/CLEAN_FEATURE_RECONSTRUCTION_REPORT.md)

## 最终结果

| 数据集 / 模态 | 可直接下载的原提取器 | 原始权重 | 原始预处理或参数 | 原始干净特征 | 公开替代与 CMERC |
| --- | --- | --- | --- | --- | --- |
| IEMOCAP / 文本 | COSMIC 脚本可下载，原任务提取器缺权重 | 未找到可绑定的 IEMOCAP `checkpoint_best.pt` | 公开脚本和 tokenizer 资产可取，具体运行环境与权重绑定未恢复 | 整链无法复现 | 新 RoBERTa-Large 或核实过的新任务模型，需重训 |
| MELD / 文本 | COSMIC 脚本可下载，原任务提取器缺权重 | 未找到可绑定的 MELD `checkpoint_best.pt` | 脚本中的 ASCII 策略可查，精确文本版本、运行环境与权重绑定未恢复 | 整链无法复现 | 新 MELD 文本链，需重训 |
| IEMOCAP / 音频 | OpenSMILE 与公开 IS10 配方可下载，原生产配方不可定位 | IS10 是声学统计，适用项是可执行版本和参数 | 未确认原版本、递归配置、字段顺序、切段及标准化 | WAV→1582 无法复现 | 公共 IS10 实现或 wav2vec2-base，作为替代需重训 |
| MELD / 音频 | OpenSMILE 与已有后半链可取得，完整原提取器仍缺前端 | 原冻结 BiGRU 权重已找回。6373→1611 的拟合参数未找到 | 原 WAV 处理、选择器类型、字段顺序、拟合参数和归一化仍缺 | WAV→1611→300 无法复现。已有 1611→300 的容差证据 | wav2vec2-base 或新的 ComParE 选择方案，需重训 |
| IEMOCAP / 视觉 | 部分 DenseFace 源码可下载，生产权重及话语链未定位 | 未找到可绑定的 FER+ DenseNet-BC 100/12 权重 | 原人脸定位、裁剪、帧顺序、话语池化和缺失策略未恢复 | 原始 AVI→342 无法复现 | HSEmotion 等公开 FER 模型，需重训 |
| MELD / 视觉 | 部分 DenseFace 源码可下载，生产权重及话语链未定位 | 未找到可绑定的 FER+ DenseNet-BC 100/12 权重 | 原多说话人人脸归属、帧处理、池化和缺失策略未恢复 | 原始 MP4→342 无法复现 | HSEmotion 或 FER+ ONNX 作为新特征，需重训 |

本轮没有新增通过产物身份验证的原始缺失资产。已有的 CMERC 预提取特征可继续用于固定特征基准。使用同宽度或相同任务的公开替代时，按新特征空间建立 baseline。 [候选下载地址与 SHA-256](RECOVERED_ASSETS.csv) · [替代方案](ALTERNATIVE_EXTRACTOR_OPTIONS.md) · [启动条件](FINAL_PIPELINE_DECISION.md)

## 搜索口径

固定上游发布、可访问历史及与作者有关的镜像优先。核对 GitHub 历史、发行和问题讨论、作者发布的 Drive/Dropbox 入口、Hugging Face 及相关论文附件。已有包仅沿用校验记录或查公开目录、响应头。SHA-256 以实际字节计算，采用发布方报告的 LFS 摘要时另作标注。目标缺失或只查到目录时保留空摘要，目录响应与目标文件身份分别记录。

## 文本 RoBERTa-Large

两套 COSMIC 原始 task checkpoint_best.pt 均未恢复。公开源码、预处理模板和 tokenizer 可下载。实际历史 Fairseq 版本、task checkpoint 与产出特征的可复验证据仍缺，原始干净特征无法复现。

官方 Git 历史检索覆盖 5 个公开分支、297 个可达提交，其中 6 个修改过 COSMIC 路径。COSMIC 历史变更路径共 132 条，无任务权重。历史六个树和其余分支树的 GitHub API 响应均未截断，未发现 checkpoint/权重路径。GitHub Tags、Releases 均为空。 [COSMIC 提交记录](https://github.com/declare-lab/conv-emotion/commits/master/COSMIC/)

作者 Devamanyu Hazarika 与 Soujanya Poria 同名 GitHub fork 的默认分支不含 COSMIC。DeCLaRe Lab 资源页指向 conv-emotion，COSMIC 论文页未找到附加权重。 [DeCLaRe Lab 资源](https://declare-lab.github.io/) · [COSMIC 论文页](https://aclanthology.org/2020.findings-emnlp.224/)

GitHub 官方 issue 定向关键词查询零结果，Discussion #54 的生成特征提问仍无回复。全站代码搜索 API 403，因此用可达 Git 历史、官方树和常规搜索交叉核查，无法据此排除私有或已离线文件。 [公开提取讨论](https://github.com/declare-lab/conv-emotion/discussions/54)

检查 COSMIC 起始提交和 2020-10-07 两版 README 的历史发布地址，所见是 Fairseq 基础权重及两个已知的 Drive 入口。本轮通过 HTTP Range 核对 COMET atomic.zip 的中央目录，四条记录均属于 COMET。erc-training.zip 和 CMERC Dropbox 均沿用前轮归档结论，未重复下载特征包。

Hugging Face 定向检索 COSMIC、conv-emotion、roberta-iemocap、roberta-meld 及 declare-lab、作者公开账号。排除航天 CosmicRoBERTa、768 维 IEMOCAP 四类模型和无法归属的 Keras MELD 模型。公开 EmoBERTa 同架构备选的权重端点已核实，hearthoya 模型的 LFS 对象与其一样。 [EmoBERTa 模型卡](https://huggingface.co/tae898/emoberta-large)

[COSMIC 固定源码](https://github.com/declare-lab/conv-emotion/tree/6128ca20e9c736605cce7e99d5d95db0356c35f5/COSMIC/feature-extraction) · [同样特征的公开问题](https://github.com/declare-lab/conv-emotion/discussions/54) · [论文与附件入口](https://aclanthology.org/2020.findings-emnlp.224/)

## 音频 IS10 与 MELD 选择器

IEMOCAP 的 1582 维原输入可追溯至 IS10 家族。核对 MMGCN master 仍为 85732d984f70c1c84dd47c81aa97f1271397b899，公开目录 25 项，只有预提取 pickle 与下游代码，无提取配置和 release。Issue #11 的两条评论依旧是使用者追问。MM-DFN 作者在 #8 明确说明该项目特征来自 MMGCN，并称其原提取代码未开源。原二进制/版本、递归配置、实际字段顺序、PCM 切段与重采样和外部标准化参数均未获得。原 OpenSMILE 的手工特征无需学习权重，版本和处理记录是缺失项。

MELD master 仍为 e8cedf27b5d2877e198332c957127e16eb214afe，分支仅 master 和 add-license-1，无 tags/release。MELD #4 作者留言称 PCA，官方 README/ACL 文献称 L2/SVM，#11 只询问配置和索引，#12 作者只推荐通用 scikit 与 on-the-shelf openSMILE。未取得选择索引、PCA 矩阵、scaler、原 6373 输入字段及完整参数，无法在证据上选择其中一种描述作为实际生产方法。

本轮新增恢复线索来自 MELD 固定提交的 data/pickles/download-features.txt。其 bit.ly/MELD-features 当前 301 到作者旧 Google Drive 文件夹。匿名嵌入列表 HTTP 200 只列 audio_emotion.pkl、text_emotion.pkl，无 selector 或 OpenSMILE 配置。只读取目录列表，未重新下载缓存。 [原发布指针](https://github.com/declare-lab/MELD/blob/e8cedf27b5d2877e198332c957127e16eb214afe/data/pickles/download-features.txt)

MELD 的作者项目页仍指向 UMich 或 Hugging Face。declare-lab/MELD 官方 HF 目录只列两份既有归档及说明文件，Features.Models 的 LFS SHA-256 仍为历史已核的 59131c6904ab1272912c6ebec7873524e6f90bce842b333bc27f02411718b2c3。UMich/HF 归档及已知 CMERC Dropbox、COSMIC Drive 链接均做 HEAD 检查，未重新传输整包。Hugging Face 模型/数据集关键词 MELD opensmile、MELD selector、IEMOCAP IS10 仅返回第三方 25 维 MELD 派生数据/模型或空结果。

GitHub 精确文件名命中第三方 FarzanKargozari，仅读取已选 1611 维缓存。6373 关键词命中 peymanbateni 项目，在固定提交 dataset.py:434–459 自行拟合 StandardScaler 和 400 维 PCA，明确排除为原 6373→1611 选择器。关联作者公开 multimodal-deep-learning 的 bc-LSTM README 和训练 ARFF 指向 MOSI，而非目标 MELD/IEMOCAP 生产记录。GitHub 索引进行有界查询，其中一个组织限定词受到速率限制，结论依固定提交、公共目录与直读候选支持。

替代资源本轮只静态下载/查验配置或源码。openSMILE v3.0.2 的标准 IS10 和 compat 有不同的历史数值语义，两者的相同输出宽度不能用来确定 CMERC 字段顺序和生产参数。未执行声学提取、训练或下游实验。

[MMGCN 提取询问](https://github.com/hujingwen6666/MMGCN/issues/11) · [MM-DFN 作者说明](https://github.com/zerohd4869/MM-DFN/issues/8#issuecomment-2184076715) · [MELD 选择器讨论](https://github.com/declare-lab/MELD/issues/4) · [MELD 作者旧发布目录](https://drive.google.com/drive/folders/1y4nj9rBMHyEvfLNMcpoKsXm9cGdAcZpy)

## 视觉 FER+ DenseFace 及 342 维管线

MMIN main（2 个提交）与 master（9 个提交）、MMGCN master（1 个提交）、MEmoBert 的 code/denseface、preprocess/MELD 与 preprocess/iemocap 路径、MDI-M3ED 的 extract_fts 路径合计核对 69 个不重复提交的变更清单。疑似序列化资产只出现 MMGCN 已知的两份特征 pickle。MMIN、MMGCN、MEmoBert Releases 与 Tags API 均无记录。固定版本还检查了 JinmingZhao/MEmoConv、mmdialog、CIF-MMIN 和 MEIJU2025-baseline 的树。 [MMIN 历史](https://github.com/AIM3-RUC/MMIN/commits/master/) · [MMGCN 历史](https://github.com/hujingwen6666/MMGCN/commits/master/) · [MEmoBert 历史](https://github.com/AIM3-RUC/MEmoBert/commits/main/) · [MDI-M3ED](https://github.com/AIM3-RUC/MDI-M3ED)

MMGCN #9 和 MMIN #13 的原权重及提取代码请求均无评论，MMGCN #11 只有两条非维护者跟进。作者公开 ACL 项目页未定位额外 checkpoint 附件。 [MMGCN #9](https://github.com/hujingwen6666/MMGCN/issues/9) · [MMGCN #11](https://github.com/hujingwen6666/MMGCN/issues/11) · [MMIN #13](https://github.com/AIM3-RUC/MMIN/issues/13) · [MMGCN 论文页](https://aclanthology.org/2021.acl-long.440/) · [MMIN 论文页](https://aclanthology.org/2021.acl-long.203/)

作者链接的 Google Drive IEMOCAP_features.zip 只读末尾 128 KiB，解析 82 个中央目录项并排除已知权重容器。MMIN 的 Baidu 条目为 README 标注的 IEMOCAP/MSP-IMPROV 数据源，网页需要提取码，未借此推断内容。CMERC 官方 Dropbox 已核验为预提取特征包，本轮未重复下载。 [MMIN 作者发布说明](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/README.md) · [Drive](https://drive.google.com/file/d/1X5wjY-eMnLPV2qkFaaRi9ZPkrMcCAv7Q/view) · [CMERC Dropbox 来源](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23)

公开 GitHub 代码检索找到 IF-MMIN、CIF-MMIN、RedCore、MCE 四份实现，固定提交的 denseface_extractor.py 全文件 SHA 与 MMIN 相同。MEIJU2025 修改了外围代码，默认权重路径仍为同一作者本机 epoch-200。MDI-M3ED/MEmoConv 作者代码找到了不同语料的逐帧 342 维、轨迹筛选及话语平均/补零候选，仍无证据证明原 MELD/IEMOCAP 特征沿用这套规则。 [CIF-MMIN](https://github.com/ZhuoYulang/CIF-MMIN/blob/91f426fc0ae28949ef8dad868264a42c45bb3938/preprocess/tools/denseface_extractor.py) · [MEIJU2025](https://github.com/AI-S2-Lab/MEIJU2025-baseline/blob/352812f2313071e9101bf506c99d1cd0a2927e63/feature_extraction/tools/denseface_extractor.py) · [MDI-M3ED 聚合](https://github.com/AIM3-RUC/MDI-M3ED/blob/1dbffcbe3f5dd7eae624eb96ee1f7b6e8156419f/extract_fts/extract_visual_ft.py#L355-L427)

Hugging Face 按 DenseFace、DenseNet-BC100、FERPlus、MMGCN、MMIN 和 MEmoBert 反查。唯一 DenseFace 同名模型无模型卡，约 7.89 GB，有限头部包含扩散模型参数命名。没有候选凭此绑定原权重。 [同名候选的发布元数据](https://huggingface.co/api/models/josephnguyencse/dense-face?blobs=true)

[MMGCN 权重询问](https://github.com/hujingwen6666/MMGCN/issues/9) · [MMIN 权重询问](https://github.com/AIM3-RUC/MMIN/issues/13) · [MMIN 固定源码](https://github.com/AIM3-RUC/MMIN/blob/69a45fedff66fa0da74205ad425440c1ee8f6d1f/preprocess/tools/denseface_extractor.py)

## 候选身份与搜索结束

清单共 38 条，包含候选资产及用于排除候选的线索。`same_architecture_reference` 表示相同架构或声学配方家族的其他实现。`different_architecture_alternative` 用于可另建管线的其他模型。`reference_only` 表示代码、目录或论文线索。`missing` 表示目标资产当前无可确认下载文件。SHA-256 是否覆盖权重全文件、代码、归档目录字节还是发布方 LFS 元数据，由每条的 `hash_scope` 指定。

证据范围限于上述公开渠道及直接关联项目。新线索未提供能与原生产向量绑定的完整资产。当前停止扩展搜索，保留找回原资产或另立替代管线的启动条件。本轮仅查证和记录文件，没有训练、重新提取或生成干扰输入。
