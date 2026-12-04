# LYX 统一原始特征重建最终决定

**采用一套原始输入配方。** 两条文本以 COSMIC 官方脚本为起点重新微调。其余四条链复用已核验的 V2 冻结资产。主配方使用 IEMOCAP C100 和 MELD 自训练 FER+ DenseNet。干净与修改后的输入按照同一配方签名和依赖关系处理。官方缓存仍用来核对来源、接口、覆盖及相近程度。 [主配方](UNIFIED_RAW_FEATURE_PIPELINE.md) · [逐链矩阵](OFFICIAL_CACHE_VS_RECONSTRUCTED_FEATURE_MATRIX.csv)

| 事项 | 决定与依据 |
|---|---|
| 官方脚本的可运行性 | COSMIC 两套 shell 及四层 BOS 实现可取，原路径依赖已有 binarized 数据和任务 checkpoint。先按 Canonical 生成 bin、绑定 Fairseq 和 tokenizer，再应用仅限兼容性及输入路径的修补。标准 openSMILE CLI 和两个配置在冻结工具包内可执行。MELD 的历史 BiGRU 推理有选后参考输入可跑，整条历史 WAV 链仍缺选择器。MMGCN 的发布工程读取已提取视觉，MMIN 提供 DenseFace 架构或推理路径但仍需要对应权重和输入处理。 |
| 可下载或可复用的权重与工具 | Meta RoBERTa-Large 基础权重、GPT-2 BPE、Fairseq 代码、openSMILE 发布工具、FER+ 的标签与登记的检测器资源可获取。官方 MELD BiGRU HDF5 已归档核验。现有 C100、FER+ DenseNet、MELD 新选择器和新 BiGRU 均有 SHA-256，可在原依赖环境复用。 |
| 仍需拟合的资产 | 两个新的 COSMIC `checkpoint_best.pt`。从 Meta 基础权重启动，分别按 Canonical Train 拟合、Validation 选最佳。两份旧 LYX 文本权重保留为历史参考；历史 COSMIC 任务权重仍未找到。当前无证据要求重复拟合另四条链。 |
| 六条链的最终接口 | IEMOCAP 为四层 1024／1582／100。MELD 为四层 1024／300／342。全部话语顺序、覆盖、`valid` 和 `missing_reason` 明示，特征为 float32。 |
| 有论文或源码依据的参数 | RoBERTa-Large、COSMIC 四层 BOS 与每个任务类别数、IEMOCAP 发布版 IS10 1582 接口、MELD ComParE 6373 与线性正则特征选择、IEMOCAP 5×5×5 的 128 通道原生 Conv3D、MELD FER+ DenseNet 及原生 342 维路径。依据和配置来自不同论文或公开工程，逐链文档列明。 |
| LYX 决定或仍待确定的参数 | Fairseq 兼容环境、小批有效更新数及其 warmup 要在实际 Canonical bin 上核对。IS10 的 PCM 与工具版本、MELD 的选列、缩放及上下文权重、C100 的裁剪时序及读出、MELD 主动说话人匹配与拒绝、两个视觉的聚合规则由已登记的重建配方确定。历史作者的时间采样、精确归一化和资产生成版本仍缺证。 |
| 何时可进入原始输入配对实验 | 两个 COSMIC 权重及四条复用链同一入口在 Train／Validation 完成验收，全部配置／代码／权重及输入摘要封存。重新生成统一干净特征，完成同空间的干净 M³Net 与 CMERC。改动输入按键映射和依赖全量校验，Test 在冻结后只做前向及最终评价。 |

## 与原发布环境的剩余差异

COSMIC 官方代码可以沿用，历史任务微调权重和原 binarized 数据不能据发布缓存倒推出。IEMOCAP IS10 在同索引有很强的数值对应，原始幅值与提取细节仍不同。MELD 的 6373→1611 历史映射缺失，历史 HDF5 仅与旧坐标配套。IEMOCAP C100 属于论文 3D-CNN 方法的 100 维重建，CMERC 发布缓存为另一个 342 维 DenseFace 空间。MELD 的 DenseNet 虽保持 FER+ 八类和原生 342 维，权重及目标脸流程来自 LYX 重建。两套数据继续采用冻结 Canonical 划分，IEMOCAP 作者实际验证名单仍未知。 [原始资产恢复](../audits/cmerc_final_asset_recovery_20261129/FINAL_ASSET_RECOVERY_REPORT.md) · [IEMOCAP 发布特征复现](../official_iemocap_reproduction/FINAL_TABLE4_REPRODUCTION_COMPARISON.md)

本轮只读重验通过 85 项 V2 冻结登记、独立的 C100 权重与收据、18 份历史干净分片，以及四份 CMERC 参考 pickle 的 SHA-256。音频资产专用入口在已登记 TensorFlow 2.14.0 CPU 环境成功装载并核对冻结配套件。此项核验确认现有资产与历史登记相符，统一配对仍需在新输入绑定层上验收。 [静态验收入口](../extractor_reconstruction_v2/formal/verify_freeze.py) · [历史干净分片登记](../extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json) · [音频资产专用验收](MELD_AUDIO_RECONSTRUCTION_PLAN.md)

本轮只完成资产与代码审计和路线冻结。当前状态为 `PLAN_AND_ASSETS_AUDITED`。官方入口下的新文本微调与统一的原始输入配对验收尚未执行。
