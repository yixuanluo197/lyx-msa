# 最终管线决定

**保留官方预提取特征作为原 CMERC 的基准输入。** 在本轮限定检索范围内，没有找到能补全六个数据集与模态组合原始路径的缺失资产。已验证的 MELD 1611→300 仅能维持已有后半段证据。旧模型的原始输入干扰须等对应整链有合格的 clean parity。 [本轮定向报告](FINAL_ASSET_RECOVERY_REPORT.md) · [上一轮 clean 重建证据](../cmerc_feature_extractor_20261129/CLEAN_FEATURE_RECONSTRUCTION_REPORT.md)

## 复现与新实验的启动条件

| 目标 | 采用方案 | 启动条件 | 对 CMERC 的要求 |
| --- | --- | --- | --- |
| 复现官方预提取特征上的基准 | 按 Canonical Split 读取四份已核验的官方 pickle | 出处、文件 SHA-256、Dialogue–Utterance 对齐及既有模型输入契约均一致 | 如用已有冻结 checkpoint，须另核实其训练/选模使用的角色与拟声明的协议相符 |
| 用原有冻结模型做原始输入干扰 | 使用真正的原冻结提取器和原预处理 | 每个拟干扰模态先取得可验证资产和处理链，固定权重、配置 SHA-256，且在 Canonical 验证样本上通过按话语的 clean parity | 符合原输入契约的资产恢复可继续沿用旧模型。当前启动条件未满足 |
| 用新管线做原始输入联合干扰 | 以公开 RoBERTa-Large 初始化新文本链，使用冻结 wav2vec2-base，视觉优先选有公开模型和嵌入接口的 HSEmotion 方案 | 先冻结原始输入版本和新提取链，按同一 Canonical Split 生成替换模态的全部特征，再完成新的 clean baseline 和验证选模 | **需要重新训练 CMERC**。以新特征方案登记和比较结果 |

若后续取得原资产，验收应同时核对输入身份、层或字段顺序、dtype、维度、对齐、缺失处理和预先约定的误差容差。文本逐层比较四路 BOS，MELD 音频从干净 WAV 开始比较完整路径，视觉从未改动媒体开始核验逐话语特征。作者源码、相同网络宽度或同一预训练数据可缩小搜索范围，产物身份仍需来源和数值证据。 [候选清单](RECOVERED_ASSETS.csv)

若推进替代管线，推荐先复用项目已经跑通的文本和音频工程路径，再接入明确可取的视觉编码器。固定 Train 拟合、Validation 选模、Test 最终评估，正式比较在同一可复现特征空间内建立 clean 与受扰动配对。所有改动和运行需另立实验批次。 [各模态替代方案](ALTERNATIVE_EXTRACTOR_OPTIONS.md) · [Canonical Split](../../canonical_split/CANONICAL_SPLIT_PROTOCOL.md)

公开渠道定向查证至本报告收口。本轮交付仅包含搜索证据、可核验候选和管线决定。
