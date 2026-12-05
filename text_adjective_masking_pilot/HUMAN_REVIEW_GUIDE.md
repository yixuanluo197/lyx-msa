# 形容词遮蔽人工审核指南

审核单位是一行物理编辑版本。IEMOCAP 有 156 行，MELD 有 135 行，共 291 行。同一输入同时属于 Mild 和 Strong 时只审一次。目标是判断删去指定词后，是否仍适合沿用原话语的情绪标签来做配对实验。遮蔽文本可以少掉最显眼的情绪线索，也可以因为 `<mask>` 而读起来不完整。

## 1. 准备审核副本

从仓库根目录进入 `text_adjective_masking_pilot/local/degree_guarded/`，找到两份本地原表。

- `IEMOCAP_HUMAN_REVIEW.csv`
- `MELD_HUMAN_REVIEW.csv`

给两位审核者分别复制两份表，保留原始签名表供复算。可以用 Excel、Numbers 或 LibreOffice，以 UTF-8 打开。将 Dialogue ID、Utterance ID、版本号与 SHA-256 列按文本导入。保持原行号和身份字段对应，合并时用 `dataset + dialogue_id + utterance_id + source_utterance_index + version_id`。逐人审核时隐藏另一位审核者的结果，以及任何模型翻转、置信度和分数。

## 2. 每一行按这个顺序检查

1. **对照原话。** 先读 `original_transcript`、`true_emotion` 和 `speaker`。先搞清这是谁说的话、表达什么、否定词和程度词修饰谁。
2. **核对遮蔽范围。** 用 `masked_words` 对照 `edited_transcript`。确认只有列出的词位替换成了 `<mask>`，并保留其他词、否定、程度、标点和说话人。Mild 应只遮一个位置。Strong 和随机控制按该行列出的全部目标对照。有重复词时根据原句位置判断实际遮的是哪一次。
3. **检查情绪和语境。** 检查编辑是否让一句话从否定读成肯定、把语气强弱或对象读反、造成相反情绪暗示，或破坏指代和对话关系。遇到反讽、双关或指代不明，可在本地查看同一 Validation 对话的相邻话语及原音视频，再决定。上下文仍无法支持判断时填 `UNCERTAIN`。
4. **填写结论和一句依据。** 第 1 位填 `reviewer_1_decision` 和 `reviewer_1_notes`，第 2 位填 `reviewer_2_decision` 和 `reviewer_2_notes`。备注写具体证据，例如「否定词 not 保留，删除形容词只降低了情绪线索强度」。

| 结论 | 什么时候选择 |
| --- | --- |
| `PASS` | 只发生预期遮蔽。原始话语的主语、否定和语境仍对齐，未发现相反含义或不合理改动，原标签可用于配对。原来的情绪变得不容易从文本单独猜出，仍可通过。 |
| `REJECT` | 有明确错误，例如遮掉了非目标词，删改了否定或程度成分，或者剩余文本在上下文中产生了与原情绪相冲突的解读。注明问题发生在哪个词或语境。 |
| `UNCERTAIN` | 语义或原标签的保持性无法确认，例如反讽依赖说话语气、指代对象不清，或一处遮蔽同时支持互相冲突的解释。注明缺少的证据。 |

如果怀疑数据原标签本身有问题，记录疑点并选 `UNCERTAIN`。审核表中的真值和原始转写保持原样。

### 合成示例

以下例句是教程素材。

| 原句 | 编辑后 | 原标签 | 示例结论 |
| --- | --- | --- | --- |
| `I am very happy you came.` | `I am very <mask> you came.` | 喜悦 | `PASS`。只遮 `happy`，`very` 保留。显性的喜悦词被隐藏，句子仍对应原话语。 |
| `I am not angry. That was a lovely surprise.` | `I am angry. That was a <mask> surprise.` | 喜悦 | `REJECT`。遮蔽目标只有 `lovely`，编辑却删了 `not`，把第一句的含义翻转了。 |
| `Oh, that's wonderful.` | `Oh, that's <mask>.` | 愤怒 | `UNCERTAIN`（语气和相邻话语缺失时）。原句可能是反讽，需查上下文才能判断该版本是否适合沿用标签。 |

## 3. 合并两人的结论

在合并副本里保留双方独立记录，再填写 `review_status`。原始签名表始终保留。

| 两位审核者的结论 | 合并副本的 `review_status` |
| --- | --- |
| 都填 `PASS` | `APPROVED` |
| 都填 `REJECT` | `REJECTED` |
| 任一栏未填、任一方填 `UNCERTAIN`，或两人分歧 | `PENDING_HUMAN_REVIEW` |

对待审核行，共同核对相邻语境或请第三人复核。保留最初的两份意见，把复核结论和依据记入本地裁决记录。仍有疑问的行继续待审。最后分别按数据集和条件汇总通过、拒绝和待审数。一个版本有多个条件时，逐条件统计可分别计数，合计按物理版本去重。进入标签保持性分析的分母只计 `APPROVED` 行，同时报告排除和待审数。

只有本指南和匿名汇总可上传 GitHub。填写后的表、裁决记录、原文、编辑文本、逐样本标签和预测留在本地。完成审核后可依据通过率和可用版本数评估正式方案。当前覆盖数据不足以采用固定 K=5。 [Pilot 结论](../reports/text_adjective_masking_pilot/FINAL_REPORT.md)
