# LYX 固定 Dialogue 划分协议

自 2026-11-29 起，LYX 的正式基线、模块、消融和干扰实验统一采用 `lyx-canonical-dialogue-split-v1`。各 Seed 共用同一套有序 ID。训练可以改变批次遍历顺序，Train、Validation、Test 的 Dialogue 归属以冻结清单为准。 [固定清单](canonical_split_manifest.json)

| 数据集 | Train Dialogue / Utterance | Validation Dialogue / Utterance | Test Dialogue / Utterance | 总 Dialogue |
| --- | ---: | ---: | ---: | ---: |
| IEMOCAP | 108 / 5,163 | 12 / 647 | 31 / 1,623 | 151 |
| MELD | 1,038 / 9,989 | 114 / 1,109 | 280 / 2,610 | 1,432 |

## 数据来源与 ID 顺序

**IEMOCAP。** `iemocap_features_roberta.pkl` 的零基槽位 7、9、8 分别给出有序的 Train、Validation、Test 列表。清单完整保留三个列表的顺序，包括 RoBERTa 自身的 Test 顺序。使用 `IEMOCAP_features.pkl` 的话语 ID 验证覆盖和计数，并核对 Train 与 Validation 的并集和 Test 分别匹配原训练池和测试集成员。论文 §4.1 描述从 120 个训练池 Dialogue 留出 10%。作者实际验证 ID 为 **UNKNOWN**。 [CMERC 论文](https://www.atailab.cn/seminar2024Fall/pdf/2024_MM_Multimodal%20Emotion%20Recognition%20Calibration%20in%20Conversations.pdf) · [CMERC 特征获取说明](https://github.com/HITSZ-HLT/CMERC/blob/815c7c060914f5b55db816c0ba3662b11d08552f/README.md#L16-L23)

**MELD。** 固定使用 `declare-lab/MELD` 提交 `e8cedf27b5d2877e198332c957127e16eb214afe` 的 Train、Dev、Test CSV，按每个 Dialogue 在 CSV 中的首次出现顺序取 ID。清单同时保存 CSV 原始 ID 和 CMERC 特征全局 ID。Train、Dev、Test 的全局 ID 分别为原始 ID 加 0、1039、1153，三组列表与 `meld_features_roberta.pkl` 的 Train、Validation、Test 逐项同序。每个话语 ID 也与 `MELD_features_raw1.pkl` 逐项对应。Train 原始 ID 60 保留为空洞。论文 Table 1 的 Train 报告 1039，公开文件中有 1038 个有效训练 Dialogue。 [MELD 数据仓库](https://github.com/declare-lab/MELD) · [前序审计](https://github.com/yixuanluo197/lyx-msa/tree/c2ef0b28c865c598ef36eae578ba664e9d3eaa24/audits/cmerc_original_paper_split_20261128)

## 正式运行的角色边界

1. Train 用于模型拟合及由训练数据生成的产物。
2. Validation 用于模型选择和超参数调整。
3. Test 用于方案及模型确定后的最终评价。
4. 所有 Seed、实验分支和对照从同一份清单建立数据集。成员与角色以清单为准，随机种子仅用于训练等过程。IEMOCAP 的 XP04 随机 10% 和官方 sampler 前缀均退出此协议，MELD 直接使用官方 Dev。

## 运行前自动校验

新建的正式入口在构建 DataLoader 前调用 `load_verified_split()`，并用返回的三个列表直接构建相应数据集。任何校验失败都会抛出异常，停在数据准备阶段。现有历史运行入口与历史结果为原始档案，本协议适用于后续正式运行。

从 CMERC 仓库根目录调用。特征目录默认为仓库的 `data/`。MELD 的三个原始 CSV 路径可从清单的 `source_files` 获取，在运行环境中准备相同字节的本地文件。

```bash
python -B canonical_split/verify_split.py --dataset IEMOCAP
python -B canonical_split/verify_split.py --dataset MELD --meld-csv-dir /path/to/meld-csv
```

从仓库根目录运行的 Python 入口可直接加载校验后的清单。

```python
from canonical_split.verify_split import load_verified_split

dialogue_ids = load_verified_split(
    dataset="MELD",
    feature_dir="data",
    meld_csv_dir="/path/to/meld-csv",
)
# dialogue_ids["train"], dialogue_ids["validation"], dialogue_ids["test"]
```

独立校验命令也可用 `--dataset all` 同时检查两套数据。命令检查原始文件 SHA-256、清单 SHA-256、每套有序划分 SHA-256、重复 ID、两两交集、有效 Dialogue 覆盖及各角色 Dialogue 和 Utterance 数量。MELD 额外核实 CSV/RoBERTa 顺序和原始话语 ID 对应。命令成功时以 JSON 输出校验值，可保存到运行目录用于追踪。启动记录应保存协议 ID、清单 SHA-256 和当前数据集的有序划分 SHA-256。 [校验入口](verify_split.py) · [冻结校验记录](split_verification.json)

有序划分 SHA-256 对三个角色的 UTF-8 紧凑 JSON 计算。角色键排序，ID 列表顺序保留。清单文件 SHA-256 对文件原始字节计算。运行时只校验原始来源及 ID 元数据，无需访问网络。使用项目现有 NumPy 环境读取经过哈希校验的发布版特征 pickle。
