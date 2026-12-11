# Phase 1 独立复核

**复核结论：审计证据与报告主要结论一致，未发现阻止 Phase 1 报告交付的实质性缺陷。当前 legacy 基线仍有正式重训练前必须修复或冻结的事项，不能把“审计通过”理解为“可以原样正式重训”。**

本复核只读源码、既有 Train/Validation 配置与逐轮日志、聚合证据和历史 Test 汇总。没有读取任何 Test 标签、Test 概率数组或数据集 NPZ，没有执行 Test 前向、优化器更新、正式训练或学习率搜索，没有载入官方特征值或 checkpoint 张量，没有修改模型/特征/历史记录或复制大型二进制。

## 独立核查的证据

- 重新计算 20 次实际运行各 25 个已登记源文件的 SHA，共 **500 次**匹配；另从固定 Git 对象重算官方 M³Net 8 个、CMERC 11 个源文件，共 **19 个官方文件**哈希。
- 直接读取并重新核验 **20 份实际 effective.json、20 份 selection.json、1,200 条 Train/Validation epoch 日志**及对应 60 个文件哈希；独立复算首次达到最大 Validation W-F1 的 epoch 与全部优化器更新步数，均吻合。20 次记录的 LR 均为 `1e-4`。
- 核查四个角色的输入探针脚本与聚合收据：原官方 A/V 载荷以合成 0/37 替换，最终 D 路由的重建 tensor 仍逐位相等。`FEATURE_EVIDENCE.json/runtime_loader_probe` 明确记录 IEMOCAP Train 5,163 条实际监督，其中 51 条 Canonical 未知标签被接纳；其规范已知标签为 5,112 条。该问题还与当前 loader 的标签/mask 源码链一致。
- 核验 `SOURCE_EVIDENCE.json` 中脚本和收据 SHA 与实际 `source_probes.py`、`SOURCE_PROBES.json` 一致，嵌入探针结果完全相等；指标探针脚本 SHA 亦吻合。
- 对原工作区启动保护快照复核：原 **13 个已修改 tracked 文件**字节哈希、原 HEAD、分支和完整 porcelain 状态均未改变。新增工作位于隔离 worktree。

完整复核计数及绑定哈希见 [REVIEW_EVIDENCE.json](REVIEW_EVIDENCE.json)。本复核不重复打开真实特征数组；实际特征和归一化重放证据来自已审脚本与分报告，父代理的独立重放另有记录。

## 报告一致性和推断边界

五份报告正确区分了以下事项：

1. MELD **MinMax B** 是音频缩放命名，实际 AV 路由是 **D**；当前两库视觉输入均为 342 维，而非旧协议中 100 维默认值。原五 Seed 和指定 V0 版本保持不变。
2. IEMOCAP 未知标签被类0监督是已证实的资格问题；MELD 非标准 Focal 及 padded BN/未 pack BiGRU 则是已证实的继承语义，不能一概说成 LYX 新引入的错误。是否纠正需显式版本化并对两模型共同生效。
3. CMERC 真实辅助项及当前合成梯度均有效，不支持“F1 接近就是 loss 没开”。标量 loss 比例不等于梯度比例；历史全程逐项梯度未记录，不能被本轮合成范数替代。
4. 历史 ECE 的过置信/欠置信描述与既有聚合结果一致；CC/Focal 等机制尚未获得历史差异的因果识别。没有用 Test 选择新损失或 LR，也没有重算真实 Test 分箱。
5. 原训练 Torch1.13.1+cu117 与当前合成逻辑探针 Torch2.2.2+cu121 被明确分开；没有凭官方 requirements 推断未记录的历史 PyG 安装版本。
6. 后续 LR 方案先固定监督/分类目标/环境/时序协议，再由 Validation 审定 M³Net 并冻结每 Seed 教师及 Train-only Difficulty，随后只比较 CMERC LR，避免同时改变教师来源。该方案尚未执行。

源码报告的一个引用端点曾超出 `downstream_v2/objectives.py` 的 24 行实际长度，已交父代理修正为 `15–24`；不影响任何公式或结论。

## 必须保留的源码溯源限制

**500 次签名匹配只覆盖每次运行登记的 25 个文件，不证明完整传递依赖闭包已被冻结。** 独立检查确认这些映射没有包含：

- `official_iemocap_reproduction/train.py`：`hybrid_feature_reproduction/train.py:24` 从这里导入实际使用的 `official_batches`，而 `:73–75` 的 `source_hashes()` 没有把该文件纳入。
- `meld_scaler_ablation/downstream.py`：该入口的 `GROUPS` 和目录绑定决定 MinMax B 的路由，但未进入上述每 Run 的源码哈希映射。

实际 effective 配置有 `model_reference=901e1dd`、`lyx_text_reference=7a87f7b` 和逐文件 `code_sha256`，没有完整实际运行 Git commit/dirty-diff 快照。以上是**可追溯性覆盖不足**，不是目前输入或数值已错误的证据。下一阶段应冻结完整 commit、未提交 diff、入口/传递导入文件哈希与实际安装环境；不能把未被记录的历史版本说成已逐字节重现。

## 结论

Phase 1 可以按“已完成审计，保留明确重训练门禁”的状态交付。应先修复未知监督资格，明确 MELD 分类目标与时序/Padding 兼容策略，补齐环境和完整依赖冻结，再按新协议进入 Train/Validation 验证。当前阶段到报告为止，不实施这些修复或训练；历史五 Seed Test 继续仅作参照。
