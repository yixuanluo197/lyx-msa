# MELD Legacy 与 XP04：历史协议及指标口径审计

本轮只做源码、签名配置及已发布 Train/Validation 聚合日志审计；不运行 MELD 新训练，不打开特征/标签/预测 pickle 或数组，不计算或引用封存评估字段。历史源码中的其他入口只静态检查，绝不执行。

## 结论

1. Phase2/2.1 的 Legacy 确实是兼容历史非标准 FocalLoss 的分类目标。名称相同不能推出整个训练协议相同；其公式不会因为三 Seed W-F1 排序较高而变成标准 Focal。
2. XP04 与当前重建特征训练存在输入档案、有效性掩码、GRU后端、RNG、Batch采样及课程Teacher等多项差异，不能用两组分数差单独判断 Legacy 或重建特征的因果效果。
3. XP04 签名实际配置已采用 `rnn_backend=aten`、`rng_policy=continuous`，其源码只在循环层调用内关闭cuDNN。Phase2控制使用cuDNN+每epoch重设Seed；本轮GRU-only修复只改变后端，仍保留Phase2其余协议，不冒称完整复现XP04。
4. 目录 `results/{baseline,cmerc}/{dataset}/validation/seed*/metrics.json` 的名称不能作为当前Validation身份依据；父执行者已确认其中是训练完成后的留出评估归档。本审计未打开/引用该位置的指标，只使用 `runs/*/MELD_validation_seed*/metrics.jsonl` 的 `validation_*` 字段和可对应的签名选模记录。

## Legacy 的真实公式

记 `l_ic=log softmax(logits)_ic`，MELD七类，γ=2.5。历史criterion实际计算：

`L_legacy = -mean_{i,c}[(1 - 1(c=y_i)*l_ic)^2.5 * l_ic]`。

这包含非目标类别项，目标项调制量使用负的log概率。标准target-only Focal为 `-mean_i[(1-p_i,y)^2.5 * log(p_i,y)]`；CE为 `-mean_i log(p_i,y)`。

签名历史 `model_cm.py:15–50` 定义FocalLoss，`train_cm.py:1207`为MELD选择它，`:773`传入log概率。历史criterion再次执行log_softmax；数学上对规范化log概率幂等，FP32仍可能有细小舍入。当前 `baseline_protocol_repair/objectives.py:56–67` 的Legacy复现同一公式。新增CPU测试仅提取历史criterion类、使用23×7合成logits，损失与对原logits的梯度均在绝对1e−6容差内一致；没有执行历史训练模块或读取其数据。

`class_weight=true`这个历史CLI标志不代表MELD Focal用了七类权重：实际构造器alpha=1；IEMOCAP的类别加权NLL另属不同分支。Legacy raw分类loss与正确类别NLL不是同一个指标，不能直接比较大小或把旧日志的validation_loss重命名成NLL。

## 固定条件与实际不同之处

| 项目 | XP04 MELD签名实际配置/源码 | 当前Phase2/2.1重建协议 |
|---|---|---|
| 数值输入 | 历史 `data/MELD_features_raw1.pkl` + `data/meld_features_roberta.pkl` 缓存 | LYX COSMIC文本 + MinMax B音频 + DenseFace V0独立签名NPZ |
| 维度 | 文本4×1024，音频300，视觉342的模型接口 | 接口维度相同，数值来源不同 |
| 有效性 | 旧dataloader直接返回缓存A/V及话语umask，没有当前LYX逐模态有效性掩码 | 保留官方有效性AND重建有效性；V0 Train2786/9989、Validation421/1109有效 |
| 视觉质量解释 | 不加载旧缓存，不能根据没有显式mask就声称100%可靠视觉覆盖 | 技术有效率不等同人工目标匹配准确率，本轮不改掩码 |
| 预算与优化器 | Adam LR1e−4、WD3e−5、Batch16、40轮、Dropout0.4 | 同一名义参数；没有学习率搜索 |
| CC/MSCL/CSCL | 0.002/0.15/0.15，rank保留SUM语义 | 保留同一名义系数与SUM；有效支持随掩码/批次而异 |
| GRU后端 | 原配置aten，源码循环层forward局部禁用cuDNN | Phase2控制为cuDNN；本轮另有单因素gru_native |
| 随机数 | continuous，初始Seed一次，独立loader生成器按seed+epoch，评价保存/恢复RNG | 每epoch Train和Validation前重新设置相同Seed；本轮GRU修复不顺带改变这个策略 |
| Batch顺序 | capacity_safe重排/拒绝超过固定图容量的排列 | 固定发布话语顺序，Dialogue按既有SubsetRandomSampler协议组织 |
| Curriculum | 历史 `caldiff/MELD_diff.pkl`，生成谱系本轮不重新认证 | 每Seed/每分类目标新M³Net的冻结Train-only Difficulty |
| Teacher权重 | 训练函数入口复制当前student，评价态固定 | 同样保留epoch入口快照；Teacher的实际输入/后端须跟随该条件 |
| 选模 | Validation W-F1，百分数先round到2位；严格提高才换checkpoint | Validation W-F1完整精度，精确并列取最早轮 |

名义历史Train/Validation分别为1038/114个Dialogue。这里未重开原始缓存做逐ID、逐标签配对，不以名义数量相同证明队列与特征一模一样。

## 只使用真实Validation日志的历史分数

XP04五Seed为42、1475、2024、3407、67137；以下每个Seed只按40轮中 `validation_weighted_f1` 最大值取最早轮，sample SD为ddof=1。日志已经四舍五入，不能假装恢复出更多精度。

| 模型 | Seed | 最佳轮 | Validation W-F1 % | 该轮原始分类目标loss |
|---|---:|---:|---:|---:|
| M3Net | 1475 | 11 | 66.07 | 4.0317 |
| M3Net | 2024 | 8 | 65.81 | 4.0153 |
| M3Net | 3407 | 7 | 66.02 | 3.9952 |
| M3Net | 42 | 15 | 65.66 | 4.2762 |
| M3Net | 67137 | 5 | 65.75 | 3.9301 |
| CMERC | 1475 | 11 | 66.10 | 4.2497 |
| CMERC | 2024 | 9 | 66.01 | 4.1074 |
| CMERC | 3407 | 14 | 66.79 | 4.3575 |
| CMERC | 42 | 5 | 65.98 | 4.0365 |
| CMERC | 67137 | 8 | 65.24 | 4.1291 |

五Seed均值±样本SD：M3Net **65.8620±0.1763%**；CMERC **66.0240±0.5498%**。

旧日志这些字段没有同口径Validation ECE/NLL，本次记为不可用，不从其他目录补数、不用raw Focal loss代替NLL。底层 `evaluation_metrics.py` 的签名在旧版与当前一致，但代码相同不等于不同队列/不同Checkpoint的指标可直接配对。

## 当前三Seed已冻结结果

以下复用Phase2.1既有聚合，没有新前向或重新选模。W-F1/ECE为百分数，NLL不缩放。

| 模型 | 分类目标 | W-F1均值±SD % | ECE均值±SD % | NLL均值±SD |
|---|---|---:|---:|---:|
| m3net | legacy | 63.9948±0.0910 | 21.7414±1.1321 | 1.232122±0.047142 |
| cmerc | legacy | 64.2243±0.2952 | 14.8824±3.0611 | 1.154359±0.040403 |
| m3net | ce | 63.9646±0.7414 | 25.3551±4.8203 | 2.232394±0.709432 |
| cmerc | ce | 64.1141±0.6454 | 20.3179±6.1462 | 1.768482±0.697937 |
| m3net | focal | 63.8150±0.2140 | 16.2371±5.3353 | 1.280835±0.138879 |
| cmerc | focal | 64.0864±0.3252 | 17.4756±5.8366 | 1.446690±0.419793 |

Legacy在当前两个模型的三Seed平均W-F1均最高；CE的平均增益未复现且NLL在两模型各3/3 Seed变差。保留Legacy作历史兼容参照有依据，但不能因这一排序取消对其非标准目标语义的说明；当前也未检验其他学习率下标准目标是否更优。

仅按共同Seed67137描述：XP04 M³Net为65.75%、CMERC为65.24%；当前重建Legacy分别为64.0984%和64.1364%。这些不是单因素配对实验；即使Seed相同，也不能用差值认定某一输入或某一损失错误导致下降。

本轮新的10轮IEMOCAP Pilot也只能与同Seed、同预算、同特征的本轮control比较；XP04的40/80轮完整结果和不同seed集合不是可以直接要求达到的统一门槛。没有据这些历史分数调整本轮阈值或追加训练。

## 可追溯来源

以下路径均相对于本仓库；SHA来自实际文本文件，未打开原始特征/标签/预测归档。`experiment_records/04_xp_mainline_validation/code` 的12个源码SHA全部吻合公开签名参考。其他辅助实验的code_xp04副本可能已有后续修改，不能只凭目录名当成原XP04源码。

| 来源 | SHA-256 |
|---|---|
| `experiments/auxiliary_loss_diagnostic/20261025T123240Z/provenance/xp04_validation_reference_public.json` | `773d47c955fe1439c46bb13157faa633acdc2e92fa2eee085d74f0ecf3c786aa` |
| `experiment_records/04_xp_mainline_validation/code/train_cm.py` | `67fa7e48a3ecfda9f011d1df3344b68cc9eaa3fdb105a23a117684b1a669a3a0` |
| `experiment_records/04_xp_mainline_validation/code/dataloader.py` | `337a7dc92d9e69e4f8854a8031197085ffca84cdc08b070b6ef5b05ebb6f3390` |
| `experiment_records/04_xp_mainline_validation/code/model_cm.py` | `94acf11e2e9edd1bcd98049eb12d85b3604f8d71d46f64f0c3b8b9837fa12625` |
| `experiment_records/04_xp_mainline_validation/code/evaluation_metrics.py` | `ed831a1f38d5706d6d47d7310d03e8b35f6eb4573623c9650934c638d65835c8` |
| `baseline_protocol_repair/objectives.py` | `f9e34f0f3faddaf477cb4f8a1c3819c65919cf7f3e9496deadb95d22b7e4933d` |
| `baseline_protocol_repair/protocol.py` | `7db8ae84a407e47a4214b9074f0b14726458d29ac77210ce27dd63b5c4c02a1a` |
| `baseline_protocol_repair/runner.py` | `850050c87f335ececaf17f268026ae5d3d1730af585864e2c1ba6c39388cada2` |
| `downstream_v2/cmerc_adapter.py` | `7707cc8cef7a8afb937b59c19d97d23e70bc6177f25bc1dad7e4510fed7b59cf` |
| `downstream_v2/metrics.py` | `80174ec5be3c865e5e2bd4839b2f69d8833cb9fae66d8ac6fbf17646dbeb0830` |
| `evaluation_metrics.py` | `ed831a1f38d5706d6d47d7310d03e8b35f6eb4573623c9650934c638d65835c8` |
| `experiments/baseline_retraining_20261211/phase2_1_seed_confirmation/LOSS_COMPARISON.csv` | `71a6129fe10390e778b1cb002fce2f65f4bead204ee4e9b3dfaf23c87053d9a1` |
| `experiments/baseline_retraining_20261211/phase2_1_seed_confirmation/PER_SEED_RESULTS.csv` | `b49223e514dfbb02a3a8e47b9b8f23d161c3aa9d10cee8fe27216303f637982e` |
| `experiment_records/04_xp_mainline_validation/runs/baseline/MELD_validation_seed1475/metrics.jsonl` | `358244a39f86e54789c97f45d0095b30b210b6320e9a61a04da28a8a7f205344` |
| `experiment_records/04_xp_mainline_validation/runs/baseline/MELD_validation_seed2024/metrics.jsonl` | `98e7859cafa331001f7d607891c9e83ca2451dce51faf780105d6be3a29a4460` |
| `experiment_records/04_xp_mainline_validation/runs/baseline/MELD_validation_seed3407/metrics.jsonl` | `ece08f3fa41b4021124ee9d546751c502c8fed716cc64469fcef3fcb65996224` |
| `experiment_records/04_xp_mainline_validation/runs/baseline/MELD_validation_seed42/metrics.jsonl` | `8f08d33d3dcff3a73e60f84c4728e2c21ca584da3fda2841c8b9c5d8743bec86` |
| `experiment_records/04_xp_mainline_validation/runs/baseline/MELD_validation_seed67137/metrics.jsonl` | `12a449c74e3c03f59f8851c93bfcdd97442144120b28cacab1a14c849e46180c` |
| `experiment_records/04_xp_mainline_validation/runs/cmerc/MELD_validation_seed1475/metrics.jsonl` | `5e3c7feb06bc1150c35c0febc27fbe8a493c1382f0eccb06f3e86d6aeebceb83` |
| `experiment_records/04_xp_mainline_validation/runs/cmerc/MELD_validation_seed2024/metrics.jsonl` | `2fd751c0e6054e45455eea64d4c091788b786f03547bcfa6eccce24627f68bee` |
| `experiment_records/04_xp_mainline_validation/runs/cmerc/MELD_validation_seed3407/metrics.jsonl` | `c143672a93e4c6f882e9cd574010dea210c15b9ffd958df823278fabb70c756d` |
| `experiment_records/04_xp_mainline_validation/runs/cmerc/MELD_validation_seed42/metrics.jsonl` | `f7efeaea9d7d7368d9e1ef5020c01c2183c6c9d801f47dc979f6f3710f3c345e` |
| `experiment_records/04_xp_mainline_validation/runs/cmerc/MELD_validation_seed67137/metrics.jsonl` | `768759caab16432f3f8cb41f4cca67b4ba32582f18920a5cb260f7b48e48fea7` |

关键源码定位：XP04 `train_cm.py:69–91`为局部循环后端，`:307–313`为loader RNG，`:615–616`为legacy策略才重置全局Seed，`:951`为continuous→aten映射，`:818–820`为指标舍入，`:1339`为严格提高选模；当前 `runner.py:397–410`为每epoch重设Seed及Validation评价。所有历史分数来自指定Validation日志字段，未使用封存评估字段。
