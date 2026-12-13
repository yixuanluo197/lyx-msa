# 六 Seed 来源与课程稳定性审计

本文件仅对应来源/环境和课程A。只读核验1475、20261203、20261204、20261205、20261206、20261207的实际冻结来源、训练收据、最佳/末轮checkpoint字节、同Seed M³Net Train-only Difficulty和完整80轮记录。该审计没有反序列化checkpoint张量，没有模型构造或前向，没有训练和Test数据访问；B/C项诊断另有独立记录。来源证明见`AUDIT_EVIDENCE.json`。

## 来源与环境

- `SOURCE_ENV_DIFF.csv`共457行。六个Seed共同存在204条冻结路径，其中200条SHA完全一致。四条变化仅为`FROZEN_CONFIG.json`、`FROZEN_ENVIRONMENT.json`、`SOURCE_GIT_CONTEXT.json`及历史发布器`baseline_protocol_repair/report.py`；共同的训练、数据、模型和目标函数代码没有变化。
- 70条路径未在所有阶段共同存在，包括后增的Seed调度器、测试、历史视觉审计模块；这类文件缺席不能当作训练代码变化或视觉输入变化。实际导入模块、签名输入和对应执行版本已另外逐Seed核验。
- 两模型有效配置的跨Seed差异只有`seed`和实验状态。实际环境、2493个外部模块文件的聚合SHA、训练GPU身份完全一致。实际宿主为`user23`，GPU为TITAN Xp、UUID `GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248`。
- 固定环境：Python3.10.13、PyTorch1.13.1+cu117、CUDA11.7、cuDNN8500、PyG2.4.0、scatter2.1.0+pt113cu117、sparse0.6.15+pt113cu117。各阶段冻结记录本身的SHA不同，不等价于实际依赖不同。
- 六个Difficulty均与已公布Phase2.2执行来源、对应M³Net选中checkpoint/selection及CMERC effective中的Teacher哈希完全对应。每个包含完整108个Canonical Train Dialogue、5163条上下文、5112条已知标签监督；51条未知标签没有取得监督资格。只输出聚合和哈希，不输出逐Dialogue ID或分数。

## 课程 A

`CURRICULUM_STABILITY.csv`保留15对完整排序比较和60行指定轮次集合比较。Spearman使用平均秩，Kendall使用tau-b；真实六组保存分数没有完全相等的并列值。没有报告p值或将Seed对当作独立实验样本。

| 15对Seed比较 | 最小 | 均值 | 中位数 | 最大 |
|---|---:|---:|---:|---:|
| 全108对话Spearman | 0.356893 | 0.559473 | 0.586937 | 0.747425 |
| 全108对话Kendall tau-b | 0.244375 | 0.400877 | 0.415715 | 0.548979 |
| 第1轮入选集合交集数 | 6 | 8.8 | 9 | 12 |
| 第1轮Jaccard | 0.230769 | 0.386007 | 0.391304 | 0.600000 |
| 第1轮等规模重合率 | 0.375000 | 0.550000 | 0.562500 | 0.750000 |

最弱排序相关性对应1475–20261205，最强对应20261204–20261206。原实现为按保存Difficulty稳定升序排列，取`int(min(1,round(.15*epoch,2))*108)`个，再恢复Canonical索引升序；相关性没有人为打破并列。独立调用实际执行的`hybrid_feature_reproduction/train.py:135`，其文件SHA与各冻结来源一致，六Seed的四个指定轮次均与重建结果逐项完全相同。

第1轮每Seed入选16/108个Dialogue，Batch16只构成一批。跨Seed集合不完全一致，恢复Canonical顺序后的列表亦不完全一致。第7轮已饱和至108个Dialogue，因此第20/40/80轮所有15对的集合交集=108、Jaccard=1、等规模重合率=1，恢复后的训练顺序相同；完整Difficulty排序仍然不同。后三个时点的完美集合重合来自课程饱和，不能解释为排序完全稳定。

结果说明早期课程暴露与Teacher初始化存在跨Seed差异，是值得后续受控比较的机制候选。它不能识别课程差异对最终W-F1/ECE的因果影响，也不能证明某个Seed训练故障。

## Dropout及RNG静态证据

- 构造链由`MatchedAvailabilityAdapter`继承的`OfficialCacheAdapter.build_model`及`ForwardAdapter.build_model`委托给`downstream_v2/cmerc_adapter.py:13`，IEMOCAP dropout=0.5，`av_using_lstm=False`；文本两层BiGRU层间Dropout在`model_cm.py:658`，分类头Dropout定义于`model_cm.py:713`。实际执行的是`audio_visual_reconstruction/downstream.py:39`的`MatchedAvailabilityAdapter.forward_batch`覆盖方法，`:50`调用文本BiGRU，`:56`调用分类头Dropout。音/视GRU受`av_using_lstm`条件保护，不能把它们算作当前活跃Dropout。
- `baseline_protocol_repair/runner.py:221`建立冻结eval Teacher；`:397`每轮开头重置同一Seed，`:399`把学生期初权重复制到Teacher，`:400`将学生设为train；`:410`在Validation前再次重置Seed，`validate`于`:152`关闭Dropout。
- `downstream_v2/run.py:51`重置Python、NumPy、Torch CPU和全部CUDA RNG，并设置cuDNN benchmark=False、deterministic=True。这不是对所有CUDA图聚合操作确定性的承诺，也不保证跨Seed或不同batch形状的Dropout轨迹相同；由B项实测补充。
- 实际五视图执行的是`audio_visual_reconstruction/downstream.py:61`的`MatchedAvailabilityAdapter.paper_views`覆盖方法，临时eval并在`:74`恢复调用前状态；`baseline_protocol_repair/objectives.py:113`调用该覆盖方法、`:121`使用`cmerc_adapter._differences`。它同时比较学生train Clean与期初eval Teacher视图，不能将训练CC的全部变化视为纯输入扰动效应。难度继承`official_iemocap_reproduction/adapters.py:104`，也通过`self.paper_views`动态分派到该覆盖方法。
- 已有Phase1 `SOURCE_CODE_AUDIT.md:109`明确记录学生Dropout、Teacher期初快照及输入移除共同进入差值。历史MELD XP10/XP11审计也确认Dropout超参数同时改变文本GRU层间和分类头；其数据/监督协议和当前IEMOCAP不同，不能直接充当本轮受控消融。未读取这些历史任务的混合Test摘要或Test标签。

测试：`test_audit.py`的11项合成测试通过，覆盖平均并列秩、tau-b、不可估计常量、稳定排序、恢复顺序、原课程floor/cap、集合重合、同SeedTeacher、完整上下文/knownness及不可变输出字段。
