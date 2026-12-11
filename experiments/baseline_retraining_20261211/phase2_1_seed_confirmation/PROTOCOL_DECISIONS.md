# Phase 2.1 运行前冻结决策

父提交 cddf719dec5069ad56042cbf126937c13a6939de；新分支 baseline-retraining/phase2-seed-confirmation-20261211。本文件及机器协议在查看新增训练结果前建立。

复用 Phase 2 的20261203，不重新训练它。新增 IEMOCAP 1475/20261204（每Seed M³Net/CMERC，共4项）和 MELD 67137/20261204（每Seed Legacy/CE/Standard Focal×两模型，共12项）。官方示例Seed来自CMERC固定版本815c7c0 README；不引入其其他默认参数或官方特征。

输入继续固定IEMOCAP D、MELD MinMax B+COSMIC+DenseFace V0；不使用官方数值特征、V3或新提特征。Canonical known-mask、发布顺序、缺失规则、BN、未pack BiGRU、Dropout、加权NLL/三分类目标及CC/MSCL/CSCL权重全部复用。LR=1e-4、Adam、WD=3e-5、Batch16、FP32，IEMOCAP80轮、MELD40轮；每轮reseed，最大Validation W-F1选模，同分最早。

每个数据集/Seed/损失：独立初始化M³Net→其最优checkpoint生成Train-only Difficulty→独立初始化CMERC。CMERC期初自身冻结Teacher视图机制保持不变。新入口只绑定Seed与状态标记，训练循环不复制、不改历史源码。

16项新配置先全部通过真实Train/Validation Smoke与完整状态恢复，再启动800个新增训练epoch。保留Phase2连续指标绝对1e-6重放容差，其他状态、分类决策和计数仍严格一致。所有批次记录raw/scaled分类及辅助损失、全参数梯度和有效/正负支持。新/旧代码分别冻结，历史产物不覆盖。

分别按数据集/模型/损失报告三个Seed均值与样本SD(ddof=1)，保留逐Seed结果；配对改善相对同Seed的Legacy。2/3正向仅为多数，3/3仅表示本队列方向一致，均不等于统计显著。五/三Seed共享Dialogue，不视为独立数据样本。共同均值只延续Phase2的描述性参考，不按最高单Seed选最终方法；ECE/NLL解释代价，不改变W-F1选模规则。

本轮没有给官方Seed新增未修复mask对照，不能因三Seed表现估计mask修复的独立净效应；可以验证监督资格执行和表现的跨Seed变化。不访问Test，不进行学习率搜索，不启动额外Seed。完成本阶段后停止。

服务器仍为历史基线所在本地user23；四张健康TITANXp按UUID绑定。Phase2同配置完整梯度探针测得2进程/card总吞吐1.778倍，峰值每worker不足1GB，沿用最多2/card上限并随启动复查资源，日志/命令/PID/产物分组隔离。不能为并发更改训练参数。
