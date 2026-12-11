# 实现与验证范围

新增 `baseline_protocol_repair/` 隔离入口和数据加载器；原模型主体源码及特征档案不覆盖。数据加载对 Phase 1 签名逐项核验，明确只允许 Train/Validation 角色；未知标签仅影响监督资格，上下文位置不删除。

分类损失对 M³Net 与 CMERC 同时支持 Legacy、CE、标准 target-only Focal；IEMOCAP 保留原类别权重。CMERC CC、MSCL、CSCL 和 Difficulty 使用同一 Canonical mask。诊断用 autograd.grad 在实际 backward 前测量所有可训练参数，不改变参数梯度、优化器更新或 teacher。没有增加 Scheduler，也没有改 BN/GRU/Padding。

Smoke 验证真实 Train/Validation、有限反向、Adam/RNG 恢复和 Validation 判定精确重放（ECE/NLL/批均分类损失仅容许绝对误差 1e-6）。最终选模仅 Validation Weighted-F1，精确并列选最早 epoch；结果汇总器再次校验全部 receipt、epoch 与来源哈希。源码只复制小型代码和必要元数据到不可覆盖的新快照，不复制媒体、特征、模型权重或框架二进制。

`runner.py` 执行训练、`launch.py` 编排资源、`objectives.py` 实现已知标签目标、`data.py` 核验特征、`provenance.py` 冻结源码、`report.py` 汇总聚合结果。各单元测试仅使用合成数据。实际源码内容和依赖闭包由 SOURCE_HASH_MANIFEST 的 execution_source_files_sha256 绑定；最终结果汇总代码以 publication_code_sha256 单独绑定。快照也封存了当时尚未提交、未被训练入口导入的汇总脚本版本；其字节和 Git 未提交内容保留于 SOURCE_LOCK / SOURCE_GIT_CONTEXT，不冒充完整提交后的汇总器。
