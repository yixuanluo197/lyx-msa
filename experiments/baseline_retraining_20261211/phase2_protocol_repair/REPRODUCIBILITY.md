# Phase 2 复现与产物位置

本轮留在历史基线服务器 `user23`，Seed=20261203，只使用 Train/Validation。训练入口不接受 Test、其他 Seed 或学习率覆盖。没有迁移到 biggpu。

- 可提交工作树：`/data2/yb/paper/.lyx-baseline-phase2-protocol-repair-20261211`。
- 实际训练快照：`/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2/execution_source`。
- 私有日志、Difficulty、checkpoint 和 Validation 预测：`/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2`。
- 数据只读根目录：`/data2/yb/paper/lyx-msa/CMERC`。只解码签名的 LYX 数值分片，混合容器仅解码允许的身份、Canonical 标签和有效性元数据。旧 adapter 名字中的 official 不代表本轮使用官方特征值。
- 首次浮点严格比较失败的 Smoke 和诊断保留在 `/data2/yb/paper/.lyx-baseline-phase2-runs-20261211`；没有 Pilot 混入最终统计。

## 环境与启动

使用既有 `/data2/yb/conda_envs/cmerc-xp-repro/bin/python`，未安装依赖或修改环境。启动 Python 前：

```bash
export LD_LIBRARY_PATH=/data2/yb/conda_envs/cmerc-xp-repro/lib/python3.10/site-packages/nvidia/cusparse/lib:/data2/yb/conda_envs/cmerc-xp-repro/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
```

在独立工作树先运行 `python -B -m pytest -q baseline_protocol_repair downstream_v2/test_metrics.py`。用 `provenance.freeze_source`、protocol.json 和环境清单创建新快照，入口为 `baseline_protocol_repair.runner`、`launch`、`benchmark_launch`。函数拒绝覆盖已有目录。`-B` 避免向严格冻结快照写入 pycache，所有输出必须位于快照外。

在快照目录依次调用以下模块，公共参数为：

```text
--snapshot /data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2/execution_source
--source-root /data2/yb/paper/lyx-msa/CMERC
--private /data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2
```

1. `python -u -B -m baseline_protocol_repair.launch --stage smoke --workers-per-gpu 1`。
2. `python -u -B -m baseline_protocol_repair.benchmark_launch --gpu-uuid GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248`。
3. `python -u -B -m baseline_protocol_repair.launch --stage pilot --workers-per-gpu 2`。

实际调用均使用上述历史环境完整 Python 路径。路径指向已有本轮产物；重跑须换新私有目录和快照，不能覆盖现存结果。2进程/card依据 RESOURCE_BENCHMARK 的实测吞吐，不改 Batch16/FP32。每条件依次 M³Net → Train-only Difficulty → CMERC，模型独立初始化。

中断先核实 PID、日志及完整 checkpoint，再对同一源码/输入/配置/Teacher 使用 runner 的 `--phase train --resume`。调度器不自动恢复部分目录；仅加载权重不是完整续训。完整 selection 不可覆盖。调度器的存在性缓存不代替最终汇总的签名核验。

全部8项训练完成后，在可提交工作树执行 `python -B -m baseline_protocol_repair.report`，传入 `--private`、`--snapshot`、`--output` 和 `--phase1-root`。汇总器只读取聚合记录并哈希 checkpoint 字节，不加载其张量，不读取预测归档或原始标签文件。

## 公开边界

只公开新增代码/合成测试、协议、环境/源码/输入/产物哈希、各轮聚合损失/梯度/支持数、Validation 汇总。逐 Dialogue Difficulty、逐批日志、模型/Adam/RNG checkpoint 和逐话语预测留在私有目录。框架以安装版本及实际导入文件哈希锁定，不复制框架/数据二进制。

未知标签不产生直接监督，但保留的图和 GRU 上下文仍可间接影响已知话语，这是保留上下文的预期行为。历史特征、结果和原工作区修改均不覆盖。

实际训练入口及其运行依赖固定于源码提交 `ee2640af020ef862f43ca5bc3755e840a5e1e333`。快照还封存了当时未提交、未被训练导入的汇总脚本版本，其内容与 Git 状态均进入 SOURCE_GIT_CONTEXT；最终汇总器继续独立迭代，以 publication_code_sha256 另行签名。完整执行快照未被后续报告编辑改变。

Difficulty 使用所选 M³Net、eval 模式、每次单个完整 Train Dialogue（batch_size=1），沿用历史计算方式。标签相关 gap 的资格排除未知标签；原公式中的完整上下文长度和 speaker-slot 归一化仍保留，不将结构性上下文长度改成已知标签数量。

本轮修复的验收范围是新增 `baseline_protocol_repair` 训练协议。历史入口保留原行为用于复核旧实验；后续重训和学习率搜索必须沿用修复后的 Canonical mask 入口，不能直接运行旧的 cache-label 监督路径并称其已修复。

指标单位：PILOT_RESULTS / PER_SEED_VALIDATION CSV 中 W-F1、Macro-F1、Accuracy、ECE 均为0–1比例，NLL为未缩放的多分类负对数似然；Markdown表格将前四项乘100显示百分数，差值列为百分点。公开CSV统一使用LF换行，以便工作树与Git blob按同一字节核验。
