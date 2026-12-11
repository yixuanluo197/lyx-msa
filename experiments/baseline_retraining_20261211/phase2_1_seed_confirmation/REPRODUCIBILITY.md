# Phase 2.1 复现入口与私有产物

本轮源于 Phase 2 交付提交 cddf719dec5069ad56042cbf126937c13a6939de。新增实现位于 `baseline_seed_confirmation/`，没有修改任何 Phase 2 历史代码或报告。protocol.json列出全部16个新增任务、固定参数、官方Seed来源和40个不变训练依赖签名。

- 工作树：`/data2/yb/paper/.lyx-baseline-phase2-seed-confirmation-20261211`。
- 新运行根：`/data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211`。
- 真实执行快照：运行根下 `execution_source/`，commit `1635e3901991566ad06329c9b7e4e3460836902f`。
- 每组产物：运行根下 `official/`（IEMOCAP1475/MELD67137）及 `additional/`（两库20261204）。其下 `cases/<dataset>/<objective>/smoke/<model>`、`runs/<model>` 和 `difficulty.json` 沿用Phase2布局。
- 复用结果：`/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2`，只读复核，未重新训练20261203。
- 特征只读根：`/data2/yb/paper/lyx-msa/CMERC`。未改特征或提取器。

使用既有 `/data2/yb/conda_envs/cmerc-xp-repro/bin/python`。Python启动前设置：

```bash
export LD_LIBRARY_PATH=/data2/yb/conda_envs/cmerc-xp-repro/lib/python3.10/site-packages/nvidia/cusparse/lib:/data2/yb/conda_envs/cmerc-xp-repro/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
```

用 `baseline_protocol_repair.provenance.freeze_source` 创建新快照，配置为 `baseline_seed_confirmation/protocol.json`，额外元数据也包括该文件；环境使用本目录ENVIRONMENT_MANIFEST。入口为 `baseline_seed_confirmation.runner` 与 `baseline_seed_confirmation.launch`。冻结函数拒绝覆盖现有快照；重跑必须另建根目录。快照禁止写pycache、日志或产物，使用Python `-B`。

在不可变快照目录执行 `python -u -B -m baseline_seed_confirmation.launch`，分别指定 `--stage smoke` 与 `--stage pilot`，共同参数：

```text
--snapshot /data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211/execution_source
--source-root /data2/yb/paper/lyx-msa/CMERC
--private /data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211
--workers-per-gpu 2
--concurrency-reference /data2/yb/paper/.lyx-baseline-phase2-seed-confirmation-20261211/experiments/baseline_retraining_20261211/phase2_protocol_repair/RESOURCE_BENCHMARK.json
```

16项Smoke完整通过后才可开始Pilot。调度器按M³Net→Train-only Difficulty→CMERC依赖运行24个训练/难度任务，绑定本地健康GPU UUID。它复用Phase2签名并发证据并复查资源，保留PID/命令/日志/失败原因，拒绝覆盖完成产物、错误签名、活跃重复任务和不完整输出目录。

单项恢复须先确认没有重复进程，使用同一源码/输入/配置/Teacher下完整checkpoint，然后调用 `python -u -B -m baseline_seed_confirmation.runner --replicate <official|additional> --phase train --resume` 并附上原worker参数；其 `--private` 为运行根对应replicate子目录。只加载权重不能称为完整续训。

后处理在可提交工作树使用 `baseline_seed_confirmation.report`，核验各Seed组对应的新/旧源码锁、每份配置、实际导入、完整预算、最早Val最佳轮和Teacher后才发布。公开CSV用LF；逐Seed分类指标与ECE为0–1比例，Markdown表格转成百分数，NLL不缩放，SD为ddof=1。归档仅发布代码、合成测试、聚合统计/报告与哈希，逐样本、标签、特征、checkpoint和大型日志留在私有目录。

本轮完整后处理调用（在可提交工作树，使用既有Python或纯stdlib解释器）：

```bash
python -B -m baseline_seed_confirmation.report \
  --private /data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211 \
  --snapshot /data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211/execution_source \
  --phase2-private /data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2 \
  --phase2-snapshot /data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2/execution_source \
  --phase2-reports experiments/baseline_retraining_20261211/phase2_protocol_repair \
  --output experiments/baseline_retraining_20261211/phase2_1_seed_confirmation
```

结果文件已发布时，汇总器拒绝覆盖；重新验证可调用collect_all而不写报告。训练/统计代码、冻结协议、环境和报告均以SHA绑定，最终科研判断补充另经算术复核后纳入报告哈希。全部24行/1200轮中，16行/800轮为本轮新增，8行/400轮来自Phase2原封复用。127项测试通过。
