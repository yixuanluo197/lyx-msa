# CMERC Test 选轮诊断

在 IEMOCAP D 和 MELD MinMax B 上，用逐轮完整 Test 评价量化只对 CMERC 改为 Test W-F1 选轮的影响。两组各使用五个相同 Seed。M³Net 分数直接引用归档的 Validation-selected Test 指标。

**本诊断的 Test 分数参与选轮，适合衡量选轮造成的分数变化。正式泛化性能继续引用原 Validation-selected 结果。** [实验协议](PROTOCOL.md)

## 阅读结果

- [最终报告](reports/FINAL_REPORT.md)包含两库的五 Seed 均值、样本标准差、选轮差、轨迹差及校准变化。
- [全部对照](results/VALIDATION_VS_TEST_SELECTION.csv)包含逐 Seed 指标、配对差、均值和样本标准差。
- IEMOCAP D 的 [80 轮指标](iemocap_d/EPOCH_METRICS.csv)、[五条曲线](iemocap_d/TEST_WF1_CURVES.svg)、[选轮](iemocap_d/SELECTED_EPOCHS.csv)和 [Seed 汇总](iemocap_d/SEED_SUMMARY.csv)。
- MELD MinMax B 的 [40 轮指标](meld_minmax_b/EPOCH_METRICS.csv)、[五条曲线](meld_minmax_b/TEST_WF1_CURVES.svg)、[选轮](meld_minmax_b/SELECTED_EPOCHS.csv)和 [Seed 汇总](meld_minmax_b/SEED_SUMMARY.csv)。
- [原始资产](manifests/SOURCE_ASSETS.json)、[逐 Seed 配置](manifests/DIAGNOSTIC_CONFIG.json)和 [SHA-256 汇总](manifests/SHA256_MANIFEST.json)绑定本轮结果及已冻结的历史来源。大型权重、每轮运行日志、逐话语预测和含标签文件留在 `local/`。

## 在原实验机执行

以下命令从仓库根目录执行，依赖原归档和 `cmerc-xp-repro` 环境。校验脚本会生成来源清单。归档的物理 GPU 空闲时，调度脚本在各 Seed 原 GPU 上启动对应的 CMERC 训练。对应输出已存在时，入口停止以保留原记录。

```bash
venv=/data2/yb/conda_envs/cmerc-xp-repro
cuda_libs=$(find "$venv/lib/python3.10/site-packages/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib | sort | paste -sd:)
export LD_LIBRARY_PATH="$cuda_libs:$venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$venv/bin/python" -uB -m cmerc_test_selection_diagnostic.scripts.audit_assets
"$venv/bin/python" -uB -m cmerc_test_selection_diagnostic.scripts.run_diagnostic
```

来源清单已存在时，可直接查看并使用该清单。只有新的诊断运行目录才启动完整队列。

## 从已完成的运行重生成报告

从仓库根目录执行以下命令。绘图使用 Matplotlib，离线汇总只读取指标记录、签名及模型文件摘要。用 `--out` 指定新的输出目录可以保留已发布报告。

```bash
python -B -m cmerc_test_selection_diagnostic.scripts.generate_report \
  --out cmerc_test_selection_diagnostic/local/report_replay
```
