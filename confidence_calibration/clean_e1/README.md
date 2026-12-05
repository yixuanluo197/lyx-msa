# Clean Baseline V1

使用 IEMOCAP D 和 MELD MinMax B 的原始 Validation-selected M³Net、CMERC 冻结预测，建立 20 个 Clean E1 正确概率映射。E0 是最大 Softmax 置信度。E1 是 `q = sigmoid(a + b*C)`。情绪类别始终来自原 Softmax 的 Top-1。

- [固定协议](protocol.json)
- [20 组冻结参数](E1_PARAMETERS.json)
- [实验结果与来源审计](../../reports/clean_e1_confidence_calibration/)

## 复算

从仓库根目录使用项目已有的 NumPy、SciPy、scikit-learn 与下游评估环境。源核验器从签名的实验记录定位本地资产；如资产存放在另一目录，使用 `--asset-root` 指定完整的对应资产根目录。复算需要原权重、配置、Clean 预测及其签名记录。

```bash
python -m confidence_calibration.clean_e1.experiment fit \
  --local confidence_calibration/clean_e1/local/replay \
  --parameters confidence_calibration/clean_e1/local/replay_parameters.json
python -m confidence_calibration.clean_e1.experiment test \
  --local confidence_calibration/clean_e1/local/replay \
  --parameters confidence_calibration/clean_e1/local/replay_parameters.json
python -m confidence_calibration.clean_e1.audit_metrics \
  --local confidence_calibration/clean_e1/local/replay \
  --parameters confidence_calibration/clean_e1/local/replay_parameters.json \
  --output confidence_calibration/clean_e1/local/replay_audit.json
python -m confidence_calibration.clean_e1.report \
  --results confidence_calibration/clean_e1/local/replay/results.json \
  --parameters confidence_calibration/clean_e1/local/replay_parameters.json \
  --output confidence_calibration/clean_e1/local/replay_reports
python -m pytest -q confidence_calibration/clean_e1/tests
```

`fit` 只在已知标签的 Clean Validation 上拟合，并生成 Leave-One-Dialogue-Out OOF。若某折拟合侧缺少正确或错误样本，该折独立记录，OOF 指标使用其余有预测的相同样本。所有拟合产物封存后，`test` 才能打开 Test 预测和标签。逐话语数组、标签与每折拟合记录写入忽略的 `local/`。复算使用新的本地输出目录。

## 复用冻结 E1

```python
import json
from pathlib import Path

from confidence_calibration.clean_e1.experiment import apply_e1

path = Path("confidence_calibration/clean_e1/E1_PARAMETERS.json")
parameters = json.loads(path.read_text())
# checkpoint_sha256 来自实际使用的冻结下游权重，c 是这组权重输出的最大 Softmax。
q = apply_e1(parameters, "MELD", "cmerc", 20261203, checkpoint_sha256, c)
```

后续配对实验对同一 Dataset、Model、Seed、Checkpoint 的 Clean 和 Corrupted 置信度应用同一组系数。两个条件的预测类别都保留原 Top-1。对每种干扰重新拟合会改变对照基线。

ECE、MCE 和 RMSCE 使用固定 15 个等宽置信度区间。第一个区间包括 0，其余区间左开右闭。Binary Brier 与 Binary NLL 的目标是预测正确性。仅 Binary NLL 将概率裁剪到 `[1e-15, 1−1e-15]`。AUPRC 使用 Average Precision 汇总 PR 曲线。汇报的标准差为五 Seed 样本标准差。
