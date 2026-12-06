# Frozen CMERC behavior attribution

`PENDING_HUMAN_REVIEW` · Clean correctness · Validation only

Base: `ea94f556f3f62fa5c27abe98bc9d74cdeca1731d`.

This package reuses the signed CMERC behavior loader, frozen condition
aggregation, Brier optimizer, original Dialogue grouping, and historical
calibrator parameters. It never runs the base model or regenerates perturbations.
Missing signed archives, references, or mismatched rosters fail the run.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u \
  -m cmerc_behavior_attribution_ablation.run \
  --stage /path/to/formal_modality_interference/local \
  --e1-dir /path/to/confidence_calibration/clean_e1/local \
  --raw-roster /path/to/features_reconstructed/train_validation_input_manifest.jsonl \
  --workers 6 \
  --aggregate-checkpoint /tmp/cmerc-attribution-aggregates.json \
  --output reports/cmerc_behavior_attribution_ablation
```

Use an empty output directory. `--model-source-root` can relocate the original
signed CMERC Validation NPZ archives without changing their relative paths or
hashes. No Test archive is required. The E1 loader opens only the existing
Validation OOF after every new calibration fit is complete. E1 is excluded from
all behavior matrices, folds, losses and hyperparameter selection.

- A: six one-feature JS/D models.
- B: three modality-specific JS+D models on the common cohort, plus each
  modality's full observed primary-condition cohort and its own Bias-only.
- C: JS-only and D-only; JS+D replays the frozen six-weight parameters.
- D: five direct mu/delta models; signed/absolute lambda models replay the
  existing bidirectional parameters. Absolute delta is taken after the frozen
  aggregation, exactly as in the original lambda implementation.

All new fits use train-only mean/std, a fixed Clean logit offset, an unpenalized
intercept, mean Binary Brier plus half-L2 weight penalty, outer LODO and inner
three Dialogue folds. Each dataset retains its existing L2 candidates. The
fitter is adapted from the previously existing modality-ablation implementation;
a regression test verifies numerical agreement with the original six-weight
fitter, including inner-fold membership and selected L2.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest \
  cmerc_behavior_attribution_ablation \
  cmerc_behavioral_reliability_calibration \
  cmerc_behavior_indicator_screening -q
```

The optional checkpoint contains only aggregate metrics and anonymous parameters.
The `.fitted.json` checkpoint is written before baseline replay and diagnostics.
Keep both outside Git. Public outputs contain no per-sample correctness targets,
Softmax vectors, raw media, weights or feature caches.

The report's descriptive gain rule requires lower mean Brier and NLL and an
improvement in each loss on at least four of five seeds. Seeds share Dialogues;
no independence or statistical significance is claimed. Feature correlations
and linear partial correlations describe associations only.

Verify the publication inventory from the repository root:

```python
from hashlib import sha256
import json
from pathlib import Path

root = Path.cwd()
inventory = json.loads((root / "reports/cmerc_behavior_attribution_ablation/SHA256_MANIFEST.json").read_text())
for name, expected in inventory["files"].items():
    assert sha256((root / name).read_bytes()).hexdigest() == expected, name
```
