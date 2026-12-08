# CMERC piecewise bidirectional calibration

**EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM**

This separately authorized experiment preserves the formal pending-review gate.
It calibrates original Clean confidence with D_pred and μ from independently
perturbed Text, Audio and V0 Visual inputs. There is no joint raw-input edit, no
CMERC training, no expanded coverage, and no E1 input to E2.

The only learned piecewise parameters are α and the selected standardized behavior
weights. β=1. With t=Σmask*w*z−α and s=sigmoid(t), prediction is 2*s*C0 for
s≤0.5, or C0+(1−C0)*(2*s−1) otherwise. C0 is never logit-transformed by this
model. All-invalid selected indicators return original C0 exactly. The separate
Logit comparator is frozen on the same Validation inputs and route.

Validation uses outer LODO and inner three Dialogue folds, original L2 ranges,
Binary Brier+L2, train-fold observed-only standardization and all five original
Seeds. D+μ is the prespecified candidate; protocol.py records the Validation-only
simplification rule and Brier-nearness threshold1e-4. When no method qualifies,
D+μ remains exploratory rather than being declared selected-effective.

## Original staged execution

Use the existing `multimodalerc310` environment and a worktree at base
`1675716fcf93bf3af62c999cd821ae7a0499e082` with this new package. Set `repo`,
`source_root` and an isolated experiment `private` directory explicitly. The
following are the execution stages, not instructions to overwrite the completed
one-shot experiment:

```python
from pathlib import Path
from cmerc_piecewise_bidirectional_calibration import validation
repo = Path.cwd()
source_root = Path('/data2/yb/paper/lyx-msa/CMERC')
private = source_root / 'formal_modality_interference/local/cmerc_piecewise_bidirectional_calibration'
validation.run(source_root, repo, private, workers=4)
```

Only after `FREEZE_LOCK.json` exists may the label-blind Test audit/inference run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -u -B \
  -m cmerc_piecewise_bidirectional_calibration.launch_missing \
  --source-root /data2/yb/paper/lyx-msa/CMERC \
  --private /data2/yb/paper/lyx-msa/CMERC/formal_modality_interference/local/cmerc_piecewise_bidirectional_calibration
```

The persistent launcher restores only compatible jobs, skips hash-verified complete
receipts and never retrains CMERC. Test source projections skip label-bearing JSON
values and request only approved NPZ members. Existing perturbations/features are
reused; missing frozen-CMERC responses are inferred without supervision.

```python
import json
from cmerc_piecewise_bidirectional_calibration import test_inputs, heldout_run
audit = test_inputs.audit_test_sources(source_root, repo, private)
receipts = json.loads((private/'NN_FULL_RECEIPTS.json').read_text())
supplements = {(key.split('/')[0], int(key.split('/')[1])): Path(value)
               for key, value in receipts.items()}
jobs, source, availability = test_inputs.assemble_blind_inputs(audit, supplements)
heldout_run.predict(jobs, source, availability, private)
# The only real Test-label evaluation entry point, after all ten seals:
heldout_run.evaluate(source_root, repo, private)
```

Validation refuses an already frozen experiment, prediction refuses existing
exports/seals, and evaluation refuses its existing evaluation lock. Do not rerun
these immutable stages to tune against Test. The recorded post-seal ID-type
alignment repair preserved predictions, parameters and the first label-read time;
its receipt is included in publication provenance.

## Publication from sealed results

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B \
  -m cmerc_piecewise_bidirectional_calibration.delivery \
  --source-root /data2/yb/paper/lyx-msa/CMERC \
  --private /data2/yb/paper/lyx-msa/CMERC/formal_modality_interference/local/cmerc_piecewise_bidirectional_calibration
```

`delivery.publish_run` authenticates freeze/prediction/evaluation handoffs and
reuses only sealed Test aggregate statistics. It opens no Test labels and decodes
no Test probability arrays. It reloads signed Validation-only sources to authenticate
the exact historical Logit fold controls and aggregate coefficient stability. It
performs no fitting. Frozen parameter bytes are copied exactly. Optional private
independent verification, visual QA, environment, test XML and scientific notes
are bound by hashes in the public manifest. Publishing can be repeated to refresh
verification documentation without re-evaluating Test or refitting any model.

Reports go to `reports/cmerc_piecewise_bidirectional_calibration/`. Only code,
tests, parameters, aggregate tables/15-bin sufficient statistics and hashes are
public. No raw labels, utterance keys, complete probability distributions, media,
weights or private caches are uploaded. Reliability curves pool five Seeds
descriptively; Seeds and overlapping folds are not iid significance-test samples.

## Tests and environment

No dependencies were installed. The complete repository suite uses the existing
Parselmouth0.4.7/Praat6.1.38 binary and the existing pure-Python pytest installation:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B -c \
'import sys; sys.path.insert(0,"/data2/yb/paper/lyx-msa/CMERC/audio_pilot/local/deps"); sys.path.append("/home/yangbin/miniconda3/lib/python3.13/site-packages"); import pytest; raise SystemExit(pytest.main(["-q", "--import-mode=importlib"]))'
```

Use only the project test scope when reproducing in an environment without all
historical optional assets. `ENVIRONMENT.json` and JUnit hashes document the actual
validated runtime and test scope. All positive and negative outcomes are retained;
human review must precede any final claim.
