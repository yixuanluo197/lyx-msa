# CMERC availability-aware exploratory E2

**EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM**

This is a separately authorized exploration of technically accepted, unreviewed
Validation perturbations. The formal protocol and its pending human-review gate
remain unchanged. No Test data, CMERC forward/training, new perturbation or feature
extraction is used. Original Clean confidence C0 and original Clean correctness
are the only offset/target. E1 opens only after all E2 fits and OOF predictions.

The inherited source loader authenticates original archives and the f5c43c0
private descriptive assets. Text uses existing adjective mild; Audio/Visual use
the frozen primary condition aggregation; Visual is strictly V0. Missing values
remain NaN with an explicit observed mask. Fit-only masked sums do not turn
missing terms into observed zero features.

There are 23 predeclared primary models and four absolute-delta sensitivity
models. Full uses all12 signed/main features. No adaptive feature selection is
performed, so outer labels cannot select model columns. Each dataset/seed/outer
training fold has one shared parameter vector across all availability patterns.
Four cached Bias-only controls match the scheme's exact Text/Audio/Visual/Any
route and training cohort; they are not separate calibrators for T/TA/TAV patterns.

Use the existing local CPU calibration environment; no new dependencies:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -u -B \
  -m cmerc_availability_aware_exploratory.run \
  --source-root /data2/yb/paper/lyx-msa/CMERC \
  --private /data2/yb/paper/lyx-msa/CMERC/formal_modality_interference/local/cmerc_availability_aware_exploratory \
  --workers 4
```

Execute at base f5c43c0 plus the recorded new-code diff. An execution lock stores
the source hashes/snapshot, input hashes, dependencies and host. Compatible
completed dataset/seed jobs can resume from private hash-bound receipts. Existing
public report directories are never overwritten by the runner. After delivery,
use a fresh worktree at the base with these new files to reproduce the run.

Nested validation is outer LODO, inner3 Dialogue groups on the complete known-label
roster; all methods share these groups. Original L2 grids and Brier objective are
preserved. Two deterministic optimizer starts and historical larger-L2 tie rule
are used. Missing routed training classes, empty routed inner held folds or failed
optimization explicitly mark the entire model not estimable. Rows without selected
behavior return original C0 exactly. IEMOCAP's one unknown-label canonical row is
retained in the private availability manifest and excluded from correctness metrics.

Tests, using the existing pure-Python pytest installation:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B -c \
'import sys; sys.path.append("/home/yangbin/miniconda3/lib/python3.13/site-packages"); import pytest; raise SystemExit(pytest.main(["-q", "cmerc_availability_aware_exploratory", "cmerc_availability_aware_indicator_screening", "cmerc_behavior_indicator_screening", "cmerc_behavioral_reliability_calibration", "cmerc_behavior_attribution_ablation"]))'
```

Only aggregate metrics, coefficient stability, anonymous fold design, hashes,
reports, code and tests are public. Per-utterance labels/probabilities, complete
fold parameters and predictions stay private. All Seed results are reported;
shared Dialogues mean Seeds/folds are not iid significance-test samples. Every
claimed exploratory gain requires lower mean Brier and NLL with each improving
in at least4/5 Seeds against the same-route Bias-only. Every result requires
human label-preservation review and rerun before a final claim.
