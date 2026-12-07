# CMERC availability-aware indicator screening

Canonical Validation only; **V0** visual; five original frozen CMERC seeds.
This delivery stops formal fitting because there are zero verified human-approved
perturbation versions. It completes descriptive recomputation from existing signed
predictions and preserves aggregate evidence of the stop.

No model is trained or forwarded, no perturbation or feature is generated, and no
Test archive is opened. E1 is an independently loaded existing OOF comparator.
The numerical core tests the proposed mask/standardization/routing contract; it
does not supply or claim a trained shared E2.

Run with the existing `multimodalerc310` environment, from this worktree:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B \
  -m cmerc_availability_aware_indicator_screening.run \
  --source-root /data2/yb/paper/lyx-msa/CMERC \
  --private /data2/yb/paper/lyx-msa/CMERC/formal_modality_interference/local/cmerc_availability_aware_indicator_screening \
  --e1-dir /data2/yb/paper/lyx-msa/CMERC/confidence_calibration/clean_e1/local
```

The private directory must already contain `PRECHECK_REVIEW_EVIDENCE.json` with
actual aggregate review counts and hashes. The runner rehashes its CSV/index
sources and refuses changed inputs or an existing report directory. This runner
is deliberately specific to the recorded pending-review stop; do not use it to
claim approved fitting after reviews change. A complete future review ingestion
must bind each decision to the exact physical edit/input hashes before fitting.

Historical definitions and loaders are reused from
`cmerc_behavior_indicator_screening` and
`cmerc_behavioral_reliability_calibration`. Original Clean C0 is read from the
frozen CMERC validation export, independently of E1. Fixed-condition variants
are reduced first; primary condition summaries then receive equal weight within
each available modality. Auxiliary strengths remain descriptive separate rows.
`delta_absolute` is taken after the relevant signed reduction. Missing raw
features remain NaN with an explicit mask; a genuine observed zero remains valid.

Outputs are under `reports/cmerc_availability_aware_indicator_screening/`.
The local utterance availability manifest, independent condition summaries and
small masked matrices are private.
Public outputs have aggregate statistics only; blocked model scores/coefficients
are blank, never zero or copied baseline values.

Tests (no real Test data):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/yangbin/miniconda3/envs/multimodalerc310/bin/python -B -c \
'import sys; sys.path.append("/home/yangbin/miniconda3/lib/python3.13/site-packages"); import pytest; raise SystemExit(pytest.main(["-q", "cmerc_availability_aware_indicator_screening", "cmerc_behavior_indicator_screening", "cmerc_behavioral_reliability_calibration/test_data.py", "cmerc_behavioral_reliability_calibration/test_six_weight_data.py"]))'
```

Five Seed repetitions share Dialogues and do not establish statistical significance.
No indicator/combination is selected from unreviewed descriptive observations.
