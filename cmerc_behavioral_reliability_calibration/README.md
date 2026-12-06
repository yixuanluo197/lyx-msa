# CMERC Clean behavioral reliability calibration

`PRIMARY_MODEL=CMERC` · `PENDING_HUMAN_REVIEW`

The current design runs six standardized JS/D coefficients (two per single modality), without an outer modality weighting layer. Both the full model and the featureless bias baseline minimize Brier on the training dialogues. Existing Clean-E1 OOF scores enter the report after the new fits are complete.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m cmerc_behavioral_reliability_calibration.six_weight_run \
  --stage /path/to/signed/formal/validation \
  --e1-dir /path/to/clean_e1/local \
  --raw-roster /path/to/signed/train_validation_input_manifest.jsonl \
  --workers 4 \
  --output /path/to/empty/report-directory
```

Use `--model-source-root` if original signed CMERC Validation prediction archives were relocated. Keep the original repository-relative archive paths recorded in the signed source registry under that root.

[Current six-weight results](../reports/cmerc_behavioral_reliability_calibration/six_weight_revision/FINAL_REPORT.md)

## Bidirectional CaliDist follow-up

This experiment adds one standardized CaliDist reliability term to the Clean logit. Signed and absolute confidence change are fitted separately. The primary incremental comparison uses the matched Brier Bias-only calibration, and the existing E1 OOF scores provide the Clean-only performance benchmark on the same evaluation utterances.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m cmerc_behavioral_reliability_calibration.bidirectional_calidist_run \
  --stage /path/to/signed/formal/validation \
  --workers 6 \
  --output /path/to/empty/report-directory
```

Use the original signed asset layout with NumPy and SciPy. The runner authenticates the original CMERC Validation archives, replays the pinned Bias-only fits, and reuses the E1 and original CaliDist aggregates. It saves aggregate metrics and Dialogue fold parameters.

[Bidirectional CaliDist results](../reports/cmerc_behavioral_reliability_calibration/bidirectional_calidist/FINAL_REPORT.md)

## Historical experiment

The original `run` entry point and already signed reports below are retained for reproduction of commit `9484d8371997d728bf6fee9454cd462996c2ba07`.

The target is original Clean Top-1 correctness. All calibrators use Clean confidence as their adjustment target and derive behavioral indicators from previously signed Validation interventions. The existing Clean-E1 Validation OOF is paired by identity and compared independently.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m cmerc_behavioral_reliability_calibration.run \
  --stage /path/to/signed/formal/validation \
  --e1-dir /path/to/clean_e1/local \
  --raw-roster /path/to/signed/train_validation_input_manifest.jsonl \
  --workers 6 \
  --output /path/to/empty/report-directory
```

The runner uses the pinned formal interference and Clean-E1 receipts. It authenticates signed archives and publishes only aggregate metrics, fold parameters, and opaque provenance hashes. The original labels supervise Clean correctness. Corrupted label preservation remains pending. Python, NumPy, SciPy and Matplotlib are sufficient.

[CaliDist publication](https://proceedings.mlr.press/v306/jawad26a.html) · [Run report](../reports/cmerc_behavioral_reliability_calibration/FINAL_REPORT.md)
