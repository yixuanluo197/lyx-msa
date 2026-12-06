# CMERC Clean behavioral reliability calibration

`PRIMARY_MODEL=CMERC` · `PENDING_HUMAN_REVIEW`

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
