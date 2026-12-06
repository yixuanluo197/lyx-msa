# CMERC E2-V1 screening

`PRIMARY_MODEL=CMERC` · `E2_V1_ORIGINAL_LABEL_SUPERVISION` · `PENDING_HUMAN_REVIEW`

Run in an existing NumPy, SciPy, Matplotlib environment using the private signed Validation archives and original Train/Validation roster. The runner verifies the pinned historical manifest and assembles only CMERC observations. It writes public aggregates and fold model parameters to an empty output directory.

```sh
OPENBLAS_NUM_THREADS=1 python -B -m cmerc_behavior_indicator_screening.run \
  --stage /path/to/private/formal_modality_interference/local \
  --raw-roster /path/to/signed/train_validation_input_manifest.jsonl \
  --output /path/to/empty/report-directory
```

The source archives contain records from the historical dual-model run. File digests cover the original bytes. Only CMERC predictions are decoded and evaluated. The process uses the original labels as exploratory supervision and writes no individual observations or probabilities.

[Run report](../reports/cmerc_behavior_indicator_screening/FINAL_REPORT.md) · [Model comparison and recommendation](../reports/cmerc_behavior_indicator_screening/E2_DESIGN_DECISION.md)
