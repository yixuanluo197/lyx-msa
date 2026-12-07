# MELD DenseFace V0 / independent V3 / Official audit

`PENDING_HUMAN_REVIEW`

Base: `3a94eb112ae40c26fb183f85b199325e9dc98f52`.
Branch: `codex/meld-denseface-v0-v3-audit`.
Only MELD Canonical Train (9,989) and Validation (1,109) enter this audit.
The existing local `user23` visual-extraction server is retained. No CMERC,
E1 or E2 is trained or evaluated. DenseFace stays frozen and is used only for
inference. The explicitly requested visual-only linear classifiers fit on Train
and evaluate on Validation.

## Independent V3 definition

The previous final Combined archives inherit V0 vectors by design. They are
**never read as V3 features here**. `independent.py` authenticates all 11,098 raw
worker records against the base commit's published artifact digest, code,
protocol and checkpoint hashes. It recomputes selection and verifies that each
raw `combined` array equals pooling of the independent raw per-track embeddings.
Those raw pools were written before legacy acceptance was overridden, which is
why they are reusable; the final Combined arrays are not.

The former pipeline skipped the improved frontend on V0-valid standard
rejections. This audit fills exactly 1,610 such missing runs (Train 1,452,
Validation 158), using the same frozen improved frontend, TalkNet, Light-ASD and
342-dimensional DenseFace encoder. It does not repeat existing standard or
improved inference. After all completions, it rebuilds a fixed independent
donor set and performs one dialogue-local rescue pass. There is no V0-vector or
V0-validity fallback. Newly rejected rows remain explicitly invalid.

Numeric definitions and the unchanged base acceptance protocol are recorded in
`PROTOCOL.json`. Execution snapshots and all derived vectors stay private.

## Audit components

- `sources.py`: authenticates V0 and Official vectors, all row identities and
  original MELD labels. Official vectors are read only from the signed aligned
  `MELD/train.npz` and `MELD/validation.npz`, never the mixed-split pickle.
  No text or audio array is decompressed. Labels are cross-checked with the
  explicit original Train/Dev CSV files for the authorized linear diagnostics.
- `encoder.py`: samples 64 old-valid utterances by a label-blind hash and streams
  up to four historical gray crops each. It checks separate frozen Encoder
  instances at historical batch16 and V3 batch32, on CPU and a UUID-bound GPU.
  It separately reports cross-device numerical error and a controlled two-stage
  pooling-roundoff comparison. This experiment does not replace native-pipeline
  crop/track comparisons or reconstruct V0 feature arrays.
- `geometry.py`: replays only the original V0 frontend for all 4,457 old-valid
  utterances. Complete gray64 bytes and reasons must match authenticated old
  archives before replay metadata is used. It does not encode DenseFace or run
  ASD. Exact original utility definitions are loaded through the existing AST
  whitelist plus three frozen helper definitions, avoiding the unused historical
  ONNX dependency and unrelated Test-store globals.
- `geometry_statistics.py`: compares normalized selected boxes on nearby source
  times with one-to-one matching within 0.125 seconds. It reports frame-weighted
  and utterance-weighted IoU separately, unmatched frames and unverifiable cases.
  Local tracking indices are never compared as shared identity labels. Standard
  V0/V3 alignment uses the same frozen function; improved SFace fallback events
  are reported at their recorded observation scope. Pixel alignment error is
  unavailable when all selected V3 gray crops were not cached; it is not filled
  with zero. Geometric overlap is not human matching accuracy.
- `statistics.py`: same-key cosine, row/dimension Pearson, L1/L2, relative error,
  covariance and CKA, plus per-dimension distributions and Train/Validation
  drift. Undefined norms/variances and empty cohorts are explicit. Shared bins
  are fitted on Train only, with both overflow tails retained.
- `linear.py`: fixed RidgeClassifier (`alpha=1`, `solver=lsqr`) after separate
  Train-only StandardScalers on identical paired rows, and `sqrt(342)` feature
  normalization, following the existing repository diagnostic. Comparisons A,
  B and the supplementary three-way intersection have separate cohorts. The A
  cross-representation rows reuse the training source's scaler and classifier
  unchanged; they are linear drop-in proxies, not CMERC predictions. No weights
  or individual predictions are published. There is no hyperparameter search.

V0/V3 common, old-only, new-only and both-invalid groups remain separate. The B
primary comparison uses the full Official/V3 joint-valid intersection; V0-based
strata are supplementary. Official is a reference representation with historical
weights/preprocessing not bound to the LYX checkpoint, not dimensionwise truth.
Low cosine alone cannot establish that V3 failed.

## Reproduction in the recorded environment

Existing assets must be present and authenticated; the audit does not regenerate
historical interference data or overwrite feature archives. Reuse the Python
3.10 `multimodalerc310` environment, PyTorch 2.2.2+cu121, NumPy 1.24.3,
SciPy 1.15.3, OpenCV 4.10.0 and scikit-learn 1.3.2. No package was installed.

```bash
V3A_PYTHON=/home/yangbin/miniconda3/envs/multimodalerc310/bin/python
V3A_SOURCE=/data2/yb/paper/lyx-msa/CMERC
V3A_PRIVATE="$V3A_SOURCE/formal_modality_interference/local/meld_denseface_v0_v3_audit"

# Freeze the computation/metric definitions and run or verify the actual
# same-crop experiment. On first use this performs frozen DenseFace inference.
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
"$V3A_PYTHON" -B -m meld_denseface_v0_v3_audit.run \
  --source-root "$V3A_SOURCE" --private "$V3A_PRIVATE" --prepare-only \
  --encoder-gpu 0 --encoder-gpu-uuid GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248

# CPU provenance-only plan; performs no new model inference.
"$V3A_PYTHON" -B -m meld_denseface_v0_v3_audit.independent \
  --phase plan --source-root "$V3A_SOURCE" --private "$V3A_PRIVATE"

# Full V0 geometry replay; a limited run is technical verification only.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
"$V3A_PYTHON" -u -B -m meld_denseface_v0_v3_audit.geometry \
  --source-root "$V3A_SOURCE" --private "$V3A_PRIVATE" --workers 8

# One independent completion shard. Use the recorded physical UUID for each
# other shard/GPU, and inspect current resource availability before launch.
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
"$V3A_PYTHON" -u -B -m meld_denseface_v0_v3_audit.independent \
  --phase complete --source-root "$V3A_SOURCE" --private "$V3A_PRIVATE" \
  --num-shards 4 --shard-index 0 --workers 2 --gpu 0 \
  --gpu-uuid GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248
```

All four unlimited completion receipts and the full geometry receipt are needed.
The 4-worker GPU capacity check was reduced to 2 workers per GPU for the actual
run after unrelated jobs consumed 7–8 GiB per 12 GiB GPU. Batch size, frame rate,
model weights, acceptance rules and server assignment were unchanged. Private
registries preserve commands, UUIDs, process IDs, logs and resource rationale.

The actual same-crop experiment is `encoder.run_check`, called by `--prepare-only`
with authenticated assets and `CUDA_VISIBLE_DEVICES=0`, physical GPU0 and its
recorded UUID. This mode freezes the eight computation/configuration source
hashes in `AUDIT_LOCKED_INPUT_POLICY.json`; `run.py` checks this snapshot.
After the full jobs and encoder check finish:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
"$V3A_PYTHON" -u -B -m meld_denseface_v0_v3_audit.run \
  --source-root "$V3A_SOURCE" --private "$V3A_PRIVATE" \
  --output reports/meld_denseface_v0_v3_audit
```

Raw independent feature archives, case-level metadata, crop/frame references,
emotion labels and audit checkpoints remain under the private root. The public
`UTTERANCE_ALIGNMENT_AUDIT.csv` contains aggregate counts and key digests, not a
per-utterance roster. `FEATURE_DISTRIBUTION.csv` contains aggregate per-coordinate
statistics, not individual feature vectors. Public source hashes for completion
caches are summarized by an ordered digest rather than individual case names.

Tests use synthetic arrays except the separately recorded real encoder and
media-replay checks. The existing base environment's pure-Python pytest was
reused from `/home/yangbin/miniconda3/lib/python3.13/site-packages`, appended after
the Python3.10 environment's own packages, with plugin autoload disabled. With
pytest installed directly in the selected environment, its normal module entry
point is equivalent. No real Test media, labels or feature archives enter this
audit. Public outputs remain `PENDING_HUMAN_REVIEW`: dataset emotion labels and
technical acceptance do not supply human target-face/speaking ground truth.
