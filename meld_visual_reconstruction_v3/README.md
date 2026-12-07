# MELD visual reconstruction V3

`PENDING_HUMAN_REVIEW`

This implementation reconstructs **MELD Canonical Train (9,989) and Validation
(1,109)** visual inputs. It does not train CMERC, E1, E2, DenseFace or either
active-speaker detector. Existing text, audio and visual stores are immutable.
New feature archives and review materials stay outside Git.

## Versions and input contract

The work starts at `0a910b3ccb4c1358e8f440e14aaedd1e7ed8decf` on branch
`codex/meld-visual-reconstruction-v3`. `assets.py` authenticates the existing
Train/Validation rosters, media, matching protocol, old crop archives and frozen
DenseFace dependencies. Its returned media/identity projection excludes emotion labels and transcripts;
the signed Train/Validation JSON roster itself contains supervision fields.

| Component | Official version / checkpoint SHA-256 |
| --- | --- |
| [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) | commit `6d6821479af485e251c4991487e40573b42181b4`; AVA checkpoint `a83d7e88c46633ebd06025337512a7d78edd8ebb8981b148b702c02de767a4e0` |
| [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) | commit `ed38c232de5efe0261dbd68627c0ade7cdfe14eb`; AVA checkpoint `d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317` |

Both repositories use MIT licenses. Upstream source and weight acquisition
receipts are retained privately and summarized by hashes in the public manifest.
The selected models are AVA checkpoints; TalkNet's demo TalkSet checkpoint is
not used. [AVA](https://research.google.com/ava/) describes movie clips, whereas
[MELD](https://affective-meld.github.io/) derives from Friends. These declarations
do not constitute exhaustive source-content or identity deduplication. Undeclared
pretraining overlap remains a risk.

The existing local `user23` visual-extraction server and Python environment were
reused: Python 3.10.20, PyTorch 2.2.2+cu121, NumPy 1.24.3, OpenCV 4.10.0,
SciPy 1.15.3, python_speech_features 0.6, and the previously pinned FFmpeg binary.
No additional package was installed. Local physical GPUs 0–3 were bound by UUID;
each hosted four worker processes after a capacity check. The execution registry
and four shard receipts record physical UUIDs, commands, parent PIDs, code hashes,
environment and completion counts. This run does not use `biggpu`.

## Frozen computation

`PROTOCOL.json` was fixed before confirmation inference. A development-only
revision changed the spatial ASD crop from demo context geometry to the official
AVA bounding rectangle convention. The original development outputs are retained
separately. No acceptance threshold was changed after confirmation started.

1. Decode source media at 25 fps and mono 16 kHz int16 PCM. Reuse the exact
   authenticated historical decode/alignment utility definitions without
   executing unrelated historical ONNX or Test-store globals.
2. Detect shots and faces. The standard frontend uses 512×288 detections every
   five frames and IoU assignment. The improved frontend uses 768×432 every
   three frames, shorter tracks, Hungarian assignment with appearance, and a
   logged SFace alignment fallback. Tracking never crosses a detected shot cut.
3. Interpolate bounding boxes between observed detections, then crop the actual
   source frame to a gray 112×112 AVA face. Feed official MFCC audio and full
   temporal sequences to the frozen ASD models. No 8 fps crop cache is reused
   as an ASD input. Audio/video decoding shares source bounds; there is no
   learned time-offset correction in this version.
4. TalkNet's spatial frontend is chunked with a two-frame halo; Light-ASD's
   frontend uses six (three temporal convolutions of radius two). Full temporal
   attention/TCN or BiGRU and audio are preserved. Actual official-model tests
   verify equivalence, including long sequences and an insufficient-halo
   negative control.
5. Select active tracks using the declared raw-logit, speaking-fraction, margin,
   known-identity conflict and cross-shot identity checks. The two-model
   combination requires agreement and tries the improved frontend when the
   standard route fails on an originally rejected utterance. No largest-face
   fallback is used.
6. Encode only observed aligned 64×64 face crops with frozen DenseFace, at most
   32 per track. Pool in float64 and export float32 vectors of dimension 342.
   ASD interpolation does not create DenseFace observations.
7. Finalization may rescue rejected cases using fixed strong two-model donors
   from the same dialogue and canonical speaker. Each donor utterance contributes
   one compatible pooled identity; require two distinct **other** utterances.
   No recursive donor bootstrap or global named-template training is allowed.

The combination retains every original V0 accepted vector bit-for-bit. Its
100% retention is an explicit policy, not renewed evidence of matching accuracy.
The new independent technical mask does not intersect with official validity;
the old official-AND-rebuilt count is separately reported. Every new archive
has a separate human-approval field initially false.

## Reproduction

The source root must contain the existing authenticated assets. Missing assets
are an error; this workflow does not regenerate historical inputs. Keep media,
weights, SFace identities, case-level records and features in a private directory.
The full run uses a separate namespace from development pilots.

```bash
V3_PYTHON=/home/yangbin/miniconda3/envs/multimodalerc310/bin/python
V3_SOURCE=/data2/yb/paper/lyx-msa/CMERC
V3_PRIVATE="$V3_SOURCE/formal_modality_interference/local/meld_visual_reconstruction_v3/final"

# One of the four independent shards; use its actual physical GPU UUID.
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
"$V3_PYTHON" -u -B -m meld_visual_reconstruction_v3.run \
  --source-root "$V3_SOURCE" --private "$V3_PRIVATE" --phase full \
  --num-shards 4 --shard-index 0 --workers 4 --gpu 0 \
  --gpu-uuid GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248
```

Other shards use indices/physical GPUs 1, 2 and 3. The receipt lookup reads
`V3_PRIVATE/upstream/{talknet,light-asd}/upstream_receipt.json`; the actual final
namespace links to the already downloaded parent `upstream` tree. On another
authorized setup, use the official pinned checkouts and checkpoints with:

```bash
"$V3_PYTHON" -B -m meld_visual_reconstruction_v3.prepare_upstream \
  --manifest reports/meld_visual_reconstruction_v3/VISUAL_FEATURE_MANIFEST.json \
  --talknet-repo /path/to/TalkNet-ASD \
  --talknet-weights /path/to/pretrain_AVA.model \
  --light-asd-repo /path/to/Light-ASD \
  --light-asd-weights /path/to/pretrain_AVA_CVPR.model \
  --dest "$V3_PRIVATE"
```

This verifies source commits, all published source hashes and checkpoint bytes,
then creates compatible private receipts. It does not download, load models,
open datasets or overwrite different receipts. This path was also checked with
the actual official assets.
A `--limit` run is a resource benchmark, never a completed full experiment.
Case caches are checked by protocol/code/media input signatures before reuse.
The authenticated 81-case historical Validation matcher diagnostic subset is
also reused during finalization, with its original selection bias retained; it
cannot estimate failure rates for all Validation utterances.
Finalization requires all four unlimited completion receipts and all 11,098
canonical cases. After all shards finish, finalize the authenticated caches:

```bash
"$V3_PYTHON" -B -m meld_visual_reconstruction_v3.finalize \
  --source-root "$V3_SOURCE" --private "$V3_PRIVATE" \
  --output reports/meld_visual_reconstruction_v3
```

This exports private features, prepares private blinded review packets and
publishes the seven aggregate report files. Existing review answers and prior
artifacts are protected against overwrite. For report-only revisions, reuse the
private `postprocess/SUMMARY_CHECKPOINT.json` through `report.publish`, without
resampling the blind packet or rerunning inference.

Tests use synthetic rosters and inputs except explicit official-checkpoint
adapter equivalence tests. Set `TALKNET_REPO` and `TALKNET_WEIGHTS` to enable
the optional TalkNet weight tests; set `LIGHT_ASD_REPO` and `LIGHT_ASD_WEIGHTS` to enable the optional
Light-ASD real-checkpoint and dual-model checks. Synthetic adapter tests have no
weight requirement. Run with the recorded Python 3.10 environment. The local
validation reused the already installed base environment's pure-Python pytest
by appending `/home/yangbin/miniconda3/lib/python3.13/site-packages` after the
Python 3.10 environment's own packages, with plugin autoload disabled. It did
not install or replace packages. The complete relevant suite is:

```python
import sys
sys.path.append('/home/yangbin/miniconda3/lib/python3.13/site-packages')
import pytest
raise SystemExit(pytest.main([
    '-q', '--import-mode=importlib',
    'meld_visual_reconstruction_v3', 'meld_visual_coverage_expansion',
    'extractor_reconstruction_v2/formal/speaker/test_inference.py',
]))
```

Run this with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and the four official-weight
environment variables set. With pytest directly installed in the selected
environment, its normal module entry point is equivalent. The JUnit and text
test logs stay private; the public manifest records their hashes and outcome.
The single pre-existing `HypergraphConv.py` invalid-escape deprecation warning
does not affect these checks. No project lint or type-check configuration or
standalone linter is installed here; syntax compilation, integrity checks and
the relevant unit suites are recorded explicitly.

## Quality and interpretation

Dialogue-hash partitions separate development from independent confirmation.
The blinded sample covers newly accepted, originally accepted and still
rejected cases. Two reviewers must independently inspect identity, speaking,
track switches and crop quality. Until completed labels exist, matching
accuracy, added-sample correctness, reliable coverage and their confidence
intervals are **not estimable**. Algorithm rejection is not proof of target
invisibility or intrinsic unrecoverability. Missing source media is recorded
separately. Count/coverage statistics describe the entire fixed roster, so they
do not need fabricated sampling error bars or significance tests.

During initial asset location a wildcard inspection parsed two Test-named
stage JSON files and printed their top-level keys. Nested Test values cannot be
ruled out; this access incident is disclosed in the report. Those files did not
enter candidate development, threshold selection or evaluation. All subsequent
loaders use explicit Train/Validation paths. Do not describe the entire session
as having had zero Test access.

Public results live in `reports/meld_visual_reconstruction_v3/`. The SHA inventory
covers public aggregates and this implementation/configuration. It never embeds
raw media, face crops, identities, checkpoints or case-level tokens/labels.
