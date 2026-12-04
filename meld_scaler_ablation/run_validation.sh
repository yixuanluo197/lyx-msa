#!/usr/bin/env bash
# Launch only the MinMax branch of the existing MELD audio-only comparison.
set -euo pipefail

stage=$(realpath "$1")
shift
if [[ "$#" -eq 0 ]]; then set -- 0 1 2 3; fi
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
venv=/data2/yb/conda_envs/cmerc-xp-repro
python="$venv/bin/python"
cuda_libs=$(find "$venv/lib/python3.10/site-packages/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib | sort | paste -sd:)
export LD_LIBRARY_PATH="$cuda_libs:$venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONPATH

git diff --quiet 0652b761 -- audio_visual_reconstruction downstream_v2 hybrid_feature_reproduction canonical_split meld_audio_official_recovery
minmax="$stage/minmax"
root="$stage/arm_B"
aligned="$root/aligned"
visual="$repo/features_reconstructed_v2/full_generation/MELD/visual"

"$python" -B - "$minmax" <<'PY'
import sys
from pathlib import Path
from extractor_reconstruction_v2.full_generation.store import read_json, sha256

root = Path(sys.argv[1])
receipt = read_json(root / "MINMAX_AUDIO_RECEIPT.json")
waveform = read_json(root / "WAV_EQUIVALENCE.json")
if receipt["test_accessed"] is not False or waveform["test_accessed"] is not False:
    raise ValueError("Expected a Train/Validation-only MinMax receipt")
for role, size in (("train", 9989), ("validation", 1109)):
    record = receipt["roles"][role]
    if (record["sha256"] != sha256(root / f"{role}.npz") or record["shape"] != [size, 300]
            or record["valid"] != size - 1 or record["repeated_inference_bitwise_equal"] is not True
            or waveform["checks"][role]["descriptors_and_300d_context_bitwise_equal"] is not True):
        raise ValueError(f"{role}: MinMax forward or matched availability did not pass acceptance")
print("MinMax Train/Validation export acceptance passed")
PY

if [[ ! -s "$aligned/AV_COMPARISON_INPUTS.json" ]]; then
  "$python" -uB -m meld_audio_official_recovery.validation --audio-train "$minmax/train.npz" \
    --audio-validation "$minmax/validation.npz" --visual-train "$visual/train.npz" \
    --visual-validation "$visual/validation.npz" --aligned "$aligned"
fi

"$python" -uB - "$stage" <<'PY'
import sys
from pathlib import Path
from meld_scaler_ablation.downstream import BASE, controls, fixed_inputs, read_json

_, _, _, proof = fixed_inputs(controls(Path(sys.argv[1]), read_json(BASE)))
print("Matched upstream inputs and all Validation cohort counts verified:", proof["cohorts"], flush=True)
PY

for phase in smoke m3net difficulty cmerc pretest; do
  "$python" -uB -m audio_visual_reconstruction.downstream_schedule "$phase" \
    --root "$root" --aligned "$aligned" --datasets MELD --arms D --gpus "$@"
done
date -u +%FT%TZ > "$root/VALIDATION_COMPLETED_AT"
