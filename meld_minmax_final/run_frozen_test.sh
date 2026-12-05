#!/usr/bin/env bash
# All evaluation predictions complete before the scorer can open held-out targets.
set -euo pipefail
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
stage=$(realpath "$1")
shift
if [[ "$#" -eq 0 ]]; then set -- 0 1 2 3; fi
venv=/data2/yb/conda_envs/cmerc-xp-repro
python="$venv/bin/python"
cuda_libs=$(find "$venv/lib/python3.10/site-packages/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib | sort | paste -sd:)
export LD_LIBRARY_PATH="$cuda_libs:$venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONPATH
git diff --quiet d38b868 -- canonical_split meld_audio_official_recovery meld_scaler_ablation audio_visual_reconstruction downstream_v2 hybrid_feature_reproduction

for previous in TEST_INPUTS_LOCK.json UNLABELED_PREDICTIONS_LOCK.json FINAL_TEST_LABELS.json; do
    if [[ -e "$stage/$previous" ]]; then
        printf '%s\n' "Existing sealed Test output found at $previous" >&2
        exit 2
    fi
done
if [[ ! -s "$stage/VERIFIED_VALIDATION_MODELS.sha256" ]]; then
    "$python" -uB -m meld_minmax_final.evaluate models --stage "$stage"
fi

declare -A devices=()
for gpu in "$@"; do
    if [[ -n "${devices[$gpu]:-}" ]]; then
        printf '%s\n' "Repeated GPU $gpu" >&2
        exit 2
    fi
    devices[$gpu]=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    if [[ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]; then
        printf '%s\n' "GPU $gpu already has a compute process" >&2
        exit 3
    fi
done

"$python" -uB -m meld_minmax_final.evaluate lock --stage "$stage"
declare -A live=()
trap 'for pid in "${!live[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
part=0
for gpu in "$@"; do
    CUDA_VISIBLE_DEVICES="$gpu" "$python" -uB -m meld_minmax_final.evaluate predict --stage "$stage" \
        --gpu "$gpu" --uuid "${devices[$gpu]}" --part "$part" --parts "$#" > "$stage/predict_gpu${gpu}.log" 2>&1 &
    live[$!]=$gpu
    printf 'GPU %s (%s) PID %s runs partition %s/%s\n' "$gpu" "${devices[$gpu]}" "$!" "$part" "$#"
    part=$((part + 1))
done
while (( ${#live[@]} )); do
    if wait -n -p completed "${!live[@]}"; then
        unset 'live[$completed]'
    else
        printf 'A Test inference partition failed. Scoring is blocked. See predict_gpu logs.\n' >&2
        exit 4
    fi
done
"$python" -uB -m meld_minmax_final.evaluate score --stage "$stage"
date -u +%FT%TZ > "$stage/TEST_SCORING_COMPLETE"
