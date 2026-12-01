#!/usr/bin/env bash
set -euo pipefail

run="${1:?give fresh V2 audio evidence directory}"
prior="${2:?give frozen V1 audio directory}"
python="${AUDIO_PYTHON:-$HOME/anaconda3/envs/mmsd/bin/python}"
gpu_uuid="GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4"
old_pipeline="$prior/formal/vectorized_training_snapshot/extractor_reconstruction"
train="$prior/formal/train_6373_aligned.npz"
validation="$prior/formal/validation_6373_aligned.npz"

cd "$run"
device="$(nvidia-smi --id=2 --query-gpu=uuid,memory.used --format=csv,noheader,nounits)"
if [[ "$device" != "$gpu_uuid, 0" ]]; then
    printf 'Assigned GPU at physical index 2 is unavailable: %s\n' "$device" >&2
    exit 1
fi
nvidia-smi --id=2 --query-gpu=index,uuid,name,memory.total,driver_version --format=csv > gpu.csv
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export TF_CPP_MIN_LOG_LEVEL=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$old_pipeline"

train_candidate() {
    local recipe="$1"
    local selector="$2"
    mkdir "$recipe"
    local -a arguments=(--train "$train" --validation "$validation" --selector "$selector"
                        --scaler "$recipe" --output "$recipe/encoder.npz" --epochs 10 --batch-size 16)
    printf '%q ' "$python" -B code/train_candidate.py "${arguments[@]}" > "$recipe/command.txt"
    printf '\n' >> "$recipe/command.txt"
    local status=0
    "$python" -B code/train_candidate.py "${arguments[@]}" > "$recipe/train.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$recipe/exit_code"
    return "$status"
}

train_candidate standard "$prior/formal/primal_vectorized_standby/selector_1611.npz"
deadline=$((SECONDS + 2400))
until [[ -f minmax_selector/exit_code ]]; do
    if (( SECONDS > deadline )); then
        printf 'Train-only MinMax selector timed out\n' >&2
        exit 1
    fi
    sleep 3
done
[[ "$(cat minmax_selector/exit_code)" == 0 ]]
train_candidate minmax minmax_selector/selector_1611.npz
