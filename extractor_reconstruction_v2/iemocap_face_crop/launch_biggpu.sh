#!/usr/bin/env bash
# Launch one staged experiment on a confirmed healthy biggpu device.
set -euo pipefail
stage=$HOME/lyx_iemocap_face_crop_20261202
name=$1
gpu=$2
capacity=${3:-empty}
case "$gpu" in
    0|1|2|3|5|6|7) ;;
    *) printf 'Unsupported host GPU %s\n' "$gpu" >&2; exit 2 ;;
esac
[[ "$name" =~ ^(screen|confirmation)_[ABC](100|512)_[0-9]+$ ]]
[[ "$capacity" =~ ^(empty|shared)$ ]]
code=$stage/code
trainer=$code/extractor_reconstruction_v2/iemocap_face_crop/train.py
config=$stage/configs/$name.json
test -f "$config"
test -f "$stage/cohort.json"
mkdir -p "$stage/logs" "$stage/runs"
session=lyx_iem_face_$name
if [[ -d "$stage/runs/$name" || -e "$stage/logs/$name.log" ]] || tmux has-session -t "$session" 2>/dev/null; then
    printf 'Existing run preserved for %s\n' "$name" >&2; exit 1
fi
read -r uuid used util < <(nvidia-smi --id="$gpu" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
max_memory=100
max_util=10
if [[ "$capacity" == "shared" ]]; then
    max_memory=7500
    max_util=60
fi
if [[ "$used" -gt "$max_memory" || "$util" -gt "$max_util" ]]; then
    printf 'Host GPU %s is occupied (%s MiB, %s%%)\n' "$gpu" "$used" "$util" >&2; exit 1
fi
python=/data2/yb/conda_envs/cmerc-repro/bin/python
printf -v command '%q ' "$python" -u -B "$trainer" --caches "$stage/cache" --canonical "$code/canonical_split/canonical_split_manifest.json" \
    --config "$config" --cohort "$stage/cohort.json" --output "$stage/runs/$name" --host-gpu "$gpu" --gpu-uuid "$uuid"
printf 'host GPU %s (%s)\n%s\n' "$gpu" "$uuid" "$command" > "$stage/logs/$name.command"
tmux new-session -d -s "$session" "cd '$stage'; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; $command > '$stage/logs/$name.log' 2>&1; rc=\$?; printf '%s\\n' \"\$rc\" > '$stage/logs/$name.exit'; exit \"\$rc\""
