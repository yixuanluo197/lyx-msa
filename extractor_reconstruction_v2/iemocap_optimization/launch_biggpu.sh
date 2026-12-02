#!/usr/bin/env bash
# Launch one already-staged experiment on an explicitly identified healthy host GPU.
set -euo pipefail
stage=$HOME/lyx_iemocap_visual_optimization_20261202
name=$1
gpu=$2
cache=$3
config_name=$4
snapshot=${5:-code}
capacity=${6:-empty}
case "$gpu" in
    0|1|2|3|5|6|7) ;;
    *) printf 'Unsupported host GPU %s\n' "$gpu" >&2; exit 2 ;;
esac
[[ "$name" =~ ^[a-zA-Z0-9_]+$ ]]
[[ "$cache" =~ ^(48x8|48x16|64x8)$ ]]
[[ "$snapshot" =~ ^(code|code_aug|code_export)$ ]]
[[ "$capacity" =~ ^(empty|shared)$ ]]
code=$stage/$snapshot/extractor_reconstruction_v2/iemocap_optimization
config=$stage/configs/$name.json
encoder_cache=$stage/cache/$cache
cache_config=$stage/$snapshot/$config_name
test -f "$config"
test -f "$encoder_cache/receipt.json"
test -f "$cache_config"
mkdir -p "$stage/logs" "$stage/runs"
session=lyx_iem_opt_$name
if [[ -d "$stage/runs/$name" || -e "$stage/logs/$name.log" ]] || tmux has-session -t "$session" 2>/dev/null; then
    printf 'Existing run preserved for %s\n' "$name" >&2
    exit 1
fi
read -r uuid used util < <(nvidia-smi --id="$gpu" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
max_memory=100
max_util=10
if [[ "$capacity" == "shared" ]]; then
    max_memory=8192
    max_util=60
fi
if [[ "$used" -gt "$max_memory" || "$util" -gt "$max_util" ]]; then
    printf 'Host GPU %s is occupied (%s MiB, %s%%)\n' "$gpu" "$used" "$util" >&2
    exit 1
fi
python=/data2/yb/conda_envs/cmerc-repro/bin/python
trainer=fit.py
if [[ "$snapshot" == "code_export" ]]; then
    trainer=train_native.py
fi
printf -v command '%q ' "$python" -u -B "$code/$trainer" --cache "$encoder_cache" --canonical "$stage/$snapshot/canonical_split/canonical_split_manifest.json" \
    --config "$config" --cache-config "$cache_config" --output "$stage/runs/$name" --host-gpu "$gpu" --gpu-uuid "$uuid"
printf 'host GPU %s (%s)\n%s\n' "$gpu" "$uuid" "$command" > "$stage/logs/$name.command"
tmux new-session -d -s "$session" "cd '$stage'; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; $command > '$stage/logs/$name.log' 2>&1; rc=\$?; printf '%s\\n' \"\$rc\" > '$stage/logs/$name.exit'; exit \"\$rc\""
