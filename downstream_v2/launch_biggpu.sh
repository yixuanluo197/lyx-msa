#!/usr/bin/env bash
# Persistent launch of one isolated V2 run on an explicitly checked healthy GPU.
set -euo pipefail
root=$HOME/lyx_v2_downstream_20261203
stage=$1
model=$2
dataset=$3
seed=$4
gpu=$5
capacity=${6:-empty}
case "$stage" in smoke|train|difficulty|evaluate) ;; *) exit 2 ;; esac
case "$model" in m3net|cmerc) ;; *) exit 2 ;; esac
case "$dataset" in IEMOCAP|MELD) ;; *) exit 2 ;; esac
case "$seed" in 20261203|20261204|20261205) ;; *) exit 2 ;; esac
case "$gpu" in 0|1|2|3|5|6|7) ;; *) exit 2 ;; esac
case "$capacity" in empty|shared) ;; *) exit 2 ;; esac
job=${model}_${dataset}_${seed}
tag=${stage}_$job
log=$root/logs/$tag
mkdir -p "$root/logs"
if [[ -e "$log.log" ]] || tmux has-session -t "lyx_down_$tag" 2>/dev/null; then
    printf 'Prior run preserved: %s\n' "$tag" >&2
    exit 1
fi
read -r uuid used util < <(nvidia-smi --id="$gpu" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
if [[ "$capacity" == empty ]]; then
    max_used=100
    max_util=10
else
    max_used=13000
    max_util=65
fi
if [[ "$used" -gt "$max_used" || "$util" -gt "$max_util" ]]; then
    printf 'GPU %s occupied %s MiB %s%%\n' "$gpu" "$used" "$util" >&2
    exit 1
fi
py=/data2/yb/conda_envs/cmerc-repro/bin/python
if [[ "$stage" == smoke ]]; then
    command=("$py" -uB -m downstream_v2.run smoke "$model" "$dataset" --seed "$seed"
        --output "$root/smoke/$job")
elif [[ "$stage" == train ]]; then
    command=("$py" -uB -m downstream_v2.run train "$model" "$dataset" --seed "$seed"
        --output "$root/runs/$job" --smoke-receipt "$root/smoke/${model}_${dataset}_20261203/smoke_receipt.json")
    if [[ "$model" == cmerc ]]; then command+=(--difficulty "$root/difficulty/$dataset/$seed.json"); fi
else
    command=("$py" -uB -m downstream_v2.evaluate "$stage" --root "$root" --model "$model"
             --dataset "$dataset" --seed "$seed")
    if [[ "$stage" == evaluate ]]; then
        command+=(--lock-sha256 "$(cat "$root/FINAL_TEST_ONLY.sha256")")
        if [[ "$dataset" == MELD ]]; then
            command+=(--meld-test-csv "$root/final_labels/test_sent_emo.csv")
        fi
    fi
fi
command+=(--host-gpu "$gpu" --gpu-uuid "$uuid")
printf -v shell_command '%q ' "${command[@]}"
printf '%s\n' "$gpu $uuid" "$shell_command" > "$log.command"
tmux new-session -d -s "lyx_down_$tag" "cd '$root/code'; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; $shell_command > '$log.log' 2>&1; rc=\$?; printf '%s\\n' \"\$rc\" > '$log.exit'; exit \"\$rc\""
