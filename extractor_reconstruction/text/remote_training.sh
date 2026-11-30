#!/usr/bin/env bash
# Run in a dedicated persistent tmux session from the text run root on biggpu.
# Arguments: dataset, stage (smoke/formal), assigned healthy host GPU, action (initial/resume).
set -euo pipefail
dataset=$1
stage=$2
gpu=$3
action=$4
case "$dataset" in IEMOCAP|MELD) ;; *) exit 2 ;; esac
case "$stage" in smoke|formal) ;; *) exit 2 ;; esac
case "$action" in initial|resume) ;; *) exit 2 ;; esac
case "$gpu" in
 0) expected=GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45 ;;
 1) expected=GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049 ;;
 *) echo "Choose an assigned healthy GPU index from 0,1"; exit 2 ;;
esac
test "$(hostname)" = user22
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
test "$uuid" = "$expected"
test "$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,nounits,noheader)" -lt 256
# PyTorch 1.13.1 on user22 reports zero visible devices for the full UUID.
# Check the numeric binding against driver PCI location before training.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu"
export LYX_TEXT_GPU_UUID="$uuid"
export LYX_TEXT_GPU_PCI="$(nvidia-smi -i "$uuid" --query-gpu=pci.bus_id --format=csv,noheader)"
export PYTHONPATH="$(pwd)/assets/runtime/python"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
mkdir -p logs
run="runs/$dataset/$stage"
log="logs/${dataset}_${stage}_${action}_$(date +%Y%m%dT%H%M%SZ)"
extra=()
if test "$stage" = smoke; then extra+=(--smoke); fi
if test "$action" = resume; then extra+=(--resume); fi
nvidia-smi -i "$uuid" --query-gpu=index,uuid,name,memory.used,memory.total --format=csv >"$log.gpu.csv"
/data2/yb/conda_envs/cmerc-repro/bin/python -B - >>"$log.gpu.csv" <<'PY'
import ctypes
import os
import torch

def normalized_pci(pci):
    domain, bus, slotfn = pci.lower().split(":")
    return int(domain, 16), int(bus, 16), slotfn

if torch.cuda.device_count() != 1:
    raise ValueError("Expected exactly one visible CUDA device")
buffer = ctypes.create_string_buffer(32)
library = ctypes.CDLL("libcudart.so.11.0")
status = library.cudaDeviceGetPCIBusId(buffer, ctypes.c_int(len(buffer)), ctypes.c_int(0))
if status or normalized_pci(buffer.value.decode()) != normalized_pci(os.environ["LYX_TEXT_GPU_PCI"]):
    raise ValueError(f"CUDA runtime PCI identity mismatch ({status}, {buffer.value!r})")
print(f"verified CUDA logical device 0 -> {buffer.value.decode()} -> {os.environ['LYX_TEXT_GPU_UUID']}")
PY
start="$(date +%s)"
set +e
/data2/yb/conda_envs/cmerc-repro/bin/python -B code/run.py --dataset "$dataset" --assets "$(pwd)/assets" \
  train --prepared "$(pwd)/prepared_root/$dataset/$stage" --output "$(pwd)/$run" "${extra[@]}" \
  >"$log.log" 2>&1
status=$?
set -e
printf '{"returncode":%d,"elapsed_wall_seconds":%d}\n' "$status" "$(($(date +%s) - start))" >"$log.exit.json"
exit "$status"
