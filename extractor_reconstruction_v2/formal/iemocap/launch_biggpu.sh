#!/usr/bin/env bash
# Stage Canonical Train/Validation inputs and launch the two independent candidate fits.
set -euo pipefail

repository=$(cd -- "$(dirname -- "$0")/../../.." && pwd)
cd -- "$repository"
runtime=features_reconstructed_v2/formal/iemocap
stage=/home/qinjinghui/lyx_v2_native_iemocap_20261201
source_tree=extractor_reconstruction_v2
code_dir=$source_tree/formal/iemocap
session_prefix=lyx_v2_native_iem
if [[ "${1:-}" == "sensitivity48" ]]; then
    runtime=$runtime/sensitivity48
    stage=$stage/sensitivity48
    protocol=$code_dir/protocol_48px.json
    reference=$code_dir/reference_48px.json
    session_prefix=lyx_v2_native_iem_48px_
elif [[ $# -eq 0 ]]; then
    protocol=$code_dir/protocol.json
    reference=$source_tree/iemocap/cmn_style_100.json
else
    printf '%s\n' 'Usage: launch_biggpu.sh [sensitivity48]' >&2
    exit 2
fi
test -f "$runtime/cache/receipt.json"

ssh -o BatchMode=yes biggpu bash -s -- "$stage" "$code_dir" "$source_tree" "$session_prefix" <<'REMOTE'
set -euo pipefail
stage=$1
code_dir=$2
source_tree=$3
session_prefix=$4
if [[ -d "$stage/runs/100" || -d "$stage/runs/512" ]] ||
   tmux has-session -t "${session_prefix}100" 2>/dev/null ||
   tmux has-session -t "${session_prefix}512" 2>/dev/null; then
    printf '%s\n' 'Existing train runs preserved' >&2
    exit 1
fi
mkdir -p "$stage/code/$code_dir" "$stage/code/$source_tree/iemocap" "$stage/logs" "$stage/cache"
REMOTE
rsync -a "$runtime/cache/" "biggpu:$stage/cache/"
rsync -a "$code_dir/fit.py" "$protocol" "$reference" "biggpu:$stage/code/$code_dir/"
rsync -a "$source_tree/iemocap/native_3dcnn.py" "biggpu:$stage/code/$source_tree/iemocap/"

ssh -o BatchMode=yes biggpu bash -s -- "$stage" "$code_dir" "$session_prefix" "${protocol##*/}" "${reference##*/}" <<'REMOTE'
set -euo pipefail
stage=$1
code_dir=$2
session_prefix=$3
protocol=$4
reference=$5
launch() {
    local width=$1 index=$2 uuid=$3 actual_uuid used
    read -r actual_uuid used < <(nvidia-smi --id="$index" --query-gpu=uuid,memory.used --format=csv,noheader,nounits | tr -d ',')
    if [[ "$actual_uuid" != "$uuid" || "$used" != 0 || "$index" == 4 ]]; then
        printf 'Expected empty healthy GPU %s, found %s memory %s\n' "$index" "$actual_uuid" "$used" >&2
        return 1
    fi
    tmux new-session -d -s "$session_prefix$width" \
      "cd '$stage' && export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$index OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; /data2/yb/conda_envs/cmerc-repro/bin/python -u -B '$stage/code/$code_dir/fit.py' --cache '$stage/cache' --output '$stage/runs/$width' --width $width --host-gpu $index --host-gpu-uuid $uuid --protocol '$stage/code/$code_dir/$protocol' --reference-config '$stage/code/$code_dir/$reference' > '$stage/logs/$width.log' 2>&1; rc=\$?; printf '%s\\n' \"\$rc\" > '$stage/logs/$width.exit'; exit \"\$rc\""
}
launch 100 1 GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049
launch 512 7 GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e
tmux ls
REMOTE
