#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
code="$repo/extractor_reconstruction/audio/pipeline.py"
features="$repo/features_reconstructed"
assets="$features/assets/audio"
inputs="$features/raw_input_manifest.jsonl"
frozen="$assets/audio_frozen.json"
weights="$assets/meld_fit/meld_bigru_frozen.npz"
python_bin=${AUDIO_PYTHON:-python}
workers=${AUDIO_WORKERS:-8}

export CUDA_VISIBLE_DEVICES=-1
export TF_CPP_MIN_LOG_LEVEL=2 TF_ENABLE_ONEDNN_OPTS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1

PYTHONPATH="$repo/extractor_reconstruction" "$python_bin" -B - "$inputs" "$frozen" <<'PY'
import sys
from pathlib import Path
from audio.pipeline import authorize_generation, check_frozen

authorize_generation(Path(sys.argv[1]), Path(sys.argv[2]))
check_frozen(Path(sys.argv[2]))
PY

ffmpeg=$("$python_bin" -B -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')

verify_output() {
    PYTHONPATH="$repo/extractor_reconstruction" "$python_bin" -B - "$1" "$2" "$3" "$inputs" "$frozen" "$weights" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

from audio.pipeline import check_frozen
from feature_store import load_shard, read_rows, sha256_file

shard, dataset, split, inputs, frozen, weights = sys.argv[1:]
shard, inputs, frozen, weights = map(Path, (shard, inputs, frozen, weights))
freeze = check_frozen(frozen)
recipe = freeze["datasets"][dataset]
expected = {
    "dataset": dataset, "split": split, "smoke": False,
    "canonical_sha256": freeze["canonical_sha256"],
    "manifest_sha256": sha256_file(inputs), "output_sha256": sha256_file(shard),
    "audio_freeze_sha256": sha256_file(frozen), "profile": recipe["profile"],
    "feature_fields_sha256": recipe["fields_sha256"], **recipe["engine_sha256"],
    "weights_sha256": recipe.get("weights_sha256"),
}
receipt = json.loads(shard.with_suffix(".json").read_text(encoding="utf-8"))
mismatched = [field for field, value in expected.items() if receipt.get(field) != value]
if mismatched:
    raise ValueError(f"Pre-existing audio shard preserved at {shard}. Receipt fields differ: {mismatched}")
if dataset == "MELD" and sha256_file(weights) != recipe["weights_sha256"]:
    raise ValueError(f"Frozen MELD weights differ. Pre-existing shard preserved at {shard}")
rows = read_rows(inputs, dataset, split)
load_shard(shard, dataset, "audio", rows)
with np.load(shard, allow_pickle=False) as array:
    if array["source_sha256"].tolist() != [row.get("audio_sha256") or "" for row in rows]:
        raise ValueError(f"Pre-existing audio shard preserved at {shard}. Source hashes differ")
print(f"Verified existing frozen audio shard {shard}")
PY
}

for dataset in IEMOCAP MELD; do
    profile=is10
    weight_args=()
    if [[ $dataset == MELD ]]; then
        profile=compare
        weight_args=(--weights "$weights")
    fi
    for split in train validation test; do
        destination="$features/$dataset/audio/${split}.npz"
        receipt="${destination%.npz}.json"
        if [[ -e $destination || -e $receipt ]]; then
            if [[ ! -f $destination || ! -f $receipt ]]; then
                printf 'Partial audio output preserved at %s or %s.\n' "$destination" "$receipt" >&2
                exit 1
            fi
            verify_output "$destination" "$dataset" "$split"
            continue
        fi
        if [[ $dataset == MELD && $split != test ]]; then
            cache="$assets/meld_fit/${split}_6373_aligned.npz"
        else
            cache="$assets/full_cache/${dataset}_${split}.npz"
            if [[ -e $cache || -e ${cache%.npz}.json ]]; then
                if [[ ! -f $cache || ! -f ${cache%.npz}.json ]]; then
                    printf 'Partial audio intermediate preserved at %s or %s.\n' "$cache" "${cache%.npz}.json" >&2
                    exit 1
                fi
            else
                "$python_bin" -B "$code" cache --manifest "$inputs" --dataset "$dataset" \
                    --split "$split" --profile "$profile" --ffmpeg "$ffmpeg" --workers "$workers" \
                    --frozen "$frozen" --output "$cache"
            fi
        fi
        "$python_bin" -B "$code" export --cache "$cache" --input-manifest "$inputs" \
            --frozen "$frozen" "${weight_args[@]}" --output "$destination"
    done
done
