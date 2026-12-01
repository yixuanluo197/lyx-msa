#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
code="$repo/extractor_reconstruction/audio/pipeline.py"
features="$repo/features_reconstructed"
assets="$features/assets/audio"
inputs="$features/clean_smoke_input_manifest.jsonl"
final="$assets/final_smoke"
frozen="$assets/audio_frozen.json"
weights="$assets/meld_fit/meld_bigru_frozen.npz"
python_bin=${AUDIO_PYTHON:-python}
remote=${AUDIO_REMOTE_DIR:-/home/qinjinghui/lyx_extractor_reconstruction_20261130/audio/formal/vectorized_fit}
wait_seconds=${AUDIO_WAIT_SECONDS:-30}
workers=${AUDIO_WORKERS:-4}

export CUDA_VISIBLE_DEVICES=-1
export TF_CPP_MIN_LOG_LEVEL=2 TF_ENABLE_ONEDNN_OPTS=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1

while status=$(ssh -o BatchMode=yes -o ConnectTimeout=8 biggpu \
    "if test -f '$remote/exit_code'; then cat '$remote/exit_code'; else printf pending; fi") && [[ $status == pending ]]; do
    sleep "$wait_seconds"
done
if [[ ${status:-unavailable} != 0 ]]; then
    printf 'Formal MELD audio fit status is %s. Log is %s.\n' "${status:-unavailable}" "$remote/train.log" >&2
    exit 1
fi

mkdir -p "$final/inputs"
for name in meld_bigru_frozen.npz meld_bigru_frozen.json train.log launch.sh host_gpu.txt exit_code; do
    dest="$assets/meld_fit/$name"
    if [[ ! -f $dest ]]; then
        scp -pq -o BatchMode=yes "biggpu:$remote/$name" "$dest.partial"
        mv -n "$dest.partial" "$dest"
    fi
done

if [[ ! -f $frozen ]]; then
    "$python_bin" -B "$code" freeze --iemocap "$assets/smoke/common_IEMOCAP_validation_raw.npz" \
        --engine "$assets/open_smile_assets.json" --meld-weights "$weights" --output "$frozen"
fi

ffmpeg=$("$python_bin" -B -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
for dataset in IEMOCAP MELD; do
    profile=is10
    weight_args=()
    if [[ $dataset == MELD ]]; then
        profile=compare
        weight_args=(--weights "$weights")
    fi
    for split in train validation; do
        for trial in repeat original; do
            cache="$final/inputs/${dataset}_${split}_${trial}.npz"
            output="$final/$dataset/audio/smoke_$split.npz"
            repeat_args=(--repeat-against "$final/inputs/${dataset}_${split}_repeat_features.npz")
            if [[ $trial == repeat ]]; then
                output="$final/inputs/${dataset}_${split}_repeat_features.npz"
                repeat_args=()
            fi
            if [[ ! -f $cache ]]; then
                "$python_bin" -B "$code" cache --manifest "$inputs" --dataset "$dataset" --split "$split" \
                    --profile "$profile" --ffmpeg "$ffmpeg" --workers "$workers" --max-dialogues 2 \
                    --frozen "$frozen" --output "$cache"
            fi
            if [[ ! -f $output ]]; then
                "$python_bin" -B "$code" export --cache "$cache" --frozen "$frozen" \
                    "${weight_args[@]}" "${repeat_args[@]}" --output "$output"
            fi
        done
    done
done

missing="$final/known_missing_dialogue_125_audio.npz"
if [[ ! -f $missing ]]; then
    "$python_bin" -B "$code" export --cache "$assets/smoke/known_missing_dialogue_125_raw.npz" \
        --frozen "$frozen" --weights "$weights" --output "$missing"
fi

PYTHONPATH="$repo/extractor_reconstruction" "$python_bin" -B - "$final" "$inputs" "$frozen" "$weights" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

from audio.pipeline import check_frozen
from feature_store import load_shard, read_rows, sha256_file

final, inputs, frozen, weights = map(Path, sys.argv[1:])
freeze = check_frozen(frozen)
freeze_hash = sha256_file(frozen)
weight_hash = sha256_file(weights)
assert weight_hash == freeze["datasets"]["MELD"]["weights_sha256"]
evidence = {"manifest_sha256": sha256_file(inputs), "freeze_sha256": freeze_hash,
            "meld_weights_sha256": weight_hash, "smoke_shards": {}}
for dataset in ("IEMOCAP", "MELD"):
    for split in ("train", "validation"):
        shard = final / dataset / "audio" / f"smoke_{split}.npz"
        repeat = final / "inputs" / f"{dataset}_{split}_repeat_features.npz"
        rows = read_rows(inputs, dataset, split)
        got = load_shard(shard, dataset, "audio", rows)
        for path in (shard, repeat):
            meta = json.loads(path.with_suffix(".json").read_text())
            assert meta["output_sha256"] == sha256_file(path)
            assert meta["manifest_sha256"] == evidence["manifest_sha256"]
            assert meta["audio_freeze_sha256"] == freeze_hash
            assert meta["weights_sha256"] == (weight_hash if dataset == "MELD" else None)
            if path == shard:
                assert meta["repeated_array_equal"] and meta["repeat_output_sha256"] == sha256_file(repeat)
        with np.load(shard, allow_pickle=False) as a, np.load(repeat, allow_pickle=False) as b:
            assert a.files == b.files and all(np.array_equal(a[key], b[key]) for key in a.files)
            assert a["source_sha256"].tolist() == [row["audio_sha256"] for row in rows]
        evidence["smoke_shards"][f"{dataset}/{split}"] = {
            "path": str(shard), "sha256": sha256_file(shard), "repeat_sha256": sha256_file(repeat),
            "shape": list(got["features"].shape), "dtype": str(got["features"].dtype),
            "bitwise_repeatable": True, "ordered_ids_and_source_sha256_match": True,
            "valid": int(got["valid"].sum()),
        }

missing = final / "known_missing_dialogue_125_audio.npz"
with np.load(missing, allow_pickle=False) as data:
    valid = data["valid"]
    assert data["utterance_id"][~valid].tolist() == [3]
    assert data["missing_reason"][~valid].tolist() == ["missing_audio_source"]
    assert not np.any(data["features"][~valid])
    assert np.all(np.any(data["features"][valid], axis=1))
    evidence["known_missing"] = {"dialogue_id": 125, "utterance_id": 3, "zero_invalid": True,
                                 "nonzero_valid_rows": int(valid.sum()), "sha256": sha256_file(missing)}

file = final / "smoke_verification.json"
if not file.exists():
    with file.open("x", encoding="utf-8") as out:
        json.dump(evidence, out, indent=2)
        out.write("\n")
elif json.loads(file.read_text(encoding="utf-8")) != evidence:
    raise ValueError("final audio smoke verification changed")
print(json.dumps(evidence, indent=2))
PY
