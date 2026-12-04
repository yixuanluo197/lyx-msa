"""Apply the frozen MELD ComParE and contextual BiGRU to original or replacement WAV media."""

import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.audio.generate import (
    DATASETS, FORBIDDEN_INPUTS, collect, frozen_encoder, infer_meld, verified_recipe,
)
from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, KEYS, ROLE, digest_ok, input_hash, open_job, read_json, sha256, verify_arrays, write_json,
)


RUNTIME = Path(__file__).resolve().parents[1] / "features_reconstructed_v2/full_generation"


def authorize_test(args, weight_sha256):
    if not args.permit or not args.validation_receipt or sha256(args.permit) != args.permit_sha256:
        raise ValueError("MELD Test audio requires the independently hashed frozen-media permit")
    permit = read_json(args.permit)
    lane = permit.get("lanes", {}).get("MELD/audio", {})
    if (permit.get("status") != "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE"
            or permit.get("canonical_sha256") != CANONICAL_SHA or permit.get("downstream_selection_count") != 80
            or permit.get("test_labels_accessed") is not False or lane.get("approved") is not True
            or lane.get("code_sha256") != sha256(__file__) or lane.get("weight_sha256") != weight_sha256
            or lane.get("validation_receipt_sha256") != sha256(args.validation_receipt)):
        raise ValueError("MELD audio does not match the authorized frozen recipe")


def media_rows(args):
    rows = open_job(args.runtime, "MELD", "audio", args.role)
    if args.dialogue is not None:
        rows = [row for row in rows if row["dialogue_id"] == args.dialogue]
    if not rows or any(FORBIDDEN_INPUTS.intersection(row) for row in rows):
        raise ValueError("Expected label-free inputs with full Canonical dialogue context")
    if args.media_overrides:
        index = {(row["dialogue_id"], row["utterance_id"]): row for row in rows}
        seen = set()
        for replacement in read_json(args.media_overrides):
            key = (replacement["dialogue_id"], replacement["utterance_id"])
            row, path, digest = index.get(key), Path(replacement["path"]), replacement["sha256"]
            if (key in seen or row is None or row["audio_sha256"] != replacement["expected_original_sha256"]
                    or not digest_ok(digest) or sha256(path) != digest):
                raise ValueError(f"Invalid or repeated WAV replacement: {key}")
            row.update(audio_path=str(path.resolve()), audio_sha256=digest)
            seen.add(key)
    return rows


def apply(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1" or os.environ.get("TF_ENABLE_ONEDNN_OPTS") != "0":
        raise ValueError("Frozen audio replay requires CUDA_VISIBLE_DEVICES=-1 and TF_ENABLE_ONEDNN_OPTS=0")
    receipt_path = args.output.with_suffix(".json")
    if args.output.suffix != ".npz" or args.output.exists() or receipt_path.exists():
        raise ValueError("Expected a new .npz output and an unused adjacent receipt path")
    recipe, _, release, ffmpeg, weights = verified_recipe()
    if args.role == "test":
        authorize_test(args, recipe["selected_meld_weight_sha256"])
    rows = media_rows(args)
    model, tensorflow = frozen_encoder(recipe, weights)
    profile, fields = DATASETS["MELD"]
    raw, valid, why = collect(rows, release, ffmpeg, profile, fields, args.workers)
    features = infer_meld(model, "standard", weights, raw, valid, rows)
    indices = sorted({0, len(rows) // 2, len(rows) - 1})
    repeat, new_valid, new_why = collect([rows[i] for i in indices], release, ffmpeg, profile, fields, args.workers)
    if not (np.array_equal(raw[indices], repeat) and np.array_equal(valid[indices], new_valid)
            and np.array_equal(why[indices], new_why)):
        raise ValueError("Repeated openSMILE extraction differs from the first pass")
    raw[indices] = repeat
    if not np.array_equal(features, infer_meld(model, "standard", weights, raw, valid, rows)):
        raise ValueError("Repeated contextual BiGRU inference differs from the first pass")
    arrays = {**{key: np.array([row[key] for row in rows]) for key in KEYS},
              "features": features, "valid": valid, "missing_reason": why,
              "input_sha256": np.array([input_hash(row, "audio") for row in rows], dtype="U64"),
              "label_mask": np.array([row["label_mask"] for row in rows], dtype=bool)}
    verify_arrays(arrays, "MELD", "audio", rows)
    arrays["source_utterance_index"] = np.array([row["source_utterance_index"] for row in rows])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, **arrays)
    write_json(receipt_path, {"dataset": "MELD", "split": args.role, "canonical_sha256": CANONICAL_SHA,
              "rows": len(rows), "shape": list(features.shape), "dtype": str(features.dtype),
              "valid": int(valid.sum()), "missing_reasons": dict(Counter(why[~valid].tolist())),
              "tensorflow": tensorflow, "source_fields_sha256": fields,
              "code_sha256": sha256(__file__), "weight_sha256": recipe["selected_meld_weight_sha256"],
              "selector_sha256": recipe["selected_meld_selector_sha256"],
              "media_overrides_sha256": sha256(args.media_overrides) if args.media_overrides else None,
              "source_key_and_input_hashes_sha256": sha256(args.runtime / "inference_inputs.jsonl"),
              "test_labels_accessed": False, "feature_sha256": sha256(args.output),
              "repeat": {"indices": indices, "bitwise_equal": True, "max_absolute_error": 0}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=ROLE)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runtime", default=RUNTIME, type=Path)
    parser.add_argument("--dialogue", type=int)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    parser.add_argument("--media-overrides", type=Path)
    parser.add_argument("--permit", type=Path)
    parser.add_argument("--permit-sha256")
    parser.add_argument("--validation-receipt", type=Path)
    apply(parser.parse_args())


if __name__ == "__main__":
    main()
