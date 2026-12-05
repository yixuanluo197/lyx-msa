"""Apply both frozen MELD scalers and their matched BiGRUs to the sealed Test audio."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
import os
from pathlib import Path
import platform
from time import monotonic

import numpy as np

from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, KEYS, REPO, input_hash, open_job, read_json, sha256, verify_arrays, write_json,
)
from meld_audio_official_recovery import minimal, minimal_apply as apply
from meld_scaler_ablation import candidate


SOURCE_RUNTIME = REPO / "features_reconstructed_v2/full_generation"
BASE = REPO / "meld_scaler_ablation"
AUDIO_MANIFEST = BASE / "MELD_MINMAX_AUDIO_FEATURE_MANIFEST.json"
A_MANIFEST = REPO / "meld_audio_official_recovery/MELD_AUDIO_FINAL_MANIFEST.json"
SCALER_SHA = "4afa7534387277b5505005ef06d3050e5ec260befbf8c10e62f5a5c2a9de7ae5"
B_ENCODER_SHA = "cd19000ab160405221dfed18ffc94931808f80b9dfaba44b4e214f1271f188d1"
A_ENCODER_SHA = "0fc6b6d794353e3fd9ee82cfe42565f373c57f46d7588d5f10c4839c46be7ca8"
ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "-1", "TF_ENABLE_ONEDNN_OPTS": "0", "TF_NUM_INTRAOP_THREADS": "2",
    "TF_NUM_INTEROP_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
}


def locked_asset(record, expected=None):
    path = REPO / record["path"]
    if sha256(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Frozen artifact does not match its receipt: {path}")
    if expected is not None and record["sha256"] != expected:
        raise ValueError(f"Unexpected frozen artifact SHA-256: {path}")
    return path


def runtime_record(path):
    return {"path": path.resolve().relative_to(REPO).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}


def array_sha(array):
    return digest(np.ascontiguousarray(array).tobytes()).hexdigest()


def pack_checked(path, rows, forward):
    details = apply.pack(path, rows, forward)
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    indices = arrays.pop("source_utterance_index")
    verify_arrays(arrays, "MELD", "audio", rows)
    np.testing.assert_array_equal(indices, [r["source_utterance_index"] for r in rows])
    return {**details, **runtime_record(path), "features_dtype": str(arrays["features"].dtype),
            "features_sha256": array_sha(arrays["features"]), "valid_sha256": array_sha(arrays["valid"]),
            "input_sha256_column_digest": array_sha(arrays["input_sha256"]),
            "source_keys_sha256": array_sha(np.stack([arrays[k] for k in KEYS] + [indices], axis=1)),
            "label_mask_populated": bool(np.any(arrays["label_mask"])), "repeated_inference_bitwise_equal": True}


def generate(output, manifest, workers):
    started = monotonic()
    if output.exists() or manifest.exists():
        raise FileExistsError("Use a new audio output directory and manifest")
    if any(os.environ.get(key) != value for key, value in ENVIRONMENT.items()):
        raise ValueError("Frozen TensorFlow CPU environment differs")
    b_register = read_json(AUDIO_MANIFEST)
    a_register = read_json(A_MANIFEST)["minimal_l2"]
    fit_receipt = read_json(BASE / "MELD_MINMAX_FIT_RECEIPT.json")
    if (b_register["canonical_sha256"] != CANONICAL_SHA or b_register["test_accessed"]
            or b_register["roles"] != ["train", "validation"] or fit_receipt["fit_role"] != "train"
            or fit_receipt["scaler_sha256"] != SCALER_SHA or fit_receipt["clip"]
            or fit_receipt["source_selector_sha256"] != minimal.SELECTOR_SHA):
        raise ValueError("Expected the original MinMax Train-only approval")
    b_scaler_path = locked_asset(b_register["scaler"], SCALER_SHA)
    b_encoder = locked_asset(b_register["bi_gru_weights"], B_ENCODER_SHA)
    a_encoder = locked_asset(a_register["encoder"], A_ENCODER_SHA)
    for filename in ("scaler.json", "encoder.json"):
        locked_asset(b_register["artifacts"][filename])
    locked_asset(a_register["fit_receipt"])
    for code in ("source_media_frontend", "candidate_source", "unchanged_baseline_architecture", "unchanged_baseline_raw_frontend"):
        locked_asset(b_register[code])
    a_scaler = minimal.load_selector(minimal.SELECTOR)
    b_scaler = candidate.load_scaler(b_scaler_path, minimal.SELECTOR)
    release, ffmpeg, frontend = apply.frontend()
    rows = open_job(SOURCE_RUNTIME, "MELD", "audio", "test")
    if len(rows) != 2610 or len({row["dialogue_id"] for row in rows}) != 280 or any(row["label_mask"] for row in rows):
        raise ValueError("Expected all 2,610 label-redacted Canonical MELD Test rows")
    identities = [(r["dialogue_id"], r["utterance_id"], r["source_utterance_index"]) for r in rows]
    if len(set(identities)) != len(rows):
        raise ValueError("Duplicate source utterance identity")
    source_hashes = [input_hash(row, "audio") for row in rows]
    frozen_raw = read_json(SOURCE_RUNTIME / "MELD/audio/test.json")
    tf = apply.tensorflow()
    print(f"MELD Test: processing {len(rows)} signed audio sources with {workers} CPU workers", flush=True)
    raw, valid, reasons = apply.collect(rows, release, ffmpeg, "compare", minimal.FIELDS_SHA, workers)
    if (raw.shape != (len(rows), 6373) or raw.dtype != np.float32 or not np.isfinite(raw).all()
            or np.any(raw[~valid] != 0) or int(valid.sum()) != frozen_raw["valid"]
            or dict(Counter(reasons[~valid].tolist())) != frozen_raw["missing_reasons"]):
        raise ValueError("ComParE coverage, value validity or approved raw missing reasons differ")
    repeat_indices = [0, len(rows) // 2, len(rows) - 1]
    repeat = apply.collect([rows[i] for i in repeat_indices], release, ffmpeg, "compare", minimal.FIELDS_SHA, workers)
    for values, checked in zip((raw, valid, reasons), repeat, strict=True):
        np.testing.assert_array_equal(values[repeat_indices], checked)
    transformed = candidate.selected_values(raw, valid, b_scaler)
    reports = {}
    a_models = minimal.load_fitted(a_encoder, A_ENCODER_SHA, minimal.SELECTOR, tf)[:2]
    b_models = candidate.load_models(b_encoder, B_ENCODER_SHA, b_scaler_path, tf)[0]
    data = {}
    for name, scaler, models in (("standard_a", a_scaler, a_models), ("minmax_b", b_scaler, b_models)):
        first = candidate.checked_infer(raw, valid, reasons, rows, scaler, models)
        again = candidate.checked_infer(raw, valid, reasons, rows, scaler, models)
        if not all(np.array_equal(x, y) for x, y in zip(first, again, strict=True)):
            raise ValueError(f"{name}: repeated inference differs")
        np.testing.assert_array_equal(first[1], valid)
        np.testing.assert_array_equal(first[2], reasons)
        data[name] = first
        print(f"{name}: fixed 33-step forward verified for all Test dialogues", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    for name, forward in data.items():
        reports[name] = pack_checked(output / f"{name}.npz", rows, forward)
    evidence = {
        "schema": "lyx_meld_test_audio_1", "dataset": "MELD", "role": "test",
        "canonical_sha256": CANONICAL_SHA, "dialogues": 280, "utterances": len(rows),
        "dimensions": [6373, 1611, 300], "fixed_right_padding_steps": 33,
        "context_order": "numeric Utterance ID in each complete conversation",
        "output_order": "signed Canonical source row order",
        "frozen_context": {"masking": 0, "directions": [150, 150], "reset_after": False,
                           "activation": "tanh", "recurrent_activation": "Keras 2.2.0 hard_sigmoid"},
        "test_labels_read": False, "test_used_for_fitting": False, "fit_scope": "train", "clip": False,
        "label_mask": "all false in source feature shards, pending locked independent evaluation supervision",
        "raw_observed": int(valid.sum()), "raw_missing_reasons": dict(Counter(reasons[~valid].tolist())),
        "raw_descriptor_sha256": array_sha(raw), "raw_input_hashes_sha256": array_sha(np.asarray(source_hashes)),
        "independent_source_replay_rows": repeat_indices, "independent_source_replay_bitwise_equal": True,
        "frontend_files": frontend["files"], "frontend_ffmpeg_version": frontend["ffmpeg_version"],
        "frontend_profile": "compare", "field_order_sha256": minimal.FIELDS_SHA,
        "frontend_pcm": {"sample_rate_hz": 16000, "channels": 1, "format": "pcm_s16le", "source_audio_track": "0:a:0"},
        "minmax_out_of_range": {"below_zero": int(np.count_nonzero(transformed < 0)),
                                "above_one": int(np.count_nonzero(transformed > 1)),
                                "minimum": float(transformed.min()), "maximum": float(transformed.max()),
                                "valid_utterance_zero_mask_conflicts": 0},
        "assets": {"l2_and_standard_scaler": runtime_record(minimal.SELECTOR),
                   "l2_receipt": runtime_record(minimal.SELECTOR.with_suffix(".json")),
                   "minmax_scaler": runtime_record(b_scaler_path), "minmax_fit_receipt": runtime_record(b_scaler_path.with_suffix(".json")),
                   "minmax_encoder": runtime_record(b_encoder), "minmax_encoder_receipt": runtime_record(b_encoder.with_suffix(".json")),
                   "standard_encoder": runtime_record(a_encoder), "standard_encoder_receipt": runtime_record(a_encoder.with_suffix(".json")),
                   "redacted_input_manifest": runtime_record(SOURCE_RUNTIME / "inference_inputs.jsonl"),
                   "redacted_input_preflight": runtime_record(SOURCE_RUNTIME / "preflight.json"),
                   "frozen_reference_audio_receipt": runtime_record(SOURCE_RUNTIME / "MELD/audio/test.json"),
                   "source_extraction_code": runtime_record(Path(__file__))},
        "outputs": reports, "environment": {**ENVIRONMENT, "tensorflow": tf.__version__, "python": platform.python_version(),
                                             "numpy": np.__version__, "workers": workers, "host": platform.node()},
        "elapsed_seconds": round(monotonic() - started, 3),
    }
    write_json(manifest, evidence)
    print(f"Test audio manifest {sha256(manifest)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    generate(args.output, args.manifest, args.workers)


if __name__ == "__main__":
    main()
