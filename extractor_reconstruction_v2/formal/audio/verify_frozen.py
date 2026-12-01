"""Select the MELD Validation winner and verify small independent raw-media repeats."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from audio import pipeline
from audio.pipeline import CANONICAL_HASH, commands_assets, get_rows, make_gru, measure_row, sha256, write_json, write_npz
from fit_selector import BASE_COMMIT, FIELDS_SHA256, MANIFEST_SHA256, ROLE_HASHES
from train_candidate import prepare_sequences, selector_arrays


ROLE_DIALOGUES = {"IEMOCAP": 1, "MELD": 2}
IEMOCAP_FIELDS_SHA256 = "17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c"
RECEIPT_ROOT = Path(__file__).resolve().parents[3] / "features_reconstructed_v2/formal/audio"


def read(path):
    return json.loads(path.read_bytes())


def inspect_fit(root, recipe, selector):
    folder = root / recipe
    checkpoint = folder / "encoder.npz"
    info = read(checkpoint.with_suffix(".json"))
    actual = sha256(checkpoint)
    if (
        int((folder / "exit_code").read_text()) != 0 or info["scaler"] != recipe
        or info["kind"] != "v2_meld_bigru_new_for_train_only_coordinates"
        or info["code_sha256"] != sha256(Path(__file__).with_name("train_candidate.py"))
        or info["selector_code_sha256"] != sha256(Path(__file__).with_name("fit_selector.py"))
        or info["inherited_gru_source_sha256"] != sha256(pipeline.__file__)
        or info["base_commit"] != BASE_COMMIT or info["canonical_sha256"] != CANONICAL_HASH
        or info["train_cache_sha256"] != ROLE_HASHES["train"]
        or info["validation_cache_sha256"] != ROLE_HASHES["validation"]
        or info["feature_fields_sha256"] != FIELDS_SHA256 or info["weight_sha256"] != actual
        or info["selector_sha256"] != sha256(selector)
        or info["selector_receipt_sha256"] != sha256(selector.with_suffix(".json"))
        or info["legacy_hdf5_used"] or info["batch_size"] != 16 or info["seed"] != 67137
        or info["n_train_fit"] != 9988 or info["n_validation_selection"] != 1108
        or info["selected"] != max(info["history"], key=lambda row: row["validation_weighted_f1"])
        or len(info["history"]) != 10 or info["epoch_limit"] != 10
    ):
        raise ValueError(f"{recipe}: unexpected proof or training conditions")
    original_selector = selector_arrays(selector, recipe)
    with np.load(checkpoint, allow_pickle=False) as package:
        for key, expected in original_selector.items():
            if not np.array_equal(package[key], expected):
                raise ValueError(f"{recipe}: embedded {key} differs from the exact selector")
        arrays = {key: package[key] for key in package.files}
    return info, arrays


def raw_rows(rows, release, ffmpeg, profile, fields_sha256):
    with tempfile.TemporaryDirectory(prefix="v2_audio_repeat_") as scratch:
        def one(row):
            return measure_row(row, release, ffmpeg, profile, scratch)

        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(one, rows))
    expected = pipeline.PROFILES[profile][1]
    array = np.zeros((len(rows), expected), np.float32)
    valid = []
    for index, (column_names, values, source_sha256, reason) in enumerate(outputs):
        if not reason:
            digest = hashlib.sha256("\n".join(column_names).encode()).hexdigest()
            if digest != fields_sha256 or source_sha256 != rows[index]["audio_sha256"]:
                raise ValueError("raw audio field order or bytes differ from frozen input")
            array[index] = values
        valid.append(not reason)
    return array, np.asarray(valid, dtype=bool)


def infer_meld(encoder, scaler, checkpoint, raw, valid, rows):
    cache = {"features": raw, "valid": valid, "dialogue_id": np.asarray([row["dialogue_id"] for row in rows])}
    selected, mask, _, groups = prepare_sequences(cache, checkpoint, scaler)
    predictions = encoder([selected, mask], training=False).numpy()
    result = np.zeros((len(rows), 300), np.float32)
    for dialogue_index, indices in enumerate(groups):
        result[indices] = predictions[dialogue_index, :len(indices)]
    result[~valid] = 0
    return result


def verify(args):
    import tensorflow as tf

    if not args.output.resolve().is_relative_to(RECEIPT_ROOT.resolve()):
        raise ValueError("write the V2 verification under its isolated artifact root")
    if sha256(args.manifest) != MANIFEST_SHA256:
        raise ValueError("expected exact Canonical Train/Validation input index")
    if tf.config.list_physical_devices("GPU"):
        raise ValueError("verify on CPU with CUDA disabled")
    tf.config.experimental.enable_op_determinism()
    tf.keras.utils.set_random_seed(67137)
    engine = commands_assets(args.release.resolve(), args.ffmpeg.resolve())
    if engine["files"] != read(args.engine_receipt)["files"]:
        raise ValueError("openSMILE or FFmpeg bytes differ from verified V2 recordings")
    models = {}
    for recipe in ("standard", "minmax"):
        selector = args.runs / f"{recipe}_selector/selector_1611.npz"
        models[recipe] = inspect_fit(args.runs, recipe, selector)
    scores = {recipe: info["selected"]["validation_weighted_f1"] for recipe, (info, _) in models.items()}
    recipe = max(("standard", "minmax"), key=scores.get)
    selected_info, checkpoint = models[recipe]
    _, encoder = make_gru(tf)
    encoder.set_weights([checkpoint[f"w_{index}"] for index in range(len(encoder.get_weights()))])
    for layer in encoder.layers:
        layer.trainable = False

    evidence = {}
    for dataset, profile, field_hash in (("IEMOCAP", "is10", IEMOCAP_FIELDS_SHA256),
                                        ("MELD", "compare", FIELDS_SHA256)):
        for role in ("train", "validation"):
            rows = get_rows(args.manifest, dataset, role, ROLE_DIALOGUES[dataset])
            raw, valid = raw_rows(rows, args.release, args.ffmpeg, profile, field_hash)
            repeat_raw, repeat_valid = raw_rows(rows, args.release, args.ffmpeg, profile, field_hash)
            if not valid.any() or not np.array_equal(raw, repeat_raw) or not np.array_equal(valid, repeat_valid):
                raise ValueError(f"{dataset}/{role}: repeated raw openSMILE extraction differs")
            if dataset == "MELD":
                features = infer_meld(encoder, recipe, checkpoint, raw, valid, rows)
                repeat = infer_meld(encoder, recipe, checkpoint, repeat_raw, repeat_valid, rows)
            else:
                features, repeat = raw, repeat_raw
            if not np.array_equal(features, repeat) or not np.isfinite(features).all():
                raise ValueError(f"{dataset}/{role}: frozen readout repeat differs")
            output = args.output / f"{dataset}_{role}_frozen_smoke.npz"
            write_npz(output, features=features, valid=valid,
                      dialogue_id=np.asarray([row["dialogue_id"] for row in rows]),
                      utterance_id=np.asarray([row["utterance_id"] for row in rows]))
            evidence[f"{dataset}/{role}"] = {
                "profile": profile, "input_field_sha256": field_hash, "shape": list(features.shape),
                "valid_rows": int(valid.sum()), "features_sha256": sha256(output),
                "raw_repeat_bitwise": True, "frozen_repeat_bitwise": True,
            }
    toolkit = {
        "engine_receipt_sha256": sha256(args.engine_receipt),
        "ffmpeg_sha256": sha256(args.ffmpeg), "open_smile_executable_sha256": sha256(args.release / "bin/SMILExtract"),
        "config_sha256": {profile: sha256(args.release / "config/is09-13" / pipeline.PROFILES[profile][0])
                          for profile in ("is10", "compare")},
    }
    result = {
        "kind": "lyx_v2_audio_frozen_train_and_validation", "base_commit": BASE_COMMIT,
        "canonical_sha256": CANONICAL_HASH, "train_validation_manifest_sha256": MANIFEST_SHA256,
        "recipe_protocol_sha256": sha256(Path(__file__).with_name("RECIPE_PROTOCOL.json")),
        "verify_script_sha256": sha256(__file__), "tested_roles": ["train", "validation"],
        "selected_iemocap_recipe": "is10", "selected_meld_scaler": recipe,
        "selected_meld_weight_sha256": selected_info["weight_sha256"],
        "selected_meld_selector_sha256": selected_info["selector_sha256"],
        "selected_meld_fit_receipt_sha256": sha256(args.runs / recipe / "encoder.json"),
        "candidates": {recipe: {"selected": info["selected"], "weights_sha256": info["weight_sha256"],
                               "fit_receipt_sha256": sha256(args.runs / recipe / "encoder.json")}
                       for recipe, (info, _) in models.items()},
        "tools": toolkit, "smoke": evidence, "tensorflow_cpu": tf.__version__,
    }
    write_json(args.output / "AUDIO_FREEZE_RECEIPT.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("manifest", "release", "ffmpeg", "engine-receipt", "runs", "output"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    verify(parser.parse_args())
