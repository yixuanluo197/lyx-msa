"""Verify all 18 fixed raw-feature shards and assemble their release manifest."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
from itertools import product
from math import prod
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, COUNTS, KEYS, REPO, ROLE, input_hash, open_gate, read_json, sha256, write_json,
)


WIDTHS = {"IEMOCAP": {"text": (4, 1024), "audio": (1582,), "visual": (342,)},
          "MELD": {"text": (4, 1024), "audio": (300,), "visual": (342,)}}
COSMIC = Path("unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json")
SOURCE = Path("features_reconstructed_v2/hybrid_text_20261204/text")
V2 = Path("extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json")
V2_SHA256 = "bc4df148bd613ef9146096a69aaf6846ab46749ca029ec9576461d770ed5ee78"
COSMIC_SHA256 = "0dfb4b8c3335cb8616a7be0445755691961b88f710a7ef63cf06e7092addba41"
MELD_CROSS_RUNTIME_TOLERANCE = {"audio": 1e-6, "visual": 1e-5}


def file_record(path):
    path = Path(path).absolute()
    return {"path": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
            "sha256": sha256(path), "bytes": path.stat().st_size}


def load_receipted_shard(path, dataset, modality, role, cosmic):
    if modality == "text":
        proof = cosmic["datasets"][dataset]["text_export"]
        receipt_path = path.parent / "BOS_EXPORT_RECEIPT.json"
        if sha256(receipt_path) != proof["receipt"]["sha256"]:
            raise ValueError(f"Frozen COSMIC receipt differs for {dataset}")
        expected = proof["roles"][role]["sha256"]
    else:
        receipt_path = path.with_suffix(".json")
        proof = read_json(receipt_path)
        canonical = proof.get("canonical_sha256")
        if dataset == "MELD" and canonical is None:
            frozen = read_json(REPO / V2)
            entry = frozen["shards"][f"{dataset}/{modality}/{role}"]
            if (sha256(REPO / V2) != V2_SHA256 or entry["receipt_sha256"] != sha256(receipt_path)
                    or entry["sha256"] != proof["feature_sha256"]
                    or proof["preflight_sha256"] != frozen["preflight_sha256"]
                    or proof["inference_input_sha256"] != frozen["inference_input_sha256"]):
                raise ValueError(f"Historical signed MELD shard receipts differ: {receipt_path}")
            canonical = frozen["canonical_sha256"]
        if canonical != CANONICAL_SHA or proof.get("test_labels_accessed") is not False:
            raise ValueError(f"Invalid Canonical extraction receipt: {receipt_path}")
        expected = proof.get("feature_sha256", proof.get("output_sha256"))
    record = file_record(path)
    if record["sha256"] != expected:
        raise ValueError(f"Feature SHA-256 differs from its extraction receipt: {path}")
    with np.load(path, allow_pickle=False) as source:
        if {"label", "labels", "cache_labels", "masked_labels", "emotion"} & set(source.files):
            raise ValueError(f"Feature shard included supervision: {path}")
        return {key: source[key] for key in source.files}, {**record, "receipt": file_record(receipt_path)}


def verify_rows(arrays, rows, dataset, modality, role):
    key_fields = (*KEYS, "source_utterance_index") if "source_utterance_index" in arrays else KEYS
    for name in key_fields:
        if arrays[name].tolist() != [row[name] for row in rows]:
            raise ValueError(f"{dataset}/{modality}/{role}: Canonical {name} changed")
    features, valid, reason = (arrays[key] for key in ("features", "valid", "missing_reason"))
    if (features.shape != (len(rows), *WIDTHS[dataset][modality]) or features.dtype != np.float32
            or not np.isfinite(features).all() or valid.shape != (len(rows),) or valid.dtype != np.bool_
            or reason.shape != (len(rows),) or reason.dtype.kind != "U"
            or np.any(valid != (reason == "")) or np.any(features[~valid] != 0)
            or np.any(~np.any(features[valid].reshape(int(valid.sum()), prod(features.shape[1:])) != 0, axis=1))):
        raise ValueError(f"{dataset}/{modality}/{role}: Invalid features, validity or missing reasons")
    mask = arrays["label_mask"]
    if mask.dtype != np.bool_ or mask.tolist() != [row["label_mask"] for row in rows] or (role == "test" and mask.any()):
        raise ValueError(f"{dataset}/{modality}/{role}: Unexpected label visibility")
    inputs = arrays["raw_text_sha256" if modality == "text" else "input_sha256"]
    if inputs.tolist() != [input_hash(row, modality) for row in rows] or np.any(valid & (inputs == "")):
        raise ValueError(f"{dataset}/{modality}/{role}: Original input SHA-256 changed")
    identification = repr([tuple(row[name] for name in (*KEYS, "source_utterance_index")) for row in rows]).encode()
    return {"shape": list(features.shape), "dtype": "float32", "rows": len(rows), "valid": int(valid.sum()),
            "dialogues": COUNTS[dataset][ROLE.index(role)][0], "supervision_enabled": int(mask.sum()),
            "missing_reasons": dict(Counter(reason[~valid].tolist())),
            "canonical_key_sha256": digest(identification).hexdigest(),
            "input_sha256_vector_sha256": digest("\n".join(inputs.tolist()).encode()).hexdigest()}


def verify_lane_receipt(record, dataset, modality, role, permit):
    receipt = read_json(REPO / record["receipt"]["path"])
    if modality == "text":
        if receipt["test_labels_used"] is not False:
            raise ValueError("A frozen COSMIC export accessed Test labels")
        return
    lane = permit["lanes"][f"{dataset}/{modality}"]
    if dataset == "IEMOCAP" and modality == "audio":
        frozen = read_json(REPO / V2)
        if (sha256(REPO / V2) != V2_SHA256 or receipt["method"] != "zscore" or receipt["fit_role"] != "train"
                or receipt["role"] != role or receipt["normalizer_sha256"] != lane["weight_sha256"]
                or receipt["raw_shard_sha256"] != frozen["shards"][f"{dataset}/{modality}/{role}"]["sha256"]):
            raise ValueError("Expected selected Train-only IS10 z-score and the original frozen raw IS10 input")
    elif dataset == "IEMOCAP":
        if (receipt["split"] != role or receipt["weight_sha256"] != lane["weight_sha256"]
                or receipt["code_sha256"] != lane["code_sha256"]):
            raise ValueError("IEMOCAP AVI shard was generated with a different DenseFace recipe")
    else:
        asset = "meld_audio_encoder" if modality == "audio" else "meld_visual_weights"
        if receipt["frozen_lane"]["assets"][asset]["sha256"] != lane["weight_sha256"]:
            raise ValueError(f"MELD signed {modality} shard did not use the verified frozen weight")


def verify_features(stage):
    permit_path = stage / "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE.json"
    permit = read_json(permit_path)
    if (sha256(permit_path) != permit_path.with_suffix(".sha256").read_text().strip()
            or permit.get("status") != "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE"
            or permit.get("canonical_sha256") != CANONICAL_SHA or permit.get("downstream_selection_count") != 80
            or permit.get("test_labels_accessed") is not False):
        raise ValueError("The 80 pre-Test selections must be frozen before producing a release manifest")
    canonical = REPO / "canonical_split/canonical_split_manifest.json"
    cosmic = read_json(REPO / COSMIC)
    if (sha256(canonical) != CANONICAL_SHA or sha256(REPO / COSMIC) != COSMIC_SHA256
            or cosmic["canonical_sha256"] != CANONICAL_SHA):
        raise ValueError("Frozen Canonical Split or COSMIC receipt changed")
    runtime = REPO / "features_reconstructed_v2/full_generation"
    gate, grouped = open_gate(runtime)
    recipe = read_json(stage / "SELECTED_FEATURE_RECIPE.json")
    shards = {}
    for dataset, modality, role in product(WIDTHS, ("text", "audio", "visual"), ROLE):
        path = (REPO / SOURCE / dataset / f"{role}.npz" if modality == "text"
                else Path(recipe[dataset][modality][role]))
        arrays, evidence = load_receipted_shard(path, dataset, modality, role, cosmic)
        verify_lane_receipt(evidence, dataset, modality, role, permit)
        shards[f"{dataset}/{modality}/{role}"] = {
            **evidence, **verify_rows(arrays, grouped[dataset, role], dataset, modality, role)}
    lanes = {}
    for name, selected in permit["lanes"].items():
        lanes[name] = {"recipe": selected["recipe"]}
        for field in ("weights", "source", "validation_receipt"):
            approved = selected[field]
            record = file_record(approved["path"])
            if record["sha256"] != approved["sha256"]:
                raise ValueError(f"Frozen {name} {field} changed between selection and release")
            lanes[name][field] = record
    for dataset, text in cosmic["datasets"].items():
        lanes[f"{dataset}/text"] = {"recipe": "7a87f7b COSMIC Fairseq RoBERTa-Large, final four BOS layers",
                                     "checkpoint": text["checkpoints"]["best"], "base_model_sha256": text["base_model_sha256"],
                                     "tokenizer_and_upstream_extraction_sha256": text["text_export"]["tokenizer_and_upstream_extraction_sha256"]}
    return {"schema": "lyx_raw_audio_visual_reconstruction_release_v1", "canonical": file_record(canonical),
            "status": "RAW_EXTRACTORS_AND_18_CLEAN_SHARDS_VERIFIED", "source_media_index_sha256": gate["inference_input_sha256"],
            "fixed_text_freeze": file_record(REPO / COSMIC), "media_permit": file_record(permit_path),
            "selected_recipe": file_record(stage / "SELECTED_FEATURE_RECIPE.json"), "lanes": lanes, "shards": shards}


def verify_meld_replay(stage, record):
    permit_path = stage / "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE.json"
    permit = read_json(permit_path)
    results = {}
    for modality, folder in (("audio", "meld_audio_apply"), ("visual", "meld_visual")):
        historical = REPO / record["shards"][f"MELD/{modality}/test"]["path"]
        replay = stage / folder / "test.npz"
        receipt_path = replay.with_suffix(".json")
        receipt = read_json(receipt_path)
        lane = permit["lanes"][f"MELD/{modality}"]
        if (receipt["feature_sha256"] != sha256(replay) or receipt["split"] != "test"
                or receipt["dataset"] != "MELD" or receipt["canonical_sha256"] != CANONICAL_SHA
                or receipt["code_sha256"] != lane["code_sha256"] or receipt["weight_sha256"] != lane["weight_sha256"]
                or not permit_path.stat().st_mtime_ns <= replay.stat().st_mtime_ns <= receipt_path.stat().st_mtime_ns
                or (modality == "audio" and receipt["test_labels_accessed"] is not False)):
            raise ValueError(f"Fresh MELD {modality} generation has no matching frozen receipt")
        if modality == "visual":
            raw_receipt_path = stage / folder / "raw/test/receipt.json"
            frozen_validation = read_json(lane["validation_receipt"]["path"])
            if (receipt["raw_receipt_sha256"] != sha256(raw_receipt_path)
                    or receipt["chosen_matcher"] != frozen_validation["chosen_matcher"]
                    or receipt["selection_sha256"] != frozen_validation["selection_sha256"]):
                raise ValueError("MELD Test visual encoding changed the frozen Validation matcher selection")
        with np.load(historical, allow_pickle=False) as first, np.load(replay, allow_pickle=False) as second:
            checks = (*KEYS, "valid", "missing_reason", "input_sha256", "label_mask")
            if not all(np.array_equal(first[key], second[key]) for key in checks):
                raise ValueError(f"Fresh MELD {modality} replay differs in Canonical keys, validity or input provenance")
            old, new = first["features"], second["features"]
            if old.shape != new.shape or new.dtype != np.float32 or not np.isfinite(new).all():
                raise ValueError(f"Fresh MELD {modality} replay changed the feature interface")
            error = float(np.max(np.abs(old - new)))
            tolerance = MELD_CROSS_RUNTIME_TOLERANCE[modality]
            if error > tolerance:
                raise ValueError(f"Fresh MELD {modality} replay exceeds frozen {tolerance:g} tolerance: {error}")
        results[modality] = {"feature": file_record(replay), "receipt": file_record(receipt_path),
                             "max_absolute_error": error, "keys_and_validity_equal": True,
                             "threshold_absolute_error": tolerance, "authorized_media_permit_sha256": sha256(permit_path)}
    return results


def verify_iemocap_audio_replay(stage):
    permit = stage / "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE.json"
    runtime = stage / "iemocap_audio/raw_regeneration"
    observations = read_json(runtime / "TV_PARITY.json")
    signed = read_json(REPO / V2)
    if sha256(REPO / V2) != V2_SHA256 or observations["test_labels_accessed"] is not False:
        raise ValueError("Expected the signed raw IS10 reference and label-free Train/Validation replay")
    results = {}
    for role in ROLE:
        entry = signed["shards"][f"IEMOCAP/audio/{role}"]
        old = REPO / "features_reconstructed_v2/full_generation" / entry["path"]
        new = runtime / entry["path"]
        receipt_path = new.with_suffix(".json")
        receipt = read_json(receipt_path)
        if (entry["sha256"] != sha256(old) or receipt["feature_sha256"] != sha256(new)
                or receipt["split"] != role or receipt["execution"]["profile"] != "is10"
                or receipt["execution"]["raw_cache_reused"] is not False or receipt["test_labels_accessed"] is not False
                or (role == "test" and new.stat().st_mtime_ns < permit.stat().st_mtime_ns)):
            raise ValueError(f"Invalid fresh IS10 extraction evidence for {role}")
        with np.load(old, allow_pickle=False) as old_arrays, np.load(new, allow_pickle=False) as new_arrays:
            if set(old_arrays.files) != set(new_arrays.files) or any(
                    not np.array_equal(old_arrays[key], new_arrays[key]) for key in old_arrays.files):
                raise ValueError(f"Fresh IS10 extraction is not bitwise equal for {role}")
        results[role] = {"input_reference_sha256": entry["sha256"], "fresh": file_record(new),
                         "receipt": file_record(receipt_path), "bitwise_equal": True}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-fresh-meld-test", action="store_true")
    parser.add_argument("--verify-fresh-iemocap-audio", action="store_true")
    args = parser.parse_args()
    record = verify_features(args.stage.resolve())
    if args.verify_fresh_meld_test:
        record["label_free_meld_test_replay"] = verify_meld_replay(args.stage.resolve(), record)
    if args.verify_fresh_iemocap_audio:
        record["raw_iemocap_is10_replay"] = verify_iemocap_audio_replay(args.stage.resolve())
    write_json(args.output, record)
    print(len(record["shards"]), "verified Canonical feature shards", flush=True)


if __name__ == "__main__":
    main()
