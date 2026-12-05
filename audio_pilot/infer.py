"""Replay the frozen graph models with each QC-admitted Validation audio version."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from confidence_calibration.clean_e1.experiment import apply_e1
from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from hybrid_feature_reproduction.evaluate import ordered_keys
from hybrid_feature_reproduction.train import device as checked_device
from paired_inference.pipeline import (
    Features, SIZES, archived_logits, digest_arrays, eligibility, inject, load_frozen, max_error, replay_dialogue, restrict_pair,
)
from text_adjective_masking_pilot.analysis import response
from text_adjective_masking_pilot.assets import open_validation
from text_adjective_masking_pilot.pilot import graph_locations, write_rows


ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
PROTOCOL_PATH = ROOT / "protocol.json"
PROTOCOL = read_json(PROTOCOL_PATH)
E1_PATH = ROOT.parent / "confidence_calibration/clean_e1/E1_PARAMETERS.json"
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
MODALITIES = ("text", "audio", "visual")


def key(row):
    return tuple(row[name] for name in KEYS)


def probabilities(logs):
    return np.exp(logs.astype(np.float64))


def assert_same_prediction(reference, replay):
    limit = PROTOCOL["absolute_tolerance"]
    log_error = max_error(reference, replay)
    probability_error = max_error(probabilities(reference), probabilities(replay))
    if (log_error > limit["log_probabilities"] or probability_error > limit["probabilities"]
            or not np.array_equal(reference.argmax(1), replay.argmax(1))):
        raise ValueError(f"Frozen validation replay mismatch: log={log_error:.9g}, probability={probability_error:.9g}")
    return log_error, probability_error


def private_path(stage, name):
    path = (stage / name).resolve()
    if stage not in path.parents:
        raise ValueError("Feature record must resolve within the private pilot stage")
    return path


def feature_index(stage, dataset):
    path = stage / f"{dataset}_feature_index.json"
    index = read_json(path)
    if ((index["dataset"], index["role"], index["test_inputs_opened"]) != (dataset, "validation", False)
            or len(index["targets"]) != PROTOCOL["targets_per_dataset"]):
        raise ValueError("Expected the complete preregistered Validation-only source cohort")
    if len({r["case_id"] for r in index["targets"]}) != len(index["targets"]):
        raise ValueError("Duplicated source identity in audio Pilot feature index")
    return index, sha256(path)


def read_dialogue_features(stage, dataset, record, item):
    path = private_path(stage, record["path"])
    if sha256(path) != record["sha256"]:
        raise ValueError("Signed per-dialogue feature archive changed")
    wanted = ordered_keys([item])
    with np.load(path, allow_pickle=False) as archive:
        keys = list(zip(*(archive[k].tolist() for k in KEYS), strict=True))
        if len(keys) != len(set(keys)) or set(keys) != set(wanted):
            raise ValueError("Audio archive does not match the complete downstream dialogue")
        position = {k: i for i, k in enumerate(keys)}
        order = [position[k] for k in wanted]
        n = len(keys)
        width = SIZES[dataset]["audio"]
        clean = Features(archive["clean"][order], archive["valid"][order], archive["missing_reason"][order]).verify(n, width)
        indices = list(zip(archive["case_id"].tolist(), archive["variant_id"].tolist(), strict=True))
        changed = archive["edited"]
        if len(indices) != len(set(indices)) or changed.shape != (len(indices), n, *width):
            raise ValueError("Audio variants do not resolve to one full feature tensor each")
        edited = {k: Features(edited[order], clean.valid, clean.reasons).verify(n, width)
                  for k, edited in zip(indices, changed, strict=True)}
    return clean, edited


def attach_cases(stage, dataset, index, items):
    lookup = graph_locations(items)
    position_by_dialogue = {item["dialogue_id"]: i for i, item in enumerate(items)}
    by_dialogue = defaultdict(list)
    for target in index["targets"]:
        dialogue, target_index = lookup[key(target)]
        item = items[dialogue]
        if (int(item["labels"][target_index]) != target["label"] or not item["label_mask"][target_index]
                or not item["valid"]["audio"][target_index]):
            raise ValueError("A selected target lost its signed known label or audio observation")
        if any(variant["valid"] for variant in target["variants"]):
            by_dialogue[dialogue].append((target, target_index))
    files = {position_by_dialogue[file["dialogue_id"]]: file for file in index["files"]}
    if len(index["files"]) != len(files) or set(files) != set(by_dialogue):
        raise ValueError("Missing or repeated dialogue audio feature archive")
    cases, clean_max = {}, 0.
    for dialogue, targets in by_dialogue.items():
        item = items[dialogue]
        clean, edited = read_dialogue_features(stage, dataset, files[dialogue], item)
        n = len(item["utterance_ids"])
        registered = {m: Features(item["features"][m].numpy(), item["valid"][m].numpy(), item["missing_reason"][m])
                      .verify(n, SIZES[dataset][m]) for m in MODALITIES}
        observed = registered["audio"].valid
        clean_error = max_error(clean.masked(observed).values, registered["audio"].values)
        if clean_error > PROTOCOL["absolute_tolerance"]["audio"]:
            raise ValueError(f"Clean audio features diverged from the frozen Validation archive ({clean_error:.9g})")
        clean_max = max(clean_max, clean_error)
        paired = []
        for target, target_index in targets:
            for variant in target["variants"]:
                uid = (target["case_id"], variant["variant_id"])
                if not variant["valid"]:
                    if uid in edited:
                        raise ValueError("QC-rejected variant entered the feature archive")
                    continue
                replacement = edited.pop(uid)
                lanes = {m: (registered[m], registered[m]) for m in MODALITIES}
                lanes["audio"] = clean, replacement
                original, altered, proof = restrict_pair(lanes, registered, n, target_index, {"audio"}, dataset == "MELD")
                if not eligibility({"audio"}, item["label_mask"].numpy(), original, altered)[target_index]:
                    raise ValueError("A target left the signed audio scoring cohort")
                if any(proof[m]["clean_features_sha256"] != proof[m]["corrupted_features_sha256"] for m in ("text", "visual")):
                    raise ValueError("Audio-only intervention changed a non-target modality")
                paired.append((target, target_index, variant, inject(item, original), inject(item, altered), proof))
        if edited:
            raise ValueError("Unexpected edited variants remained after the signed join")
        if paired:
            cases[dialogue] = paired
    return cases, clean_max


def infer_model(dataset, seed, model_name, group, items, cases, device, calibration):
    model, adapter, config, prediction_path, source = load_frozen(group, model_name, seed, device)
    model.eval()
    records, errors = [], defaultdict(float)
    for dialogue, candidates in cases.items():
        keys = ordered_keys([items[dialogue]])
        clean_item = candidates[0][3]
        clean_logits, clean_logs = replay_dialogue(model, adapter, config, device, items, dialogue, clean_item)
        log_error, p_error = assert_same_prediction(archived_logits(prediction_path, keys), clean_logs)
        errors["clean_log_probability_max_error"] = max(log_error, errors["clean_log_probability_max_error"])
        errors["clean_probability_max_error"] = max(p_error, errors["clean_probability_max_error"])
        clean_probs = probabilities(clean_logs)
        for target, pos, variant, _, updated, proof in candidates:
            alt_logits, alt_logs = replay_dialogue(model, adapter, config, device, items, dialogue, updated)
            if not records:
                _, repeated = replay_dialogue(model, adapter, config, device, items, dialogue, updated)
                errors["repeat_log_probability_max_error"], errors["repeat_probability_max_error"] = assert_same_prediction(alt_logs, repeated)
            p, q = clean_probs[pos], probabilities(alt_logs[pos])
            clean_e1, corrupted_e1 = apply_e1(calibration, dataset, model_name, seed, source["checkpoint_sha256"],
                                             [p.max(), q.max()]).tolist()
            direction = variant.get("direction")
            if direction is None:
                direction = (("up" if variant["parameter"] > 0 else "down") if variant["kind"] == "pitch" else
                             ("up" if variant["kind"] == "timbre" else "additive"))
            records.append({
                "dataset": dataset, "split": "validation", "model": model_name, "seed": seed,
                **dict(zip(KEYS, key(target), strict=True)), "label": target["label"], "case_id": target["case_id"],
                "condition": variant["variant_id"], "version_id": variant["variant_id"],
                "kind": variant["kind"], "strength": variant["strength"], "direction": direction,
                "parameter": variant["parameter"], "parameters": variant["parameters"], "valid": True,
                "clean_sha256": variant["original_sha256"], "corrupted_sha256": variant["edited_sha256"],
                "canonical_clean_wav_sha256": variant["clean_sha256"],
                "clean_pcm_sha256": variant["qc"]["clean_pcm_sha256"],
                "corrupted_pcm_sha256": variant["qc"]["pcm_sha256"],
                "clean_probs": p.tolist(), "corrupted_probs": q.tolist(),
                "clean_e1": clean_e1, "corrupted_e1": corrupted_e1, **response(p, q, target["label"]),
                "checkpoint_sha256": source["checkpoint_sha256"],
                "validation_predictions_sha256": source["validation_predictions_sha256"],
                "clean_dialogue_logits_sha256": digest_arrays(clean_logits),
                "corrupted_dialogue_logits_sha256": digest_arrays(alt_logits), "feature_fingerprints": proof,
            })
    if not records:
        raise ValueError("No variants passed source and prediction verification")
    checks = {
        "checkpoint_sha256": source["checkpoint_sha256"], "validation_predictions_sha256": source["validation_predictions_sha256"],
        "matched_validation_clean_top1": True, "non_audio_inputs_bitwise_equal": True, "repeated_edited_top1_equal": True,
        "pairs": len(records), "checked_dialogues": len(cases), **errors,
    }
    del model
    torch.cuda.empty_cache()
    return records, checks


def run(stage, dataset, seed, gpu, gpu_uuid):
    if seed not in PROTOCOL["seeds"]:
        raise ValueError("Use the original five frozen Seeds")
    index, index_sha = feature_index(stage, dataset)
    condition = PROTOCOL["technical_seed"]
    if seed != condition:
        # Verify that the same frozen audio plan passed the first inferential gate.
        for d in PROTOCOL["datasets"]:
            preliminary = read_json(stage / f"{d}_{condition}_predictions.json")
            if (preliminary["seed"] != condition or preliminary["test_inputs_opened"]
                    or set(preliminary["models"]) != set(PROTOCOL["models"])
                    or preliminary["plan_sha256"] != sha256(stage / f"{d}_feature_index.json")
                    or preliminary["protocol_sha256"] != sha256(PROTOCOL_PATH)
                    or preliminary["prediction_sha256"] != sha256(stage / f"{d}_{condition}_predictions.jsonl")):
                raise ValueError("Only run the remaining Seeds after the exact technical pilot passes on both datasets")
    prefix = stage / f"{dataset}_{seed}_predictions"
    if prefix.with_suffix(".json").exists() or prefix.with_suffix(".jsonl").exists():
        raise FileExistsError("Use a new private output for inference")
    if sha256(E1_PATH) != PROTOCOL["clean_e1_sha256"]:
        raise ValueError("E1 changed since the original clean calibration")
    group = open_validation()[0][dataset]
    items = group["items"]
    cases, clean_error = attach_cases(stage, dataset, index, items)
    device, hardware = checked_device(gpu, gpu_uuid)
    calibration = read_json(E1_PATH)
    results, models = [], {}
    for model in PROTOCOL["models"]:
        scores, details = infer_model(dataset, seed, model, group["group"], items, cases, device, calibration)
        results += scores
        models[model] = details
        print(dataset, seed, model, "verified pairs", len(scores), flush=True)
    write_rows(prefix.with_suffix(".jsonl"), results)
    write_json(prefix.with_suffix(".json"), {
        "dataset": dataset, "role": "validation", "seed": seed, "test_inputs_opened": False, "models": models,
        "plan_sha256": index_sha, "protocol_sha256": sha256(PROTOCOL_PATH), "clean_feature_max_error": clean_error,
        "prediction_sha256": sha256(prefix.with_suffix(".jsonl")), "cuda": hardware["torch_cuda"],
        "gpu_name": hardware["name"], "torch_version": torch.__version__,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    parser.add_argument("--dataset", required=True, choices=PROTOCOL["datasets"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage != LOCAL and LOCAL not in stage.parents:
        raise ValueError("Save signed audio features and predictions in the ignored local stage")
    run(stage, args.dataset, args.seed, args.gpu, args.gpu_uuid)


if __name__ == "__main__":
    main()
