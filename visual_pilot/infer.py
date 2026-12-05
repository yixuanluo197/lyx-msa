"""Validation-only frozen graph pairing on speaker-aligned DenseFace edits."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from audio_pilot.infer import assert_same_prediction, private_path, probabilities
from confidence_calibration.clean_e1.experiment import apply_e1
from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from hybrid_feature_reproduction.evaluate import ordered_keys
from hybrid_feature_reproduction.train import device as checked_device
from paired_inference.pipeline import (
    Features, SIZES, archived_logits, digest_arrays, eligibility, inject, load_frozen,
    max_error, replay_dialogue, restrict_pair,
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


def index_path(stage, dataset):
    return stage / f"{dataset}_visual_index.json"


def feature_index(stage, dataset):
    path = index_path(stage, dataset)
    index = read_json(path)
    rows = index["targets"]
    if ((index["dataset"], index["role"], index["test_inputs_opened"]) != (dataset, "validation", False)
            or len(rows) != PROTOCOL["targets_per_dataset"]
            or len({target["case_id"] for target in rows}) != len(rows)
            or len({key(target) for target in rows}) != len(rows)):
        raise ValueError("Expected 50 unique signed Validation visual targets")
    visual_archive(index)
    for target in rows:
        observed = [variant["variant_id"] for variant in target["variants"]]
        if len(observed) != len(PROTOCOL["conditions"]) or set(observed) != set(PROTOCOL["conditions"]):
            raise ValueError("Target is missing preregistered visual edit conditions")
        grid = {(v["source_frame_identity_sha256"], v["frames"], v["clean_pixels_sha256"]) for v in target["variants"]}
        if len(grid) != 1 or next(iter(grid))[1] < 1:
            raise ValueError("Visual conditions must reuse exactly the same frame grid and Clean crops")
    return index, sha256(path)


def visual_archive(index):
    shard = index["archive"]
    if shard["rows"] != len(index["targets"]) or set(shard["variants"]) != set(PROTOCOL["conditions"]):
        raise ValueError("Visual feature shard roster disagrees with the signed index")
    return shard


def read_features(stage, index):
    archive = visual_archive(index)
    path = private_path(stage, archive["path"])
    if sha256(path) != archive["sha256"]:
        raise ValueError("Signed DenseFace edits changed")
    with np.load(path, allow_pickle=False) as data:
        keys = list(zip(*(data[name].tolist() for name in KEYS), strict=True))
        clean, edited = data["clean"], data["edited"]
        condition_ids = data["variant_ids"].tolist() if "variant_ids" in data.files else PROTOCOL["conditions"]
    rows = index["targets"]
    n = len(rows)
    if (len(keys) != len(set(keys)) or set(keys) != {key(row) for row in rows}
            or clean.shape != (n, 342) or edited.shape != (n, len(condition_ids), 342)
            or len(condition_ids) != len(set(condition_ids)) or set(condition_ids) != set(PROTOCOL["conditions"])
            or clean.dtype != np.float32 or edited.dtype != np.float32
            or not np.isfinite(clean).all() or not np.isfinite(edited).all()):
        raise ValueError("Expected signed, finite float32 342D DenseFace embeddings in the selected cohort")
    return {row: (clean[i], {name: edited[i, j] for j, name in enumerate(condition_ids)}) for i, row in enumerate(keys)}


def prepare_cases(stage, dataset, index, items):
    source_features = read_features(stage, index)
    lookup = graph_locations(items)
    cases, clean_views, registered_by_dialogue = defaultdict(list), {}, {}
    clean_max = 0.
    for target in index["targets"]:
        ident = key(target)
        dialogue, position = lookup[ident]
        item = items[dialogue]
        n = len(item["utterance_ids"])
        if (int(item["labels"][position]) != target["label"] or not item["label_mask"][position]
                or not item["valid"]["visual"][position]):
            raise ValueError("Selected target lost its known label or shared registered visual observation")
        if dialogue not in registered_by_dialogue:
            registered_by_dialogue[dialogue] = {
                modality: Features(item["features"][modality].numpy(), item["valid"][modality].numpy(),
                                   item["missing_reason"][modality]).verify(n, SIZES[dataset][modality])
                for modality in MODALITIES
            }
        registered = registered_by_dialogue[dialogue]
        clean, edited = source_features[ident]
        visual = registered["visual"]
        clean_error = max_error(clean, visual.values[position])
        clean_max = max(clean_max, clean_error)
        if clean_error > PROTOCOL["absolute_tolerance"]["visual"]:
            raise ValueError(f"Clean DenseFace did not reproduce its frozen feature ({clean_error:.9g})")
        clean_values = visual.values.copy()
        clean_values[position] = clean
        clean_vision = Features(clean_values, visual.valid, visual.reasons).verify(n, (342,))
        clean_views[dialogue, position] = inject(item, {**registered, "visual": clean_vision})
        for variant in target["variants"]:
            if not variant["valid"]:
                continue
            condition = variant["variant_id"]
            if variant["clean_pixels_sha256"] == variant["edited_pixels_sha256"]:
                raise ValueError("An unchanged image entered the visual cohort")
            alt_values = clean_values.copy()
            alt_values[position] = edited[condition]
            alt_vision = Features(alt_values, visual.valid, visual.reasons).verify(n, (342,))
            lanes = {m: (registered[m], registered[m]) for m in MODALITIES}
            lanes["visual"] = clean_vision, alt_vision
            base, altered, proof = restrict_pair(lanes, registered, n, position, {"visual"}, False)
            if (proof["visual"]["changed_rows"] != [position]
                    or not eligibility({"visual"}, item["label_mask"].numpy(), base, altered)[position]
                    or any(proof[m]["clean_features_sha256"] != proof[m]["corrupted_features_sha256"] for m in ("text", "audio"))):
                raise ValueError("Visual crop intervention changed an unrelated modality, row or mask")
            cases[dialogue].append((target, position, variant, inject(item, altered), proof))
    return cases, clean_views, clean_max


def replay_model(dataset, seed, model_name, group, cases, clean_views, device, calibration):
    items = group["items"]
    model, adapter, conf, archived_path, source = load_frozen(group["group"], model_name, seed, device)
    model.eval()
    out, checks = [], defaultdict(float)
    for dialogue, variants in cases.items():
        archive = archived_logits(archived_path, ordered_keys([items[dialogue]]))
        clean_predictions = {}
        for target, position, variant, altered, fingerprints in variants:
            if position not in clean_predictions:
                clean_outputs, clean_logs = replay_dialogue(model, adapter, conf, device, items, dialogue,
                                                            clean_views[dialogue, position])
                log_diff, prob_diff = assert_same_prediction(archive, clean_logs)
                checks["max_clean_log_probability_abs_error"] = max(checks["max_clean_log_probability_abs_error"], log_diff)
                checks["max_clean_probability_abs_error"] = max(checks["max_clean_probability_abs_error"], prob_diff)
                clean_predictions[position] = (clean_outputs, clean_logs)
            clean_outputs, clean_logs = clean_predictions[position]
            altered_outputs, altered_logs = replay_dialogue(model, adapter, conf, device, items, dialogue, altered)
            if not out:
                _, repeat = replay_dialogue(model, adapter, conf, device, items, dialogue, altered)
                checks["repeat_log_probability_error"], checks["repeat_probability_error"] = assert_same_prediction(altered_logs, repeat)
            p, q = probabilities(clean_logs[position]), probabilities(altered_logs[position])
            clean_e1, corrupted_e1 = apply_e1(calibration, dataset, model_name, seed, source["checkpoint_sha256"],
                                             [p.max(), q.max()]).tolist()
            out.append({
                "dataset": dataset, "split": "validation", "seed": seed, "model": model_name,
                **dict(zip(KEYS, key(target), strict=True)), "label": target["label"], "case_id": target["case_id"],
                "condition": variant["variant_id"], "version_id": variant["variant_id"], "valid": True,
                "parameters": variant["parameters"], "clean_pixels_sha256": variant["clean_pixels_sha256"],
                "edited_pixels_sha256": variant["edited_pixels_sha256"],
                "clean_probs": p.tolist(), "corrupted_probs": q.tolist(),
                "clean_e1": clean_e1, "corrupted_e1": corrupted_e1, **response(p, q, target["label"]),
                "clean_logits": clean_outputs[position].tolist(), "corrupted_logits": altered_outputs[position].tolist(),
                "clean_dialogue_logits_sha256": digest_arrays(clean_outputs),
                "corrupted_dialogue_logits_sha256": digest_arrays(altered_outputs),
                "checkpoint_sha256": source["checkpoint_sha256"],
                "validation_predictions_sha256": source["validation_predictions_sha256"],
                "feature_fingerprints": fingerprints,
            })
    if not out:
        raise ValueError("No valid visual edits passed the frozen forward")
    del model
    torch.cuda.empty_cache()
    return out, {
        "pairs": len(out), "clean_top1_matches_archive": True, "repeated_corrupted_top1": True,
        "peer_visual_text_audio_masks_unchanged": True,
        "checkpoint_sha256": source["checkpoint_sha256"],
        "validation_predictions_sha256": source["validation_predictions_sha256"], **checks,
    }


def run(stage, dataset, seed, gpu, gpu_uuid):
    if seed not in PROTOCOL["seeds"]:
        raise ValueError("Only original frozen Seed values are allowed")
    index, index_sha = feature_index(stage, dataset)
    protocol_sha = sha256(PROTOCOL_PATH)
    technical = PROTOCOL["technical_seed"]
    if seed != technical:
        for name in PROTOCOL["datasets"]:
            earlier = stage / f"{name}_{technical}_predictions"
            proof = read_json(earlier.with_suffix(".json"))
            if (proof["visual_index_sha256"] != sha256(index_path(stage, name))
                    or proof["test_inputs_opened"] or proof["protocol_sha256"] != protocol_sha
                    or set(proof["models"]) != set(PROTOCOL["models"])
                    or proof["prediction_sha256"] != sha256(earlier.with_suffix(".jsonl"))):
                raise ValueError("Complete both preregistered first-Seed checks before running the other Seeds")
    prefix = stage / f"{dataset}_{seed}_predictions"
    if prefix.with_suffix(".json").exists() or prefix.with_suffix(".jsonl").exists():
        raise FileExistsError("Use a new private output for this run")
    if sha256(E1_PATH) != PROTOCOL["clean_e1_sha256"]:
        raise ValueError("Clean E1 parameters changed")
    data = open_validation()[0][dataset]
    cases, clean, clean_error = prepare_cases(stage, dataset, index, data["items"])
    device, hardware = checked_device(gpu, gpu_uuid)
    calibration = read_json(E1_PATH)
    rows, models = [], {}
    for name in PROTOCOL["models"]:
        output, proof = replay_model(dataset, seed, name, data, cases, clean, device, calibration)
        rows += output
        models[name] = proof
        print(dataset, seed, name, "verified pairs", len(output), flush=True)
    write_rows(prefix.with_suffix(".jsonl"), rows)
    write_json(prefix.with_suffix(".json"), {
        "dataset": dataset, "role": "validation", "seed": seed, "test_inputs_opened": False, "models": models,
        "visual_index_sha256": index_sha, "protocol_sha256": protocol_sha, "max_clean_feature_error": clean_error,
        "prediction_sha256": sha256(prefix.with_suffix(".jsonl")), "cuda_version": hardware["torch_cuda"],
        "gpu_name": hardware["name"], "torch_version": str(torch.__version__),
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
        raise ValueError("Save all private visual assets under visual_pilot/local")
    run(stage, args.dataset, args.seed, args.gpu, args.gpu_uuid)


if __name__ == "__main__":
    main()
