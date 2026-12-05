"""Recover numerical logits for the signed MELD Pitch/Timbre Validation pairs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from audio_pilot.infer import assert_same_prediction, probabilities
from confidence_calibration.clean_e1.experiment import apply_e1
from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from hybrid_feature_reproduction.evaluate import ordered_keys
from hybrid_feature_reproduction.train import device as checked_device
from paired_inference.pipeline import (
    Features, SIZES, archived_logits, digest_arrays, eligibility, inject, load_frozen, max_error, replay_dialogue, restrict_pair,
)
from text_adjective_masking_pilot.analysis import response
from text_adjective_masking_pilot.assets import open_validation
from text_adjective_masking_pilot.pilot import graph_locations

from .diagnose import AP, AUDIO_TOL, KEYS, KINDS, MODELS, PRIVATE, REPO, SEEDS, array_keys, audio_sources, key

E1_PATH = REPO / "confidence_calibration/clean_e1/E1_PARAMETERS.json"
E1_SHA = "0d6b134cd392852a04c6e64ea2f5ba53d3eae3cf46b7e5fffbd908c9dc262e39"
P_TOL = 1e-4
DATASET = "MELD"


def archived_rows(stage, seed, receipt):
    path = stage / f"MELD_{seed}_predictions.jsonl"
    if sha256(path) != receipt["prediction_sha256"]:
        raise ValueError("Prior per-seed prediction artifact SHA changed")
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["kind"] not in KINDS:
                continue
            ident = row["case_id"], row["condition"], row["model"]
            if ((row["dataset"], row["seed"], row["split"]) != (DATASET, seed, "validation")
                    or not row["valid"] or ident in rows):
                raise ValueError("Previous model pair has invalid signed identity")
            rows[ident] = row
    return rows


def dialogue_features(record, item, allow):
    path = AP / record["path"]
    if AP not in path.resolve().parents or sha256(path) != record["sha256"]:
        raise ValueError("Signed per-dialogue audio features changed")
    wanted = ordered_keys([item])
    with np.load(path, allow_pickle=False) as archive:
        keys = array_keys(archive)
        if len(keys) != len(set(keys)) or set(keys) != set(wanted):
            raise ValueError("Archive does not match complete downstream dialogue")
        lookup = {k: i for i, k in enumerate(keys)}
        order = [lookup[k] for k in wanted]
        n = len(keys)
        clean = Features(archive["clean"][order], archive["valid"][order],
                         archive["missing_reason"][order]).verify(n, (300,))
        ids = list(zip(archive["case_id"].tolist(), archive["variant_id"].tolist(), strict=True))
        if len(ids) != len(set(ids)) or not allow <= set(ids):
            raise ValueError("Missing or duplicated signed variants")
        # An NPZ decodes the complete member, but only requested Pitch/Timbre
        # variants are indexed, validated or passed to any downstream model.
        changed = archive["edited"]
        return clean, {case: Features(changed[i, order], clean.valid, clean.reasons).verify(n, (300,))
                       for i, case in enumerate(ids) if case in allow}


def cases(index, items, allowed):
    locations = graph_locations(items)
    by_dialogue = defaultdict(list)
    for target, variant in allowed:
        dialogue, target_pos = locations[key(target)]
        item = items[dialogue]
        if (int(item["labels"][target_pos]) != target["label"] or not item["label_mask"][target_pos]
                or not item["valid"]["audio"][target_pos]):
            raise ValueError("A signed MELD Validation target lost its label or valid audio")
        by_dialogue[dialogue].append((target, target_pos, variant))
    archive = {record["dialogue_id"]: record for record in index["files"]}
    for dialogue, variants in sorted(by_dialogue.items()):
        item = items[dialogue]
        allowed_variants = {(target["case_id"], variant["variant_id"]) for target, _, variant in variants}
        clean, edited = dialogue_features(archive[item["dialogue_id"]], item, allowed_variants)
        n = len(item["utterance_ids"])
        registered = {m: Features(item["features"][m].numpy(), item["valid"][m].numpy(), item["missing_reason"][m])
                      .verify(n, SIZES[DATASET][m]) for m in ("text", "audio", "visual")}
        if max_error(clean.masked(registered["audio"].valid).values, registered["audio"].values) > AUDIO_TOL:
            raise ValueError("Archived clean MELD features changed")
        records = []
        for target, idx, variant in variants:
            replacement = edited[target["case_id"], variant["variant_id"]]
            lanes = {m: (registered[m], registered[m]) for m in registered}
            lanes["audio"] = clean, replacement
            original, altered, proof = restrict_pair(lanes, registered, n, idx, {"audio"}, True)
            if not eligibility({"audio"}, item["label_mask"].numpy(), original, altered)[idx]:
                raise ValueError("A target left the signed audio scoring cohort")
            records.append((target, idx, variant, inject(item, altered), proof))
        yield dialogue, inject(item, original), records


def probability_error(old, p, q):
    expected = np.array([old["clean_probs"], old["corrupted_probs"]])
    actual = np.array([p, q])
    diff = max_error(expected, actual)
    if diff > P_TOL or not np.array_equal(expected.argmax(1), actual.argmax(1)):
        raise ValueError(f"Frozen replay mismatched prior Audio Pilot probabilities (max {diff:.3g})")
    return diff


def run(stage, seed, gpu, uuid):
    _, index, allowed, _, history = audio_sources(AP)
    receipt = next(r for r in history["datasets"][DATASET]["inference"] if r["seed"] == seed)
    archived = archived_rows(AP, seed, receipt)
    if sha256(E1_PATH) != E1_SHA:
        raise ValueError("Frozen E1 changed")
    e1 = read_json(E1_PATH)
    identity = open_validation()[0][DATASET]
    items = identity["items"]
    cases_to_run = list(cases(index, items, allowed))
    device, hardware = checked_device(gpu, uuid)
    rows = []
    drift = defaultdict(float)
    match = Counter()
    for name in MODELS:
        model, adapter, config, prior, source = load_frozen(identity["group"], name, seed, device)
        model.eval()
        for dialogue, clean, variants in cases_to_run:
            keys = ordered_keys([items[dialogue]])
            clean_logits, clean_logs = replay_dialogue(model, adapter, config, device, items, dialogue, clean)
            assert_same_prediction(archived_logits(prior, keys), clean_logs)
            clean_probs = probabilities(clean_logs)
            for t, pos, variant, edited, audio_proof in variants:
                rec_id = t["case_id"], variant["variant_id"], name
                old = archived.pop(rec_id)
                if (key(t) != key(old) or t["label"] != old["label"]
                        or variant["original_sha256"] != old["clean_sha256"]
                        or variant["edited_sha256"] != old["corrupted_sha256"]
                        or old["feature_fingerprints"] != audio_proof
                        or source["checkpoint_sha256"] != old["checkpoint_sha256"]
                        or source["validation_predictions_sha256"] != old["validation_predictions_sha256"]):
                    raise ValueError("Archived waveform/identity/features/weights digest mismatch")
                edited_logits, edited_logs = replay_dialogue(model, adapter, config, device, items, dialogue, edited)
                q = probabilities(edited_logs)[pos]
                p = clean_probs[pos]
                drift[name] = max(drift[name], probability_error(old, p, q))
                match[name + "_clean"] += digest_arrays(clean_logits) == old["clean_dialogue_logits_sha256"]
                match[name + "_edited"] += digest_arrays(edited_logits) == old["corrupted_dialogue_logits_sha256"]
                conf = np.array([p.max(), q.max()])
                clean_e1, corrupted_e1 = apply_e1(e1, DATASET, name, seed, source["checkpoint_sha256"], conf).tolist()
                rows.append({
                    "case_id": t["case_id"], "condition": variant["variant_id"], "kind": variant["kind"],
                    "model": name, "seed": seed, "role": "validation", **dict(zip(KEYS, key(t))),
                    "label": t["label"], "clean_logits": clean_logits[pos].tolist(), "edited_logits": edited_logits[pos].tolist(),
                    "clean_probs": p.tolist(), "corrupted_probs": q.tolist(), "clean_e1": clean_e1,
                    "corrupted_e1": corrupted_e1, **response(p, q, t["label"]),
                })
        del model
        torch.cuda.empty_cache()
    if archived or len(rows) != len(allowed) * len(MODELS):
        raise ValueError("Incomplete downstream diagnosis of the signed cohort")
    output = stage / f"{seed}_replayed_predictions.jsonl"
    with output.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(output.with_suffix(".json"), {
        "role": "validation", "test_inputs_opened": False, "pairs": len(rows), "seed": seed,
        "archived_probabilities_max_abs_delta": dict(drift), "dialogue_logits_digest_equivalent": dict(match),
        "artifact_sha256": sha256(output), "original_prediction_sha256": receipt["prediction_sha256"],
        "gpu_type": hardware["name"], "non_audio_and_masks_bitwise": True,
    })
    print(f"Seed {seed}: {len(rows)} frozen graph outputs, max probability Δ={max(drift.values()):.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--gpu", type=int, choices=range(4), required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--stage", type=Path, default=PRIVATE)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage != PRIVATE and PRIVATE not in stage.parents:
        raise ValueError("Keep paired logits and probabilities inside the ignored local stage")
    stage.mkdir(parents=True, exist_ok=True)
    run(stage, args.seed, args.gpu, args.gpu_uuid)


if __name__ == "__main__":
    main()
