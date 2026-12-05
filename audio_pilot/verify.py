"""Audit final 20 Validation inference runs and merge private response vectors."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from text_adjective_masking_pilot.analysis import response
from text_adjective_masking_pilot.pilot import read_rows

from .infer import E1_PATH, LOCAL, PROTOCOL, PROTOCOL_PATH, feature_index, key, private_path


REPORTS = LOCAL.parent.parent / "reports/audio_pilot"
CONDITIONS = {
    "pitch_m3", "pitch_m2", "pitch_m1", "pitch_p1", "pitch_p2", "pitch_p3",
    "timbre_mild", "timbre_strong", "noise_30db", "noise_20db", "noise_10db",
}


def valid_variants(index):
    variants = {}
    attempts = Counter()
    context = {row["dialogue_id"]: row["context_rows"] for row in index["files"]}
    for target in index["targets"]:
        roster = [v["variant_id"] for v in target["variants"]]
        if Counter(roster) != Counter(CONDITIONS):
            raise ValueError("Every target needs the full preregistered audio attempt roster")
        for variant in target["variants"]:
            condition = variant["variant_id"]
            attempts[condition, variant["valid"]] += 1
            if variant["valid"]:
                n = context[target["dialogue_id"]]
                proof = variant["feature_proof"]
                if (proof["context_rows_encoded"] != n
                        or proof["raw_indices_reextracted_for_corrupted"] != [target["source_utterance_index"]]
                        or proof["raw_untouched_reused"] != n - 1 or not proof["peer_raw_descriptors_bitwise_equal"]
                        or not 0 <= proof["non_target_rows_with_changed_output"] <= n - 1
                        or proof["edited_features_sha256"] == proof["clean_features_sha256"]):
                    raise ValueError("Waveform edit was not re-extracted and replayed in its original audio context")
                variants[target["case_id"], condition] = target, variant
    return variants, attempts


def verify_model(rows, model, dataset, seed, expected, calibration, proof):
    indexed = {(row["case_id"], row["condition"]): row for row in rows}
    if set(indexed) != set(expected) or len(indexed) != len(rows) or len(rows) != proof["pairs"]:
        raise ValueError("A frozen model must score every admitted physical edit exactly once")
    fitted = calibration["calibrators"][f"{dataset}/{model}/{seed}"]
    if fitted["checkpoint_sha256"] != proof["checkpoint_sha256"] or not proof["matched_validation_clean_top1"]:
        raise ValueError("The scored model does not match the frozen Clean calibration")
    clean_by_key = {}
    for ident, row in indexed.items():
        target, variant = expected[ident]
        if (row["dataset"], row["split"], row["model"], row["seed"], row["valid"]) != (dataset, "validation", model, seed, True):
            raise ValueError("A private prediction escaped its known Validation role")
        if (key(row) != key(target) or row["label"] != target["label"]
                or row["clean_sha256"] != variant["original_sha256"] or row["corrupted_sha256"] != variant["edited_sha256"]
                or row["canonical_clean_wav_sha256"] != variant["clean_sha256"]
                or row["clean_pcm_sha256"] != variant["qc"]["clean_pcm_sha256"]
                or row["corrupted_pcm_sha256"] != variant["qc"]["pcm_sha256"]
                or row["parameters"] != variant["parameters"] or row["checkpoint_sha256"] != fitted["checkpoint_sha256"]):
            raise ValueError("The response does not bind signed input and canonical identity")
        base, altered = (np.asarray(row[name]) for name in ("clean_probs", "corrupted_probs"))
        if base.shape != altered.shape or base.shape != (6 if dataset == "IEMOCAP" else 7,):
            raise ValueError("Archived outputs must store the full class vector")
        observed = response(base, altered, row["label"])
        if any(observed[name] != row[name] for name in observed):
            raise ValueError("Output diagnostics do not independently replay from archived vectors")
        maximum = np.array([base.max(), altered.max()])
        mapped = 1 / (1 + np.exp(-fitted["a"] - fitted["b"] * maximum))
        if not np.allclose(mapped, [row["clean_e1"], row["corrupted_e1"]], atol=1e-15, rtol=0):
            raise ValueError("Frozen E1 mapping changed")
        saved_clean = clean_by_key.setdefault(key(row), row["clean_probs"])
        if row["clean_probs"] != saved_clean:
            raise ValueError("A paired comparison changed its Clean reference")
        fingerprints = row["feature_fingerprints"]
        for unchanged in ("text", "visual"):
            check = fingerprints[unchanged]
            if check["changed_rows"] or check["clean_features_sha256"] != check["corrupted_features_sha256"]:
                raise ValueError("A text or visual tensor changed in an audio-only pair")
        changed = fingerprints["audio"]["changed_rows"]
        if not changed or dataset == "IEMOCAP" and len(changed) != 1:
            raise ValueError("Unexpected audio dependency range in downstream input")


def run(stage, report_dir):
    protocol_sha = sha256(PROTOCOL_PATH)
    if sha256(E1_PATH) != PROTOCOL["clean_e1_sha256"]:
        raise ValueError("Frozen E1 digest changed")
    calibration = read_json(E1_PATH)
    source_summary, predictions = {}, []
    for dataset in PROTOCOL["datasets"]:
        index, index_sha = feature_index(stage, dataset)
        expected, attempts = valid_variants(index)
        proofs = []
        for seed in PROTOCOL["seeds"]:
            path = stage / f"{dataset}_{seed}_predictions.jsonl"
            receipt = read_json(path.with_suffix(".json"))
            if (receipt["role"] != "validation" or receipt["dataset"] != dataset or receipt["seed"] != seed
                    or receipt["test_inputs_opened"] or receipt["prediction_sha256"] != sha256(path)
                    or receipt["plan_sha256"] != index_sha or receipt["protocol_sha256"] != protocol_sha
                    or set(receipt["models"]) != set(PROTOCOL["models"])):
                raise ValueError("Prediction SHA, frozen plan or original Validation record changed")
            rows = read_rows(path)
            for model, proof in receipt["models"].items():
                verify_model([r for r in rows if r["model"] == model], model, dataset, seed, expected, calibration, proof)
            if len(rows) != len(expected) * len(PROTOCOL["models"]):
                raise ValueError("Unexpected rows outside the frozen models")
            predictions.extend(rows)
            proofs.append(receipt)
        sources = {f"{i:02d}": sha256(private_path(stage, record["path"])) for i, record in enumerate(index["files"], 1)}
        if list(sources.values()) != [record["sha256"] for record in index["files"]]:
            raise ValueError("Frozen per-dialogue audio artifacts changed")
        source_summary[dataset] = {
            "selected_targets": len(index["targets"]), "accepted_variants": len(expected),
            "full_dialogue_audio_replays": len(expected) if dataset == "MELD" else 0,
            "variants_with_audio_context_peer_updates": sum(
                v["feature_proof"]["non_target_rows_with_changed_output"] > 0 for _, v in expected.values()),
            "valid_and_rejected_per_condition": {condition: {"valid": attempts[condition, True],
                                                            "rejected": attempts[condition, False]}
                                                 for condition in sorted(CONDITIONS)},
            "feature_index_sha256": index_sha, "private_dialogue_feature_sha256": sources, "inference": proofs,
        }
    payload = stage / "PREDICTION_RESPONSES.jsonl"
    with payload.open("x", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "AUDIO_PAIRED_INFERENCE_AUDIT.json", {
        "role": "validation", "test_inputs_opened": False,
        "status": "TECHNICAL_PAIRING_PASSED", "human_review": PROTOCOL["human_review"],
        "runs": len(PROTOCOL["datasets"]) * len(PROTOCOL["models"]) * len(PROTOCOL["seeds"]),
        "paired_records": len(predictions), "protocol_sha256": protocol_sha,
        "clean_e1_sha256": PROTOCOL["clean_e1_sha256"], "private_response_sha256": sha256(payload),
        "datasets": source_summary,
    })
    print(f"All 20 frozen runs verified, {len(predictions)} admitted audio pairs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage != LOCAL and LOCAL not in stage.parents:
        raise ValueError("Save signed results in the ignored local stage")
    run(stage, args.reports)


if __name__ == "__main__":
    main()
