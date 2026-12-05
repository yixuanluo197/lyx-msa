"""Verify signed per-Seed Validation responses without publishing row-level data."""
from __future__ import annotations

import argparse
from collections import Counter
from csv import DictReader
import json
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from text_adjective_masking_pilot.analysis import response
from text_adjective_masking_pilot.pilot import read_rows

from .infer import E1_PATH, KEYS, LOCAL, PROTOCOL, PROTOCOL_PATH, feature_index, key, read_features, visual_archive
from .pixels import apply_condition


REPORTS = LOCAL.parent.parent / "reports/visual_pilot"


def softmax(logits):
    p = np.exp(logits - logits.max())
    return p / p.sum()


def verify_run(dataset, model, seed, rows, wanted, calibration, receipt):
    indexed = {(row["case_id"], row["condition"]): row for row in rows}
    if set(indexed) != set(wanted) or len(rows) != len(indexed) or len(rows) != receipt["pairs"]:
        raise ValueError("Each admitted crop edit must use exactly one signed model pair")
    params = calibration["calibrators"][f"{dataset}/{model}/{seed}"]
    if (receipt["checkpoint_sha256"] != params["checkpoint_sha256"] or not receipt["clean_top1_matches_archive"]
            or not receipt["peer_visual_text_audio_masks_unchanged"]):
        raise ValueError("Vision paired replay diverged from the original Clean model or masks")
    references = {}
    max_error = 0.
    for identity, row in indexed.items():
        target, variant = wanted[identity]
        if (row["dataset"], row["model"], row["seed"], row["split"]) != (dataset, model, seed, "validation"):
            raise ValueError("A prediction escaped the frozen Validation roster")
        if (not row["valid"] or key(target) != key(row) or target["label"] != row["label"]
                or row["parameters"] != variant["parameters"] or row["checkpoint_sha256"] != receipt["checkpoint_sha256"]
                or row["clean_pixels_sha256"] != variant["clean_pixels_sha256"]
                or row["edited_pixels_sha256"] != variant["edited_pixels_sha256"]):
            raise ValueError("Softmax pair is not bound to the exact crop and known Validation identity")
        p, q = map(np.asarray, (row["clean_probs"], row["corrupted_probs"]))
        p_logit, q_logit = map(np.asarray, (row["clean_logits"], row["corrupted_logits"]))
        if any(v.shape != (6 if dataset == "IEMOCAP" else 7,) or not np.isfinite(v).all()
               for v in (p, q, p_logit, q_logit)):
            raise ValueError("Expected complete finite class vectors")
        max_error = max(max_error, float(np.max(np.abs(p - softmax(p_logit)))), float(np.max(np.abs(q - softmax(q_logit)))))
        if max_error > 1e-6:
            raise ValueError("Probability vector differs from the recorded logits")
        metrics = response(p, q, row["label"])
        if any(row[name] != value for name, value in metrics.items()):
            raise ValueError("Full-vector response does not replay")
        predicted_e1 = 1. / (1. + np.exp(-params["a"] - params["b"] * np.asarray([p.max(), q.max()])))
        if not np.allclose(predicted_e1, [row["clean_e1"], row["corrupted_e1"]], atol=1e-15, rtol=0):
            raise ValueError("Original frozen E1 mapping changed")
        if references.setdefault(key(row), row["clean_probs"]) != row["clean_probs"]:
            raise ValueError("Conditions for one target did not share the same Clean prediction")
        modalities = row["feature_fingerprints"]
        if (len(modalities["visual"]["changed_rows"]) != 1 or any(
                modalities[m]["changed_rows"] or modalities[m]["clean_features_sha256"] != modalities[m]["corrupted_features_sha256"]
                for m in ("text", "audio"))):
            raise ValueError("A visual edit modified unrelated embeddings")
    return max_error


def verify_pixels(stage, dataset, index):
    crop_archive = stage / f"{dataset}_crops.npz"
    edited_archive = stage / f"{dataset}_edited_pixels.npz"
    review = stage / f"{dataset}_VISUAL_HUMAN_REVIEW.csv"
    provenance = index["provenance"]
    if (sha256(edited_archive) != provenance["private_edited_pixels_sha256"]
            or sha256(review) != provenance["private_human_review_sha256"]):
        raise ValueError("Signed crop or review artifact changed")
    with review.open(encoding="utf-8", newline="") as handle:
        rows = list(DictReader(handle))
    targets = index["targets"]
    if (len(rows) != len(targets) * len(PROTOCOL["conditions"])
            or any(row["review_status"] != PROTOCOL["human_review"] for row in rows)):
        raise ValueError("Original human review roster is incomplete")
    with np.load(crop_archive, allow_pickle=False) as clean, np.load(edited_archive, allow_pickle=False) as edited:
        keys = list(zip(*(clean[name].tolist() for name in KEYS), strict=True))
        if ([key(t) for t in targets] != keys or any(not np.array_equal(clean[name], edited[name])
                for name in ("offsets", "frame_indices", "frame_times_s"))):
            raise ValueError("Frame indices or speaker-bound crop rows shifted during visual editing")
        frames, offsets = clean["gray"], clean["offsets"]
        if (offsets[0] != 0 or offsets[-1] != len(frames) or len(offsets) != len(targets) + 1
                or np.any(np.diff(offsets) <= 0)):
            raise ValueError("Missing Clean crop is outside the visual cohort")
        cases = 0
        for condition in PROTOCOL["conditions"]:
            modified = edited[condition]
            if modified.shape != frames.shape or modified.dtype != frames.dtype:
                raise ValueError("Edited crop archive changed its native image grid")
            for i, row in enumerate(targets):
                a, b = offsets[i:i + 2]
                if (not np.isfinite(clean["frame_times_s"][a:b]).all()
                        or np.any(np.diff(clean["frame_indices"][a:b]) <= 0)):
                    raise ValueError("Clean crop metadata is not a strict source frame sequence")
                variant, = (v for v in row["variants"] if v["variant_id"] == condition)
                reconstructed, proof = apply_condition(frames[a:b], condition)
                if not np.array_equal(reconstructed, modified[a:b]) or any(variant[k] != v for k, v in proof.items()):
                    raise ValueError("Edited pixels or nested occlusion/blur parameters did not replay")
                cases += 1
    return {"clean_crop_sha256": sha256(crop_archive), "edited_crop_sha256": sha256(edited_archive),
            "same_frame_grid": True, "bitwise_replayed_pixel_pairs": cases,
            "protected_human_review_sha256": sha256(review), "pending_review_rows": len(rows)}


def run(stage, reports):
    if sha256(E1_PATH) != PROTOCOL["clean_e1_sha256"]:
        raise ValueError("Frozen E1 digest changed")
    calibration = read_json(E1_PATH)
    protocol_sha = sha256(PROTOCOL_PATH)
    summary, all_rows = {}, []
    for dataset in PROTOCOL["datasets"]:
        index, index_sha = feature_index(stage, dataset)
        read_features(stage, index)
        pixel_audit = verify_pixels(stage, dataset, index)
        wanted = {(target["case_id"], v["variant_id"]): (target, v)
                  for target in index["targets"] for v in target["variants"] if v["valid"]}
        receipts = []
        error = 0.
        for seed in PROTOCOL["seeds"]:
            path = stage / f"{dataset}_{seed}_predictions.jsonl"
            receipt = read_json(path.with_suffix(".json"))
            if (receipt["dataset"], receipt["role"], receipt["seed"], receipt["test_inputs_opened"],
                    receipt["protocol_sha256"], receipt["visual_index_sha256"], receipt["prediction_sha256"]) != (
                    dataset, "validation", seed, False, protocol_sha, index_sha, sha256(path)):
                raise ValueError("Validation run digest, cohort, or identity changed")
            rows = read_rows(path)
            if set(receipt["models"]) != set(PROTOCOL["models"]) or len(rows) != len(wanted) * len(PROTOCOL["models"]):
                raise ValueError("Missing signed visual runs")
            for model in PROTOCOL["models"]:
                record_group = [row for row in rows if row["model"] == model]
                error = max(error, verify_run(dataset, model, seed, record_group, wanted, calibration,
                                              receipt["models"][model]))
            receipts.append(receipt)
            all_rows.extend(rows)
        summary[dataset] = {
            "targets": len(index["targets"]), "admitted_edits": len(wanted),
            "count_per_condition": dict(Counter(condition for _, condition in wanted)),
            "visual_index_sha256": index_sha, "feature_archive_sha256": visual_archive(index)["sha256"],
            "softmax_recompute_max_abs_error": error, "inference": receipts, "pixels": pixel_audit,
        }
    path = stage / "PREDICTION_RESPONSES.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    reports.mkdir(parents=True, exist_ok=True)
    write_json(reports / "VISUAL_PAIRED_INFERENCE_AUDIT.json", {
        "role": "validation", "test_inputs_opened": False, "status": "TECHNICAL_PAIRING_PASSED",
        "human_review": PROTOCOL["human_review"], "runs": sum(len(d["inference"]) for d in summary.values()) * len(PROTOCOL["models"]),
        "prediction_pairs": len(all_rows), "private_predictions_sha256": sha256(path),
        "protocol_sha256": protocol_sha, "clean_e1_sha256": PROTOCOL["clean_e1_sha256"], "datasets": summary,
    })
    print(f"Verified {len(all_rows)} signed logit and probability pairs across the 20 Validation replays.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage != LOCAL and LOCAL not in stage.parents:
        raise ValueError("Use an ignored visual stage")
    run(stage, args.reports)


if __name__ == "__main__":
    main()
