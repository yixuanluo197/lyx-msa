"""Verify the complete Validation pilot and produce publishable numerical/source evidence."""
import argparse
from collections import Counter
from csv import DictReader
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from paired_inference.text import file_sha256

from .analysis import response
from .assets import write_json
from .fairseq_worker import key, read_json, sha_text
from .masking import CONTENT_POS, protected
from .pilot import E1, PRIVATE, PROTOCOL, REPORT, ROOT, read_rows


def validate_dataset(stage, dataset, calibration):
    selected_path = stage / f"{dataset}_selected.json"
    selected = read_json(selected_path)["rows"]
    review_path = stage / f"{dataset}_HUMAN_REVIEW.csv"
    with review_path.open(encoding="utf-8", newline="") as handle:
        review = list(DictReader(handle))
    if any(row["review_status"] != "PENDING_HUMAN_REVIEW" or row["reviewer_1_decision"] or row["reviewer_2_decision"]
           or sha_text(row["original_transcript"]) != row["original_sha256"]
           or sha_text(row["edited_transcript"]) != row["edited_sha256"] for row in review):
        raise ValueError("Private human review roster or transcript hashes differ")
    pos_request = read_json(stage / f"{dataset}_pos_request.json")
    annotations = {key(record): {word["idx"]: word for word in record["tokens"]} for record in pos_request["rows"]}
    expected = {}
    for row in selected:
        tags = annotations[key(row)]
        for version in row["versions"]:
            allowed = CONTENT_POS if "matched_random" in version["kinds"] else {"ADJ"}
            for span in version["masked"]:
                token = SimpleNamespace(**tags[span["start"]])
                if protected(token) or token.pos_ not in allowed or token.text != span["text"]:
                    raise ValueError("An edit reached a protected or mismatched source word")
            physical = (*key(row), version["id"])
            for condition in version["kinds"]:
                if condition in ("mild", "strong"):
                    expected[(*physical, condition, None)] = version
        versions = {v["id"]: v for v in row["versions"]}
        for pair in row["pairs"]:
            if pair["status"] == "matched":
                for condition in pair["kinds"]:
                    expected[(*key(row), pair["control_id"], f"random_{condition}", pair["adjective_id"])] = versions[pair["control_id"]]

    outputs, source_checks = [], []
    for seed in PROTOCOL["seeds"]:
        path = stage / f"{dataset}_{seed}_predictions.jsonl"
        proof = read_json(path.with_suffix(".json"))
        if proof["dataset"] != dataset or proof["seed"] != seed or proof["test_opened"] or file_sha256(path) != proof["predictions_sha256"]:
            raise ValueError("Prediction archive does not match the original Validation replay")
        rows = read_rows(path)
        if len(rows) != proof["logical_pair_rows"] or set(proof["models"]) != set(PROTOCOL["models"]):
            raise ValueError("Unmatched logical pairs or checkpoint set")
        for model, checks in proof["models"].items():
            records = [row for row in rows if row["model"] == model]
            if Counter((*key(row), row["version_id"], row["condition"], row["paired_version_id"]) for row in records) != Counter(expected.keys()):
                raise ValueError("A frozen seed did not use exactly the complete planned pair/control cohort")
            for row in records:
                case = (*key(row), row["version_id"], row["condition"], row["paired_version_id"])
                version = expected[case]
                if (row["split"] != "validation" or row["dataset"] != dataset or row["seed"] != seed
                        or row["clean_sha256"] != version["original_text_sha256"] or row["corrupted_sha256"] != version["text_sha256"]
                        or row["checkpoint_sha256"] != checks["checkpoint_sha256"]):
                    raise ValueError("Logical pair changed its identity or input hashes")
                p, q = np.asarray(row["clean_probs"]), np.asarray(row["corrupted_probs"])
                actual = response(p, q, row["label"])
                if any(row[k] != v for k, v in actual.items()):
                    raise ValueError("Stored inference diagnostics differ from complete distributions")
                cfg = calibration["calibrators"][f"{dataset}/{model}/{seed}"]
                frozen = 1 / (1 + np.exp(-cfg["a"] - cfg["b"] * np.array([p.max(), q.max()])))
                if (cfg["checkpoint_sha256"] != row["checkpoint_sha256"]
                        or not np.allclose(frozen, [row["clean_e1"], row["corrupted_e1"]], rtol=0, atol=1e-15)):
                    raise ValueError("Clean/Corrupted did not use the same peer E1 parameters")
                for modality in ("audio", "visual"):
                    item = row["features"][modality]
                    if item["changed_rows"] or item["clean_features_sha256"] != item["corrupted_features_sha256"]:
                        raise ValueError("A nontarget lane changed")
                if len(row["features"]["text"]["changed_rows"]) != 1:
                    raise ValueError("More than the declared target text feature changed")
        outputs.extend(rows)
        source_checks.append(proof)
    source = read_json(stage / f"{dataset}_text_features.json")
    if len(review) != source["distinct_edits"] or len(selected) != source["targets"]:
        raise ValueError("Incomplete locally protected human review source table")
    info = {
        "technical_acceptance": "PASS",
        "human_review_status": PROTOCOL["human_review_default"],
        "targets": len(selected), "physical_variants": len(review),
        "protected_negation_and_degree_edits": 0,
        "physical_forward_pairs": len(review) * len(PROTOCOL["seeds"]) * len(PROTOCOL["models"]),
        "protected_logical_prediction_rows": len(outputs),
        "human_review_rows_sha256": file_sha256(review_path),
        "text_extractor": source,
        "pos_requests_sha256": file_sha256(stage / f"{dataset}_pos_request.json"),
        "pos_plan_sha256": file_sha256(stage / f"{dataset}_plan.json"),
        "variant_selection_sha256": file_sha256(selected_path),
        "inference": source_checks,
    }
    return outputs, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=PRIVATE)
    parser.add_argument("--reports", type=Path, default=REPORT)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage != PRIVATE and PRIVATE not in stage.parents:
        raise ValueError("Use ignored private storage for prediction and review records")
    calibration = read_json(E1)
    if file_sha256(E1) != PROTOCOL["calibrator_sha256"]:
        raise ValueError("Frozen E1 asset cannot change")
    registry = read_json(stage / "validation_provenance.json")
    registry["protocol_sha256"] = file_sha256(ROOT / "protocol.json")
    registry["pos"] = read_json(stage / "pos_receipt.json")
    registry["validation_runs"] = {}
    together = stage / "PREDICTION_RESPONSES.jsonl"
    with together.open("x", encoding="utf-8") as stream:
        for dataset in PROTOCOL["datasets"]:
            rows, info = validate_dataset(stage, dataset, calibration)
            registry["validation_runs"][dataset] = info
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    registry["private_complete_predictions_sha256"] = file_sha256(together)
    args.reports.mkdir(parents=True, exist_ok=True)
    write_json(args.reports / "VALIDATION_SOURCE_AND_REPLAY.json", registry)
    print({ds: item["physical_forward_pairs"] for ds, item in registry["validation_runs"].items()}, flush=True)


if __name__ == "__main__":
    main()
