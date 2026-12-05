"""Prepare, select and replay the signed Validation-only adjective masking pilot."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from confidence_calibration.clean_e1.experiment import apply_e1
from paired_inference.pipeline import (
    Features, SIZES, archived_logits, digest_arrays, eligibility, inject, load_frozen,
    max_error, replay_dialogue, restrict_pair,
)
from paired_inference.text import file_sha256
from hybrid_feature_reproduction import evaluate as history
from hybrid_feature_reproduction.train import device as checked_device
from scripts.evaluate_checkpoint import dataset_config

from .analysis import response
from .assets import open_validation
from .fairseq_worker import KEYS, key, read_json, sha_text, write_json


ROOT = Path(__file__).resolve().parent
PROTOCOL = read_json(ROOT / "protocol.json")
PRIVATE = ROOT / "local"
E1 = ROOT.parent / "confidence_calibration/clean_e1/E1_PARAMETERS.json"
REPORT = ROOT.parent / "reports/text_adjective_masking_pilot"
MODES = ("text", "audio", "visual")


def csv_write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def stage_inputs(stage):
    groups, provenance = open_validation()
    for dataset, value in groups.items():
        write_rows(stage / f"{dataset}_raw.jsonl", value["rows"])
    write_json(stage / "validation_provenance.json", provenance)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def pos_requests(stage):
    receipt = read_json(stage / "pos_receipt.json")
    source, annotated = stage / "pos_inputs.jsonl", stage / "pos_tokens.jsonl"
    if (receipt["input_sha256"] != file_sha256(source) or receipt["output_sha256"] != file_sha256(annotated)):
        raise ValueError("Private POS receipt does not bind the input and annotations")
    rows = read_rows(annotated)
    if (len(rows) != receipt["rows"]
            or any(row["split"] != "validation" or row["dataset"] not in PROTOCOL["datasets"] for row in rows)):
        raise ValueError("Only signed Validation tokens can reach the planning worker")
    for dataset in PROTOCOL["datasets"]:
        write_json(stage / f"{dataset}_pos_request.json",
                   {"dataset": dataset, "role": "validation", "rows": [row for row in rows if row["dataset"] == dataset]})


def selection_order(rows, dataset):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["label"]].append(row)
    classes = sorted(buckets)
    picked, counts = [], Counter()
    for values in buckets.values():
        values.sort(key=lambda row: sha_text(f"{PROTOCOL['selection_seed']}/{dataset}/{key(row)}"))
    while classes and len(picked) < PROTOCOL["targets_per_dataset"]:
        for label in classes:
            values = buckets[label]
            if values:
                index = min(range(len(values)), key=lambda i: counts[values[i]["dialogue_id"]])
                row = values.pop(index)
                counts[row["dialogue_id"]] += 1
                picked.append(row)
            if len(picked) == PROTOCOL["targets_per_dataset"]:
                break
        classes = [label for label in classes if buckets[label]]
    return picked


def coverage_row(dataset, label, rows, selected):
    counts = [r["counts"] for r in rows]
    def count(name):
        return sum(c[name] for c in counts)
    return {
        "dataset": dataset, "emotion": label, "utterances": len(rows),
        "dialogues": len({r["dialogue_id"] for r in rows}),
        "pos_adjective_occurrences": count("adjective_occurrences"),
        "with_pos_adjective": sum(c["adjective_occurrences"] > 0 for c in counts),
        "no_pos_adjective": sum(c["adjective_occurrences"] == 0 for c in counts),
        "eligible_adjective_occurrences": count("eligible_adjective_occurrences"),
        "with_eligible_adjective": sum(c["eligible_adjective_occurrences"] > 0 for c in counts),
        "unobservable_adjectives": count("unobservable_adjectives"),
        "protected_adjectives": count("protected_adjectives"),
        "protected_negation_tagged_adjectives": count("protected_negation_tagged_adjectives"),
        "protected_degree_or_adverbial_tagged_adjectives": count("protected_degree_or_adverbial_tagged_adjectives"),
        "nonalphabetic_adjectives": count("nonalphabetic_adjectives"),
        "empty_transcripts": count("empty_text"),
        "truncated_transcripts": sum(r["source_bpe_tokens"] > 510 for r in rows),
        "unaligned_transcripts": 0,
        "unknown_label_rows": sum(r["label"] < 0 for r in rows),
        "with_multiple_distinct_spelling": sum(c["distinct_eligible_adjective_spellings"] > 1 for c in counts),
        "mild_k0": sum(c["mild_unique_versions"] == 0 for c in counts),
        **{f"mild_k{n}": sum(c["mild_unique_versions"] == n for c in counts) for n in range(1, 6)},
        "with_strong": count("strong_available"),
        "mild_equals_strong": count("mild_strong_alias"),
        "selected_targets": sum(key(r) in selected for r in rows),
    }


def select(stage, reports):
    summaries, pilot_rows, diversity = [], [], []
    for dataset in PROTOCOL["datasets"]:
        plan = read_json(stage / f"{dataset}_plan.json")
        metadata = {key(row): row for row in read_rows(stage / f"{dataset}_raw.jsonl")}
        items = plan["rows"]
        if plan["dataset"] != dataset or plan["role"] != "validation" or len(items) != len(metadata):
            raise ValueError("Validation POS plan changed dataset or coverage")
        seen = set()
        for row in items:
            row_key = key(row)
            item = metadata[row_key]
            if row_key in seen or sha_text(item["text"]) != row["original_text_sha256"]:
                raise ValueError("Validation POS plan shifted an identity or transcript")
            seen.add(row_key)
            row["label"] = -1 if item["label"] is None else int(item["label"])
        label_names = dataset_config(dataset).class_names
        candidates = [r for r in items if r["label"] >= 0 and r["counts"]["mild_unique_versions"]]
        chosen = selection_order(candidates, dataset)
        if not chosen:
            raise ValueError("No eligible Validation targets")
        lookup = {key(r) for r in chosen}
        summaries.append(coverage_row(dataset, "all", items, lookup))
        slices = {"all": items}
        for label in sorted({r["label"] for r in items}):
            label_name = label_names[label] if label >= 0 else "unknown"
            cohort = [r for r in items if r["label"] == label]
            slices[label_name] = cohort
            summaries.append(coverage_row(dataset, label_name, cohort, lookup))
        for label_name, cohort in slices.items():
            for field in ("adjective_occurrences", "distinct_adjective_spellings", "distinct_adjective_lemmas",
                          "distinct_eligible_adjective_spellings"):
                distribution = Counter(r["counts"][field] for r in cohort)
                for count in sorted(distribution):
                    diversity.append({"dataset": dataset, "emotion": label_name, "measure": field,
                                      "adjectives": count, "utterances": distribution[count]})
        reviews, select_rows = [], []
        for row in chosen:
            raw = metadata[key(row)]
            select_rows.append({k: row[k] for k in (*KEYS, "original_text_sha256", "versions")})
            for version in row["versions"]:
                reviews.append({"dataset": dataset, **{k: row[k] for k in KEYS},
                                "version_id": version["id"], "conditions": "|".join(version["kinds"]),
                                "speaker": raw["speaker"], "original_transcript": raw["text"],
                                "edited_transcript": version["text"], "masked_words": " | ".join(x["text"] for x in version["masked"]),
                                "original_sha256": row["original_text_sha256"], "edited_sha256": version["text_sha256"],
                                "true_emotion": label_names[row["label"]],
                                "reviewer_1_decision": "", "reviewer_1_notes": "",
                                "reviewer_2_decision": "", "reviewer_2_notes": "",
                                "review_status": PROTOCOL["human_review_default"]})
        csv_write(stage / f"{dataset}_HUMAN_REVIEW.csv", reviews)
        write_json(stage / f"{dataset}_selected.json", {"dataset": dataset, "role": "validation", "rows": chosen})
        write_json(stage / f"{dataset}_extract_request.json", {"dataset": dataset, "role": "validation", "rows": select_rows})
        matched = [p for row in chosen for p in row["pairs"] if p["status"] == "matched"]
        pilot_rows.append({
            "dataset": dataset, "selected_targets": len(chosen),
            "selected_dialogues": len({row["dialogue_id"] for row in chosen}),
            "selected_emotion_classes": len({row["label"] for row in chosen}),
            "distinct_physical_edits": len(reviews),
            "mild_edits": sum(row["counts"]["mild_unique_versions"] for row in chosen),
            "strong_targets": sum(row["counts"]["strong_available"] for row in chosen),
            "mild_strong_shared_edits": sum(row["counts"]["mild_strong_alias"] for row in chosen),
            "selected_k5_targets": sum(row["counts"]["mild_unique_versions"] == 5 for row in chosen),
            "kept_control_pairs": len(matched), "exact_bpe_control_pairs": sum(p["piece_distance"] == 0 for p in matched),
            "missing_control_pairs": sum(p["status"] != "matched" for row in chosen for p in row["pairs"]),
            "pending_human_review": len(reviews),
        })
    reports.mkdir(parents=True, exist_ok=True)
    csv_write(reports / "VALIDATION_ADJECTIVE_COVERAGE.csv", summaries)
    csv_write(reports / "PILOT_VERSION_COVERAGE.csv", pilot_rows)
    csv_write(reports / "ADJECTIVE_DIVERSITY_HISTOGRAM.csv", diversity)


def graph_locations(items):
    lookup = {}
    for d, item in enumerate(items):
        for u, utterance_key in enumerate(history.ordered_keys([item])):
            if utterance_key in lookup:
                raise ValueError("Duplicate graph row identity")
            lookup[utterance_key] = (d, u)
    return lookup


def load_extracted(stage, dataset, case_rows, items, location):
    archive = stage / f"{dataset}_text_features.npz"
    evidence = read_json(archive.with_suffix(".json"))
    if (evidence["role"] != "validation" or evidence["dataset"] != dataset
            or evidence["archive_sha256"] != file_sha256(archive) or evidence["shape"] != [4, 1024]
            or not evidence["clean_repeat_bitwise"] or not evidence["edited_repeat_bitwise"]):
        raise ValueError("Unexpected text archive or frozen replay receipt")
    tuples = lambda rows: list(zip(*[rows[name].tolist() for name in KEYS], strict=True))
    with np.load(archive, allow_pickle=False) as src:
        clean = {k.removeprefix("clean_"): src[k] for k in src.files if k.startswith("clean_")}
        edited = {k.removeprefix("edited_"): src[k] for k in src.files if k.startswith("edited_")}
    clean_keys, edit_keys = map(tuples, (clean, edited))
    selected_dialogues = {key(r)[0] for r in case_rows}
    expected_clean = [k for k in location if k[0] in selected_dialogues]
    if clean_keys != expected_clean and (set(clean_keys) != set(expected_clean) or len(clean_keys) != len(expected_clean)):
        raise ValueError("Clean extraction failed full selected-dialogue identity check")
    variant_proof = {(*key(r), v["id"]): v["text_sha256"] for r in case_rows for v in r["versions"]}
    edited_names = list(zip(edit_keys, edited["version_id"], edited["text_sha256"], strict=True))
    if ({(*k, version): digest for k, version, digest in edited_names} != variant_proof
            or len(edited_names) != len(variant_proof)):
        raise ValueError("Edited extraction archives must match all exact requested text hashes")
    clean_map = dict(zip(clean_keys, clean["features"], strict=True))
    out = {(*k, version): np.asarray(vector) for (k, version, _), vector in zip(edited_names, edited["features"], strict=True)}
    if (edited["features"].dtype != np.float32 or clean["features"].dtype != np.float32
            or not np.isfinite(edited["features"]).all() or not np.isfinite(clean["features"]).all()):
        raise ValueError("Expected finite float32 BOS embeddings")
    compared = np.stack([items[d]["features"]["text"][u].numpy() for d, u in (location[k] for k in clean_keys)])
    clean_error = max_error(clean["features"], compared)
    if clean_error > PROTOCOL["absolute_tolerance"]["text"]:
        raise ValueError(f"Clean COSMIC replay error {clean_error:g} exceeds tolerance")
    return clean_map, out, evidence, clean_error


def candidate_cases(case_rows, items, location, clean_map, edits, dataset):
    prepared = defaultdict(list)
    for row in case_rows:
        ident = key(row)
        dialogue, target = location[ident]
        item = items[dialogue]
        keys = history.ordered_keys([item])
        if int(item["labels"][target]) != row["label"] or not bool(item["label_mask"][target]):
            raise ValueError("Selected target label is not the signed Validation supervision")
        registered = {
            mode: Features(item["features"][mode].numpy(), item["valid"][mode].numpy(),
                           item["missing_reason"][mode]).verify(len(keys), SIZES[dataset][mode])
            for mode in MODES
        }
        clean_text = np.stack([clean_map[k] for k in keys])
        text_lane = registered["text"]
        clean_raw = Features(clean_text, text_lane.valid, text_lane.reasons).verify(len(keys), (4, 1024))
        variants = {version["id"]: version for version in row["versions"]}
        pairs = defaultdict(list)
        for match in row["pairs"]:
            if match["status"] == "matched":
                for kind in match["kinds"]:
                    pairs[match["control_id"]].append((f"random_{kind}", match["adjective_id"], match["piece_distance"]))
        for version_id, version in variants.items():
            text = clean_text.copy()
            text[target] = edits[(*ident, version_id)]
            alternate = Features(text, text_lane.valid, text_lane.reasons).verify(len(keys), (4, 1024))
            lanes = {mode: (registered[mode], registered[mode]) for mode in MODES}
            lanes["text"] = clean_raw, alternate
            clean, changed, proof = restrict_pair(lanes, registered, len(keys), target, {"text"}, False)
            if not eligibility({"text"}, item["label_mask"].numpy(), clean, changed)[target]:
                raise ValueError("Target falls outside the signed paired text cohort")
            if any(proof[mode]["clean_features_sha256"] != proof[mode]["corrupted_features_sha256"] for mode in ("audio", "visual")):
                raise ValueError("Text-only intervention changed an AV input")
            logical = [(kind, None, None) for kind in version["kinds"] if kind in ("mild", "strong")]
            logical.extend(pairs[version_id])
            if not logical:
                raise ValueError("Physical edit must be bound to a planned comparison")
            prepared[dialogue].append((target, ident, row["label"], version, logical, inject(item, clean), inject(item, changed), proof))
    return prepared


def infer(stage, dataset, seed, gpu, uuid):
    if seed not in PROTOCOL["seeds"]:
        raise ValueError("Use an original frozen Seed")
    run_path = stage / f"{dataset}_{seed}_predictions.jsonl"
    receipt = run_path.with_suffix(".json")
    if any(path.exists() for path in (run_path, receipt)):
        raise FileExistsError("Use a fresh output for this Validation replay")
    target_device, device_proof = checked_device(gpu, uuid)
    group, _ = open_validation()
    selected = group[dataset]
    items = selected["items"]
    location = graph_locations(items)
    cases = read_json(stage / f"{dataset}_selected.json")["rows"]
    clean_map, edits, text_evidence, text_error = load_extracted(stage, dataset, cases, items, location)
    plan = candidate_cases(cases, items, location, clean_map, edits, dataset)
    if file_sha256(E1) != PROTOCOL["calibrator_sha256"]:
        raise ValueError("Frozen Clean E1 file has changed")
    calibrators = read_json(E1)
    results, proofs = [], {}
    for model_name in PROTOCOL["models"]:
        model, adapter, cfg, predictions, source = load_frozen(selected["group"], model_name, seed, target_device)
        model.eval()
        worst_logs, worst_probs, peer_change, copies = 0., 0., 0., 0
        repeat_logs, repeat_probs, repeat_bitwise = 0., 0., False
        for pos, candidate_rows in plan.items():
            rows = items[pos]
            keys = history.ordered_keys([rows])
            clean_item = candidate_rows[0][5]
            clean_logits, clean_logs = replay_dialogue(model, adapter, cfg, target_device, items, pos, clean_item)
            archive = archived_logits(predictions, keys)
            clean_probs, expected_probs = (np.exp(values.astype(np.float64)) for values in (clean_logs, archive))
            log_error = max_error(clean_logs, archive)
            prob_error = max_error(clean_probs, expected_probs)
            if (not np.array_equal(clean_probs.argmax(1), expected_probs.argmax(1))
                    or log_error > PROTOCOL["absolute_tolerance"]["log_probabilities"]
                    or prob_error > PROTOCOL["absolute_tolerance"]["probabilities"]):
                raise ValueError(f"{dataset}/{model_name}/{seed}: Clean predictions fail frozen replay")
            worst_logs, worst_probs = max(worst_logs, log_error), max(worst_probs, prob_error)
            if not np.isfinite(clean_logits).all():
                raise ValueError("Clean logits contain nonfinite outputs")
            for target, ident, label, version, logical, _, edited_item, feature_proof in candidate_rows:
                alt_logits, alt_logs = replay_dialogue(model, adapter, cfg, target_device, items, pos, edited_item)
                if copies == 0:
                    second_logits, second_logs = replay_dialogue(model, adapter, cfg, target_device, items, pos, edited_item)
                    repeat_logs = max_error(second_logs, alt_logs)
                    repeat_probs = max_error(np.exp(second_logs.astype(np.float64)), np.exp(alt_logs.astype(np.float64)))
                    repeat_bitwise = np.array_equal(second_logits, alt_logits) and np.array_equal(second_logs, alt_logs)
                    if (repeat_logs > PROTOCOL["absolute_tolerance"]["log_probabilities"]
                            or repeat_probs > PROTOCOL["absolute_tolerance"]["probabilities"]
                            or not np.array_equal(second_logs.argmax(1), alt_logs.argmax(1))):
                        raise ValueError("Frozen inference repeat exceeds the signed tolerances")
                alt_probs = np.exp(alt_logs.astype(np.float64))
                others = np.arange(len(alt_probs)) != target
                if others.any():
                    peer_change = max(peer_change, max_error(clean_probs[others], alt_probs[others]))
                p, q = clean_probs[target], alt_probs[target]
                evidence = response(p, q, label)
                clean_e1, edited_e1 = apply_e1(calibrators, dataset, model_name, seed, source["checkpoint_sha256"],
                                             np.array([p.max(), q.max()])).tolist()
                common = {"dataset": dataset, "split": "validation", "model": model_name, "seed": seed, "label": label,
                          **dict(zip(KEYS, ident, strict=True)), "version_id": version["id"], "valid": True,
                          "clean_probs": p.tolist(), "corrupted_probs": q.tolist(),
                          "clean_e1": clean_e1, "corrupted_e1": edited_e1, **evidence,
                          "clean_sha256": version["original_text_sha256"], "corrupted_sha256": version["text_sha256"],
                          "checkpoint_sha256": source["checkpoint_sha256"], "prediction_archive_sha256": source["validation_predictions_sha256"],
                          "clean_context_logits_sha256": digest_arrays(clean_logits),
                          "corrupted_context_logits_sha256": digest_arrays(alt_logits), "features": feature_proof}
                for condition, matched_id, bpe_distance in logical:
                    results.append({**common, "condition": condition, "paired_version_id": matched_id,
                                    "matched_bpe": bpe_distance == 0 if bpe_distance is not None else None,
                                    "bpe_distance": bpe_distance})
                copies += 1
        if copies != len(edits):
            raise ValueError("The model used a different set of distinct masked inputs")
        proofs[model_name] = {
            "targets": len(cases), "paired_physical_edits": copies, "checked_dialogues": len(plan),
            "clean_log_probability_max_abs_error": worst_logs, "clean_probability_max_abs_error": worst_probs,
            "changed_text_target_only": True, "nontarget_av_bitwise_equal": True,
            "repeat_prediction_bitwise": repeat_bitwise, "repeat_prediction_within_tolerance": True,
            "repeat_log_probability_max_abs_error": repeat_logs, "repeat_probability_max_abs_error": repeat_probs,
            "max_peer_probability_change": peer_change, "checkpoint_sha256": source["checkpoint_sha256"],
            "validation_predictions_sha256": source["validation_predictions_sha256"],
        }
        del model
        print(dataset, seed, model_name, copies, "physical edits paired", flush=True)
    write_rows(run_path, results)
    write_json(receipt, {
        "dataset": dataset, "seed": seed, "test_opened": False, "models": proofs,
        "text_features_max_abs_error": text_error, "predictions_sha256": file_sha256(run_path),
        "text_archive_sha256": text_evidence["archive_sha256"], "logical_pair_rows": len(results),
        "gpu_name": device_proof.get("name", "NVIDIA TITAN Xp"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("inputs", "pos-requests", "select", "infer"))
    parser.add_argument("--stage", type=Path, default=PRIVATE)
    parser.add_argument("--reports", type=Path, default=REPORT)
    parser.add_argument("--dataset", choices=PROTOCOL["datasets"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage != PRIVATE and PRIVATE not in stage.parents:
        raise ValueError("Raw pilot results belong in ignored private storage")
    if not stage.is_dir():
        stage.mkdir(parents=True, mode=0o700)
    if args.phase == "inputs":
        stage_inputs(stage)
    elif args.phase == "pos-requests":
        pos_requests(stage)
    elif args.phase == "select":
        select(stage, args.reports.resolve())
    elif None in (args.dataset, args.seed, args.gpu, args.gpu_uuid):
        parser.error("Inference requires dataset, seed and verified GPU binding")
    else:
        infer(stage, args.dataset, args.seed, args.gpu, args.gpu_uuid)


if __name__ == "__main__":
    main()
