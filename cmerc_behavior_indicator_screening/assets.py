"""Authenticate signed formal Validation predictions before deriving CMERC-only features."""

from collections import Counter, defaultdict
from hashlib import sha256
import csv
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from formal_modality_interference.report import (
    CLASS_COUNT,
    Prediction,
    canonical_component,
    canonical_key,
    ensure,
    paired_single,
    prediction_key,
    verify_equal_clean,
    verify_pair_qc,
)

SOURCE_BRANCH = "codex/formal-modality-interference-validation"
SOURCE_COMMIT = "05c1789d9e1eeebc23869d55a62f90c2765d35fb"
MODEL = "cmerc"
DATASETS = ("IEMOCAP", "MELD")
SEEDS = tuple(range(20261203, 20261208))
PENDING = "PENDING_HUMAN_REVIEW"
FORMAL_MANIFEST = "reports/formal_modality_interference/DATA_SOURCE_MANIFEST.json"
PROTOCOL = "formal_modality_interference/protocol.json"
PLANNING_MANIFEST = "reports/formal_perturbation_protocol/DATA_SOURCE_MANIFEST.json"
PARAMETERS = "reports/formal_perturbation_protocol/PERTURBATION_PARAMETERS.csv"
CANONICAL = "canonical_split/canonical_split_manifest.json"
PREDICTION_HEADER = re.compile(rb'^\{"dataset":"(?:IEMOCAP|MELD)","split":"validation","model":"([a-z0-9]+)","seed":\d+,')


def _committed(repo, path):
    return subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{path}"], cwd=repo)


def _asset_receipt(path, signed, consumed):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    ensure(digest == signed.get(path.name), f"{path.name}: SHA-256 differs from signed formal manifest")
    consumed[path.name] = digest
    return json.loads(raw)


def _original_labels(raw_roster, expected, canonical):
    labels = {dataset: {} for dataset in DATASETS}
    checksum = sha256()
    with raw_roster.open("rb") as reader:
        for line in reader:
            checksum.update(line)
            row = json.loads(line)
            ensure(row["split"] in {"train", "validation"}, "Frozen original-label roster has an unexpected split")
            if row["split"] == "validation":
                key = prediction_key(row)
                group = labels[row["dataset"]]
                ensure(key not in group, "Duplicate key in signed original-label roster")
                group[key] = row["label"]
    ensure(checksum.hexdigest() == expected, "Original-label roster SHA-256 differs from frozen protocol")
    for dataset, group in labels.items():
        expected_split = canonical[dataset]["splits"]["validation"]
        ensure(len(group) == expected_split["utterance_count"]
               and {key[0] for key in group} == {str(d) for d in expected_split["dialogue_ids"]},
               f"{dataset}: original-label roster differs from Canonical Validation")
    return labels


def _condition_roles(raw, protocol):
    singles = {name for conditions in protocol["single"].values() for name in conditions}
    registered = {row["condition"]: row["role"] for row in csv.DictReader(io.StringIO(raw.decode()))}
    ensure(singles <= registered.keys(), "Formal single condition missing an authenticated protocol role")
    roles = {condition: ("primary" if registered[condition].startswith("primary") else "auxiliary")
             for condition in sorted(singles)}
    ensure(all(registered[name].startswith("primary") or registered[name] == "secondary" for name in singles),
           "Unexpected role for a signed formal condition")
    return {**roles, **dict.fromkeys(protocol["joint"], "primary")}


def _source_indexes(stage, dataset, protocol, digest, signed, consumed):
    """Bind the paired predictions to the registered accepted edits and joint cohort."""
    expected = defaultdict(set)
    lanes = {}
    for mode, conditions in protocol["single"].items():
        index_name = f"{dataset}_{mode}.json"
        tensor_name = f"{dataset}_{mode}.npy"
        index = _asset_receipt(stage / index_name, signed, consumed)
        ensure((index["dataset"], index["role"], index["modality"]) == (dataset, "validation", mode)
               and not index.get("test_inputs_opened", False), f"{index_name}: invalid source role")
        feature_digest = (index.get("features_sha256") or index.get("feature_sha256") or
                          index.get("evidence", {}).get("private_artifacts_sha256", {}).get(tensor_name))
        ensure(feature_digest == signed[tensor_name], f"{index_name}: signed source feature digest differs")
        lanes[mode] = (signed[index_name], feature_digest)
        for record in index["records"]:
            condition = record["condition"]
            ensure(condition in conditions, f"{index_name}: unregistered single condition")
            if record["valid"]:
                identity = canonical_key(record["key"]), ((mode, canonical_component(record)),)
                ensure(identity not in expected[condition], f"{index_name}: duplicate physical edit in one condition")
                expected[condition].add(identity)
        ensure(set(conditions) <= expected.keys(), f"{index_name}: signed accepted condition missing")
    plan_name = f"{dataset}_plan.json"
    plan = _asset_receipt(stage / plan_name, signed, consumed)
    ensure((plan["dataset"], plan["role"], plan["protocol_sha256"]) == (dataset, "validation", digest)
           and plan["source_index_sha256"] == {mode: pair[0] for mode, pair in lanes.items()}
           and plan["source_feature_sha256"] == {mode: pair[1] for mode, pair in lanes.items()},
           f"{plan_name}: joint plan does not use the signed single sources")
    planned = {canonical_key(row) for row in plan["common_keys"]}
    intersection = set.intersection(*({key for key, _ in expected[cond]} for cond in protocol["joint"]["TAV"].values()))
    ensure(planned == intersection and len(planned) == len(plan["common_keys"]),
           f"{plan_name}: inconsistent joint intersection or repeated key")
    joint_lanes = dict(lanes)
    if dataset == "MELD":
        index_name = "MELD_audio_joint_full.json"
        replay = _asset_receipt(stage / index_name, signed, consumed)
        ensure((replay["dataset"], replay["role"], replay["phase"], replay["modality"]) ==
               (dataset, "validation", "full", "audio") and replay["keys_sha256"] == signed[plan_name]
               and replay["receipt"]["single_audio_index_sha256"] == lanes["audio"][0]
               and replay["features_sha256"] == signed["MELD_audio_joint_full.npy"]
               and replay["receipt"]["joint_stage_full_dialogue_replays"] == len(replay["records"]) == len(planned)
               and {canonical_key(row["key"]) for row in replay["records"]} == planned,
               "MELD joint audio was not signed for the full registered dialogue context")
        joint_lanes["audio"] = signed[index_name], signed["MELD_audio_joint_full.npy"]
    return expected, planned, {"single": lanes, "joint": joint_lanes}, signed[plan_name]


def _vector(row, prefix, class_count):
    probs = np.asarray(row[f"{prefix}_probs"], dtype=np.float64)
    logits = np.asarray(row[f"{prefix}_logits"], dtype=np.float64)
    ensure(probs.shape == logits.shape == (class_count,) and np.isfinite(probs).all()
           and np.isfinite(logits).all() and np.all((0 <= probs) & (probs <= 1))
           and abs(probs.sum() - 1) <= 2e-6, "Invalid normalized probabilities or logits")
    exp_logits = np.exp(logits - logits.max())
    ensure(np.allclose(probs, exp_logits / exp_logits.sum(), rtol=0, atol=2e-6)
           and probs.argmax() == logits.argmax(), "Signed logits and Softmax disagree")
    return probs


def _entropy(probs):
    positive = probs > 0
    return -np.dot(probs[positive], np.log(probs[positive]))


def _metric_row(p, q, label):
    y_clean, y_corrupted = int(p.argmax()), int(q.argmax())
    p_normalized, q_normalized = p / p.sum(), q / q.sum()
    midpoint = (p_normalized + q_normalized) / 2
    entropy_p, entropy_q = _entropy(p_normalized), _entropy(q_normalized)
    js = max(0.0, float(_entropy(midpoint) - (entropy_p + entropy_q) / 2))
    p_sorted, q_sorted = np.sort(p), np.sort(q)
    return {
        "confidence": float(q[y_corrupted]),
        "clean_confidence": float(p[y_clean]),
        "js": js,
        "drop": float(p[y_clean] - q[y_clean]),
        "correct": int(y_corrupted == label),
        "flip": y_clean != y_corrupted,
        "entropy_change": float(entropy_q - entropy_p),
        "margin_change": float((q_sorted[-1] - q_sorted[-2]) - (p_sorted[-1] - p_sorted[-2])),
    }


def _collect_phase(stage, dataset, seed, phase, checkpoint, protocol, digest, signed,
                   consumed, labels, lanes, plan_sha):
    stem = f"{dataset}_{seed}_{phase}"
    receipt = _asset_receipt(stage / f"{stem}.json", signed, consumed)
    ensure((receipt["dataset"], receipt["seed"], receipt["phase"], receipt["role"], receipt["status"])
           == (dataset, seed, phase, "validation", "PASS")
           and receipt["protocol_sha256"] == digest and receipt["human_review"] == PENDING
           and not receipt.get("test_opened", False), f"{stem}: unapproved execution scope")
    if phase == "joint":
        ensure(receipt["joint_selection_sha256"] == plan_sha, f"{stem}: joint cohort changed")
        expected_conditions = protocol["joint"]
    else:
        expected_conditions = {cond: {mode: cond} for mode, conditions in protocol["single"].items()
                               for cond in conditions}
    evidence = receipt["models"][MODEL]
    tolerances = protocol["absolute_tolerance"]
    ensure(evidence["checkpoint_sha256"] == checkpoint
           and 0 <= evidence["clean_probability_max_error"] <= tolerances["probabilities"]
           and 0 <= evidence["clean_log_probability_max_error"] <= tolerances["log_probabilities"]
           and all(evidence[field] for field in ("clean_top1_matches", "non_target_bitwise",
                                                 "original_validation_batch")),
           f"{stem}: CMERC source checkpoint or input QC differs from signed protocol")
    path = stage / f"{stem}.jsonl"
    ensure(receipt["prediction_sha256"] == signed.get(path.name), f"{stem}: conflicting prediction signatures")
    checksum = sha256()
    total = 0
    seen = {}
    clean_refs = {}
    rows = []
    by_condition = defaultdict(dict)
    with path.open("rb") as reader:
        for line in reader:
            checksum.update(line)
            total += 1
            # The whole file is authenticated. Other models' rows are never decoded.
            header = PREDICTION_HEADER.match(line)
            ensure(header is not None, f"{stem}: malformed signed prediction header")
            if header.group(1) != b"cmerc":
                continue
            row = json.loads(line)
            ensure((row["dataset"], row["seed"], row["split"], row["model"], row["checkpoint_sha256"])
                   == (dataset, seed, "validation", MODEL, checkpoint), f"{stem}: CMERC prediction provenance differs")
            condition, key = row["condition"], prediction_key(row)
            expected = expected_conditions.get(condition)
            label = row["label"]
            ensure(key in labels and type(label) is int and labels[key] == label and 0 <= label < CLASS_COUNT[dataset],
                   f"{stem}: invalid or unaligned original supervision")
            ensure(expected and set(expected) == set(row["components"]), f"{stem}: unregistered intervention")
            parts = tuple(sorted((mode, canonical_component(part)) for mode, part in row["components"].items()))
            ensure(all(name == expected[mode] and clean != edited and len(clean) == len(edited) == 64
                       for mode, (name, clean, edited) in parts), f"{stem}: invalid intervention lineage")
            clean = _vector(row, "clean", CLASS_COUNT[dataset])
            corrupted = _vector(row, "corrupted", CLASS_COUNT[dataset])
            pair_id = row["pair_id"]
            datum = Prediction(key, label, pair_id, parts, clean, corrupted, ())
            verify_pair_qc(row, datum, phase, lanes)
            if key in clean_refs:
                verify_equal_clean(datum, clean_refs[key])
            else:
                clean_refs[key] = datum
            identity = (key, parts)
            ensure(pair_id not in seen and identity not in by_condition[MODEL, condition],
                   f"{stem}: duplicate physical version")
            seen[pair_id] = condition, key, parts, label
            by_condition[MODEL, condition][identity] = datum
            rows.append({
                "seed": seed, "dialogue_id": key[0], "utterance_id": key[1], "source_utterance_index": key[2],
                "condition": condition, "pair_id": pair_id, **_metric_row(clean, corrupted, label),
            })
    ensure(checksum.hexdigest() == signed[path.name] and total == receipt["pairs"],
           f"{stem}: prediction SHA-256 or row count mismatch")
    ensure(len(rows) == evidence["pairs"] and Counter(row["condition"] for row in rows) == evidence["conditions"]
           and {condition for _, condition in by_condition} == set(expected_conditions),
           f"{stem}: missing CMERC prediction rows or conditions")
    counts = Counter((row["condition"], row["dialogue_id"], row["utterance_id"], row["source_utterance_index"])
                     for row in rows)
    for row in rows:
        k = counts[row["condition"], row["dialogue_id"], row["utterance_id"], row["source_utterance_index"]]
        row["k"] = k
        row["weight"] = 1.0 / k
    consumed[path.name] = signed[path.name]
    return rows, seen, by_condition


def load_screening_data(stage: Path, repo: Path, *, raw_roster: Path | None = None):
    """Return authenticated CMERC-only observations and a public source receipt."""

    inputs = {path: _committed(repo, path)
              for path in (FORMAL_MANIFEST, PROTOCOL, PLANNING_MANIFEST, PARAMETERS, CANONICAL)}
    hashes = {path: sha256(content).hexdigest() for path, content in inputs.items()}
    formal, protocol, planning, canonical = (
        json.loads(inputs[path]) for path in (FORMAL_MANIFEST, PROTOCOL, PLANNING_MANIFEST, CANONICAL)
    )
    ensure(hashes[PROTOCOL] == formal["execution_protocol_sha256"]
           and all(hashes[path] == formal["base_sources_sha256"][path]
                   for path in (PLANNING_MANIFEST, PARAMETERS, CANONICAL))
           and formal["split"] == protocol["role"] == "validation"
           and formal["technical_status"] == "PASS" and not formal["test_data_accessed"]
           and formal["human_review_status"] == PENDING
           and tuple(formal["seeds"]) == tuple(protocol["seeds"]) == SEEDS
           and tuple(protocol["datasets"]) == DATASETS, "Pinned formal source manifest is not the expected Validation run")
    original = planning["verified_original_raw_roster"]
    raw_path = raw_roster if raw_roster is not None else stage.parent.parent / original["relative_path"]
    labels = _original_labels(raw_path, original["sha256"], canonical["datasets"])
    signed = formal["private_artifact_sha256"]
    consumed = {}
    checkpoint_records = {}
    coverage = {}
    data = {}
    roles = _condition_roles(inputs[PARAMETERS], protocol)
    for dataset in DATASETS:
        expected, planned, lanes, plan_sha = _source_indexes(stage, dataset, protocol, hashes[PROTOCOL], signed, consumed)
        ensure(len(planned) == formal["cohort_counts"][dataset]["accepted_joint_utterances"],
               f"{dataset}: signed joint cohort count differs")
        source_models = planning["original_validation_selected_model_records"][dataset]
        checkpoint_records[dataset] = {}
        coverage[dataset] = {}
        cross_seed = {}
        data[dataset] = []
        for seed in SEEDS:
            record = source_models[f"{MODEL}/{seed}"]
            checkpoint_records[dataset][str(seed)] = record
            by_phase = {}
            collected = {}
            coverage[dataset][str(seed)] = {}
            for phase in ("single", "joint"):
                rows, identities, groups = _collect_phase(
                    stage, dataset, seed, phase, record["checkpoint_sha256"], protocol,
                    hashes[PROTOCOL], signed, consumed, labels[dataset], lanes[phase], plan_sha,
                )
                if phase == "single":
                    ensure(all(set(groups[MODEL, condition]) == keys for condition, keys in expected.items()),
                           f"{dataset}: CMERC single conditions do not match the signed physical edits")
                else:
                    ensure(all({item.key for item in groups[MODEL, condition].values()} == planned
                               and len(groups[MODEL, condition]) == len(planned) for condition in protocol["joint"]),
                           f"{dataset}: CMERC joint conditions do not match the signed cohort")
                ensure(cross_seed.setdefault(phase, identities) == identities,
                       f"{dataset}: a model seed used different label, input, or condition identities")
                coverage[dataset][str(seed)][phase] = {"cmerc_pairs": len(rows),
                                                       "counts_by_condition": dict(Counter(row["condition"] for row in rows))}
                by_phase[phase], collected[phase] = groups, rows
            anchors = paired_single(by_phase["single"], by_phase["joint"], MODEL)
            anchor_pairs = {item.pair_id for group in anchors.values() for item in group}
            for phase in ("single", "joint"):
                for row in collected[phase]:
                    row["is_joint_anchor"] = phase == "single" and row["pair_id"] in anchor_pairs
                    row["role"] = roles[row["condition"]]
                    data[dataset].append(row)
    provenance = {
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "split": "validation",
        "human_review_status": PENDING,
        "git_source_sha256": hashes,
        "original_label_roster_sha256": {original["relative_path"]: original["sha256"]},
        "private_artifact_sha256": consumed,
        "source_checkpoint_records": checkpoint_records,
        "condition_roles": roles,
        "coverage": coverage,
        "prediction_model_filter": "Authenticate full signed archive bytes, decode only CMERC prediction rows.",
    }
    return data, provenance
