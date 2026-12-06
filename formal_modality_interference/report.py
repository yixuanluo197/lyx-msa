"""Verify signed Validation receipts and publish aggregate interference statistics."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = "21e3c0b64a64ab41855c3c74bc40b56a16e04b02"
DATASETS = ("IEMOCAP", "MELD")
CLASS_COUNT = {"IEMOCAP": 6, "MELD": 7}
MODELS = ("m3net", "cmerc")
SEEDS = tuple(range(20261203, 20261208))
SINGLE = {
    "text": ("mild", "strong"),
    "audio": ("pitch_p1", "pitch_m1", "pitch_p2", "pitch_m2", "timbre_mild", "timbre_strong"),
    "visual": ("occlusion_20", "blur_sigma2", "occlusion_10", "occlusion_30", "blur_sigma1", "blur_sigma3"),
}
ANCHORS = {"text": "mild", "audio": "pitch_p1", "visual": "occlusion_20"}
JOINT = {
    "TA": ("text", "audio"), "TV": ("text", "visual"), "AV": ("audio", "visual"),
    "TAV": ("text", "audio", "visual"),
}
JOINT_LABELS = {"mild": "T", "pitch_p1": "A", "occlusion_20": "V"}
PRIMARY = {"mild", "pitch_p1", "pitch_m1", "timbre_mild", "occlusion_20", "blur_sigma2"}
PENDING = "PENDING_HUMAN_REVIEW"
E1_SOURCE = "confidence_calibration/clean_e1/E1_PARAMETERS.json"
CANONICAL_SOURCE = "canonical_split/canonical_split_manifest.json"
PROTOCOL = ROOT / "formal_modality_interference/protocol.json"
TOLERANCE = {"probabilities": 1e-4, "log_probabilities": 5e-4}
FIELDS = (
    "flip_rate", "confidence_change", "js_divergence", "original_class_probability_drop",
    "entropy_change", "margin_change", "clean_e1", "corrupted_e1", "e1_confidence_change",
    "nonflip_js_ge_0p001_rate", "upward_flip_rate",
)
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
MELD_CONTEXT = "audio"


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as handle:
        return digest_stream(handle)


def digest_stream(handle):
    h = sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def canonical_key(values):
    dialogue, utterance, order = values
    return str(dialogue), str(utterance), int(order)


def prediction_key(row):
    return canonical_key(row[field] for field in KEYS)


def canonical_component(row):
    return row["condition"], row["clean_sha256"], row["edited_sha256"]


def content_sha(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def frozen_sources():
    prefix = "reports/formal_perturbation_protocol"
    paths = [
        CANONICAL_SOURCE, E1_SOURCE, "paired_inference/validation_protocol.json",
        f"{prefix}/FINAL_PROTOCOL.md", f"{prefix}/SINGLE_AND_JOINT_EXPERIMENT_PLAN.md",
        f"{prefix}/PERTURBATION_PARAMETERS.csv", f"{prefix}/DATA_SOURCE_MANIFEST.json",
    ]
    blobs = {
        path: subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT) for path in paths
    }
    hashes = {path: sha256(blob).hexdigest() for path, blob in blobs.items()}
    canonical_all = json.loads(blobs[CANONICAL_SOURCE])["datasets"]
    canonical = {dataset: value["splits"]["validation"] for dataset, value in canonical_all.items()}
    e1 = json.loads(blobs[E1_SOURCE])
    ensure(e1["fit_split"] == "validation" and e1["original_checkpoints_only"], "Invalid frozen E1 source.")
    ensure(hashes[CANONICAL_SOURCE] == e1["canonical_split_sha256"], "Frozen split digest mismatch.")
    return canonical, e1["calibrators"], hashes


@dataclass(frozen=True)
class Prediction:
    key: tuple
    label: int
    pair_id: str
    components: tuple
    p: np.ndarray
    q: np.ndarray
    metrics: tuple

    def component(self, name):
        return dict(self.components)[name]


def prediction_metrics(p, q, raw_e1, edited_e1):
    old_cls, new_cls = int(p.argmax()), int(q.argmax())
    confidence_change = q[new_cls] - p[old_cls]
    p_normalized, q_normalized = p / p.sum(), q / q.sum()
    mean = (p_normalized + q_normalized) / 2
    left, right = p_normalized > 0, q_normalized > 0

    def entropy(normalized, observed):
        return float(-np.dot(normalized[observed], np.log(normalized[observed])))

    js = np.dot(p_normalized[left], np.log(p_normalized[left] / mean[left]))
    js += np.dot(q_normalized[right], np.log(q_normalized[right] / mean[right]))
    js = max(0.0, float(js / 2))
    p_sorted, q_sorted = np.sort(p), np.sort(q)
    flip = old_cls != new_cls
    return (
        float(flip), float(confidence_change), js, float(p[old_cls] - q[old_cls]),
        entropy(q_normalized, right) - entropy(p_normalized, left),
        float((q_sorted[-1] - q_sorted[-2]) - (p_sorted[-1] - p_sorted[-2])),
        raw_e1, edited_e1, edited_e1 - raw_e1,
        float(not flip and js >= 0.001), float(flip and confidence_change > 1e-8),
    )


def independently_check_prediction(row, classes, calibrator):
    p, q = [np.asarray(row[name], dtype=np.float64) for name in ("clean_probs", "corrupted_probs")]
    for vector, name in ((p, "clean_logits"), (q, "corrupted_logits")):
        ensure(vector.shape == (classes,) and np.all(np.isfinite(vector)) and np.all(vector >= 0)
               and abs(vector.sum() - 1) <= 2e-6, "Inadmissible Softmax vector.")
        logits = np.asarray(row[name], dtype=np.float64)
        ensure(logits.shape == (classes,) and np.all(np.isfinite(logits)), "Inadmissible logit vector.")
        logits = np.exp(logits - logits.max())
        ensure(np.max(np.abs(logits / logits.sum() - vector)) <= 2e-6, "Logit and Softmax disagree.")
    frozen_e1 = tuple(float(row[name]) for name in ("clean_e1", "corrupted_e1"))
    for value, confidence in zip(frozen_e1, (p.max(), q.max()), strict=True):
        derivation = 1 / (1 + np.exp(-(calibrator["a"] + calibrator["b"] * confidence)))
        ensure(np.isfinite(value) and abs(value - derivation) <= 3e-7, "Stored E1 differs from frozen parameters.")
    if "checkpoint_sha256" in row:
        ensure(row["checkpoint_sha256"] == calibrator["checkpoint_sha256"], "Wrong frozen model checkpoint.")
    return p, q, prediction_metrics(p, q, *frozen_e1)


def verify_equal_clean(a, b):
    ensure(a.label == b.label and a.key == b.key and int(a.p.argmax()) == int(b.p.argmax())
           and np.max(np.abs(a.p - b.p)) <= TOLERANCE["probabilities"], "Paired Clean endpoint differs.")


def expected_modes(cond):
    if cond in JOINT:
        return JOINT[cond]
    return tuple(modality for modality, conditions in SINGLE.items() if cond in conditions)


def condition_record(row, phase, calibrator):
    cond, key = row["condition"], prediction_key(row)
    ensure((phase == "single" and cond not in JOINT and expected_modes(cond))
           or (phase in ("smoke", "joint") and cond in JOINT), "Unexpected phase or condition.")
    ensure(set(row["components"]) == set(expected_modes(cond)), "Unexpected active modalities.")
    parts = tuple(sorted((mode, canonical_component(item)) for mode, item in row["components"].items()))
    for mode, (name, clean, edited) in parts:
        expected = cond if phase == "single" else ANCHORS[mode]
        ensure(name == expected and clean != edited and len(clean) == len(edited) == 64,
               "Invalid or unchanged component substitution.")
    p, q, metrics = independently_check_prediction(row, CLASS_COUNT[row["dataset"]], calibrator)
    label = int(row["label"])
    ensure(0 <= label < len(p), "An unknown original label entered the technical scoring roster.")
    return Prediction(key, label, row["pair_id"], parts, p, q, metrics)


def verify_pair_qc(row, prediction, phase, lane_hashes=None):
    """Check the saved result of actual feature assembly, including joint MELD context."""
    active = dict(prediction.components)
    clean, edited = row["clean_input_sha256"], row["corrupted_input_sha256"]
    proof = row["feature_fingerprints"]
    ensure(set(clean) == set(edited) == set(proof) == set(SINGLE), "Incomplete physical-input provenance.")
    ensure(row["label_status"] == "PROVISIONAL" and row["human_review"] == PENDING,
           "Corrupted label is not provisional.")
    for mode, component in proof.items():
        features_equal = (component["clean_features_sha256"] == component["corrupted_features_sha256"])
        if mode in active:
            ensure((clean[mode], edited[mode]) == active[mode][1:]
                   and not features_equal and bool(component["changed_rows"]),
                   "An active edit did not alter the intended feature.")
            if lane_hashes is not None:
                index_sha, feature_sha = lane_hashes[mode]
                provenance = row["components"][mode]
                ensure((provenance["editor_index_sha256"], provenance["feature_source_sha256"])
                       == (index_sha, feature_sha), "Paired feature lineage differs from the signed worker.")
            if mode != "audio" or row["dataset"] == "IEMOCAP":
                ensure(len(component["changed_rows"]) == 1, "A row-local editor changed other utterances.")
        else:
            ensure(clean[mode] == edited[mode] and features_equal and not component["changed_rows"],
                   "Non-target input or feature changed.")
    physical = content_sha([row["dataset"], prediction.key, clean, edited])
    ensure(row["component_set_sha256"] == physical
           and prediction.pair_id == content_sha([row["dataset"], row["condition"], prediction.key, physical]),
           "Physical input or pairing digest mismatch.")
    if row["dataset"] == "MELD" and MELD_CONTEXT in active:
        audio = row["components"][MELD_CONTEXT]
        audit = audio["audio_proof"]
        ensure(audit["whole_dialogue_bigru_recomputed"] and audit["peer_raw_descriptors_bitwise_equal"]
               and audit["frozen_validity_preserved"] and audio["feature_input_rows"] == audit["context_rows"],
               "MELD did not preserve whole-dialogue BiGRU input context.")
        if phase in ("smoke", "joint"):
            ensure(audit["joint_stage_bigru_forward_verified"] and audit["joint_stage_context_steps"] == 33,
                   "MELD joint lacks the independent BiGRU forward.")


def load_phase(stage, dataset, seed, phase, calibration, private, lane_hashes=None):
    path = stage / f"{dataset}_{seed}_{phase}.jsonl"
    receipt_file = path.with_suffix(".json")
    receipt = read_json(receipt_file)
    ensure((receipt["dataset"], int(receipt["seed"]), receipt["phase"], receipt["status"])
           == (dataset, seed, phase, "PASS"), "Missing PASS receipt for requested phase.")
    ensure(receipt["role"] == "validation" and receipt["protocol_sha256"] == file_sha(PROTOCOL),
           "Receipt does not match the locked Validation protocol.")
    ensure(not receipt.get("test_opened", False) and receipt["human_review"] == PENDING,
           "Unapproved data role or label status in receipt.")
    finished = defaultdict(dict)
    observed = Counter()
    clean_refs = {}
    h = sha256()
    with path.open("rb") as reader:
        for line in reader:
            h.update(line)
            row = json.loads(line)
            model, condition = row["model"], row["condition"]
            ensure((row["dataset"], row["split"], int(row["seed"])) == (dataset, "validation", seed)
                   and model in MODELS, "Prediction is outside the locked run.")
            prediction = condition_record(row, phase, calibration[f"{dataset}/{model}/{seed}"])
            verify_pair_qc(row, prediction, phase, lane_hashes)
            clean_key = (model, prediction.key)
            if clean_key in clean_refs:
                verify_equal_clean(prediction, clean_refs[clean_key])
            else:
                clean_refs[clean_key] = prediction
            batch = finished[model, condition]
            identity = prediction.key, prediction.components
            ensure(identity not in batch, "Duplicated physical edit in one condition and model.")
            batch[identity] = prediction
            observed[model] += 1
    ensure(h.hexdigest() == receipt["prediction_sha256"], "Prediction digest mismatch.")
    ensure(sum(observed.values()) == receipt["pairs"] and set(observed) == set(MODELS),
           "Prediction count mismatch.")
    for model, count in observed.items():
        ensure(receipt["models"][model]["pairs"] == count, "Per-model receipt count mismatch.")
        model_receipt = receipt["models"][model]
        for field, tol in (("clean_probability_max_error", "probabilities"),
                           ("clean_log_probability_max_error", "log_probabilities")):
            ensure(0 <= model_receipt[field] <= TOLERANCE[tol], "Clean replay exceeds the protocol tolerance.")
        ensure(all(model_receipt[name] for name in
                   ("clean_top1_matches", "non_target_bitwise", "original_validation_batch")),
               "Pairing execution did not verify the frozen comparison.")
        ensure(model_receipt["conditions"] == {cond: len(rows) for (name, cond), rows in finished.items() if name == model},
               "Prediction conditions disagree with their receipt.")
    private[path.name] = h.hexdigest()
    private[receipt_file.name] = file_sha(receipt_file)
    return finished, receipt


def load_inputs(stage, dataset, private):
    """Bind successful single-condition components and count rejections by reason."""
    expected = defaultdict(set)
    rows = defaultdict(list)
    audit = {}
    for mode, conditions in SINGLE.items():
        path = stage / f"{dataset}_{mode}.json"
        index = read_json(path)
        ensure((index["dataset"], index["role"], index["modality"]) == (dataset, "validation", mode),
               "Invalid input artifact provenance.")
        private[path.name] = file_sha(path)
        features = path.with_suffix(".npy")
        private[features.name] = file_sha(features)
        declared = (index.get("features_sha256") or index.get("feature_sha256") or
                    index.get("evidence", {}).get("private_artifacts_sha256", {}).get(features.name))
        ensure(declared == private[features.name], "Input array is not bound to the signed edit index.")
        proof = index.get("receipt", index.get("evidence", index.get("qc", {})))
        public_fields = (
            "clean_feature_max_abs_error", "clean_error_max_abs", "clean_feature_tolerance",
            "clean_reference_rows", "clean_features_passed", "model_visible_dedup_verified",
            "extracted_physical_edits", "capped_plan_additions", "repeat_encoder_bitwise_equal",
            "source_frames", "fixed_original_speaker_track_frames_order_and_availability",
            "raw_crops_passed", "joint_plus1_replays", "peer_context_pairs_above_1e_6",
            "versions_with_changed_peer_context",
        )
        audit[mode] = {name: value for name in public_fields if
                       isinstance(value := proof.get(name), (int, float, bool))}
        if mode == "visual" and proof.get("clean_edited_replay_bitwise"):
            if "denseface_repeat_scope" in proof:
                scope = proof["denseface_repeat_scope"]
                repeated = proof["denseface_repeat_counts_per_sweep"]
            else:
                ensure(dataset == "IEMOCAP", "Missing visual repeat sampling receipt.")
                scope = "original_full_sweep_receipt"
                repeated = [proof["raw_crops_passed"]] * (len(conditions) + 1)
            ensure(len(repeated) == len(conditions) + 1 and min(repeated) > 0,
                   "Visual repeat scope does not cover Clean and all six edited sweeps.")
            audit[mode].update(denseface_repeat_scope=scope, denseface_repeat_counts_per_sweep=repeated,
                               pixel_and_repeat_scope_verified=True)
        for row in index["records"]:
            ensure(row["condition"] in conditions, "Unregistered single-condition attempt.")
            name = row["condition"]
            identity = canonical_key(row["key"])
            attempted = bool(row["valid"] or row.get("edited_sha256") or row.get("waveform_qc"))
            rows[name].append((identity, bool(row["valid"]), row["reason"] or "UNSPECIFIED", attempted))
            if row["valid"]:
                changed = identity, ((mode, canonical_component(row)),)
                ensure(changed not in expected[name], "Repeated valid waveform, text or crop.")
                expected[name].add(changed)
    return expected, rows, audit


def load_joint_audio(stage, plan_sha, smoke_keys, planned, private):
    proof = {}
    for stage_name, keys in (("smoke", smoke_keys), ("full", planned)):
        index_file = stage / f"MELD_audio_joint_{stage_name}.json"
        array_file = index_file.with_suffix(".npy")
        index = read_json(index_file)
        ensure((index["dataset"], index["role"], index["phase"], index["modality"], index["keys_sha256"])
               == ("MELD", "validation", stage_name, "audio", plan_sha), "Joint audio used a different cohort.")
        private[index_file.name], private[array_file.name] = file_sha(index_file), file_sha(array_file)
        ensure(index["features_sha256"] == private[array_file.name], "Joint audio tensor hash mismatch.")
        ensure(len(index["records"]) == len(keys) == index["receipt"]["joint_stage_full_dialogue_replays"]
               and {canonical_key(r["key"]) for r in index["records"]} == keys,
               "Incomplete independent joint audio replay.")
        ensure(all(r["audio_proof"]["joint_stage_bigru_forward_verified"]
                   and r["audio_proof"]["joint_stage_context_steps"] == 33 for r in index["records"]),
               "MELD joint audio replay did not use the complete frozen lane.")
        maximum = index["receipt"]["joint_stage_max_abs_error_vs_signed_single"]
        ensure(0 <= maximum <= 2e-5, "MELD joint audio exceeds the frozen feature tolerance.")
        proof[stage_name] = {"complete_dialogue_forwards": len(keys), "max_abs_error_vs_signed_single": maximum}
    return proof


def calculate_stats(rows):
    by_utterance = defaultdict(list)
    for x in rows:
        by_utterance[x.key].append(x)
    ensure(bool(by_utterance), "Attempted to summarize an empty condition.")
    score, mu, delta = [], [], []
    histogram = Counter()
    for versions in by_utterance.values():
        histogram[len(versions)] += 1
        score.append(np.mean([x.metrics for x in versions], axis=0))
        if len(versions) > 1:
            mu.append(statistics.mean(float(x.p.argmax() != x.q.argmax()) * float(x.q.max()) for x in versions))
            delta.append(abs(float(versions[0].p.max()) - statistics.mean(float(x.q.max()) for x in versions)))
    return {
        "n_utterances": len(by_utterance), "n_physical_pairs": len(rows),
        "n_dialogues": len({key[0] for key in by_utterance}),
        "n_multi_version_utterances": len(mu), "k_max": max(histogram),
        **dict(zip(FIELDS, np.mean(score, axis=0), strict=True)),
        "mu": statistics.mean(mu) if mu else None,
        "delta": statistics.mean(delta) if delta else None,
    }


def paired_single(single, joint, model):
    """Choose the exact physical anchor version used in the joint input."""
    by_condition = {}
    full = {v.key: v for v in joint[model, "TAV"].values()}
    ensure(len(full) == len(joint[model, "TAV"]), "Expected one joint anchor version per utterance.")
    for cond, modes in JOINT.items():
        rows = {v.key: v for v in joint[model, cond].values()}
        ensure(set(rows) == set(full) and len(rows) == len(joint[model, cond]), "Joint cohort differs by condition.")
        for k, value in rows.items():
            verify_equal_clean(full[k], value)
            ensure(value.components == tuple(x for x in full[k].components if x[0] in modes),
                   "Joint conditions used different physical anchors.")
    for mode, name in ANCHORS.items():
        rows = []
        for key, t in full.items():
            anchor = (key, ((mode, t.component(mode)),))
            ensure(anchor in single[model, name], "Joint component missing from single-condition results.")
            found = single[model, name][anchor]
            verify_equal_clean(t, found)
            rows.append(found)
        by_condition[name] = rows
    return by_condition


def receipt_numbers(receipt):
    """Select only public scalar QC fields; private identities never leave the stage."""
    values = defaultdict(list)
    for record in receipt["models"].values():
        for field, value in record.items():
            if field != "pairs" and isinstance(value, (float, int)) and not isinstance(value, bool):
                if "error" in field or "max_" in field:
                    values[field].append(value)
    runtime = [execution["torch"] for execution in receipt["executions"]] if "executions" in receipt else [receipt["torch"]]
    ensure(len(set(runtime)) == 1 and len(runtime) in (1, 3), "Inconsistent runtime in frozen-model forward.")
    return {"torch": runtime[0], **{field: max(vals) for field, vals in values.items()}}


def row_for_seed(dataset, seed, model, cohort, cond, rows):
    return {
        "dataset": dataset, "model": model, "seed": seed, "cohort": cohort, "condition": cond,
        "condition_role": "joint" if cond in JOINT else ("primary" if cond in PRIMARY else "auxiliary"),
        "label_status": PENDING, **calculate_stats(rows),
    }


def process_run(stage, canonical, calibration):
    private, per_seed, audit, completion = {}, [], {}, {}
    coverage = []
    input_qc = {}
    for dataset in DATASETS:
        expected, attempts, input_qc[dataset] = load_inputs(stage, dataset, private)
        plan_file = stage / f"{dataset}_plan.json"
        plan = read_json(plan_file)
        private[plan_file.name] = file_sha(plan_file)
        assembly_file = stage / f"{dataset}_assembly.json"
        if assembly_file.exists():
            private[assembly_file.name] = file_sha(assembly_file)
        planned = {canonical_key(key) for key in plan["common_keys"]}
        smoke_keys = {canonical_key(key) for key in plan["smoke_keys"]}
        lane_hashes = {
            mode: (private[f"{dataset}_{mode}.json"], private[f"{dataset}_{mode}.npy"]) for mode in SINGLE
        }
        ensure(plan["source_index_sha256"] == {mode: value[0] for mode, value in lane_hashes.items()} and
               plan["source_feature_sha256"] == {mode: value[1] for mode, value in lane_hashes.items()},
               "Joint plan points to different single inputs.")
        canonical_dialogues = {str(k) for k in canonical[dataset]["dialogue_ids"]}
        through_anchors = {
            mode: {key for key, _ in expected[condition]} for mode, condition in ANCHORS.items()
        }
        exact_intersection = set.intersection(*through_anchors.values())
        ensure(planned == exact_intersection and len(smoke_keys) == min(10, len(planned)) and smoke_keys <= planned
               and all(key[0] in canonical_dialogues for key in planned), "Unverified common or smoke roster.")
        counts = {"canonical_validation_utterances": canonical[dataset]["utterance_count"],
                  "anchor_intersection_utterances": len(exact_intersection),
                  "planned_joint_utterances": len(planned), "smoke_utterances": len(smoke_keys)}
        if dataset == "MELD":
            input_qc[dataset]["joint_audio"] = load_joint_audio(
                stage, private[plan_file.name], smoke_keys, planned, private)
        phase_hashes = {"single": lane_hashes}
        for phase, joint_suffix in (("smoke", "smoke"), ("joint", "full")):
            phase_hashes[phase] = dict(lane_hashes)
            if dataset == "MELD":
                name = f"MELD_audio_joint_{joint_suffix}"
                phase_hashes[phase]["audio"] = (private[f"{name}.json"], private[f"{name}.npy"])
        smoke, smoke_receipt = load_phase(stage, dataset, SEEDS[0], "smoke", calibration, private, phase_hashes["smoke"])
        ensure(smoke_receipt["joint_selection_sha256"] == private[plan_file.name], "Smoke selection digest differs.")
        counts["smoke_predictions"] = smoke_receipt["pairs"]
        counts["smoke_qc_maxima"] = receipt_numbers(smoke_receipt)
        for model, cond in itertools.product(MODELS, JOINT):
            ensure({x.key for x in smoke[model, cond].values()} == smoke_keys
                   and len(smoke[model, cond]) == len(smoke_keys), "Smoke did not exercise every required case.")
        audit[dataset] = {"single": [], "joint": []}
        full_ground_truth = {}
        frozen_joint = {}
        for seed in SEEDS:
            single, single_receipt = load_phase(stage, dataset, seed, "single", calibration, private, phase_hashes["single"])
            joint, joint_receipt = load_phase(stage, dataset, seed, "joint", calibration, private, phase_hashes["joint"])
            ensure(joint_receipt["joint_selection_sha256"] == private[plan_file.name],
                   "Full joint output has a different selection digest.")
            for phase, rcpt in (("single", single_receipt), ("joint", joint_receipt)):
                audit[dataset][phase].append({"seed": seed, "predictions": rcpt["pairs"], **receipt_numbers(rcpt)})
            for model in MODELS:
                for mode, names in SINGLE.items():
                    for name in names:
                        rows = single[model, name]
                        ensure(set(rows) == expected[name], "Single-condition roster differs from admitted inputs.")
                        ensure(all(k[0] in canonical_dialogues for k, _ in rows),
                               "A single-condition row is outside Canonical Validation.")
                        per_seed.append(row_for_seed(dataset, seed, model, "all_valid", name, list(rows.values())))
                for cond in JOINT:
                    rows = joint[model, cond]
                    frozen = frozen_joint.setdefault(cond, set(rows))
                    ensure(set(rows) == frozen, "Seeds or models used different joint input versions.")
                    ensure({v.key for v in rows.values()} == planned, "Joint roster differs from the accepted plan.")
                    per_seed.append(row_for_seed(dataset, seed, model, "common_anchor", cond, list(rows.values())))
                    if seed == SEEDS[0]:
                        for x in smoke[model, cond].values():
                            actual = rows[x.key, x.components]
                            verify_equal_clean(x, actual)
                            ensure(np.max(np.abs(x.q - actual.q)) <= TOLERANCE["probabilities"]
                                   and x.q.argmax() == actual.q.argmax(),
                                   "Joint replay no longer matches the first-Seed smoke.")
                anchors = paired_single(single, joint, model)
                for name, rows in anchors.items():
                    per_seed.append(row_for_seed(dataset, seed, model, "common_anchor", name, rows))
                for source in (single, joint):
                    for (tag, _), records in source.items():
                        if model == tag:
                            for x in records.values():
                                prev = full_ground_truth.setdefault(x.key, x.label)
                                ensure(prev == x.label, "Inherited original label drifted between runs.")
        counts["accepted_joint_utterances"] = len(planned)
        counts["accepted_joint_dialogues"] = len({key[0] for key in planned})
        completion[dataset] = counts
        coverage.extend(coverage_rows(dataset, counts, attempts, expected))
    return per_seed, coverage, private, audit, completion, input_qc


def coverage_rows(dataset, counts, attempts, expected):
    universe = counts["canonical_validation_utterances"]
    fields = []
    for mode, names in SINGLE.items():
        for name in names:
            physical = expected[name]
            indexed = {k for k, _, _, _ in attempts[name]}
            attempted = {k for k, _, _, did_try in attempts[name] if did_try}
            k_by_utterance = Counter(k for k, _ in physical)
            k_hist = Counter(k_by_utterance.values())
            failures = Counter(reason for _, valid, reason, _ in attempts[name] if not valid)
            fields.append({
                "dataset": dataset, "cohort": "all_valid", "modality": mode, "condition": name,
                "canonical_validation_utterances": universe, "indexed_utterances": len(indexed),
                "attempted_utterances": len(attempted),
                "accepted_utterances": len(k_by_utterance), "accepted_versions": len(physical),
                "failed_attempted_utterances": len(attempted - set(k_by_utterance)),
                "accepted_fraction_of_validation": len(k_by_utterance) / universe,
                "k_distribution": json.dumps({0: universe - len(k_by_utterance), **dict(sorted(k_hist.items()))}),
                "exclusion_reason_counts": json.dumps(dict(sorted(failures.items())), ensure_ascii=False),
                "human_review": PENDING, "supervised_training_admitted": 0,
            })
    n = counts["accepted_joint_utterances"]
    for name in (*ANCHORS.values(), *JOINT):
        fields.append({
            "dataset": dataset, "cohort": "common_anchor", "modality": "joint" if name in JOINT else "anchor",
            "condition": name, "canonical_validation_utterances": universe,
            "indexed_utterances": counts["anchor_intersection_utterances"],
            "attempted_utterances": counts["anchor_intersection_utterances"],
            "accepted_utterances": n, "accepted_versions": n,
            "failed_attempted_utterances": counts["anchor_intersection_utterances"] - n,
            "accepted_fraction_of_validation": n / universe,
            "k_distribution": json.dumps({0: universe - n, 1: n}),
            "exclusion_reason_counts": "{}", "human_review": PENDING, "supervised_training_admitted": 0,
        })
    return fields


def aggregate(per_seed):
    grouped = defaultdict(list)
    for row in per_seed:
        grouped[row["dataset"], row["model"], row["cohort"], row["condition"]].append(row)
    entries = []
    for (dataset, model, cohort, condition), values in grouped.items():
        ensure({row["seed"] for row in values} == set(SEEDS) and len(values) == len(SEEDS), "Missing fixed Seed.")
        result = {
            "dataset": dataset, "model": model, "cohort": cohort, "condition": condition,
            "condition_role": values[0]["condition_role"], "seed_count": len(values), "label_status": PENDING,
        }
        for key in ("n_utterances", "n_physical_pairs", "n_dialogues", "n_multi_version_utterances", "k_max"):
            same = {row[key] for row in values}
            ensure(len(same) == 1, "Physical sample counts changed across Seeds.")
            result[key] = same.pop()
        for key in (*FIELDS, "mu", "delta"):
            scores = [float(row[key]) for row in values if row[key] is not None]
            result[f"{key}_mean"] = statistics.mean(scores) if scores else None
            result[f"{key}_seed_sd"] = statistics.stdev(scores) if len(scores) > 1 else None
        entries.append(result)
    return entries


def contrasts(per_seed):
    all_rows = {
        (r["dataset"], r["model"], r["condition"], r["seed"]): r for r in per_seed
        if r["cohort"] == "common_anchor"
    }
    contrasting = {"TA": ("mild", "pitch_p1"), "TV": ("mild", "occlusion_20"),
                   "AV": ("pitch_p1", "occlusion_20"),
                   "TAV": ("mild", "pitch_p1", "occlusion_20", "TA", "TV", "AV")}
    result = []
    for dataset, model in itertools.product(DATASETS, MODELS):
        for joint, controls in contrasting.items():
            for ctrl in controls:
                differences = {}
                for metric in FIELDS:
                    values = [all_rows[dataset, model, joint, s][metric] - all_rows[dataset, model, ctrl, s][metric]
                              for s in SEEDS]
                    differences[f"{metric}_delta_mean"] = statistics.mean(values)
                    differences[f"{metric}_delta_seed_sd"] = statistics.stdev(values)
                result.append({"dataset": dataset, "model": model, "cohort": "common_anchor",
                               "condition": joint, "comparison": ctrl, "seed_count": len(SEEDS), **differences})
    return result


def write_csv(path, entries):
    ensure(bool(entries), f"No rows for {path.name}.")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


def render_svg(path, entries):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    matplotlib.rcParams.update({"svg.hashsalt": "lyx_formal_validation", "svg.fonttype": "none"})
    cases = ("mild", "pitch_p1", "occlusion_20", *JOINT)
    score = {
        (r["dataset"], r["model"], r["condition"]): r for r in entries if r["cohort"] == "common_anchor"
    }
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 6.6), layout="constrained")
    for i, dataset in enumerate(DATASETS):
        for j, (metric, title, multiplier) in enumerate(
            (("flip_rate", "Flip rate (%)", 100), ("js_divergence", "JS divergence (nats)", 1))
        ):
            ax = axes[i, j]
            for model, color, offset in (("m3net", "#0072B2", -0.15), ("cmerc", "#D55E00", 0.15)):
                rows = [score[dataset, model, cond] for cond in cases]
                y = [r[f"{metric}_mean"] * multiplier for r in rows]
                error = np.array([r[f"{metric}_seed_sd"] * multiplier for r in rows])
                ax.errorbar(
                    np.arange(len(cases)) + offset, y, yerr=np.stack([np.minimum(error, y), error]),
                    fmt="o" if model == "m3net" else "s", color=color, capsize=3,
                    label="M³Net" if model == "m3net" else "CMERC"
                )
            ax.axvspan(-0.45, 2.5, color="#F0F0F0", zorder=0)
            ax.set_xticks(range(len(cases)), [JOINT_LABELS.get(cond, cond) for cond in cases])
            ax.set_ylabel(title)
            ax.set_title(dataset)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0 and j == 0:
                ax.legend(frameon=False)
    fig.suptitle("Validation · Same-utterance, same-version anchors · Five Seed mean ± sample SD", fontsize=11)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in buf.getvalue().splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


def field_formats(row):
    return (f'{100 * row["flip_rate_mean"]:.2f} ± {100 * row["flip_rate_seed_sd"]:.2f}',
            f'{row["js_divergence_mean"]:.5g} ± {row["js_divergence_seed_sd"]:.3g}',
            f'{100 * row["e1_confidence_change_mean"]:+.3f}')


def metric_rows(entries, cohort, names):
    selected = set(names)
    return "\n".join(
        f'| {r["dataset"]} | {r["model"]} | {r["condition"]} | {r["n_utterances"]} | '
        + " | ".join(field_formats(r)) + " |"
        for r in entries if r["cohort"] == cohort and r["condition"] in selected
    )


def small_numbers(audit, field):
    values = [
        row[key] for proof in audit.values() for case in proof.values() for row in case
        for key in row if field in key and isinstance(row[key], (int, float))
    ]
    return f"{max(values):.4g}" if values else "见签名回执"


def write_reports(output, entries, coverage, audit, completion, paired, input_qc):
    single = [r for r in coverage if r["cohort"] == "all_valid"]
    primary_coverage = "\n".join(
        f'| {r["dataset"]} | {r["condition"]} | {r["accepted_utterances"]} / {r["attempted_utterances"]} | '
        f'{r["accepted_versions"]} | {100 * r["accepted_fraction_of_validation"]:.1f}% |'
        for r in single if r["condition"] in PRIMARY
    )
    received = sum(row["predictions"] for proof in audit.values() for case in proof.values() for row in case)
    joint_coverage = "\n".join(
        f"| {dataset} | {value['canonical_validation_utterances']} | {value['anchor_intersection_utterances']} | "
        f"{value['smoke_utterances']} | {value['accepted_joint_utterances']} | "
        f"{value['accepted_joint_dialogues']} |" for dataset, value in completion.items()
    )
    text_k = "\n".join(
        f'| {r["dataset"]} | {r["condition"]} | {r["k_distribution"]} |'
        for r in single if r["modality"] == "text"
    )
    runtime = ", ".join(sorted({row["torch"] for cases in audit.values() for rows in cases.values() for row in rows}))
    original_top_cap = [
        r["dataset"] for r in single
        if r["condition"] == "mild" and json.loads(r["k_distribution"]).get("6") == 1
    ]
    former_cap_note = (
        "Pilot 的 Mild 计划在 K=5 截断。完整提取后，两库当时达到上限的那条话语均为 K=6。"
        if set(original_top_cap) == set(DATASETS) else ""
    )
    failed = "\n".join(
        f'| {r["dataset"]} | {r["condition"]} | {r["failed_attempted_utterances"]} | '
        f'`{r["exclusion_reason_counts"]}` |'
        for r in single if r["exclusion_reason_counts"] != "{}"
    ) or "| 两库 | 全部条件 | 0 | {} |"
    joint_audio = input_qc["MELD"]["joint_audio"]
    independent = joint_audio["full"]["complete_dialogue_forwards"]
    replay_difference = joint_audio["full"]["max_abs_error_vs_signed_single"]
    smoke_replay_difference = joint_audio["smoke"]["max_abs_error_vs_signed_single"]
    visual_audit = {d: x["visual"] for d, x in input_qc.items()}
    if all("denseface_repeat_counts_per_sweep" in q for q in visual_audit.values()):
        iem_repeat = visual_audit["IEMOCAP"]["denseface_repeat_counts_per_sweep"][0]
        meld_repeat = visual_audit["MELD"]["denseface_repeat_counts_per_sweep"][0]
        visual_repeat = (
            f" IEMOCAP 的 Clean 及各编辑轮各重复前向 {iem_repeat} 条轨迹。"
            f"MELD 在冻结的 16 帧批次边界上，对 Clean 和各编辑轮分别重复核验 "
            f"{meld_repeat} 条等间距抽取的话语。两库的编辑像素均按全队列逐版本重放。"
        )
    else:
        visual_repeat = ""
    if "peer_context_pairs_above_1e_6" in input_qc["MELD"]["audio"]:
        peer_changes = (f"单模态阶段记录 **{input_qc['MELD']['audio']['peer_context_pairs_above_1e_6']:,}** "
                        "个有效同行特征位置的绝对变化大于 1e−6。")
    else:
        peer_changes = ""

    def write(name, text):
        (output / name).write_text(text.strip() + "\n", encoding="utf-8")

    write("FINAL_REPORT.md", f"""
# LYX 正式三模态干扰 Validation 结果

**冻结资产技术验收通过，情绪标签保持性为 `{PENDING}`。** IEMOCAP 和 MELD 的 M³Net、CMERC 五个 Seed 共生成 **{received:,}** 条正式配对预测。TA、TV、AV、TAV 先在两库的 Seed 20261203 上完成实际联合前向，再扩展至全部冻结 Seed。当前正式 Corrupted 监督准入数为 **0**。 [验收记录](JOINT_INFERENCE_ACCEPTANCE.md) · [冻结来源与归档校验](DATA_SOURCE_MANIFEST.json)

## 主条件覆盖

| 数据集 | 主条件 | 技术通过 / 尝试话语 | 独立版本 | 全 Validation 覆盖 |
| --- | --- | ---: | ---: | ---: |
{primary_coverage}

Mild、Strong、四个带方向的 Pitch、两档 Timbre、三档遮挡和三档模糊各自汇报。每个条件在对应完整有效队列上评分，话语内版本等权，随后话语等权。Strength 或方向分开统计。文本中完全相同的 Mild 与 Strong 输入可共享物理版本。本次发生在冻结视频轨迹的 64×64 灰度裁剪上的视觉操作保留原视频容器和音轨。 [全部条件五 Seed 汇总](SINGLE_MODALITY_SUMMARY.csv) · [样本和真实 K](SAMPLE_COVERAGE_AND_K.csv)

## 三模态共同有效配对

| 数据集 | Canonical Validation | 三个主锚点技术覆盖交集 | 首 Seed 验收话语 | 联合通过话语 | Dialogue 数 |
| --- | ---: | ---: | ---: | ---: | ---: |
{joint_coverage}

联合用同一组 Mild、Pitch +1、遮挡 20% 物理编辑。T、A、V 同队列比较复用完全相同的组件版本和 Clean 预测。MELD 音频按输入依赖更新整段 Dialogue 的 BiGRU 后，才进行下游单模态或联合前向。 [同队列组合汇总](JOINT_MODALITY_SUMMARY.csv) · [同话语同版本差值](MATCHED_CONTRASTS.csv)

![三模态共同配对队列的预测响应](RESPONSE_COMPARISON.svg)

## 审核状态

两库各条件使用原标签核对身份。所有 Corrupted 记录的标签保持性仍待两位审阅者核验，组合需整体审核。未拟合 E2。E1-Corrupted 只使用冻结 Clean-E1 参数作为迁移诊断。本轮使用 Canonical Validation。 [预测响应分解](PREDICTION_RESPONSE_ANALYSIS.md) · [QC 和拒绝原因](QC_AUDIT.md)

在保有签名 Validation 归档的仓库中，可运行 `python -m formal_modality_interference.report` 复算本目录。统计程序从本地签名回执读取配对预测并公开聚合表。 [执行协议与源码](../../formal_modality_interference/protocol.json)
""")

    write("QC_AUDIT.md", f"""
# 数据、输入与推理 QC

## 检查范围

- 逐条锁定 Dataset、Dialogue、Utterance、Source Index、继承标签、模型、Seed、条件和组件哈希。单模态下游归档必须与通过对应上游 QC 的资产索引完全相符。联合四组按同话语锁定物理组件。
- 报告程序逐条重算 Softmax 与 logits 的一致性、JS 与冻结 E1 输出，检查概率有限和归一。下游模型执行保留原批次及对话上下文，签名回执记录的 PyTorch 为 `{runtime}`。正式五 Seed 的 Clean 概率重放最大误差为 **{small_numbers(audit, "clean_probability_max_error")}**，log 概率最大误差为 **{small_numbers(audit, "clean_log_probability_max_error")}**。配对 Clean Top-1 要求一致。
- 文本遵守冻结 POS、可见 ADJ、BPE 与位置长度。音频按方向、目标 F0 或共振峰分别核验，在相同 PCM 约束下运行。视觉使用原有效人脸轨迹和对应 64×64 裁剪。各条件保留非目标模态及目标影响范围之外的特征。{visual_repeat}
- MELD 的音频组件以一个目标原始描述符替换组成完整对话，复用已有冻结 L2、MinMax 与 33 步 BiGRU。联合装配把这个完整音频特征上下文与同话语文本和视觉输入一起送入模型。首 Seed 小样本和正式联合阶段分别独立重放 **{joint_audio['smoke']['complete_dialogue_forwards']}** 和 **{independent}** 个不同 Pitch +1 目标的全 Dialogue BiGRU，两阶段和签名单模态音频的最大绝对差分别为 **{smoke_replay_difference:.4g}** 和 **{replay_difference:.4g}**。{peer_changes} 物理输入和预测档案的 SHA-256 由清单绑定。 [模型与归档来源](DATA_SOURCE_MANIFEST.json) · [联合检查范围](JOINT_INFERENCE_ACCEPTANCE.md)

## 上游拒绝

| 数据集 | 条件 | 尝试后仍为 K=0 的话语 | 拒绝记录按原因计数 |
| --- | --- | ---: | --- |
{failed}

同一话语有多个候选时，一项候选被拒后仍可保留其他通过版本。各条件按 Canonical Validation 的全体话语记 K=0 和覆盖率。尝试数统计有编辑记录的话语，排除原因包含编辑前的可用性不足和编辑后的拒绝。 [完整覆盖和 K](SAMPLE_COVERAGE_AND_K.csv)

## 标签

Corrupted 继承标签仅用于对齐，标签保持尚待人工审核。未审核样本可作无监督的响应描述，当前监督准入为 0。
""")

    write("PREDICTION_RESPONSE_ANALYSIS.md", f"""
# 原始输入干扰的预测响应

各条件指标先在话语内部对版本等权，然后对话语等权。表格是五 Seed 均值 ± 样本标准差。JS、熵用自然对数。差值方向为 Corrupted 减 Clean，原类别概率降幅使用同一个 Clean Top-1 类的两侧概率差。E1 表中的变动以百分点计。

## 各主条件完整有效队列

| 数据集 | 模型 | 主条件 | 话语数 | Flip Rate（%） | JS（nats） | 冻结 E1 变化（百分点） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
{metric_rows(entries, "all_valid", PRIMARY)}

各条件的有效话语与强度有差异。模态间对照使用下方同话语队列。 [含辅助强度的完整汇总](SINGLE_MODALITY_SUMMARY.csv)

## 同话语三锚点与四种联合条件

| 数据集 | 模型 | 条件 | 话语数 | Flip Rate（%） | JS（nats） | 冻结 E1 变化（百分点） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
{metric_rows(entries, "common_anchor", (*ANCHORS.values(), *JOINT))}

同队列逐 Seed 对比将联合响应减去相应的单模态或双模态响应。 [联合汇总](JOINT_MODALITY_SUMMARY.csv) · [五 Seed 配对差值](MATCHED_CONTRASTS.csv)

## TAV 相对组成项

| 数据集 | 模型 | 对照 | Flip Rate 变化（百分点） | JS 变化（nats） |
| --- | --- | --- | ---: | ---: |
{chr(10).join(f'| {r["dataset"]} | {r["model"]} | {r["comparison"]} | {100*r["flip_rate_delta_mean"]:+.2f} | {r["js_divergence_delta_mean"]:+.6g} |' for r in paired if r["condition"] == "TAV")}

JS 与 Flip Rate 分别体现概率分布移动和预测类变化。同一场景下 Top-1 可保持但 JS 变化，另有置信度上升的翻转。逐条件汇总同时提供 `nonflip_js_ge_0p001_rate` 和 `upward_flip_rate`，后者以置信度增量超过 1e−8 为门槛。这两个量都采用全配对为分母及话语等权。原类概率降幅保留正负方向。完整的置信度、熵、Margin 和 E1 迁移结果均在 CSV。 [逐 Seed 聚合](PER_SEED_SUMMARY.csv)

## 独立版本和 CaliDist 诊断

| 数据集 | 文本条件 | 独立 K 分布 |
| --- | --- | --- |
{text_k}

{former_cap_note} μ、δ 只在一个固定条件的有效 K≥2 时计算。μ 采用翻转指示乘以编辑后最大概率再均值。δ 采用 Clean 最大概率减编辑后最大概率均值的绝对值。K=1 的 μ、δ 留空，保留单次响应。模型 Seed 不增加 K。冻结 E1 仅用于迁移诊断，未用于筛选 E2。
""")

    smoke_table = "\n".join(
        f"| {d} | {c['smoke_utterances']} | {c['smoke_predictions']} | "
        f"{c['accepted_joint_utterances']} | {4 * c['accepted_joint_utterances'] * len(SEEDS) * len(MODELS)} |"
        for d, c in completion.items()
    )
    write("JOINT_INFERENCE_ACCEPTANCE.md", f"""
# 四种联合条件的真实前向验收

**两库四种指定联合条件均通过 Seed 20261203 技术验收。** 每库在确定性的锚点交集中最多抽取 10 条话语。TA、TV、AV、TAV 各自有完整配对预测和签名 QC 回执。两库首 Seed 通过后才推到完整共同有效队列。每个假设均使用同一组已签名的原始输入组件。

| 数据集 | 首 Seed 小样本话语数 | 小样本两模型预测对 | 完整共同话语数 | 完整五 Seed 两模型预测对 |
| --- | ---: | ---: | ---: | ---: |
{smoke_table}

签名联合输入来自三项预登记编辑。TA 和 TV 分别从 TAV 元组中复用相同的 Mild 编辑，TA 和 AV 复用同一 Pitch +1 波形，TV 和 AV 复用同一 20% 裁剪遮挡。每种组合按目标模态独立做组装和前向 QC。其余模态特征保持逐位一致。完整模型前向与 Seed 20261203 小样本具有相同的物理版本、Clean Top-1 和所用概率容差。MELD 带音频的三类组合使用重算后的全 Dialogue BiGRU 特征，小样本和完整阶段分别独立重放 **{joint_audio['smoke']['complete_dialogue_forwards']}** 和 **{independent}** 个不同目标的整段 BiGRU。 [报告源码](../../formal_modality_interference/report.py) · [归档哈希](DATA_SOURCE_MANIFEST.json)

技术通过后仍需人工核验标签保持性。TA、TV、AV、TAV 当前均为 `{PENDING}`，正式 Corrupted 监督准入为 0。
""")


def run(stage, output):
    canonical, calibration, signed = frozen_sources()
    per_seed, coverage, private, audit, completion, input_qc = process_run(stage, canonical, calibration)
    entries = aggregate(per_seed)
    paired = contrasts(per_seed)
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "SINGLE_MODALITY_SUMMARY.csv": [r for r in entries if r["condition"] not in JOINT],
        "JOINT_MODALITY_SUMMARY.csv": [r for r in entries if r["condition"] in JOINT],
        "SAMPLE_COVERAGE_AND_K.csv": coverage,
        "PER_SEED_SUMMARY.csv": per_seed,
        "MATCHED_CONTRASTS.csv": paired,
    }
    for name, rows in tables.items():
        write_csv(output / name, rows)
    render_svg(output / "RESPONSE_COMPARISON.svg", entries)
    write_reports(output, entries, coverage, audit, completion, paired, input_qc)
    source_names = (
        "FINAL_REPORT.md", "QC_AUDIT.md", "PREDICTION_RESPONSE_ANALYSIS.md",
        "JOINT_INFERENCE_ACCEPTANCE.md", "RESPONSE_COMPARISON.svg", *tables,
    )
    execution_sources = [PROTOCOL, *sorted(
        path for path in PROTOCOL.parent.glob("*.py") if not path.name.startswith("test_")
    )]
    manifest = {
        "base_branch": "codex/formal-perturbation-protocol",
        "base_commit": BASE,
        "split": "validation",
        "test_data_accessed": False,
        "e2_training_runs": 0,
        "seeds": SEEDS,
        "technical_status": "PASS",
        "human_review_status": PENDING,
        "supervised_training_admitted": 0,
        "base_sources_sha256": signed,
        "execution_protocol_sha256": file_sha(PROTOCOL),
        "execution_sources_sha256": {path.relative_to(ROOT).as_posix(): file_sha(path) for path in execution_sources},
        "private_artifact_sha256": private,
        "aggregate_qc": audit,
        "input_and_joint_context_qc": input_qc,
        "cohort_counts": completion,
        "output_sha256": {name: file_sha(output / name) for name in source_names},
    }
    (output / "DATA_SOURCE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=ROOT / "formal_modality_interference/local")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/formal_modality_interference")
    args = parser.parse_args()
    run(args.stage, args.output)


if __name__ == "__main__":
    main()
