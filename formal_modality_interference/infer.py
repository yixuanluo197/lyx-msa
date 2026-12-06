"""Run signed Validation-only single or co-located interventions through frozen graph models."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL = HERE / "protocol.json"
SPEC = json.loads(PROTOCOL.read_bytes())
E1 = ROOT / "confidence_calibration/clean_e1/E1_PARAMETERS.json"
FIELDS = ("dialogue_id", "utterance_id", "source_utterance_index")
MODES = tuple(SPEC["single"])
SUPERVISION = SPEC["supervision"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    from text_adjective_masking_pilot.assets import file_sha as hash_file
    return hash_file(path)


def checked_json(path):
    return json.loads(path.read_bytes())


def write_receipt(path, data):
    require(not path.exists(), f"Existing private receipt {path.name}")
    tmp = path.with_suffix(".writing")
    with tmp.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def utterance_key(row):
    if isinstance(row, dict):
        row = row.get("key", [row.get(k) for k in FIELDS])
    return str(row[0]), str(row[1]), int(row[2])


def adjusted_anchor(dataset, mode, key, records):
    require(bool(records), "Empty anchor version set")
    return min(records, key=lambda x: sha_json(["lyx-valid-joint-draw", dataset, mode, key, x["edited_sha256"]]))


def sample_keys(dataset, keys, limit):
    return sorted(keys, key=lambda k: sha_json(["lyx-valid-joint-smoke", dataset, k]))[:limit]


@dataclass
class Lane:
    mode: str
    accepted: dict
    rejected: Counter
    index_sha256: str
    array_sha256: str
    array: np.ndarray


def load_lane(stage, dataset, mode, source_rows):
    from paired_inference.pipeline import SIZES

    index_path = stage / f"{dataset}_{mode}.json"
    array_path = stage / f"{dataset}_{mode}.npy"
    index = checked_json(index_path)
    require((index["dataset"], index["role"], index["modality"]) == (dataset, "validation", mode),
            "Wrong dataset, modality or role in editor output")
    digest = file_sha(array_path)
    nested = index.get("evidence", {}).get("private_artifacts_sha256", {}).get(array_path.name)
    if nested:
        require(digest == nested, "Signed visual feature archive differs")
    for name in ("features_sha256", "feature_sha256", "array_sha256", "feature_array_sha256"):
        if name in index:
            require(digest == index[name], "Editor feature hash differs")
    arr = np.load(array_path, allow_pickle=False, mmap_mode="r")
    require(arr.dtype == np.float32 and arr.shape[1:] == SIZES[dataset][mode], "Wrong frozen feature shape or dtype")
    accepted = defaultdict(dict)
    attempted, emitted = Counter(), set()
    for record in index["records"]:
        k = utterance_key(record)
        cond = record["condition"]
        require(k in source_rows and cond in SPEC["single"][mode], "Editor key or condition outside approved roster")
        attempted[cond] += 1
        if not record["valid"]:
            require(bool(record["reason"]), "Rejected input has no reason")
            continue
        source = source_rows[k]
        require(source["label"] is not None and record.get("label", source["label"]) == source["label"],
                "Editor changed label or included an unlabeled utterance")
        first, last = record["start"], record["stop"]
        keys = [utterance_key(x) for x in record["feature_keys"]]
        require(0 <= first < last <= len(arr) and last - first == len(keys) and len(set(keys)) == len(keys)
                and k in keys and all(x[0] == k[0] for x in keys), "Feature span differs from intended dialogue extent")
        require(all(re.fullmatch("[0-9a-f]{64}", record[f]) for f in ("clean_sha256", "edited_sha256"))
                and record["clean_sha256"] != record["edited_sha256"], "Physical source pair is invalid or identical")
        identity = (cond, k, record["edited_sha256"])
        require(identity not in emitted, "Repeated physical edit under one fixed condition")
        emitted.add(identity)
        accepted[cond].setdefault(k, []).append(record)
    require(set(accepted) == set(SPEC["single"][mode]), "Missing admitted single condition")
    return Lane(mode, dict(accepted), attempted, file_sha(index_path), digest, arr)


def row_groups(dataset, data):
    from paired_inference.pipeline import Features, SIZES

    pos, sorted_keys, features = {}, {}, {}
    for i, item in enumerate(data["items"]):
        keys = [utterance_key((item["dialogue_id"], utterance, index))
                for utterance, index in zip(item["utterance_ids"], item["utterance_indices"], strict=True)]
        require(len(set(keys)) == len(keys), "Repeated frozen utterance key")
        for j, k in enumerate(keys):
            pos[k] = (i, j)
        sorted_keys[i] = keys
        features[i] = {mode: Features(item["features"][mode].numpy(), item["valid"][mode].numpy(),
                                      item["missing_reason"][mode]).verify(len(keys), SIZES[dataset][mode])
                       for mode in MODES}
    source = {utterance_key(r): r for r in data["canonical_rows"]}
    require(set(source) == set(pos), "Frozen and Canonical Validation rosters differ")
    return source, pos, sorted_keys, features


def single_cases(lanes):
    return [(condition, key, {mode: r}) for mode, lane in lanes.items()
            for condition, keyed in lane.accepted.items() for key, records in keyed.items() for r in records]


def plan_stage(stage, dataset, lanes):
    anchors = {mode: lanes[mode].accepted[cond] for mode, cond in SPEC["joint"]["TAV"].items()}
    common = set.intersection(*(set(value) for value in anchors.values()))
    require(bool(common), "No three-modality anchor-eligible Validation utterances")
    plan = {"dataset": dataset, "role": "validation", "status": "READY_FOR_TECHNICAL_SMOKE",
            "common_keys": sorted(common), "smoke_keys": sample_keys(dataset, common, SPEC["smoke_limit_per_dataset"]),
            "source_index_sha256": {mode: lane.index_sha256 for mode, lane in lanes.items()},
            "source_feature_sha256": {mode: lane.array_sha256 for mode, lane in lanes.items()},
            "protocol_sha256": file_sha(PROTOCOL)}
    path = stage / f"{dataset}_plan.json"
    if path.exists():
        require(sha_json(plan) == sha_json(checked_json(path)), "Existing planned cohort differs")
    else:
        write_receipt(path, plan)
    return plan, anchors


def independently_replayed_audio(stage, dataset, phase, lane, anchors, keys):
    suffix = "smoke" if phase == "smoke" else "full"
    prefix = stage / f"{dataset}_audio_joint_{suffix}"
    index_path, array_path = prefix.with_suffix(".json"), prefix.with_suffix(".npy")
    index = checked_json(index_path)
    require(index["dataset"] == dataset and index["role"] == "validation", "Invalid joint audio replay role")
    array = np.load(array_path, allow_pickle=False, mmap_mode="r")
    digest = file_sha(array_path)
    expected = next((index[field] for field in ("features_sha256", "feature_sha256", "array_sha256")
                     if field in index), None)
    require(expected == digest and array.dtype == np.float32 and array.shape[1:] == lane.array.shape[1:],
            "Independent joint audio result is not a signed float32 context archive")
    require(index["phase"] == suffix and index["keys_sha256"] == file_sha(stage / f"{dataset}_plan.json")
            and index["receipt"]["single_audio_index_sha256"] == lane.index_sha256,
            "Independent joint contextual replay is bound to the wrong phase or plan")
    rows = {utterance_key(r): r for r in index["records"]}
    require(len(rows) == len(index["records"]) and set(rows) == {utterance_key(k) for k in keys},
            "Independent joint audio keys differ from the accepted roster")
    for k, record in rows.items():
        single = adjusted_anchor(dataset, "audio", k, anchors[k])
        proof = record["audio_proof"]
        require(proof["joint_stage_bigru_forward_verified"] and proof["joint_stage_context_steps"] == 33
                and proof["peer_raw_descriptors_bitwise_equal"] and proof["whole_dialogue_bigru_recomputed"],
                "Missing verified 33-step contextual audio recomputation")
        require(all(record[f] == single[f] for f in ("condition", "valid", "clean_sha256", "edited_sha256")),
                "Independent joint audio replay changed the selected physical intervention")
        original_keys = [utterance_key(x) for x in single["feature_keys"]]
        rerun_keys = [utterance_key(x) for x in record["feature_keys"]]
        require(rerun_keys == original_keys and 0 <= record["start"] < record["stop"] <= len(array)
                and record["stop"] - record["start"] == len(rerun_keys),
                "Independent joint audio replay changed the untouched context identities")
        diff = np.max(np.abs(array[record["start"]:record["stop"]].astype(float) -
                             lane.array[single["start"]:single["stop"]]))
        require(np.isfinite(diff) and diff <= SPEC["absolute_tolerance"]["audio"], "Independent contextual audio differs")
    return (Lane("audio", {}, Counter(), file_sha(index_path), digest, array), rows)


def joint_cases(stage, dataset, phase, lanes):
    plan, anchors = plan_stage(stage, dataset, lanes)
    universe = plan["smoke_keys" if phase == "smoke" else "common_keys"]
    audio_override = {}
    if dataset == "MELD":
        lanes["audio"], audio_override = independently_replayed_audio(
            stage, dataset, phase, lanes["audio"], anchors["audio"], universe)
    rows = []
    for raw_key in universe:
        key = utterance_key(raw_key)
        components = {mode: adjusted_anchor(dataset, mode, key, targets[key]) for mode, targets in anchors.items()}
        if audio_override:
            components["audio"] = audio_override[key]
        for condition, modes in SPEC["joint"].items():
            rows.append((condition, key, {mode: components[mode] for mode in modes}))
    return rows


def attach(dataset, stage, lanes, source, pos, orders, registered, condition, key, components):
    from paired_inference.pipeline import Features, digest_arrays, restrict_pair

    i, target = pos[key]
    baseline = registered[i]
    order = orders[i]
    bound = {mode: (value, value) for mode, value in baseline.items()}
    provenance = {}
    for mode, entry in components.items():
        extract = lanes[mode].array[entry["start"]:entry["stop"]]
        key_to_row = {utterance_key(k): j for j, k in enumerate(entry["feature_keys"])}
        proposed = baseline[mode]
        if mode == "audio" and dataset == "MELD":
            require(set(order) == set(key_to_row), "MELD requires the actual complete contextual audio sequence")
            values = extract[[key_to_row[k] for k in order]].copy()
            values[~proposed.valid] = 0
        else:
            require(set(key_to_row) == {key}, "A local edit changed another feature row")
            values = proposed.values.copy()
            values[target] = extract[0]
        replacement = Features(values, proposed.valid, proposed.reasons).verify(len(order), values.shape[1:])
        bound[mode] = proposed, replacement
        keep = ("condition", "clean_sha256", "edited_sha256", "clean_pcm_sha256", "edited_pcm_sha256",
                "source_media_sha256", "whole_dialogue_replay", "context_replay", "independent_bi_gru",
                "full_dialogue_replay", "context_descriptor_sha256", "context_embedding_sha256", "audio_proof",
                "clean_input_sha256", "edited_input_sha256")
        provenance[mode] = {f: entry[f] for f in keep if f in entry}
        provenance[mode]["feature_source_sha256"] = lanes[mode].array_sha256
        provenance[mode]["editor_index_sha256"] = lanes[mode].index_sha256
        provenance[mode]["affected_feature_input_sha256"] = digest_arrays(extract)
        provenance[mode]["feature_input_rows"] = len(extract)
    _, edited, proof = restrict_pair(bound, baseline, len(order), target, set(components), dataset == "MELD")
    for mode in MODES:
        if mode not in components:
            require(proof[mode]["clean_features_sha256"] == proof[mode]["corrupted_features_sha256"],
                    "Joint assembly changed a non-target modality")
    source_raw = source[key]
    canonical_raw = {"text": hashlib.sha256(source_raw["text"].encode()).hexdigest(), "audio": source_raw["audio_sha256"],
                     "visual": source_raw["video_sha256"]}
    clean_input = {m: provenance[m]["clean_sha256"] if m in components else canonical_raw[m] for m in MODES}
    corrupted_input = {m: provenance[m]["edited_sha256"] if m in components else clean_input[m] for m in MODES}
    joint_hash = sha_json([dataset, key, clean_input, corrupted_input])
    pair = sha_json([dataset, condition, key, joint_hash])
    return i, target, edited, proof, provenance, clean_input, corrupted_input, joint_hash, pair


def prechecked_pair(reference, replay):
    limits = SPEC["absolute_tolerance"]
    prob_ref, prob_run = [np.exp(x.astype(np.float64)) for x in (reference, replay)]
    log_error = float(np.max(np.abs(reference.astype(float) - replay)))
    p_error = float(np.max(np.abs(prob_ref - prob_run)))
    require(log_error <= limits["log_probabilities"] and p_error <= limits["probabilities"]
            and np.array_equal(reference.argmax(1), replay.argmax(1)), "Clean archive replay failed frozen tolerances")
    return log_error, p_error


def recovery_rows(path, dataset, seed):
    if not path.is_file():
        return {}
    used = {}
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            require((row["dataset"], row["seed"], row["split"]) == (dataset, seed, "validation"),
                    "Interrupted output provenance changed")
            key = (row["model"], row["pair_id"])
            require(key not in used, "Interrupted output has repeated physical prediction")
            used[key] = row
    return used


def prediction_rows(stage, dataset, seed, group, selected, lanes, inputs, device, stream, recovery):
    import torch

    from confidence_calibration.clean_e1.experiment import apply_e1
    from hybrid_feature_reproduction.evaluate import ordered_keys
    from paired_inference.pipeline import archived_logits, digest_arrays, inject, load_frozen, replay_dialogue
    from text_adjective_masking_pilot.analysis import response

    source, pos, orders, registered = inputs
    items = group["items"]
    cases = defaultdict(list)
    for condition, key, components in selected:
        i, target = pos[key]
        require(bool(items[i]["label_mask"][target]) and source[key]["label"] == int(items[i]["labels"][target]),
                "Frozen target label or known mask changed")
        cases[i].append((condition, key, components))
    calibration = checked_json(E1)
    model_receipts = {}
    condition_counts = Counter()
    if device.type == "cuda":
        torch.cuda.set_device(0)
    for model_name in SPEC["models"]:
        model, adapter, config, archive, signed = load_frozen(group["group"], model_name, seed, device)
        model.eval()
        counts, metric_receipt = Counter(), {"clean_log_probability_max_error": 0., "clean_probability_max_error": 0.,
                                             "recovered_prediction_rows": 0}
        for di, interventions in sorted(cases.items()):
            item = items[di]
            clean_logits, clean_logs = replay_dialogue(model, adapter, config, device, items, di, item)
            prior = archived_logits(archive, ordered_keys([item]))
            lv, pv = prechecked_pair(prior, clean_logs)
            metric_receipt["clean_log_probability_max_error"] = max(metric_receipt["clean_log_probability_max_error"], lv)
            metric_receipt["clean_probability_max_error"] = max(metric_receipt["clean_probability_max_error"], pv)
            cached = {}
            clean_probs = np.exp(clean_logs.astype(np.float64))
            for condition, key, components in interventions:
                i, j, altered, proof, edited_components, c0, c1, physical, pair = attach(
                    dataset, stage, lanes, *inputs, condition, key, components)
                require(i == di and j == pos[key][1], "Pair changed target alignment")
                saved = recovery.pop((model_name, pair), None)
                if saved is not None:
                    saved_probs = np.asarray(saved["corrupted_probs"])
                    saved_logits = np.asarray(saved["corrupted_logits"])
                    stable = np.exp(saved_logits - saved_logits.max())
                    require(saved["component_set_sha256"] == physical and saved["feature_fingerprints"] == proof
                            and saved["checkpoint_sha256"] == signed["checkpoint_sha256"]
                            and saved["condition"] == condition and utterance_key(saved) == key
                            and saved["label"] == source[key]["label"]
                            and np.allclose(saved["clean_probs"], clean_probs[j], rtol=0,
                                            atol=SPEC["absolute_tolerance"]["probabilities"])
                            and np.isfinite(saved_probs).all() and np.isfinite(saved_logits).all()
                            and np.allclose(stable / stable.sum(), saved_probs, rtol=0, atol=2e-6),
                            "Interrupted row does not match reconstructed input or frozen outputs")
                    stream.write(json.dumps(saved, separators=(",", ":"), allow_nan=False) + "\n")
                    metric_receipt["recovered_prediction_rows"] += 1
                    counts[condition] += 1
                    continue
                if physical in cached:
                    alt_logits, alt_logs = cached[physical]
                else:
                    alt_logits, alt_logs = replay_dialogue(model, adapter, config, device, items, di, inject(item, altered))
                    cached[physical] = alt_logits, alt_logs
                p, q = clean_probs[j], np.exp(alt_logs[j].astype(np.float64))
                label = source[key]["label"]
                c_e1, e_e1 = apply_e1(calibration, dataset, model_name, seed, signed["checkpoint_sha256"],
                                      [p.max(), q.max()]).tolist()
                record = {
                    "dataset": dataset, "split": "validation", "model": model_name, "seed": seed,
                    **dict(zip(FIELDS, key)), "label": label, "label_status": "PROVISIONAL", "human_review": SUPERVISION,
                    "condition": condition, "pair_id": pair, "component_set_sha256": physical, "components": edited_components,
                    "clean_input_sha256": c0, "corrupted_input_sha256": c1, "clean_logits": clean_logits[j].tolist(),
                    "corrupted_logits": alt_logits[j].tolist(), "clean_probs": p.tolist(), "corrupted_probs": q.tolist(),
                    "clean_e1": c_e1, "corrupted_e1": e_e1, **response(p, q, label),
                    "checkpoint_sha256": signed["checkpoint_sha256"],
                    "clean_dialogue_logits_sha256": digest_arrays(clean_logits),
                    "corrupted_dialogue_logits_sha256": digest_arrays(alt_logits), "feature_fingerprints": proof,
                }
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                counts[condition] += 1
            if (len(model_receipts) == 0 and (di % 12 == 0)) or di == max(cases):
                print(f"{dataset} seed={seed} {model_name} dialogue={di} completed={sum(counts.values())}", flush=True)
        metric_receipt.update({"pairs": sum(counts.values()), "conditions": dict(counts),
                               "checkpoint_sha256": signed["checkpoint_sha256"], "clean_top1_matches": True,
                               "non_target_bitwise": True, "original_validation_batch": True})
        model_receipts[model_name] = metric_receipt
        condition_counts.update(counts)
        del model
    require(not recovery, "Interrupted file contained predictions outside the live plan")
    return model_receipts, dict(condition_counts)


def seal_single(stage, dataset, seed):
    target = stage / f"{dataset}_{seed}_single"
    receipts = [check_finished(stage / f"{dataset}_{seed}_single_{mode}") for mode in MODES]
    archive = target.with_suffix(".jsonl")
    require(not archive.exists(), "Sealed single archive exists")
    tmp = target.with_suffix(".writing")
    with tmp.open("xb") as dest:
        for mode in MODES:
            path = stage / f"{dataset}_{seed}_single_{mode}.jsonl"
            with path.open("rb") as source:
                while block := source.read(512 * 1024):
                    dest.write(block)
    tmp.replace(archive)
    models = {}
    for name in SPEC["models"]:
        metrics = [r["models"][name] for r in receipts]
        conditions = {}
        for m in metrics:
            conditions.update(m["conditions"])
        models[name] = {**metrics[0], "pairs": sum(conditions.values()), "conditions": conditions,
                        **{key: max(m[key] for m in metrics)
                           for key in ("clean_log_probability_max_error", "clean_probability_max_error")}}
    counters = {k: v for r in receipts for k, v in r["condition_counts"].items()}
    write_receipt(target.with_suffix(".json"), {
        "dataset": dataset, "seed": seed, "phase": "single", "role": "validation", "status": "PASS",
        "condition_counts": counters, "pairs": sum(counters.values()), "prediction_sha256": file_sha(archive),
        "protocol_sha256": file_sha(PROTOCOL), "models": models,
        "manifest_sha256": sha_json([r["manifest_sha256"] for r in receipts]),
        "executions": receipts, "human_review": SUPERVISION,
    })


def check_finished(prefix):
    receipt = checked_json(prefix.with_suffix(".json"))
    require(receipt["status"] == "PASS" and receipt["role"] == "validation"
            and receipt["protocol_sha256"] == file_sha(PROTOCOL)
            and receipt["prediction_sha256"] == file_sha(prefix.with_suffix(".jsonl")),
            f"Prerequisite {prefix.name} did not pass this protocol")
    return receipt


def gate(stage, phase):
    if phase in ("smoke", "joint"):
        for d in SPEC["datasets"]:
            for s in SPEC["seeds"]:
                check_finished(stage / f"{d}_{s}_single")
    if phase == "joint":
        s = SPEC["smoke_seed"]
        for d in SPEC["datasets"]:
            smoke = check_finished(stage / f"{d}_{s}_smoke")
            require(set(smoke["condition_counts"]) == set(SPEC["joint"])
                    and smoke["joint_selection_sha256"] == file_sha(stage / f"{d}_plan.json")
                    and all(0 < n <= SPEC["smoke_limit_per_dataset"] * len(SPEC["models"])
                            for n in smoke["condition_counts"].values()), "Four joint smoke arms are required in both datasets")


def main():
    import torch
    from text_adjective_masking_pilot.assets import open_validation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("single", "seal-single", "plan", "smoke", "joint"))
    parser.add_argument("--stage", type=Path, default=HERE / "local")
    parser.add_argument("--dataset", choices=SPEC["datasets"], required=True)
    parser.add_argument("--seed", type=int, choices=SPEC["seeds"], required=True)
    parser.add_argument("--modality", choices=MODES)
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    d, s, phase = args.dataset, args.seed, args.phase
    stage = args.stage.resolve()
    require(stage == HERE / "local" or (HERE / "local") in stage.parents, "Private stage must be gitignored")
    require(phase != "smoke" or s == SPEC["smoke_seed"], "Use the frozen joint smoke seed")
    if phase == "seal-single":
        seal_single(stage, d, s)
        return
    if phase != "plan":
        require(args.gpu_uuid and os.environ["CUDA_VISIBLE_DEVICES"] == args.gpu_uuid, "Bind the original host GPU by UUID")
    gate(stage, phase)
    subprocess.run(["git", "merge-base", "--is-ancestor", SPEC["base_commit"], "HEAD"], cwd=ROOT, check=True)
    require(file_sha(E1) == SPEC["clean_e1_sha256"], "Frozen E1 signature drift")
    group = open_validation()[0][d]
    inputs = row_groups(d, group)
    modes = (args.modality,) if phase == "single" and args.modality else MODES
    lanes = {mode: load_lane(stage, d, mode, inputs[0]) for mode in modes}
    if phase == "plan":
        plan, _ = plan_stage(stage, d, lanes)
        print(f"{d} anchor intersections={len(plan['common_keys'])}, smoke={len(plan['smoke_keys'])}")
        return
    selected = single_cases(lanes) if phase == "single" else joint_cases(stage, d, phase, lanes)
    require(bool(selected), "No valid cases for approved phase")
    suffix = f"_{args.modality}" if args.modality and phase == "single" else ""
    prefix = stage / f"{d}_{s}_{phase}{suffix}"
    archive = prefix.with_suffix(".jsonl")
    require(not archive.exists() and not prefix.with_suffix(".json").exists(), "Prediction output already exists")
    tmp = prefix.with_suffix(".writing")
    recovery = recovery_rows(prefix.with_suffix(".partial"), d, s)
    with tmp.open("x", encoding="utf-8") as stream:
        models, counts = prediction_rows(stage, d, s, group, selected, lanes, inputs,
                                         torch.device("cuda:0"), stream, recovery)
    require(sum(counts.values()) == len(selected) * len(SPEC["models"]), "Incomplete pairs")
    tmp.replace(archive)
    write_receipt(prefix.with_suffix(".json"), {
        "dataset": d, "role": "validation", "seed": s, "phase": phase, "status": "PASS",
        "condition_counts": counts, "pairs": sum(counts.values()), "models": models,
        "manifest_sha256": sha_json({m: x.index_sha256 for m, x in lanes.items()}),
        "source_index_sha256": {m: x.index_sha256 for m, x in lanes.items()},
        "source_feature_sha256": {m: x.array_sha256 for m, x in lanes.items()},
        "prediction_sha256": file_sha(archive), "protocol_sha256": file_sha(PROTOCOL), "gpu_uuid": args.gpu_uuid,
        "torch": str(torch.__version__), "human_review": SUPERVISION,
        "joint_selection_sha256": file_sha(stage / f"{d}_plan.json") if phase in ("smoke", "joint") else None,
        "test_opened": False,
    })


if __name__ == "__main__":
    main()
