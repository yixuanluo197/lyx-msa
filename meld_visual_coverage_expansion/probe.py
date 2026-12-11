"""MELD Validation-only paired visual restoration probes."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np

BASE = "c800fb7683876a7c3695ac8a6dc3cd8d2fd38a7c"
FORMAL = "05c1789d9e1eeebc23869d55a62f90c2765d35fb"
REPO = Path(__file__).resolve().parents[1]
CANONICAL = "canonical_split/canonical_split_manifest.json"
CANONICAL_SHA = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
SOURCE_ASSETS = "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
SOURCE_SHA = "cb4cf568759644fda5dc7e8d7cacf743b5106f35c16be5b1be4ef5f3be2654a6"
RAW_ROSTER = "features_reconstructed/train_validation_input_manifest.jsonl"
RAW_SHA = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
FORMAL_MANIFEST = "reports/formal_modality_interference/DATA_SOURCE_MANIFEST.json"
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
MODES = ("text", "audio", "visual")
EDITS = ("occlusion_20", "blur_sigma2")
SEEDS = tuple(range(20261203, 20261208))
PENDING = "PENDING_HUMAN_REVIEW"
PHASE = "recovered_visual_shadow"


def check(valid, message):
    if not valid:
        raise ValueError(message)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    result = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def json_blob(path, revision=BASE, expected=None):
    raw = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=REPO)
    digest = sha256(raw).hexdigest()
    check(expected is None or digest == expected, f"Signature changed for {path}")
    return json.loads(raw), digest


def key(row):
    return tuple(int(row[f]) for f in KEYS)


def np_keys(data):
    return list(zip(*(data[field].astype(int).tolist() for field in KEYS), strict=True))


def load_sources(assets):
    frozen, source_sha = json_blob(SOURCE_ASSETS, expected=SOURCE_SHA)
    canonical, canonical_sha = json_blob(CANONICAL, expected=CANONICAL_SHA)
    check(frozen["canonical_sha256"] == canonical_sha and tuple(frozen["seeds"]) == SEEDS,
          "CMERC registry does not match the frozen Canonical source")
    spec = canonical["datasets"]["MELD"]["splits"]["validation"]
    group = frozen["datasets"]["meld_minmax_b"]
    check(group["dataset"] == "MELD" and group["arm"] == "D"
          and Path(group["root"]).resolve().is_relative_to(assets), "Unexpected CMERC experiment")
    path = assets / RAW_ROSTER
    check(file_sha(path) == RAW_SHA, "Train/Validation raw roster signature differs")
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            check(row["split"] in ("train", "validation"), "Raw roster exposes a non-training role")
            if row["dataset"] == "MELD" and row["split"] == "validation":
                identity = key(row)
                check(identity not in rows, "Duplicate raw Validation identity")
                rows[identity] = row
    check(len(rows) == spec["utterance_count"] == 1109 and all(
        isinstance(row["label"], int) and row["label"] in range(7) for row in rows.values())
        and list(dict.fromkeys(d for d, _, _ in rows)) == spec["dialogue_ids"],
        "MELD raw source differs from Canonical Validation")
    return group, rows, {"source_registry_sha256": source_sha, "canonical_sha256": canonical_sha,
                         "raw_roster_sha256": RAW_SHA}


def sealed_history(stage, rows, group):
    manifest, digest = json_blob(FORMAL_MANIFEST, FORMAL)
    check(manifest["split"] == "validation" and not manifest["test_data_accessed"]
          and manifest["human_review_status"] == PENDING and tuple(manifest["seeds"]) == SEEDS,
          "Unexpected scope in the historical visual release")
    signatures = manifest["private_artifact_sha256"]
    lane_path = stage / "MELD_visual.json"
    lane = json.loads(lane_path.read_bytes())
    check(lane["dataset"] == "MELD" and lane["role"] == "validation" and lane["modality"] == "visual"
          and lane["test_inputs_opened"] is False and file_sha(lane_path) == signatures[lane_path.name],
          "Historical visual lane changed")
    paths = [stage / "MELD_visual.npy"]
    conditions = {}
    for edit in EDITS:
        selected = [r for r in lane["records"] if r["condition"] == edit and r["valid"]]
        matched = {tuple(map(int, r["key"])) for r in selected}
        check(len(matched) == len(selected) == 421 and matched <= rows.keys(),
              "Historical technical visual roster changed")
        check(all(r["clean_sha256"] != r["edited_sha256"] and (
            r["source_video_sha256"] == rows[tuple(map(int, r["key"]))]["video_sha256"]) for r in selected),
            "Historical visual physical-edit provenance differs")
        conditions[edit] = matched
    check(conditions[EDITS[0]] == conditions[EDITS[1]], "Historical visual cohorts are not paired")
    for seed in SEEDS:
        prefix = f"MELD_{seed}_single"
        receipt_path = stage / f"{prefix}.json"
        prediction_path = stage / f"{prefix}.jsonl"
        receipt = json.loads(receipt_path.read_bytes())
        model = receipt["models"]["cmerc"]
        check(receipt["dataset"] == "MELD" and receipt["role"] == "validation"
              and receipt["phase"] == "single" and receipt["seed"] == seed and receipt["status"] == "PASS"
              and receipt["human_review"] == PENDING and not receipt.get("test_opened", False)
              and receipt["prediction_sha256"] == signatures[prediction_path.name]
              and all(model["conditions"][c] == len(conditions[c]) for c in EDITS)
              and model["non_target_bitwise"] and model["original_validation_batch"] and model["clean_top1_matches"]
              and model["checkpoint_sha256"] == group["seeds"][str(seed)]["cmerc"]["checkpoint_sha256"],
              "Historical CMERC visual result lineage differs")
        paths.extend((receipt_path, prediction_path))
    for path in paths:
        check(file_sha(path) == signatures[path.name], f"Historical SHA differs for {path.name}")
    return conditions, {"formal_commit": FORMAL, "manifest_sha256": digest,
                        "artifacts_sha256": {p.name: signatures[p.name] for p in (lane_path, *paths)},
                        "per_condition_rows": {c: len(v) for c, v in conditions.items()},
                        "predictions_decoded": False}


def load_crops(directory, rows, history):
    receipt_path = directory / "replay_receipt.json"
    archive = directory / "new_v2_crops.npz"
    receipt = json.loads(receipt_path.read_bytes())
    digest = file_sha(archive)
    check((receipt["split"], receipt["dataset"], receipt["test_accessed"]) == ("validation", "MELD", False)
          and digest == receipt["new_v2_crops_sha256"], "Unexpected replay scope or crop signature")
    with np.load(archive, allow_pickle=False) as data:
        keys = np_keys(data)
        pixels, offsets, input_hashes = (data[k] for k in ("gray", "offsets", "input_sha256"))
    check(0 < len(keys) == receipt["new_v2_count"] == len(set(keys))
          and set(keys) <= rows.keys() and not set(keys) & history[EDITS[0]]
          and [rows[k]["video_sha256"] for k in keys] == input_hashes.tolist(),
          "Recovered crop roster does not match new Canonical originals")
    check(pixels.dtype == np.uint8 and pixels.ndim == 3 and pixels.shape[1:] == (64, 64)
          and offsets.shape == (len(keys) + 1,) and offsets.dtype == np.int64 and offsets[0] == 0
          and offsets[-1] == len(pixels) and np.all(np.diff(offsets) > 0),
          "Recovered crop spans or native frame shape differ")
    return keys, [pixels[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)], {
        "replay_receipt_sha256": file_sha(receipt_path), "new_v2_crops_sha256": digest}


def forward_features(blocks, encoder):
    from visual_pilot.pixels import apply_condition, pixel_sha256

    offsets = np.r_[0, np.cumsum([len(block) for block in blocks], dtype=np.int64)]
    clean_pixels = np.concatenate(blocks)
    clean = encoder(clean_pixels, offsets)
    check(clean.shape == (len(blocks), 342) and clean.dtype == np.float32 and
          np.isfinite(clean).all() and (clean != 0).any(axis=1).all()
          and np.array_equal(clean, encoder(clean_pixels, offsets)), "Recovered Clean DenseFace integrity failed")
    features = {"recovered_clean": clean}
    statuses = [{"frame_count": len(block), "clean_pixels_sha256": pixel_sha256(block)} for block in blocks]
    for edit in EDITS:
        alternates, edits = [], []
        for block in blocks:
            changed, proof = apply_condition(block, edit)
            repeated, other = apply_condition(block, edit)
            check(changed.shape == block.shape and np.array_equal(changed, repeated) and proof == other,
                  "Recovered frame geometry, order or replay drifted")
            alternates.append(changed)
            edits.append(proof)
        pixels = np.concatenate(alternates)
        values = encoder(pixels, offsets)
        check(values.shape == clean.shape and values.dtype == np.float32
              and np.array_equal(values, encoder(pixels, offsets), equal_nan=True),
              "Edited DenseFace integrity failed")
        for status, proof, original, feature in zip(statuses, edits, clean, values, strict=True):
            reason = ("UNCHANGED_PIXELS" if not proof["changed_frames"] else
                      "INVALID_DENSEFACE" if not np.isfinite(feature).all() or not np.any(feature) else
                      "UNCHANGED_DENSEFACE" if np.array_equal(original, feature) else "")
            status[edit] = {"valid": not reason, "reason": reason,
                            "edited_pixels_sha256": proof["edited_pixels_sha256"],
                            "changed_frames": proof["changed_frames"]}
        features[edit] = values
    return features, statuses


def replace_target(features, target, value, restore):
    """Create an isolated graph observation, verifying the one-row change."""
    from paired_inference.pipeline import Features

    clean = features["visual"]
    check(0 <= target < len(clean.values) and clean.valid[target] != restore, "Wrong restoration stage or target")
    check(value.shape == (342,) and value.dtype == np.float32 and np.isfinite(value).all()
          and np.any(value) and not np.array_equal(clean.values[target], value), "Invalid changed target visual feature")
    vectors, valid, reason = clean.values.copy(), clean.valid.copy(), clean.reasons.copy()
    vectors[target], valid[target], reason[target] = value, True, ""
    updated = {**features, "visual": Features(vectors, valid, reason).verify(len(vectors), (342,))}
    peers = np.arange(len(vectors)) != target
    check(all(updated[m] is features[m] for m in ("text", "audio"))
          and np.array_equal(clean.valid[peers], valid[peers])
          and np.array_equal(clean.reasons[peers], reason[peers])
          and np.array_equal(clean.values[peers], vectors[peers])
          and (restore or np.array_equal(clean.valid, valid) and np.array_equal(clean.reasons, reason)),
          "Recovered probe changed frozen peers or the paired validity mask")
    return updated


def private_npz(path, **fields):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **fields)


def private_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def archived_validation(archive, proof, items, raw_rows):
    from hybrid_feature_reproduction.evaluate import ordered_keys
    from reports.baseline_metrics_tables.generate_tables import keys_sha

    keys = ordered_keys(items)
    with np.load(archive, allow_pickle=False) as value:
        check(keys == np_keys(value) and keys_sha(keys) == proof["validation_keys_sha256"]
              and value["known"].tolist() == [raw_rows[k]["label"] is not None for k in keys],
              "Archived Clean Validation predictions or mask changed")
        raw = value["log_probabilities"]
    check(raw.shape == (len(keys), 7) and raw.dtype == np.float32 and np.isfinite(raw).all()
          and np.allclose(np.exp(raw.astype(float)).sum(axis=1), 1., atol=2e-6, rtol=0),
          "Malformed Clean Validation prediction archive")
    return dict(zip(keys, raw, strict=True))


def frozen_graph(group, raw_rows):
    from audio_visual_reconstruction import downstream_data
    from hybrid_feature_reproduction.evaluate import ordered_keys

    aligned = Path(group["aligned"])
    check(file_sha(aligned / downstream_data.MANIFEST) == group["tv_alignment"]["sha256"],
          "Historical MELD graph alignment changed")
    items = downstream_data.prepare("validation", group["arm"], "MELD", aligned=aligned, validation_common=True)
    check(len(items) == 114 and all(i["dataset"] == "MELD" and i["split"] == "validation" for i in items),
          "Unexpected frozen graph context")
    graph_keys = ordered_keys(items)
    check(len(graph_keys) == len(set(graph_keys)) == 1109 and set(graph_keys) == raw_rows.keys()
          and [i["dialogue_id"] for i in items] == list(dict.fromkeys(k[0] for k in raw_rows)),
          "Canonical graph identity/order changed")
    for item in items:
        keys = ordered_keys([item])
        expected = [raw_rows[k] for k in keys]
        check(item["labels"].tolist() == [r["label"] for r in expected]
              and item["speakers"].numpy().argmax(1).tolist() == [r["speaker_index"] for r in expected]
              and item["canonical_utterance_indices"].tolist() == [r["utterance_index"] for r in expected],
              "Historical graph utterance labels, order or speaker slots changed")
    return items


def probe_seed(seed, device, group, rows, items, roster, features, statuses, output):
    import torch
    from formal_modality_interference.infer import prechecked_pair
    from hybrid_feature_reproduction.evaluate import ordered_keys
    from paired_inference.pipeline import Features, digest_arrays, inject, load_frozen, replay_dialogue

    torch.cuda.reset_peak_memory_stats(device)
    graph, adapter, config, archive, source = load_frozen(group, "cmerc", seed, device)
    graph.eval()
    check(not graph.training and not any(p.requires_grad for p in graph.parameters()), "CMERC must be frozen")
    archived = archived_validation(archive, source, items, rows)
    positions = {key: (i, j) for i, item in enumerate(items) for j, key in enumerate(ordered_keys([item]))}
    check(not any(items[i]["valid"]["visual"][j].item() for i, j in (positions[k] for k in roster)),
          "Restoration probe includes a historically valid visual observation")
    clean_replay = {}
    arrays = {f"{stage}_{name}": np.full((len(roster), 7), np.nan, dtype=np.float32)
              for stage in ("original_live", "recovered_clean", *EDITS) for name in ("logits", "log_probabilities")}
    archive_rows = np.stack([archived[k] for k in roster])
    base_c = np.exp(archive_rows.astype(np.float64))
    base_top = base_c.argmax(axis=1)
    base_correct = base_top == np.asarray([rows[k]["label"] for k in roster])
    changes = {edit: {"valid_predictions": 0, "distribution_unchanged": 0, "top1_changed": 0} for edit in EDITS}
    improvements = {"restored_distribution_unchanged": 0, "restored_top1_changed": 0}
    p_max = l_max = 0.
    fingerprints = []
    for ix, target in enumerate(roster):
        index, position = positions[target]
        item = items[index]
        original = {m: Features(item["features"][m].numpy(), item["valid"][m].numpy(), item["missing_reason"][m])
                    for m in MODES}
        if index not in clean_replay:
            live_logits, live_logs = replay_dialogue(graph, adapter, config, device, items, index, item)
            expected = np.stack([archived[k] for k in ordered_keys([item])])
            lg, pb = prechecked_pair(expected, live_logs)
            l_max, p_max = max(l_max, lg), max(p_max, pb)
            clean_replay[index] = live_logits, live_logs
        live_logits, live_logs = clean_replay[index]
        arrays["original_live_logits"][ix] = live_logits[position]
        arrays["original_live_log_probabilities"][ix] = live_logs[position]
        restored = replace_target(original, position, features["recovered_clean"][ix], True)
        recovered, recovered_logs = replay_dialogue(graph, adapter, config, device, items, index, inject(item, restored))
        check(np.isfinite(recovered).all(), "Nonfinite recovered graph logits")
        arrays["recovered_clean_logits"][ix] = recovered[position]
        arrays["recovered_clean_log_probabilities"][ix] = recovered_logs[position]
        # Exact invariance uses two live forwards in the same runtime. Archive values stay separately preserved.
        improvements["restored_distribution_unchanged"] += int(np.array_equal(recovered_logs[position], live_logs[position]))
        improvements["restored_top1_changed"] += int(recovered_logs[position].argmax() != base_top[ix])
        proof = {
            "original_visual_sha256": digest_arrays(original["visual"].values, original["visual"].valid),
            "recovered_visual_sha256": digest_arrays(restored["visual"].values, restored["visual"].valid),
            "recovered_visual_mask_sha256": digest_arrays(restored["visual"].valid),
            "text_sha256": digest_arrays(restored["text"].values, restored["text"].valid),
            "audio_sha256": digest_arrays(restored["audio"].values, restored["audio"].valid),
        }
        for edit in EDITS:
            if not statuses[ix][edit]["valid"]:
                continue
            alternate = replace_target(restored, position, features[edit][ix], False)
            proof[f"{edit}_visual_sha256"] = digest_arrays(alternate["visual"].values, alternate["visual"].valid)
            logits, logs = replay_dialogue(graph, adapter, config, device, items, index, inject(item, alternate))
            check(np.isfinite(logits).all(), "Nonfinite edited graph logits")
            arrays[f"{edit}_logits"][ix] = logits[position]
            arrays[f"{edit}_log_probabilities"][ix] = logs[position]
            changes[edit]["valid_predictions"] += 1
            changes[edit]["distribution_unchanged"] += int(np.array_equal(logs[position], recovered_logs[position]))
            changes[edit]["top1_changed"] += int(logs[position].argmax() != recovered_logs[position].argmax())
        fingerprints.append(proof)
    path = output / f"{seed}_paired_predictions.npz"
    private_npz(path, **dict(zip(KEYS, (np.asarray(x, dtype=np.int64) for x in zip(*roster)), strict=True)),
                original_signed_log_probabilities=archive_rows, original_clean_c0=base_c.max(axis=1),
                original_clean_top1=base_top,
                original_clean_correct=base_correct, **arrays)
    detail = output / f"{seed}_input_fingerprints.json"
    private_json(detail, fingerprints)
    return {"checkpoint_sha256": source["checkpoint_sha256"], "original_clean_sha256": file_sha(archive),
            "predictions_sha256": file_sha(path), "input_fingerprints_sha256": file_sha(detail),
            "clean_replay_max_log_error": l_max, "clean_replay_max_probability_error": p_max,
            "technical_prediction_changes": changes, "restoration_changes": improvements,
            "gpu_peak_memory_bytes": torch.cuda.max_memory_allocated(device)}


def publish_qc(path, rows_count, history, stats, runs):
    use = []
    for edit in EDITS:
        passed = sum(s[edit]["valid"] for s in stats)
        fail = Counter(s[edit]["reason"] for s in stats if not s[edit]["valid"])
        check(all(r["technical_prediction_changes"][edit]["valid_predictions"] == passed for r in runs.values()),
              "A frozen Seed is missing a technically valid pair")
        technical = len(history[edit])
        for cohort, count, forward_count, failures, recovered in (
            ("historical_frozen_reused", technical, technical * len(SEEDS), {}, False),
            ("new_recovery_shadow", passed, passed * len(runs), fail, True),
        ):
            same = sum(r["technical_prediction_changes"][edit]["distribution_unchanged"] for r in runs.values())
            changed = sum(r["technical_prediction_changes"][edit]["top1_changed"] for r in runs.values())
            use.append({"dataset": "MELD", "split": "validation", "condition": edit, "cohort": cohort,
                        "validation_utterances": 1109,
                        "candidate_utterances": rows_count if recovered else technical,
                        "technical_valid_utterances": count, "technical_pair_forwards": forward_count,
                        "coverage_fraction": count / 1109, "matched_seed_count": len(runs),
                        "newly_human_approved_utterances": 0 if recovered else "",
                        "same_output_valid_forwards": same if recovered else "",
                        "corrupted_top1_change_forwards": changed if recovered else "",
                        "technical_failures": json.dumps(failures, sort_keys=True), "status": PENDING})
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(use[0]))
        writer.writeheader()
        writer.writerows(use)


def launch(args):
    from visual_pilot.crops import frozen_encoder
    from visual_pilot.pixels import require_frozen_normalization

    import torch
    from hybrid_feature_reproduction.train import device as frozen_device

    assets = args.assets.resolve()
    root = assets / "formal_modality_interference/local/meld_visual_coverage_expansion"
    raw_dir = root / "matcher"
    output = root / "probe"
    check(args.host_gpu in range(4) and args.gpu_uuid, "Use an explicitly bound local frozen CMERC GPU")
    device, gpu = frozen_device(args.host_gpu, args.gpu_uuid)
    check(str(torch.__version__) == "1.13.1+cu117", "Use the historical CMERC and DenseFace environment")
    group, rows, frozen = load_sources(assets)
    history, history_proof = sealed_history(root.parent, rows, group)
    roster, blocks, match_proof = load_crops(raw_dir, rows, history)
    items = frozen_graph(group, rows)
    encoder, encode_proof = frozen_encoder("MELD")
    require_frozen_normalization(encode_proof["gray_mean"], encode_proof["gray_std"])
    if args.phase == "smoke":
        output = output / "smoke"
        seeds = SEEDS[:1]
        # Use two distinct dialogue groups, deterministic and independent of predictions.
        dialogs = set()
        take = [i for i, (d, _, _) in enumerate(roster) if d not in dialogs and not dialogs.add(d)][:2]
        check(len(take) == 2, "Insufficient distinct support for the technical smoke")
        roster, blocks = [roster[i] for i in take], [blocks[i] for i in take]
    else:
        smoke = json.loads((output / "smoke/receipt.json").read_bytes())
        check(smoke["phase"] == "smoke" and smoke["scope"] == PHASE
              and smoke["source_code_sha256"] == file_sha(__file__)
              and smoke["matcher"] == match_proof and smoke["test_accessed"] is False
              and all(n == 2 for n in smoke["passed_utterances_by_condition"].values()),
              "A matching successful technical smoke is required before all recovered targets")
        seeds = SEEDS
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    check(not (output / "receipt.json").exists(), "Keep existing probe outputs immutable")
    features, statuses = forward_features(blocks, encoder)
    features_path = output / "feature_vectors.npz"
    private_npz(features_path, **features)
    runs = {}
    for seed in seeds:
        print(f"{args.phase}: frozen CMERC {seed} on {len(roster)} MELD Validation targets", flush=True)
        runs[str(seed)] = probe_seed(seed, device, group, rows, items, roster, features, statuses, output)
    rows_path = output / "rows.jsonl"
    with rows_path.open("x", encoding="utf-8") as stream:
        for identity, status in zip(roster, statuses, strict=True):
            record = {**dict(zip(KEYS, identity, strict=True)),
                      "scope": PHASE, "status": PENDING, "split": "validation",
                      "frame_count": status["frame_count"], "clean_pixels_sha256": status["clean_pixels_sha256"],
                      **{f"{c}_valid": status[c]["valid"] for c in EDITS},
                      **{f"{c}_reason": status[c]["reason"] for c in EDITS},
                      "edit_provenance": {c: status[c] for c in EDITS}}
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    passed = {c: sum(s[c]["valid"] for s in statuses) for c in EDITS}
    if args.phase == "full":
        publish_qc(REPO / "reports/meld_visual_coverage_expansion/VISUAL_PERTURBATION_QC.csv",
                   len(roster), history, statuses, runs)
    private_json(output / "receipt.json", {
        "phase": args.phase, "scope": PHASE, "status": PENDING,
        "dataset": "MELD", "split": "validation", "test_accessed": False,
        "E1_used": False, "E2_fit": False, "training_runs": 0,
        "runner_host_gpu": gpu, "numpy": np.__version__, "torch": str(torch.__version__),
        "source_code_sha256": file_sha(__file__), "matcher": match_proof,
        "encoder": encode_proof, "source": frozen, "history": history_proof,
        "candidate_utterances": len(roster), "passed_utterances_by_condition": passed,
        "rows_sha256": file_sha(rows_path), "feature_vectors_sha256": file_sha(features_path),
        "seeds": runs, "seed_count": len(seeds), "human_approved_new_utterances": 0,
    })
    print(f"{args.phase} complete: {passed}, {len(seeds)} frozen Seeds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "full"))
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--host-gpu", required=True, type=int)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.host_gpu), "Explicit GPU binding is required")
    launch(args)


if __name__ == "__main__":
    main()
