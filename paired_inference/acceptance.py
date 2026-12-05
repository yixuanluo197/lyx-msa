"""Run the locked two-dialogue Validation paired-inference stage and save local outputs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json
from hybrid_feature_reproduction.train import device as checked_device

from .input_files import work_files
from .manifest import MODALITIES, validate_manifest
from .pipeline import (
    PROTOCOL, ROOT, archived_logits, digest_arrays, eligibility, from_worker, frozen_validation, inject, load_frozen,
    max_error, replay_dialogue, restrict_pair,
)


def save_pair(path, keys, item, clean, edited, logits, logs, edited_logits, edited_logs, eligible, source,
              manifest_sha256, feature_receipt):
    path.parent.mkdir(parents=True, exist_ok=True)
    probabilities, probability_edit = [np.exp(x.astype(np.float64)) for x in (logs, edited_logs)]
    fields = dict(zip(("dialogue_id", "utterance_id", "source_utterance_index"), map(np.asarray, zip(*keys)), strict=True))
    with path.open("xb") as handle:
        np.savez_compressed(
            handle, **fields, speakers=item["speakers"].numpy(), times=item["utterance_time_seconds"],
            labels=item["labels"].numpy(), label_mask=item["label_mask"].numpy(), evaluation_mask=eligible,
            clean_logits=logits, corrupted_logits=edited_logits,
            clean_log_probabilities=logs, corrupted_log_probabilities=edited_logs,
            clean_probabilities=probabilities, corrupted_probabilities=probability_edit,
            clean_prediction=probabilities.argmax(axis=1), corrupted_prediction=probability_edit.argmax(axis=1),
            clean_confidence=probabilities.max(axis=1), corrupted_confidence=probability_edit.max(axis=1),
            checkpoint_sha256=source["checkpoint_sha256"], effective_config_sha256=source["effective_config_sha256"],
            canonical_pair_manifest_sha256=manifest_sha256,
            **{f"{arm}_{mode}_valid": lanes[mode].valid for arm, lanes in (("clean", clean), ("corrupted", edited))
               for mode in MODALITIES},
            **{f"{arm}_{mode}_missing_reason": lanes[mode].reasons for arm, lanes in (("clean", clean), ("corrupted", edited))
               for mode in MODALITIES},
            **{f"{arm}_{mode}_features_sha256": feature_receipt[mode][f"{arm}_features_sha256"]
               for arm in ("clean", "corrupted") for mode in MODALITIES},
        )
    return sha256(path)


def prepare_cases(stage, assets, protocol, dataset, visual_fixture):
    case = protocol["cases"][dataset]
    group = assets["datasets"][case["group"]]
    items, pos, keys, raw, registered = frozen_validation(group, case["dialogue_id"])
    if len(keys) != case["rows"] or keys[case["target_source_index"]][2] != case["target_source_index"]:
        raise ValueError("The preregistered Validation dialogue identity or size changed")
    paths = work_files(stage, dataset, visual_fixture)
    lanes = {mode: from_worker(path, keys, dataset, mode) for mode, path in paths.items()}
    raw_errors = {mode: max_error(lane[0].values, raw[mode]) for mode, lane in lanes.items()}
    for mode, error in raw_errors.items():
        # Missing positions were already checked separately and remain zero placeholders.
        if error > protocol["absolute_tolerance"][mode]:
            raise ValueError(f"{dataset}/{mode}: Clean feature error {error:.9g} exceeds locked tolerance")
    bundles, blocked = {}, {}
    for condition, changed_modes in protocol["conditions"].items():
        path = stage / "manifests" / dataset / f"{condition}.json"
        pair = read_json(path)
        key_map = validate_manifest(pair)
        if (pair["dataset"], pair["role"], pair["dialogue_id"], tuple(pair["condition_modalities"])) != (
                dataset, "validation", case["dialogue_id"], tuple(changed_modes)):
            raise ValueError("Input-manifest provenance does not match the registered condition")
        if key_map != {key[2]: key[1] for key in keys}:
            raise ValueError("Raw input-manifest utterance identities differ from the graph batch")
        target = case["target_source_index"]
        if "visual" in changed_modes:
            visual_a, visual_b = lanes["visual"]
            if visual_a.valid[target] and not visual_b.valid[target]:
                common = registered["visual"].valid & visual_a.valid & visual_b.valid
                common &= items[pos]["label_mask"].numpy()
                blocked[condition] = {"reason": str(visual_b.reasons[target]), "target_retained_for_inference": False,
                                      "eligible_target_rows": 0, "visual_intersection_rows_unscored": int(common.sum()),
                                      "input_manifest_sha256": sha256(path)}
                continue
        clean, edited, feature_receipt = restrict_pair(lanes, registered, len(keys), case["target_source_index"],
                                                       changed_modes, dataset == "MELD")
        if dataset == "MELD" and "audio" in changed_modes and len(feature_receipt["audio"]["changed_rows"]) < 2:
            raise ValueError("MELD audible edit did not demonstrate a contextual update to any peer")
        scored = eligibility(changed_modes, items[pos]["label_mask"].numpy(), clean, edited)
        if not scored[case["target_source_index"]]:
            raise ValueError("The registered target row is outside its fixed paired evaluation cohort")
        bundles[condition] = (clean, edited, scored, feature_receipt, sha256(path))
    return group, items, pos, keys, raw_errors, paths, bundles, blocked


def experiment(stage, dataset, device, gpu, visual_fixture=None):
    report_path = stage / f"{dataset}_acceptance.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    protocol = read_json(PROTOCOL)
    frozen = stage / "frozen_source_assets.json"
    assets = read_json(frozen)
    published = REPO / "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
    if assets != read_json(published):
        raise ValueError("The rerun source audit does not match the frozen roster")
    group, items, pos, keys, raw_errors, worker_paths, bundles, blocked = prepare_cases(
        stage, assets, protocol, dataset, visual_fixture)
    coefficients = protocol["absolute_tolerance"]
    historical_item = items[pos]
    all_checks = {}
    model_count = 0
    for model_name in ("m3net", "cmerc"):
        for seed in protocol["seeds"]:
            network, adapter, config, old_archive, source = load_frozen(group, model_name, seed, device)
            clean_bundle = next(iter(bundles.values()))[0]
            raw_clean = inject(historical_item, clean_bundle)
            logits, clean_logs = replay_dialogue(network, adapter, config, device, items, pos, raw_clean)
            original = archived_logits(old_archive, keys)
            log_error = max_error(clean_logs, original)
            prob_error = max_error(np.exp(clean_logs.astype(np.float64)), np.exp(original.astype(np.float64)))
            class_equal = np.array_equal(clean_logs.argmax(axis=1), original.argmax(axis=1))
            if log_error > coefficients["log_probabilities"] or prob_error > coefficients["probabilities"] or not class_equal:
                raise ValueError(f"{dataset}/{model_name}/{seed}: frozen baseline divergence "
                                 f"log={log_error:.9g}, prob={prob_error:.9g}, class_equal={class_equal}")
            all_checks[f"{model_name}/{seed}"] = {"checkpoint_sha256": source["checkpoint_sha256"],
                "archived_prediction_sha256": source["validation_predictions_sha256"],
                "selected_epoch": source["selected_epoch"], "max_clean_log_probability_error": log_error,
                "max_clean_probability_error": prob_error, "class_ids_equal": bool(class_equal), "conditions": {}}
            for condition, entry in bundles.items():
                clean, edited, eligible, features, manifest_sha = entry
                changed = inject(historical_item, edited)
                edit_logits, edit_logs = replay_dialogue(network, adapter, config, device, items, pos, changed)
                path = stage / "predictions" / dataset / model_name / str(seed) / f"{condition}.npz"
                digest = save_pair(path, keys, historical_item, clean, edited, logits, clean_logs, edit_logits, edit_logs,
                                   eligible, source, manifest_sha, features)
                all_checks[f"{model_name}/{seed}"]["conditions"][condition] = {
                    "paired_rows": int(eligible.sum()), "evaluation_mask_sha256": digest_arrays(eligible),
                    "predictions_sha256": digest, "maximum_probability_change": max_error(
                        np.exp(clean_logs.astype(np.float64)), np.exp(edit_logs.astype(np.float64)))}
            print(dataset, model_name, seed, "matched frozen Clean", f"log={log_error:.3g}", f"p={prob_error:.3g}", flush=True)
            model_count += 1
            del network
            torch.cuda.empty_cache()
    report = {"dataset": dataset, "role": "validation", "model_forwards_only": True, "protocol_sha256": sha256(PROTOCOL),
              "visual_fixture": visual_fixture,
              "visual_positive_control_sha256": sha256(ROOT / "visual_positive_control.json") if visual_fixture else None,
              "source_assets_sha256": sha256(frozen), "dialogue_id": protocol["cases"][dataset]["dialogue_id"],
              "target_source_index": protocol["cases"][dataset]["target_source_index"], "utterances": len(keys),
              "original_batch_size": config["batch_size"], "archived_batch_index": pos // config["batch_size"],
              "raw_feature_maximum_errors": raw_errors, "model_checkpoints": model_count,
              "worker_output_hashes": {name: sha256(path) for name, path in worker_paths.items()},
              "conditions": {condition: {"paired_rows": int(entry[2].sum()), "feature_fingerprints": entry[3],
                                          "input_manifest_sha256": entry[4]} for condition, entry in bundles.items()},
              "blocked_conditions": blocked, "models": all_checks}
    write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("IEMOCAP", "MELD"), required=True)
    parser.add_argument("--stage", type=Path, default=ROOT / "local")
    parser.add_argument("--visual-fixture", choices=("visual_brightness",))
    parser.add_argument("--host-gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    target, gpu = checked_device(args.host_gpu, args.gpu_uuid)
    experiment(args.stage.resolve(), args.dataset, target, gpu, args.visual_fixture)


if __name__ == "__main__":
    main()
