"""Verify model, raw input and output contracts and publish sanitized evidence."""
import argparse
from pathlib import Path

import numpy as np

from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json

from .manifest import MODALITIES, validate_manifest
from .pipeline import PROTOCOL, ROOT, digest_arrays


PUBLIC = REPO / "reports/paired_inference_acceptance"


def verify_dataset(stage, dataset, report, source, protocol):
    n = protocol["cases"][dataset]["rows"]
    width = 6 if dataset == "IEMOCAP" else 7
    reference = None
    verified = 0
    current, blocked = report["conditions"], report.get("blocked_conditions", {})
    if (set(current) | set(blocked) != set(protocol["conditions"]) or set(current) & set(blocked)
            or report["utterances"] != n):
        raise ValueError("Incomplete condition roster")
    for name in protocol["conditions"]:
        path = stage / "manifests" / dataset / f"{name}.json"
        validate_manifest(read_json(path), read_json(path.parent / "local_data_roots.json"))
        if sha256(path) != (current.get(name) or blocked[name])["input_manifest_sha256"]:
            raise ValueError("The raw input manifest changed")
    roster = {f"{model}/{seed}" for model in ("m3net", "cmerc") for seed in protocol["seeds"]}
    if set(report["models"]) != roster:
        raise ValueError("The Validation smoke requires all five frozen seeds for both models")
    for key, run in report["models"].items():
        model, seed = key.split("/")
        if run["checkpoint_sha256"] != source["seeds"][seed][model]["checkpoint_sha256"] or not run["class_ids_equal"]:
            raise ValueError("The predicted classes or selected historical checkpoint drifted")
        folder = stage / "predictions" / dataset / model / seed
        if {p.stem for p in folder.glob("*.npz")} != set(current):
            raise ValueError("A blocked pair reached inference or a required output is missing")
        for name, meta in current.items():
            record = run["conditions"][name]
            path = folder / f"{name}.npz"
            if sha256(path) != record["predictions_sha256"]:
                raise ValueError("The prediction archives changed after the paired infer pass")
            with np.load(path, allow_pickle=False) as arrays:
                repeated = tuple(arrays[k] for k in ("dialogue_id", "utterance_id", "source_utterance_index",
                                                      "speakers", "times", "labels", "label_mask"))
                if reference is None:
                    reference = repeated
                if not all(np.array_equal(a, b, equal_nan=(a.dtype.kind in "fc")) for a, b in
                           zip(repeated, reference, strict=True)):
                    raise ValueError("Row identity, time, speaker or target changed")
                mask = arrays["evaluation_mask"]
                expected = arrays["label_mask"].copy()
                for mode in MODALITIES:
                    left, right = (arrays[f"{arm}_{mode}_valid"] for arm in ("clean", "corrupted"))
                    if not np.array_equal(left, right):
                        raise ValueError("Mask divergence between admitted pairs")
                    if mode in protocol["conditions"][name]:
                        expected &= left & right
                    elif arrays[f"clean_{mode}_features_sha256"] != arrays[f"corrupted_{mode}_features_sha256"]:
                        raise ValueError("An untargeted feature digest changed")
                if (not np.array_equal(mask, expected) or int(mask.sum()) != meta["paired_rows"]
                        or digest_arrays(mask) != record["evaluation_mask_sha256"]):
                    raise ValueError("Paired scoring mask differs from common availability")
                for arm in ("clean", "corrupted"):
                    logits, probs = arrays[f"{arm}_logits"], arrays[f"{arm}_probabilities"]
                    if (logits.shape != (n, width) or probs.shape != (n, width)
                            or not np.isfinite(logits).all() or not np.isfinite(probs).all()
                            or not np.allclose(probs.sum(axis=-1), 1, rtol=0, atol=2e-6)
                            or not np.array_equal(probs.argmax(axis=1), arrays[f"{arm}_prediction"])
                            or not np.array_equal(probs.max(axis=1), arrays[f"{arm}_confidence"])):
                        raise ValueError("Probabilities and classifications failed structural checking")
            verified += 1
    maxima = {field: max(row[field] for row in report["models"].values())
              for field in ("max_clean_log_probability_error", "max_clean_probability_error")}
    return {**report, "maximum_replay_error": maxima, "verified_prediction_pairs": verified}


def raw_proofs(stage):
    def av(*args):
        return read_json(stage.joinpath("av", *args))

    audio = av("MELD", "audio.json")
    iemocap = av("IEMOCAP", "visual_container_qc.json")
    primary = av("MELD", "visual.json")
    mux = av("MELD", "visual_container_qc.json")
    control = av("MELD", "visual_brightness", "visual.json")
    qc = av("MELD", "visual_matcher_rejection_qc.json")
    clean, = [t for t in qc["clean"]["speaker_track_evidence"] if t["decision"] == "ACCEPTED"]
    edited, = [t for t in qc["brightness"]["speaker_track_evidence"] if t["decision"] == "INSUFFICIENT_AUDIOVISUAL_SYNC"]
    if (not iemocap["decoded_audio_equal"] or mux["decoded_audio_equal"] or not control["media_qc"]["decoded_audio_equal"]
            or primary["target_valid_on_both_sides"] or control["target_valid_on_both_sides"]
            or audio["raw_indices_reextracted_for_corrupted"] != [4] or audio["raw_untouched_reused"] != 10
            or audio["context_rows_encoded"] != 11 or audio["fixed_context_steps"] != 33):
        raise ValueError("The frozen A/V QC evidence does not match these two Validation dialogues")
    compact = {mode: {"valid_clean": data["original_valid"], "valid_corrupted": data["corrupted_valid"],
                      "clean_input_sha256": data["clean_source_sha256"], "corrupted_input_sha256": data["corrupted_source_sha256"]}
               for mode, data in (("blur", primary), ("brightness", control))}
    return {"IEMOCAP_video_audio_unchanged": True, "MELD_visual": {
                **compact, "blur_preserves_decoded_pcm": False,
                "blur_decoded_pcm_bytes": [mux[arm]["decoded_pcm_bytes"] for arm in ("original", "edited")],
                "brightness_preserves_decoded_pcm": True, "clean_av_sync": clean["av_sync"],
                "edited_av_sync": edited["av_sync"], "edited_sync_decision": edited["decision"]},
            "MELD_audio": {key: audio[key] for key in ("raw_indices_reextracted_for_corrupted", "raw_untouched_reused",
                           "context_rows_encoded", "non_target_rows_with_changed_output", "fixed_context_steps",
                           "selector_sha256", "scaler_sha256", "encoder_sha256")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=ROOT / "local")
    parser.add_argument("--origin-main", required=True)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if len(args.origin_main) != 40 or any(c not in "0123456789abcdef" for c in args.origin_main):
        raise ValueError("Expected the complete GitHub main hash observed before branching")
    protocol = read_json(PROTOCOL)
    audit = stage / "frozen_source_assets.json"
    sources = read_json(audit)
    original = REPO / "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
    if sources != read_json(original) or sources["seeds"] != protocol["seeds"]:
        raise ValueError("The frozen source audit does not match the pinned checkpoint roster")
    cases = {name: verify_dataset(stage, name, read_json(stage / f"{name}_acceptance.json"),
                                   sources["datasets"][record["group"]], protocol)
             for name, record in protocol["cases"].items()}
    total = sum(row["verified_prediction_pairs"] for row in cases.values())
    if total != 60 or set(cases["MELD"]["blocked_conditions"]) != {"V", "TAV"}:
        raise ValueError("Expected 60 admitted pairs and the explicit MELD visual rejection records")
    result = {"schema": "lyx_paired_acceptance_v1", "status": "FAIL", "origin_main_at_start": args.origin_main,
              "training_runs": 0, "new_test_forwards": 0, "corrupted_test_runs": 0, "validation_dialogues": 2,
              "verified_prediction_pairs": total, "protocol_sha256": sha256(PROTOCOL),
              "frozen_model_source_audit_sha256": sha256(audit),
              "existing_test_source_index_sha256": sha256(REPO / "reports/baseline_metrics_tables/SOURCE_HASHES.json"),
              "cases": cases, "raw_qc": raw_proofs(stage)}
    write_json(PUBLIC / "ACCEPTANCE_EVIDENCE.json", result)
    print("Verified 60 paired outputs. MELD V and TAV are blocked and full acceptance is FAIL.")


if __name__ == "__main__":
    main()
