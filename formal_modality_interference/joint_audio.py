"""Replay frozen MELD whole-dialogue BiGRU for exact joint Pitch +1 components."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from audio_pilot.assets import AUDIO_CLEAN_TOLERANCE, row_key, signed_audio_snapshot
from audio_pilot.features import FrozenValidationLane, digest_array, exact, take
from extractor_reconstruction_v2.full_generation.store import sha256
from formal_modality_interference.audio import (
    LOCAL, atomic_array, atomic_json, max_delta, replace_descriptor, verified_wav,
)
from formal_modality_interference.infer import PROTOCOL, gate
from text_adjective_masking_pilot.assets import open_validation


def replay(staged, keys):
    """Bind every persisted waveform and peer descriptor to a new actual BiGRU forward."""
    feature_index = staged / "MELD_audio.json"
    registered = json.loads(feature_index.read_text())
    values_path = staged / "MELD_audio.npy"
    if (registered["dataset"], registered["role"], registered["modality"]) != ("MELD", "validation", "audio"):
        raise ValueError("Joint replay requires signed MELD Validation single-audio features")
    if registered["features_sha256"] != sha256(values_path):
        raise ValueError("Single-audio feature archive changed")
    signed = {(tuple(str(value) for value in x["key"])): x for x in registered["records"]
              if x["condition"] == "pitch_p1" and x["valid"]}
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= signed.keys():
        raise ValueError("Joint selected keys must be distinct, nonempty, and admitted Pitch +1 targets")

    private = staged / "MELD_audio_private"
    descriptor_path = private / "audio_descriptors.npz"
    expected_raw_archive = registered["receipt"]["private_descriptor_receipt"]["archive_sha256"]
    if sha256(descriptor_path) != expected_raw_archive:
        raise ValueError("Original and edited ComParE descriptors changed")

    groups, _ = open_validation()
    data = groups["MELD"]
    rows = data["canonical_rows"]
    ref_sha, _, _, _, downstream_valid = signed_audio_snapshot("MELD", data)
    if ref_sha != registered["receipt"]["frozen_clean_features_sha256"]:
        raise ValueError("Clean audio feature register changed")
    contexts = defaultdict(list)
    for i, row in enumerate(rows):
        contexts[str(row["dialogue_id"])].append(i)

    lane = FrozenValidationLane("MELD", 1)
    if lane.proof != registered["receipt"]["frozen_audio_recipe"]:
        raise ValueError("Joint audio attempted a different frozen recipe")
    blocks, receipt = [], []
    single_values = np.load(values_path, allow_pickle=False, mmap_mode="r")
    with np.load(descriptor_path, allow_pickle=False) as archive:
        clean, changed = tuple(tuple(archive[f"{mode}_{field}"] for field in ("v", "m", "r"))
                               for mode in ("clean", "edited"))
    start = 0
    for key in keys:
        record = signed[key]
        proof = record["audio_proof"]
        indices = contexts[key[0]]
        context = [rows[i] for i in indices]
        context_keys = [list(row_key(row)) for row in context]
        position = [tuple(str(x) for x in k) for k in context_keys].index(key)
        clean_raw = take(clean, indices)
        n = proof["descriptor_archive_index"]
        # The same PCM used by the single arm is a declared operand of TA, AV and TAV.
        qc = record["waveform_qc"]
        verified_wav(private / "media" / record["edited_wav_file"], record["edited_sha256"],
                     record["edited_pcm_sha256"], qc["sample_count"])
        edited_raw, peers = replace_descriptor(clean_raw, position, tuple(x[n] for x in changed))
        if (context_keys != record["feature_keys"] or digest_array(clean_raw[0]) != proof["clean_raw_context_sha256"]
                or digest_array(edited_raw[0]) != proof["edited_raw_context_sha256"]
                or digest_array(edited_raw[0][position]) != proof["raw_target_descriptor_sha256"]
                or exact(clean_raw, edited_raw)):
            raise ValueError("Joint context does not match the signed waveform, keys and descriptor")
        edited = lane.encode(edited_raw, context)
        if not exact(edited[1:], clean_raw[1:]):
            raise ValueError("Joint BiGRU changed the frozen modality mask or missing reason")
        observed = np.asarray([downstream_valid[row_key(row)] for row in context], dtype=np.bool_)
        masked = np.where(observed[:, None], edited[0], np.float32(0))
        registered_single = single_values[record["start"]:record["stop"]]
        error = max_delta(masked, registered_single)
        if error > AUDIO_CLEAN_TOLERANCE:
            raise ValueError("True joint-stage audio replay diverges from the single component")
        end = start + len(context)
        receipt.append({
            "key": record["key"], "condition": "pitch_p1", "start": start, "stop": end,
            "valid": True, "reason": "", "clean_sha256": record["clean_sha256"],
            "edited_sha256": record["edited_sha256"], "feature_keys": context_keys,
            "feature_sha256": digest_array(masked), "clean_feature_sha256": record["clean_feature_sha256"],
            "edited_pcm_sha256": record["edited_pcm_sha256"], "human_review_status": record["human_review_status"],
            "audio_proof": {
                **proof, "joint_stage_bigru_forward_verified": True,
                "joint_stage_max_abs_error_vs_signed_single": error,
                "joint_stage_context_steps": lane.proof["fixed_context_steps"],
                "peer_raw_descriptors_reused": len(peers),
            },
        })
        blocks.append(masked)
        start = end
    return np.concatenate(blocks), receipt, {
        "single_audio_index_sha256": sha256(feature_index),
        "descriptor_archive_sha256": expected_raw_archive, "frozen_audio_recipe": lane.proof,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    parser.add_argument("--keys", type=Path, help="Private anchor plan, defaults to MELD_plan.json")
    parser.add_argument("--phase", required=True, choices=("smoke", "full"))
    args = parser.parse_args()
    stage = args.stage.resolve()
    plan = (args.keys or stage / "MELD_plan.json").resolve()
    if not stage.is_relative_to(LOCAL) or not plan.is_relative_to(stage):
        parser.error("Use a private stage and a key list staged within it")
    approved = json.loads(plan.read_text())
    if ((approved["dataset"], approved["role"]) != ("MELD", "validation")
            or approved["protocol_sha256"] != sha256(PROTOCOL)
            or approved["source_index_sha256"]["audio"] != sha256(stage / "MELD_audio.json")):
        raise ValueError("Audio replay plan does not bind the current Validation protocol and original index")
    phase_keys = "smoke_keys" if args.phase == "smoke" else "common_keys"
    keys = [tuple(str(x) for x in row) for row in approved[phase_keys]]
    gate(stage, "smoke" if args.phase == "smoke" else "joint")
    if args.phase == "smoke" and len(keys) > 10:
        parser.error("The joint smoke plan may include at most ten distinct targets")
    stem = stage / f"MELD_audio_joint_{args.phase}"
    index = stem.with_suffix(".json")
    if index.exists():
        raise FileExistsError("Preserve the signed joint-stage audio record")
    values, records, inputs = replay(stage, keys)
    archive = stem.with_suffix(".npy")
    atomic_array(archive, values)
    atomic_json(index, {"dataset": "MELD", "role": "validation", "phase": args.phase,
                        "modality": "audio", "records": records,
                        "features_sha256": sha256(archive), "keys_sha256": sha256(plan),
                        "receipt": {
                            "joint_stage_full_dialogue_replays": len(records),
                            "joint_stage_max_abs_error_vs_signed_single": max(
                                row["audio_proof"]["joint_stage_max_abs_error_vs_signed_single"] for row in records),
                            **inputs,
                        }})
    print(f"MELD joint audio {args.phase}: {len(records)} distinct complete-dialogue BiGRU forwards", flush=True)


if __name__ == "__main__":
    main()
