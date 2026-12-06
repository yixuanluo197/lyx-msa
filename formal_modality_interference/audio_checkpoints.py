"""Checkpoint independent frozen MELD dialogue blocks without regenerating waveforms."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from audio_pilot import signal
from audio_pilot.assets import AUDIO_CLEAN_TOLERANCE, row_key, signed_audio_snapshot
from audio_pilot.features import FrozenValidationLane, digest_array, exact, take
from extractor_reconstruction_v2.full_generation.store import sha256
from formal_modality_interference.audio import (
    BASE, CONDITIONS, LOCAL, atomic_array, atomic_json, clean_block_reason, encoded_stage,
    max_delta, review_sheet, skeleton, verified_wav,
)
from text_adjective_masking_pilot.assets import open_validation


def prepared(stage):
    """Verify the existing physical-input/key/ComParE binding before using cached descriptors."""
    workspace = stage / "MELD_audio_private"
    groups, provenance = open_validation()
    data = groups["MELD"]
    rows = data["canonical_rows"]
    ref_sha, reference, valid, reasons, downstream_valid = signed_audio_snapshot("MELD", data)
    runtime = signal.runtime_info()
    registered = json.loads((workspace / "audio_work_binding.json").read_text())
    if (registered["base_commit"], registered["runtime"], registered["conditions"]) != (
            BASE, runtime, list(CONDITIONS)):
        raise ValueError("Partition must use the original waveform job and frozen runtime")
    cases = []
    for index, row in enumerate(rows):
        reason = clean_block_reason(row, downstream_valid)
        if reason:
            cases.append({"index": index, "clean_reason": reason, "variants": []})
            continue
        record = json.loads((workspace / "media" / f"{index:04d}.json").read_text())
        if record["index"] != index or record["source_audio_sha256"] != row["audio_sha256"]:
            raise ValueError("Cached waveform identity differs from signed Validation")
        cases.append(record)
    accepted = [(r, edit) for r in cases if not r["clean_reason"] for edit in r["variants"] if edit["qc"]["valid"]]
    plan = [f"{r['index']}/{e['condition']}/{e['wav_sha256']}" for r, e in accepted]
    archive = workspace / "audio_descriptors.npz"
    receipt = {"archive_sha256": sha256(archive), "plan_sha256": digest_array(np.asarray(plan))}
    if json.loads((workspace / "audio_descriptors.json").read_text()) != receipt:
        raise ValueError("Frozen original and edited descriptor archive differs")
    blocks = defaultdict(list)
    for j, (case, _) in enumerate(accepted):
        blocks[str(rows[case["index"]]["dialogue_id"])].append(j)
    work = [list(blocks)[i:i + 4] for i in range(0, len(blocks), 4)]
    work.sort(key=lambda dialogues: (-sum(len(blocks[d]) for d in dialogues), tuple(dialogues)))
    binding = {
        "base_commit": BASE, "descriptors": receipt,
        "driver_sha256": sha256(Path(__file__)),
        "original_audio_driver_sha256": registered["producer_sha256"],
        "canonical_split_sha256": provenance["canonical_split_sha256"],
        "frozen_clean_features_sha256": ref_sha,
    }
    return workspace, rows, cases, (reference, valid, reasons), downstream_valid, accepted, work, blocks, binding, runtime


def replay_partition(stage, worker, workers):
    workspace, rows, cases, expected, observed, accepted, work, blocks, binding, _ = prepared(stage)
    out = workspace / "blocks"
    out.mkdir(mode=0o700, exist_ok=True)
    lane = FrozenValidationLane("MELD", 1)
    with np.load(workspace / "audio_descriptors.npz", allow_pickle=False) as raw:
        clean, other = tuple(tuple(raw[f"{mode}_{f}"] for f in ("v", "m", "r"))
                             for mode in ("clean", "edited"))
    baseline = lane.encode(clean, rows)
    error = max_delta(baseline[0], expected[0])
    if not exact(baseline[1:], expected[1:]) or error > AUDIO_CLEAN_TOLERANCE:
        raise ValueError("Partition startup clean replay differs")
    _, indexed = skeleton(rows, cases)
    for i in range(worker, len(work), workers):
        selected = work[i]
        stem = out / f"block_{i:03d}"
        index, archive = stem.with_suffix(".json"), stem.with_suffix(".npy")
        if index.exists():
            value = json.loads(index.read_text())
            if (value["binding"], value["dialogues"], value["features_sha256"]) != (
                    binding, selected, sha256(archive)):
                raise ValueError("Existing checkpoint changed")
            continue
        desc = [j for d in selected for j in blocks[d]]
        current = [accepted[j] for j in desc]
        features, qc = encoded_stage(rows, lane, workspace, clean, baseline, take(other, desc),
                                     current, expected, observed, indexed)
        by_keys = [indexed[r["index"], e["condition"]] for r, e in current]
        for row in by_keys:
            if row["valid"]:
                proof = row["audio_proof"]
                proof["descriptor_archive_index"] = desc[proof["descriptor_archive_index"]]
        atomic_array(archive, features)
        atomic_json(index, {"binding": binding, "dialogues": selected, "record_rows": by_keys,
                            "features_sha256": sha256(archive), "clean_error_max_abs": error,
                            "frozen_audio_recipe": lane.proof, "encoder_qc": qc})
        print(f"MELD worker {worker}/{workers}: checkpoint {i}, {len(selected)} dialogues, "
              f"{sum(row['valid'] for row in by_keys)} encoded waveforms", flush=True)


def merge_partitions(stage):
    workspace, rows, cases, _, observed, accepted, work, _, binding, runtime = prepared(stage)
    out = workspace / "blocks"
    target = stage / "MELD_audio.json"
    if target.exists():
        raise FileExistsError("A final MELD editor index already exists")
    records, indexed = skeleton(rows, cases)
    keyed = {(tuple(record["key"]), cond): (index, cond)
             for (index, cond), record in indexed.items()}
    raw_ids = {(tuple(row_key(rows[c["index"]])), e["condition"]) for c, e in accepted}
    checked = set()
    pointer, error = 0, 0.
    unbatched = defaultdict(float)
    features, counts, recipes = [], Counter(), []
    for i, group in enumerate(work):
        stem = out / f"block_{i:03d}"
        index, archive = stem.with_suffix(".json"), stem.with_suffix(".npy")
        obj = json.loads(index.read_text())
        if (obj["binding"], obj["dialogues"], obj["features_sha256"]) != (binding, group, sha256(archive)):
            raise ValueError("Cannot merge an unbound audio checkpoint")
        data = np.load(archive, allow_pickle=False)
        for record in obj["record_rows"]:
            key = (tuple(record["key"]), record["condition"])
            row = indexed[keyed[key]]
            if key not in raw_ids or key in checked or any(record[name] != row[name] for name in
                                                           ("clean_sha256", "edited_sha256", "edited_pcm_sha256")):
                raise ValueError("Edited waveform condition duplicated or changed on merge")
            checked.add(key)
            if record["valid"]:
                selected = data[record["start"]:record["stop"]]
                if (len(selected) != len(record["feature_keys"]) or not len(selected)
                        or digest_array(selected) != record["feature_sha256"] or not np.isfinite(selected).all()):
                    raise ValueError("Context checkpoint slice differs")
                record["start"], record["stop"] = pointer, pointer + len(selected)
                features.append(selected)
                pointer += len(selected)
            elif not record["reason"]:
                raise ValueError("Missing contextual rejection evidence")
            row.update(record)
        qc = obj["encoder_qc"]
        if not qc["repeat_encoder_bitwise_equal"]:
            raise ValueError("Audio worker repeat mismatch")
        for field in ("joint_plus1_replays", "peer_context_pairs_above_1e_6", "versions_with_changed_peer_context"):
            counts[field] += qc.get(field, 0)
        for kind, delta in qc["independent_unbatched_replays_max_abs_error"].items():
            unbatched[kind] = max(unbatched[kind], delta)
        error = max(error, obj["clean_error_max_abs"])
        recipes.append(obj["frozen_audio_recipe"])
    if raw_ids != checked or any(x != recipes[0] for x in recipes):
        raise ValueError("One waveform was not processed or frozen recipes differ")
    repeated = {}
    for case, edit in accepted:
        condition = edit["condition"]
        if condition in repeated:
            continue
        pcm = verified_wav(workspace / "media" / case["clean_file"], case["clean_wav_sha256"],
                           case["clean_qc"]["pcm_sha256"], case["clean_qc"]["sample_count"])
        edited = verified_wav(workspace / "media" / edit["wav_file"], edit["wav_sha256"],
                              edit["qc"]["pcm_sha256"], len(pcm))
        replay, qc = signal.perturb(pcm, next(v for v in signal.VARIANTS if v["id"] == condition),
                                    edit["praat_seed"], case["clean_qc"])
        if not qc["valid"] or not np.array_equal(replay, edited):
            raise ValueError("Frozen waveform spot replay changed")
        repeated[condition] = True
    fixed = {}
    for condition in CONDITIONS:
        parts = [r for r in records if r["condition"] == condition]
        fixed[condition] = {
            "eligible_before_signal_qc": sum(not clean_block_reason(r, observed) for r in rows),
            "eligible_after_clean_qc": sum(not c["clean_reason"] for c in cases),
            "admitted": sum(p["valid"] for p in parts),
            "rejections": dict(Counter(p["reason"] for p in parts if not p["valid"])),
        }
    output = stage / "MELD_audio.npy"
    review = workspace / "MELD_audio_human_review.csv"
    review_sheet(review, records, rows, "MELD")
    atomic_array(output, np.concatenate(features))
    proof = {
        "frozen_audio_recipe": recipes[0], "frozen_clean_features_sha256": binding["frozen_clean_features_sha256"],
        "canonical_split_sha256": binding["canonical_split_sha256"], "validation_only": True,
        "full_canonical_rows": len(rows), "clean_error_max_abs": error,
        "clean_feature_tolerance": AUDIO_CLEAN_TOLERANCE, "clean_canonical_pcm_and_descriptors_verified": True,
        "repeated_waveform_pcm_equal_per_condition": repeated, "render_runtime": runtime,
        "private_descriptor_receipt": binding["descriptors"], "private_human_review_csv_sha256": sha256(review),
        "fixed_conditions": fixed, **counts, "repeat_encoder_bitwise_equal": True,
        "independent_unbatched_replays_max_abs_error": dict(unbatched), "dialogue_checkpoints": len(work),
        "dialogue_checkpoint_sha256": {p.name: sha256(p) for p in sorted(out.glob("block_*.json"))},
    }
    atomic_json(target, {"dataset": "MELD", "role": "validation", "modality": "audio",
                         "records": records, "features_sha256": sha256(output), "receipt": proof})
    print(f"MELD audio complete from {len(work)} whole-dialogue checkpoints: {pointer} context rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if not stage.is_relative_to(LOCAL) or not 1 <= args.workers <= 6:
        parser.error("Use a private local stage and a bounded worker partition")
    if args.worker is None:
        merge_partitions(stage)
    elif 0 <= args.worker < args.workers:
        replay_partition(stage, args.worker, args.workers)
    else:
        parser.error("Worker index is outside the partition")


if __name__ == "__main__":
    main()
