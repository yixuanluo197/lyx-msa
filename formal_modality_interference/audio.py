"""Render and verify frozen full-Validation Pitch and Timbre responses."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess

import numpy as np

from audio_pilot import signal
from audio_pilot.assets import (
    AUDIO_CLEAN_TOLERANCE, DATASETS, SAMPLE_SEED, row_key, seed_for,
    signed_audio_snapshot, validate_clean,
)
from audio_pilot.features import FrozenValidationLane, digest_array, exact, take
from extractor_reconstruction_v2.full_generation.store import REPO, sha256
from paired_inference.audio import image_or_audio_overrides
from text_adjective_masking_pilot.assets import open_validation

BASE = "21e3c0b64a64ab41855c3c74bc40b56a16e04b02"
LOCAL = Path(__file__).resolve().parent / "local"
TECHNICAL_STATUS = "PENDING_HUMAN_REVIEW"
SPECS = tuple(v for v in signal.VARIANTS if v["kind"] == "timbre" or
              (v["kind"] == "pitch" and abs(v["parameter"]) in (1, 2)))
CONDITIONS = tuple(v["id"] for v in SPECS)
BLOCK_SIZE = 32


def atomic_json(path, content):
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    temp.replace(path)


def atomic_array(path, values):
    temp = path.with_name(path.name + ".partial")
    with temp.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    temp.replace(path)


def atomic_npz(path, **arrays):
    temp = path.with_name(path.name + ".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def atomic_wave(path, pcm):
    temp = path.with_name(path.name + ".partial")
    temp.unlink(missing_ok=True)
    signal.write_wav(temp, pcm)
    temp.replace(path)


def verified_wav(path, checksum, pcm_checksum, samples):
    pcm = signal.read_wav_pcm(path)
    if sha256(path) != checksum or len(pcm) != samples or digest_array(
            np.frombuffer(signal.pcm_bytes(pcm), dtype="<i2")) != pcm_checksum:
        raise ValueError("A persisted WAV differs from the render receipt")
    return pcm


def synthesize_one(entry, workspace, ffmpeg):
    """Render every fixed condition once for one source with deterministic Praat state."""
    index, row, blocked = entry
    stem = f"{index:04d}"
    media = workspace / "media"
    if blocked:
        return {"index": index, "clean_reason": blocked, "variants": []}
    receipt = media / f"{stem}.json"
    if receipt.is_file():
        value = json.loads(receipt.read_text())
        if value["index"] != index or value["source_audio_sha256"] != row["audio_sha256"]:
            raise ValueError("Staged waveform has different signed identity")
        if not value["clean_reason"]:
            clean_qc = value["clean_qc"]
            verified_wav(media / value["clean_file"], value["clean_wav_sha256"],
                         clean_qc["pcm_sha256"], clean_qc["sample_count"])
            for edit in value["variants"]:
                if edit["qc"]["valid"]:
                    verified_wav(media / edit["wav_file"], edit["wav_sha256"],
                                 edit["qc"]["pcm_sha256"], clean_qc["sample_count"])
        return value

    pcm, clean_qc = validate_clean(row, ffmpeg, signal)
    value = {"index": index, "clean_reason": clean_qc["reason"] or "", "clean_qc": clean_qc,
             "source_audio_sha256": row["audio_sha256"], "variants": []}
    if not clean_qc["valid"]:
        atomic_json(receipt, value)
        return value

    base = media / f"{stem}_clean.wav"
    atomic_wave(base, pcm)
    value["clean_file"], value["clean_wav_sha256"] = base.name, sha256(base)
    clean_replay = verified_wav(base, value["clean_wav_sha256"], clean_qc["pcm_sha256"], len(pcm))
    if not np.array_equal(pcm, clean_replay):
        raise ValueError("Canonical clean WAV failed PCM parity on serialization")
    # An immutable dialogue/utterance identity makes the same synthesized input available to all model Seeds.
    waveform_seed = seed_for(SAMPLE_SEED, row["dataset"], *row_key(row), "praat_psola")
    for spec in SPECS:
        condition = spec["id"]
        edited, qc = signal.perturb(pcm, spec, waveform_seed, clean_qc)
        variant = {"condition": condition, "qc": qc, "praat_seed": waveform_seed}
        if qc["valid"]:
            output = media / f"{stem}_{condition}.wav"
            atomic_wave(output, edited)
            digest = sha256(output)
            if (qc["pcm_sha256"] == clean_qc["pcm_sha256"] or qc["overload_samples"]
                    or not np.array_equal(edited, verified_wav(output, digest, qc["pcm_sha256"], len(pcm)))):
                raise ValueError("An admitted waveform failed SHA, duration or PCM checks")
            variant.update(wav_file=output.name, wav_sha256=digest)
        value["variants"].append(variant)
    atomic_json(receipt, value)
    return value


def clean_block_reason(row, downstream_valid):
    if row["label"] is None:
        return "unknown_label"
    if not row["audio_path"]:
        return "missing_signed_original_audio"
    if not downstream_valid[row_key(row)]:
        return "frozen_downstream_audio_invalid"
    return ""


def waveform_stage(rows, downstream_valid, lane, workspace, workers, runtime):
    (workspace / "media").mkdir(mode=0o700, exist_ok=True)
    binding = {
        "base_commit": BASE, "producer_sha256": sha256(Path(__file__)), "conditions": list(CONDITIONS),
        "validation_sha256": digest_array(np.asarray([r["audio_sha256"] or "" for r in rows])),
        "runtime": runtime, "physical_seed_algorithm": "sha256(20261203,dataset,dialogue,utterance,source_index,praat_psola)",
    }
    manifest = workspace / "audio_work_binding.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != binding:
            raise ValueError("Use a new private audio workspace after changing source, code or runtime")
    else:
        atomic_json(manifest, binding)
    job = partial(synthesize_one, workspace=workspace, ffmpeg=lane.ffmpeg)
    cases = []
    entries = [(i, r, clean_block_reason(r, downstream_valid)) for i, r in enumerate(rows)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for count, value in enumerate(pool.map(job, entries, chunksize=1), 1):
            cases.append(value)
            if count % 100 == 0 or count == len(rows):
                print(f"{lane.dataset}: waveform QC {count}/{len(rows)}", flush=True)

    repeated = {}
    for case in cases:
        for edit in case["variants"]:
            if not edit["qc"]["valid"] or edit["condition"] in repeated:
                continue
            spec = next(v for v in SPECS if v["id"] == edit["condition"])
            pcm = signal.read_wav_pcm(workspace / "media" / case["clean_file"])
            replay, qc = signal.perturb(pcm, spec, edit["praat_seed"], case["clean_qc"])
            persisted = signal.read_wav_pcm(workspace / "media" / edit["wav_file"])
            if not qc["valid"] or not np.array_equal(replay, persisted):
                raise ValueError("Frozen waveform spot replay changed")
            repeated[edit["condition"]] = True
    return cases, repeated


def descriptor_stage(rows, cases, lane, workspace, expected):
    """Replay original descriptors plus only the target of each accepted waveform edit."""
    full = workspace / "audio_descriptors.npz"
    bound = workspace / "audio_descriptors.json"
    selected = [c for c in cases if not c["clean_reason"]]
    accepted = [(c, edit) for c in selected for edit in c["variants"] if edit["qc"]["valid"]]
    plan = [f"{c['index']}/{e['condition']}/{e['wav_sha256']}" for c, e in accepted]
    plan_id = digest_array(np.asarray(plan))
    if full.is_file() and bound.is_file():
        receipt = json.loads(bound.read_text())
        if receipt != {"plan_sha256": plan_id, "archive_sha256": sha256(full)}:
            raise ValueError("Staged descriptor cache is not bound to the accepted inputs")
        with np.load(full, allow_pickle=False) as archive:
            clean_raw, changed = tuple(tuple(archive[f"{mode}_{field}"] for field in ("v", "m", "r"))
                                       for mode in ("clean", "edited"))
    else:
        clean_raw = lane.describe(rows)
        canonical_clean = [
            image_or_audio_overrides([rows[c["index"]]], {0: (
                workspace / "media" / c["clean_file"], c["clean_wav_sha256"])}, "audio")[0]
            for c in selected
        ]
        if not exact(lane.describe(canonical_clean), take(clean_raw, [c["index"] for c in selected])):
            raise ValueError("Canonical Clean WAV does not reproduce original-source openSMILE descriptors")
        alternates = [
            image_or_audio_overrides([rows[c["index"]]], {0: (
                workspace / "media" / e["wav_file"], e["wav_sha256"])}, "audio")[0]
            for c, e in accepted
        ]
        print(f"{lane.dataset}: re-extract {len(alternates)} distinct edited target waveforms", flush=True)
        changed = lane.describe(alternates)
        atomic_npz(full, **{f"{mode}_{field}": values for mode, group in
                           (("clean", clean_raw), ("edited", changed))
                           for field, values in zip(("v", "m", "r"), group, strict=True)})
        atomic_json(bound, {"plan_sha256": plan_id, "archive_sha256": sha256(full)})

    baseline = lane.encode(clean_raw, rows)
    if not exact(baseline[1:], expected[1:]):
        raise ValueError("Clean audio replay changed the frozen mask or missing reason")
    error = max_delta(baseline[0], expected[0])
    if error > AUDIO_CLEAN_TOLERANCE:
        raise ValueError(f"Clean audio replay exceeds {AUDIO_CLEAN_TOLERANCE}: {error}")
    return clean_raw, baseline, changed, accepted, error, bound.name


def max_delta(first, second):
    if first.shape != second.shape or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Feature comparison requires equal shapes and finite data")
    return float(np.max(np.abs(first.astype(np.float64) - second.astype(np.float64)), initial=0.))


def replace_descriptor(original, position, new):
    result = tuple(a.copy() for a in original)
    peers = [n for n in range(len(original[0])) if n != position]
    for array, replacement in zip(result, new, strict=True):
        array[position] = replacement
    if not exact(take(result, peers), take(original, peers)):
        raise ValueError("Peer raw descriptors were changed during assembly")
    return result, peers


def skeleton(rows, cases):
    by_index = {}
    records = []
    for row, case in zip(rows, cases, strict=True):
        index = case["index"]
        spec_index = {edit["condition"]: edit for edit in case["variants"]}
        for condition in CONDITIONS:
            edit = spec_index.get(condition)
            reason = case["clean_reason"] or edit["qc"]["reason"] or ""
            record = {
                "key": list(row_key(row)), "condition": condition, "valid": False, "reason": reason,
                "clean_sha256": row["audio_sha256"], "edited_sha256": None,
                "start": 0, "stop": 0, "feature_keys": [], "human_review_status": TECHNICAL_STATUS,
            }
            if edit is not None:
                record.update(clean_wav_sha256=case["clean_wav_sha256"], clean_pcm_sha256=case["clean_qc"]["pcm_sha256"],
                              edited_sha256=edit.get("wav_sha256"), edited_pcm_sha256=edit["qc"].get("pcm_sha256"),
                              clean_wav_file=case["clean_file"], edited_wav_file=edit.get("wav_file"),
                              waveform_qc=edit["qc"], waveform_seed=edit["praat_seed"])
            records.append(record)
            by_index[index, condition] = record
    return records, by_index


def encoded_stage(rows, lane, workspace, clean_raw, baseline, alternate, accepted, expected, downstream_valid, indexed):
    by_dialogue, row_index = defaultdict(list), defaultdict(list)
    for index, row in enumerate(rows):
        row_index[row["dialogue_id"]].append(index)
    for desc_id, (case, edit) in enumerate(accepted):
        index = case["index"]
        by_dialogue[rows[index]["dialogue_id"]].append((index, edit["condition"], desc_id))
    features = []
    pointer = 0
    repeat = False
    alternate_isolated = {}
    tolerance = AUDIO_CLEAN_TOLERANCE
    audit = Counter()
    for d_number, (dialogue, jobs) in enumerate(by_dialogue.items(), 1):
        indices = row_index[dialogue]
        context = [rows[i] for i in indices]
        local_lookup = {original: pos for pos, original in enumerate(indices)}
        raw_clean = take(clean_raw, indices)
        feature_reference = take(baseline, indices)
        clean_expected = expected[0][indices]
        graph_observed = np.asarray([downstream_valid[row_key(r)] for r in context], dtype=np.bool_)
        feature_keys = [list(row_key(r)) for r in context]
        for start in range(0, len(jobs), BLOCK_SIZE):
            prepared = []
            for index, condition, descriptor_id in jobs[start:start + BLOCK_SIZE]:
                record = indexed[index, condition]
                position = local_lookup[index]
                vector, valid, reason = tuple(x[descriptor_id] for x in alternate)
                if not valid or not raw_clean[1][position]:
                    record["reason"] = "frozen_raw_frontend_invalid_for_edit"
                    record["frontend_rejection"] = str(reason)
                    continue
                raw_difference = max_delta(raw_clean[0][position], vector)
                if raw_difference <= 0:
                    record["reason"] = "frozen_target_audio_descriptors_unchanged"
                    continue
                replacement, others = replace_descriptor(raw_clean, position, (vector, valid, reason))
                if not exact(raw_clean[1:], replacement[1:]):
                    raise ValueError("A raw audio intervention changed validity or missing reasons")
                prepared.append((record, position, descriptor_id, replacement, others, raw_difference))
            if not prepared:
                continue
            packed = [raw_clean, *(entry[3] for entry in prepared)]
            encoded = lane.encode_contexts(packed, context)
            first = encoded[0]
            if not exact(first[1:], feature_reference[1:]) or max_delta(first[0], clean_expected) > tolerance:
                raise ValueError("Packed Clean context differs from registered Validation features")

            if not repeat:
                second_pass = lane.encode_contexts(packed, context)
                if not all(exact(a, b) for a, b in zip(encoded, second_pass, strict=True)):
                    raise ValueError("Repeated packed audio context encoding differs")
                repeat = True

            # Recompute every +1 whole dialogue separately for the joint-audio admission check.
            plus1 = [item for item in prepared if item[0]["condition"] == "pitch_p1"]
            joint_forwards = lane.encode_contexts([x[3] for x in plus1], context) if plus1 and lane.dataset == "MELD" else []
            joint = {item[2]: features for item, features in zip(plus1, joint_forwards)}
            for entry, edited in zip(prepared, encoded[1:], strict=True):
                record, pos, descriptor_id, raw_edited, peers, raw_difference = entry
                if not exact(first[1:], edited[1:]):
                    raise ValueError("Edited audio context changed frozen availability")
                delta = np.max(np.abs(edited[0] - first[0]), axis=1)
                if lane.dataset == "IEMOCAP" and np.count_nonzero(delta[peers]):
                    raise ValueError("IS10 transformed another utterance")
                if not delta[pos] > 0 or not max_delta(edited[0][pos], clean_expected[pos]) > 0:
                    record["reason"] = "frozen_target_audio_features_unchanged"
                    continue
                kind = record["condition"].split("_", 1)[0]
                if kind not in alternate_isolated:
                    independent = lane.encode(raw_edited, context)
                    error = max_delta(independent[0], edited[0])
                    if not exact(independent[1:], edited[1:]) or error > tolerance:
                        raise ValueError("Independent dialogue replay disagrees with packed encoder")
                    alternate_isolated[kind] = error

                joint_error = None
                joint_values_digest = None
                if descriptor_id in joint:
                    replay = joint[descriptor_id]
                    joint_error = max_delta(replay[0], edited[0])
                    if not exact(replay[1:], edited[1:]) or joint_error > tolerance:
                        raise ValueError("Joint +1 audio replay diverges from the single-arm frozen context")
                    joint_values_digest = digest_array(replay[0])
                    audit["joint_plus1_replays"] += 1
                delta_valid = graph_observed[peers] & (delta[peers] > 1e-6)
                audit["peer_context_pairs_above_1e_6"] += int(delta_valid.sum())
                audit["versions_with_changed_peer_context"] += int(delta_valid.any())
                values = edited[0] if lane.dataset == "MELD" else edited[0][pos:pos + 1]
                keep = graph_observed if lane.dataset == "MELD" else graph_observed[pos:pos + 1]
                # The common-valid frozen downstream mask, including zero placeholders, is shared by both arms.
                values = np.where(keep[:, None], values, np.float32(0))
                if values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError("Edited audio violates frozen output format")
                keys = feature_keys if lane.dataset == "MELD" else [feature_keys[pos]]
                record.update(valid=True, reason="", start=pointer, stop=pointer + len(values), feature_keys=keys,
                              feature_sha256=digest_array(values), clean_feature_sha256=digest_array(clean_expected),
                              audio_proof={
                                  "descriptor_archive_index": descriptor_id,
                                  "clean_raw_context_sha256": digest_array(raw_clean[0]),
                                  "edited_raw_context_sha256": digest_array(raw_edited[0]),
                                  "raw_target_descriptor_sha256": digest_array(raw_edited[0][pos]),
                                  "raw_target_max_abs_change": raw_difference,
                                  "feature_target_max_abs_change": float(delta[pos]),
                                  "peer_raw_descriptors_bitwise_equal": True, "peer_raw_descriptors_reused": len(peers),
                                  "frozen_validity_preserved": True,
                                  "whole_dialogue_bigru_recomputed": lane.dataset == "MELD",
                                  "context_rows": len(context), "changed_valid_peer_rows_above_1e_6": int(delta_valid.sum()),
                                  "joint_plus1_replay_max_abs_error": joint_error,
                                  "joint_plus1_replay_feature_sha256": joint_values_digest,
                              })
                features.append(values)
                pointer += len(values)
        if d_number % 20 == 0 or d_number == len(by_dialogue):
            print(f"{lane.dataset}: frozen audio encoding {d_number}/{len(by_dialogue)} dialogues", flush=True)
    if not features or not repeat:
        raise ValueError("No full Validation audio features passed QC")
    return np.concatenate(features), {**audit, "repeat_encoder_bitwise_equal": True,
                                       "independent_unbatched_replays_max_abs_error": alternate_isolated}


def review_sheet(path, records, rows, dataset):
    known = {row_key(row): row for row in rows}
    fields = ["dataset", "dialogue_id", "utterance_id", "source_utterance_index", "speaker", "original_emotion",
              "condition", "clean_wav_file", "edited_wav_file", "clean_pcm_sha256", "edited_pcm_sha256",
              "reviewer_1_label_preserved", "reviewer_1_notes", "reviewer_2_label_preserved",
              "reviewer_2_notes", "review_status"]
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for record in records:
            if record["valid"]:
                row = known[tuple(record["key"])]
                writer.writerow({"dataset": dataset, "review_status": TECHNICAL_STATUS, **{
                    field: row[field] for field in fields[1:5]}, "original_emotion": row["source_emotion"], **{
                    field: record[field] for field in fields[6:11]}})
    temp.replace(path)


def run(dataset, stage, workers):
    target = stage / f"{dataset}_audio.json"
    if target.exists():
        raise FileExistsError(f"{dataset} has a signed final audio index")
    workspace = stage / f"{dataset}_audio_private"
    workspace.mkdir(mode=0o700, exist_ok=True)
    runtime = signal.runtime_info()
    groups, provenance = open_validation()
    data = groups[dataset]
    rows = data["canonical_rows"]
    ref_sha, reference, valid, reasons, downstream_valid = signed_audio_snapshot(dataset, data)
    lane = FrozenValidationLane(dataset, workers)
    cases, repeated = waveform_stage(rows, downstream_valid, lane, workspace, workers, runtime)
    clean_raw, baseline, alternate, accepted, error, descriptor_receipt = descriptor_stage(
        rows, cases, lane, workspace, (reference, valid, reasons))
    records, indexed = skeleton(rows, cases)
    features, encoder_qc = encoded_stage(rows, lane, workspace, clean_raw, baseline, alternate, accepted,
                                         (reference, valid, reasons), downstream_valid, indexed)
    if any(not row["valid"] and not row["reason"] for row in records):
        raise ValueError("One excluded audio condition has no evidence reason")
    output = stage / f"{dataset}_audio.npy"
    atomic_array(output, features)
    human_path = workspace / f"{dataset}_audio_human_review.csv"
    review_sheet(human_path, records, rows, dataset)
    counts = {}
    for condition in CONDITIONS:
        parts = [r for r in records if r["condition"] == condition]
        counts[condition] = {
            "eligible_before_signal_qc": sum(not clean_block_reason(r, downstream_valid) for r in rows),
            "eligible_after_clean_qc": sum(not c["clean_reason"] for c in cases),
            "admitted": sum(p["valid"] for p in parts),
            "rejections": dict(Counter(p["reason"] for p in parts if not p["valid"])),
        }
    proof = {
        "frozen_audio_recipe": lane.proof, "frozen_clean_features_sha256": ref_sha,
        "canonical_split_sha256": provenance["canonical_split_sha256"],
        "validation_only": True, "full_canonical_rows": len(rows),
        "clean_error_max_abs": error, "clean_feature_tolerance": AUDIO_CLEAN_TOLERANCE,
        "clean_canonical_pcm_and_descriptors_verified": True,
        "repeated_waveform_pcm_equal_per_condition": repeated, "render_runtime": runtime,
        "private_descriptor_receipt": json.loads((workspace / descriptor_receipt).read_text()),
        "private_human_review_csv_sha256": sha256(human_path), "fixed_conditions": counts, **encoder_qc,
    }
    atomic_json(target, {"dataset": dataset, "role": "validation", "modality": "audio",
                         "records": records, "features_sha256": sha256(output), "receipt": proof})
    print(f"{dataset} audio complete: {json.dumps(counts, ensure_ascii=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if not stage.is_relative_to(LOCAL) or not 1 <= args.workers <= 12:
        parser.error("Use a private local stage with between one and twelve CPU workers")
    stage.mkdir(parents=True, mode=0o700, exist_ok=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], cwd=REPO, check=True)
    run(args.dataset, stage, args.workers)


if __name__ == "__main__":
    main()
