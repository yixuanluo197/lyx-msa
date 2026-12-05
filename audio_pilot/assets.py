"""Select signed Validation audio with clean-only QC and stage local perturbations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import wave

import numpy as np

from extractor_reconstruction_v2.full_generation.store import (
    REPO, read_json, sha256, write_json,
)

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
REPORTS = REPO / "reports/audio_pilot"
DATASETS = ("IEMOCAP", "MELD")
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
SAMPLE_SEED = 20261203
QUOTA = 50
PARENT = "31c66a43cd41d3f9d35ee6acabf170032d24f788"
AUDIO_CLEAN_TOLERANCE = 2e-5


def row_key(row):
    return tuple(row[field] for field in KEYS)


def safe_stage(value):
    path = Path(value).resolve()
    if path != LOCAL and LOCAL not in path.parents:
        raise ValueError("Place all pilot media and row-level artifacts in audio_pilot/local")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def verify_parent():
    subprocess.run(["git", "merge-base", "--is-ancestor", PARENT, "HEAD"], cwd=REPO, check=True)


def save_npz(path, **arrays):
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def columns(rows):
    return {field: np.asarray([row[field] for row in rows]) for field in KEYS}


def seed_for(*parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def balanced_clean(rows, inspect, budget=QUOTA):
    """Round-robin labels, preferring not-yet-selected dialogues at each step."""
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    for label, group in by_label.items():
        group.sort(key=lambda row: seed_for(SAMPLE_SEED, label, *row_key(row)))
    seen_dialogues = Counter()
    selected, exclusions = [], Counter()
    while len(selected) < budget and any(by_label.values()):
        for label in sorted(by_label):
            candidates = by_label[label]
            while candidates:
                index = min(range(len(candidates)), key=lambda i: seen_dialogues[candidates[i]["dialogue_id"]])
                row = candidates.pop(index)
                pcm, qc = inspect(row)
                if not qc["valid"]:
                    exclusions[qc["reason"]] += 1
                    continue
                selected.append((row, pcm, qc))
                seen_dialogues[row["dialogue_id"]] += 1
                break
            if len(selected) == budget:
                break
    return selected, exclusions


def validate_clean(row, ffmpeg, signal):
    """QC only on the candidate clean waveform, before producing variants."""
    path = Path(row["audio_path"])
    if not path.is_file():
        return None, {"valid": False, "reason": "source_missing_on_disk"}
    if sha256(path) != row["audio_sha256"]:
        raise ValueError("A signed Validation source changed identity")
    try:
        pcm = signal.decode_pcm(path, ffmpeg)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError):
        return None, {"valid": False, "reason": "decode_failed"}
    qc = signal.inspect_clean(pcm)
    reference_s = row["utterance_end_seconds"] - row["utterance_start_seconds"]
    duration_s = qc.get("duration_seconds")
    qc["annotation_duration_seconds"] = reference_s
    # Require both an absolute and relative shortfall before excluding legitimate media padding.
    if (qc["valid"] and duration_s is not None and reference_s > 0
            and duration_s < reference_s * .8 and reference_s - duration_s > .15):
        qc.update(valid=False, reason="decoded_duration_under_80_percent_of_annotated")
    return pcm, qc


def signed_audio_snapshot(dataset, data):
    from audio_visual_reconstruction import downstream_data as graph

    _, aligned = graph.read_manifest(Path(data["group"]["aligned"]))
    spec = aligned["sources"][f"{dataset}/audio"]["validation"]
    with np.load(graph.matches(spec), allow_pickle=False) as original:
        index_field = KEYS[-1] if KEYS[-1] in original else "utterance_index"
        archive_keys = list(zip(*(original[field].tolist() for field in (*KEYS[:2], index_field)), strict=True))
        archive_features = original["features"]
        archive_valid = original["valid"]
        archive_reason = original["missing_reason"]
        hashes = original["input_sha256"]
    expected = {key: index for index, key in enumerate(archive_keys)}
    rows = data["canonical_rows"]
    expected_keys = [tuple(row[key] for key in (*KEYS[:2], index_field)) for row in rows]
    if len(expected) != len(rows) or set(expected) != set(expected_keys):
        raise ValueError("Frozen audio feature identity set differs from canonical Validation")
    order = [expected[identity] for identity in expected_keys]
    if hashes[order].tolist() != [row["audio_sha256"] or "" for row in rows]:
        raise ValueError("Rebuilt audio features do not bind the original media SHA")
    downstream_valid = {}
    for item in data["items"]:
        keys = zip([item["dialogue_id"]] * len(item["utterance_ids"]),
                   item["utterance_ids"], item["utterance_indices"], strict=True)
        downstream_valid.update(zip(keys, item["valid"]["audio"].cpu().tolist(), strict=True))
    if len(downstream_valid) != len(rows) or any(downstream_valid[row_key(row)] and not archive_valid[i]
                                                for row, i in zip(rows, order, strict=True)):
        raise ValueError("Downstream audio observation mask opened an invalid source")
    return (spec["sha256"], archive_features[order], archive_valid[order], archive_reason[order],
            downstream_valid)


def prepare_dataset(dataset, stage, reports, data, provenance, workers):
    from audio_visual_reconstruction import iemocap_audio
    from . import signal

    rows = data["canonical_rows"]
    if not rows or any(row["split"] != "validation" or row["dataset"] != dataset for row in rows):
        raise ValueError("Only Canonical Validation audio may enter the Pilot")
    audio_sha, reference, valid, reasons, downstream_valid = signed_audio_snapshot(dataset, data)
    release, ffmpeg, tools = iemocap_audio.frozen_tools()
    hashes = {Path(name).name: value for name, value in tools["files"].items()}
    budget = QUOTA
    candidates = [row for row in rows if row["label"] is not None and row["audio_path"] and downstream_valid[row_key(row)]]
    selected, clean_failures = balanced_clean(candidates, lambda row: validate_clean(row, ffmpeg, signal), budget)
    if len(selected) != budget:
        raise ValueError("Clean-only QC did not provide 50 targets")
    print(f"{dataset}: locked {len(selected)} clean targets before perturbation", flush=True)
    media = stage / dataset / "media"
    media.mkdir(mode=0o700, parents=True, exist_ok=False)
    input_rows = [row for row in rows if row["dialogue_id"] in {entry[0]["dialogue_id"] for entry in selected}]
    input_indices = {row_key(row): idx for idx, row in enumerate(rows)}
    expected_ix = [input_indices[row_key(row)] for row in input_rows]
    expected_file = stage / dataset / "expected_validation_audio.npz"
    save_npz(expected_file, **columns(input_rows), features=reference[expected_ix], valid=valid[expected_ix],
             missing_reason=reasons[expected_ix])
    source_rows = [{field: row[field] for field in (*KEYS, "audio_path", "audio_sha256", "split", "dataset",
                                                     "utterance_index")} for row in input_rows]

    def generate(entry):
        index, (row, pcm, clean_qc) = entry
        case = f"{dataset.lower()}-{index + 1:03d}"
        clean_path = media / f"{case}_clean.wav"
        signal.write_wav(clean_path, pcm)
        clean_sha = sha256(clean_path)
        if not np.array_equal(pcm, signal.decode_pcm(clean_path, ffmpeg)):
            raise ValueError("Clean PCM did not survive canonical WAV storage")
        variants = []
        for variant in signal.VARIANTS:
            identifier = variant["id"]
            # Use common random draws across strength levels for each synthesis family.
            seed_family = "noise" if variant["kind"] == "noise" else "praat_psola"
            local_seed = seed_for(SAMPLE_SEED, case, seed_family)
            edited, qc = signal.perturb(pcm, variant, local_seed, clean_qc)
            relpath, digest = None, None
            if (isinstance(edited, np.ndarray) and edited.shape == pcm.shape and np.isfinite(edited).all()
                    and np.max(np.abs(edited)) < 1 and not np.array_equal(edited, pcm)):
                target = media / f"{case}_{identifier}.wav"
                signal.write_wav(target, edited)
                relpath, digest = target.relative_to(stage).as_posix(), sha256(target)
            if qc["valid"] and (not relpath or digest == clean_sha):
                raise ValueError("An accepted perturbation did not produce a distinct WAV artifact")
            variants.append({"variant_id": identifier, "kind": variant["kind"], "strength": variant["strength"],
                             "direction": variant["direction"], "parameter": variant["parameter"],
                             "parameters": {**variant, "seed": local_seed},
                             "valid": qc["valid"], "reason": qc["reason"],
                             "original_sha256": row["audio_sha256"], "clean_sha256": clean_sha,
                             "edited_sha256": digest, "path": relpath, "qc": qc})
        return {"case_id": case, **{field: row[field] for field in KEYS}, "label": row["label"],
                "label_name": row["source_emotion"], "speaker": row["speaker"],
                "original_sha256": row["audio_sha256"], "clean_sha256": clean_sha,
                "clean_path": clean_path.relative_to(stage).as_posix(), "clean_qc": clean_qc, "variants": variants}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(generate, enumerate(selected)))
    review = stage / dataset / f"{dataset}_AUDIO_HUMAN_REVIEW.csv"
    fields = ["dataset", "case_id", *KEYS, "speaker", "original_emotion", "kind", "strength",
              "variant_id", "clean_wav_relative_to_stage", "edited_wav_relative_to_stage",
              "original_sha256", "clean_wav_sha256", "edited_wav_sha256", "objective_qc_pass", "objective_qc_reason",
              "reviewer_1_speech_intelligibility", "reviewer_1_new_opposite_emotion", "reviewer_1_label_preserved",
              "reviewer_1_excess_distortion", "reviewer_1_notes", "reviewer_2_speech_intelligibility",
              "reviewer_2_new_opposite_emotion", "reviewer_2_label_preserved", "reviewer_2_excess_distortion",
              "reviewer_2_notes", "review_status"]
    with review.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in cases:
            for edit in row["variants"]:
                writer.writerow({"dataset": dataset, "case_id": row["case_id"],
                                 **{field: row[field] for field in KEYS}, "speaker": row["speaker"],
                                 "original_emotion": row["label_name"], "kind": edit["kind"],
                                 "strength": edit["strength"], "variant_id": edit["variant_id"],
                                 "clean_wav_relative_to_stage": row["clean_path"],
                                 "edited_wav_relative_to_stage": edit["path"],
                                 "original_sha256": edit["original_sha256"], "clean_wav_sha256": edit["clean_sha256"],
                                 "edited_wav_sha256": edit["edited_sha256"], "objective_qc_pass": edit["valid"],
                                 "objective_qc_reason": edit["reason"], "review_status": "PENDING_HUMAN_REVIEW"})
    evident = {
        "dataset": dataset, "role": "validation", "test_inputs_opened": False, "parent_revision": PARENT,
        "validation_rows": len(rows), "frozen_rebuilt_audio_rows": int(valid.sum()),
        "frozen_downstream_valid_audio_rows": sum(downstream_valid.values()),
        "audio_and_label_candidates": len(candidates), "clean_qc_exclusions_examined": dict(clean_failures),
        "utterances_selected": len(cases), "selected_dialogues": len({case["dialogue_id"] for case in cases}),
        "selected_labels": dict(sorted(Counter(case["label_name"] for case in cases).items())),
        "signed_audio_validation_sha256": audio_sha, "canonical_sha256": provenance["canonical_split_sha256"],
        "source_revision": provenance["datasets"][dataset]["release_revision"],
        "frozen_source_roster_sha256": provenance["frozen_source_roster_sha256"],
        "e1_parameters_sha256": provenance["e1_parameters_sha256"], "source_ffmpeg_sha256": hashes[ffmpeg.name],
        "open_smile_sha256": hashes[(release / "bin/SMILExtract").name],
        "waveform_runtime": signal.runtime_info(), "private_review_table_sha256": sha256(review),
        "physical_review_rows": len(cases) * len(signal.VARIANTS), "complete_double_reviews": 0,
        "review_status": "PENDING_HUMAN_REVIEW",
    }
    manifest = {"dataset": dataset, "role": "validation", "test_inputs_opened": False,
                "targets": cases, "source_rows": source_rows, "source_evidence": evident,
                "expected_validation_audio": {"path": expected_file.relative_to(stage).as_posix(),
                                              "sha256": sha256(expected_file)}}
    out = stage / f"{dataset}_audio_inputs.json"
    write_json(out, manifest)
    evident["private_edit_manifest_sha256"] = sha256(out)
    reports.mkdir(parents=True, exist_ok=True)
    write_json(reports / f"QC_{dataset}_SOURCE_RECEIPT.json", evident)
    aggregate_qc(reports / f"QC_{dataset}.csv", cases, signal.VARIANTS)


def safe_median(rows, field):
    values = [row["qc"][field] for row in rows
              if isinstance(row["qc"].get(field), (int, float)) and np.isfinite(row["qc"][field])]
    return "" if not values else float(np.median(values))


def aggregate_qc(path, cases, variants):
    fields = ["variant_id", "kind", "strength", "direction", "parameter", "attempted", "wav_written", "passed",
              "excluded", "exclusion_counts", "f0_change_semitones_median", "formant_ratio_measured_median",
              "actual_snr_db_median", "duration_seconds_median", "max_peak", "total_overload_samples",
              "passed_sample_rates", "passed_channel_counts", "pending_double_review"]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for variant in variants:
            edits = [edit for case in cases for edit in case["variants"] if edit["variant_id"] == variant["id"]]
            valid = [edit for edit in edits if edit["valid"]]
            writer.writerow({
                "variant_id": variant["id"], "kind": variant["kind"], "strength": variant["strength"],
                "direction": variant["direction"], "parameter": variant["parameter"],
                "attempted": len(edits), "wav_written": sum(bool(edit["path"]) for edit in edits),
                "passed": len(valid), "excluded": len(edits) - len(valid),
                "exclusion_counts": json.dumps(dict(Counter(edit["reason"] for edit in edits if not edit["valid"])),
                                               sort_keys=True),
                "f0_change_semitones_median": safe_median(valid, "f0_change_semitones"),
                "formant_ratio_measured_median": safe_median(valid, "formant_ratio_measured"),
                "actual_snr_db_median": safe_median(valid, "snr_actual_db"),
                "duration_seconds_median": safe_median(valid, "duration_seconds"),
                "max_peak": max((edit["qc"]["peak"] for edit in valid), default=""),
                "total_overload_samples": sum(edit["qc"].get("overload_samples", 0) for edit in edits),
                "passed_sample_rates": "|".join(map(str, sorted({edit["qc"]["sample_rate_hz"] for edit in valid}))),
                "passed_channel_counts": "|".join(map(str, sorted({edit["qc"]["channels"] for edit in valid}))),
                "pending_double_review": len(edits),
            })


def verify_waveforms(dataset, stage, reports):
    """Reopen emitted WAVs and independently check recorded sample hashes and repeats."""
    from . import signal

    manifest = read_json(stage / f"{dataset}_audio_inputs.json")
    if manifest["dataset"] != dataset or manifest["role"] != "validation" or manifest["test_inputs_opened"]:
        raise ValueError("Expected only a Validation edit manifest")
    counts = defaultdict(Counter)
    repeats = {}
    passed = 0
    for case in manifest["targets"]:
        clean_path = (stage / case["clean_path"]).resolve()
        clean = signal.read_wav_pcm(clean_path)
        clean_qc = case["clean_qc"]
        if (stage not in clean_path.parents or sha256(clean_path) != case["clean_sha256"]
                or hashlib.sha256(signal.pcm_bytes(clean)).hexdigest() != clean_qc["pcm_sha256"]):
            raise ValueError("A canonical Clean waveform changed since the edit was produced")
        for edit in case["variants"]:
            count = counts[edit["variant_id"]]
            count["attempted"] += 1
            qc = edit["qc"]
            for flag in qc.get("flags", ()):
                count[f"flag_{flag}"] += 1
                if edit["valid"]:
                    count[f"passed_flag_{flag}"] += 1
            if not edit["path"]:
                if edit["valid"]:
                    raise ValueError("Quality-approved edit is missing its waveform")
                continue
            destination = (stage / edit["path"]).resolve()
            if stage not in destination.parents or sha256(destination) != edit["edited_sha256"]:
                raise ValueError("Edited waveform path or byte SHA-256 changed")
            with wave.open(str(destination), "rb") as media:
                length = media.getnframes()
                header = media.getframerate(), media.getnchannels(), media.getsampwidth()
                payload = media.readframes(length)
            if (length != len(clean) or header != (16000, 1, 2) or len(payload) != 2 * length
                    or hashlib.sha256(payload).hexdigest() != qc.get("pcm_sha256")):
                raise ValueError("Edited WAV has an invalid or unexpected PCM identity")
            count["wav_sha256_replayed"] += 1
            count["overload_samples"] += qc["overload_samples"]
            if edit["valid"]:
                if qc["overload_samples"]:
                    raise ValueError("An approved edit has clipping after serialization")
                passed += 1
                count["objective_qc_passed"] += 1
                if edit["kind"] not in repeats:
                    spec = next(variant for variant in signal.VARIANTS if variant["id"] == edit["variant_id"])
                    replay, replay_qc = signal.perturb(clean, spec, edit["parameters"]["seed"], clean_qc)
                    if not replay_qc["valid"] or signal.pcm_bytes(replay) != payload:
                        raise ValueError("Spot replay differs from the persisted perturbed PCM bytes")
                    repeats[edit["kind"]] = {"variant": spec["id"], "pcm_bitwise_equal": True}
    write_json(reports / f"QC_{dataset}_WAVEFORM_VERIFICATION.json", {
        "dataset": dataset, "role": "validation", "test_inputs_opened": False,
        "wav_file_sha256_and_pcm_data_reverified": True, "preserved_16k_mono_pcm16_with_same_frame_count": True,
        "objective_qc_passed": passed, "repeat_spot_checks": repeats,
        "counts_by_variant": {key: dict(value) for key, value in counts.items()},
        "audio_content_and_emotion_preservation": "pending_double_human_review",
    })


def main():
    from text_adjective_masking_pilot.assets import open_validation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit-waveforms", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    verify_parent()
    stage = safe_stage(args.stage)
    if args.audit_waveforms:
        verify_waveforms(args.dataset, stage, args.reports)
        return
    if (stage / f"{args.dataset}_audio_inputs.json").exists():
        raise FileExistsError("Use a new stage to preserve the signed edit manifest")
    groups, provenance = open_validation()
    prepare_dataset(args.dataset, stage, args.reports, groups[args.dataset], provenance, args.workers)


if __name__ == "__main__":
    main()
