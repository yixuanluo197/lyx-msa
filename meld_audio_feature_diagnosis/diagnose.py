"""Trace signed MELD Validation audio edits through frozen descriptors and embeddings."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256 as digest
import json
from pathlib import Path
import subprocess
import wave

import numpy as np

from audio_pilot.features import FrozenValidationLane, asset, exact, load_expected, take, verify_bound_sources
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json
from meld_audio_official_recovery import minimal
from meld_scaler_ablation import candidate
from paired_inference.audio import image_or_audio_overrides

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT / "local"
PUBLIC = REPO / "reports/meld_audio_feature_diagnosis"
AP = REPO / "audio_pilot/local/seeded_wave"
BASE = "7c178d65f4bc5b7e4372b7d1139cb34133ac4153"
AP_REPORTS = REPO / "reports/audio_pilot"
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")
KINDS = ("pitch", "timbre")
CONDITIONS = ("pitch_m1", "pitch_p1", "pitch_m2", "pitch_p2", "pitch_m3", "pitch_p3", "timbre_mild", "timbre_strong")
SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)
MODELS = ("m3net", "cmerc")
AUDIO_TOL = 2e-5
DIM_TOL = 1e-6


def key(row):
    return tuple(row[k] for k in KEYS)


def array_keys(payload):
    return list(zip(*(payload[k].tolist() for k in KEYS), strict=True))


def committed(path):
    tracked = subprocess.check_output(["git", "show", f"{BASE}:{path.relative_to(REPO)}"], cwd=REPO)
    if tracked != path.read_bytes():
        raise ValueError("Audio Pilot signed public receipt differs from base")
    return json.loads(tracked)


def audio_sources(stage):
    filename = stage / "MELD_audio_inputs.json"
    idxfile = stage / "MELD_feature_index.json"
    provenance = committed(AP_REPORTS / "QC_MELD_FEATURE_RECEIPT.json")
    historical = committed(AP_REPORTS / "AUDIO_PAIRED_INFERENCE_AUDIT.json")
    if (provenance["source_manifest_sha256"] != sha256(filename)
            or provenance["private_feature_index_sha256"] != sha256(idxfile)
            or historical["datasets"]["MELD"]["feature_index_sha256"] != sha256(idxfile)
            or historical["test_inputs_opened"] or provenance["test_inputs_opened"]):
        raise ValueError("Frozen audio pilot artifact chain differs from base")
    source, index = read_json(filename), read_json(idxfile)
    if ((index["dataset"], index["role"], index["test_inputs_opened"]) != ("MELD", "validation", False)
            or len(index["targets"]) != 50):
        raise ValueError("Expected one canonical MELD Validation target roster")
    verify_bound_sources("MELD", source)
    source_targets = {row["case_id"]: row for row in source["targets"]}
    pairs, rejected = [], Counter()
    for row in index["targets"]:
        old = source_targets[row["case_id"]]
        if any(row[field] != old[field] for field in (*KEYS, "label", "clean_path", "clean_sha256", "original_sha256")):
            raise ValueError("Frozen target identity drifted between source and feature roster")
        source_edits = {edit["variant_id"]: edit for edit in old["variants"] if edit["kind"] in KINDS}
        selected = [edit for edit in row["variants"] if edit["kind"] in KINDS]
        if {edit["variant_id"] for edit in selected} != set(CONDITIONS) or len(selected) != len(CONDITIONS):
            raise ValueError("Incomplete Pitch/Timbre variant roster")
        for variant in selected:
            original = source_edits[variant["variant_id"]]
            if any(variant[field] != original[field] for field in (
                    "kind", "qc", "parameter", "path", "edited_sha256", "parameters")):
                raise ValueError("Frozen WAV or measured acoustic QC drifted")
            if not variant["valid"]:
                rejected[variant["variant_id"], variant["reason"]] += 1
                continue
            if not original["valid"]:
                raise ValueError("Feature roster admitted a failed waveform")
            pairs.append((row, variant))
    if len(pairs) + sum(rejected.values()) != 400:
        raise ValueError("Wrong MELD Pitch/Timbre cohort size")
    return source, index, pairs, rejected, historical


def waveform_digest(path, expected_file, expected_pcm):
    if sha256(path) != expected_file:
        raise ValueError("Input WAV SHA mismatch")
    with wave.open(str(path), "rb") as wav:
        fmt = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes())
        if fmt[:3] != (16000, 1, 2):
            raise ValueError("Expected signed 16 kHz mono PCM16 WAV")
        actual = digest(wav.readframes(fmt[-1])).hexdigest()
    if actual != expected_pcm:
        raise ValueError("Edited WAV PCM SHA mismatch")
    return fmt[-1]


def load_descriptors(rows):
    path = minimal.RAW / "validation_6373_aligned.npz"
    bank = minimal.load_raw(path, "validation", minimal.CANONICAL)
    wanted = [key(row)[:2] for row in rows]
    archive = list(zip(bank["dialogue_id"].tolist(), bank["utterance_id"].tolist(), strict=True))
    position = {key_: i for i, key_ in enumerate(archive)}
    if len(position) != len(bank["features"]) or any(k not in position for k in wanted):
        raise ValueError("The signed 6373D Validation descriptor bank has missing or duplicated row keys")
    ids = [position[k] for k in wanted]
    if (bank["source_sha256"][ids].tolist() != [row["audio_sha256"] or "" for row in rows]
            or bank["utterance_index"][ids].tolist() != [row["utterance_index"] for row in rows]):
        raise ValueError("Clean ComParE cache has different source media SHA identities")
    values = bank["features"]
    standard = values[bank["valid"]].astype(np.float64).std(axis=0, ddof=1)
    return tuple(bank[name][ids] for name in ("features", "valid", "missing_reason")), bank["column_names"], standard


def read_embeddings(stage, record, rows):
    archive = asset(stage, record["path"])
    if sha256(archive) != record["sha256"]:
        raise ValueError("Prior frozen audio embeddings changed")
    with np.load(archive, allow_pickle=False) as data:
        if [key(row) for row in rows] != array_keys(data):
            raise ValueError("The whole dialogue cache changed row order or identifiers")
        base = tuple(data[name] for name in ("clean", "valid", "missing_reason"))
        lookup = {(a, b): i for i, (a, b) in enumerate(zip(data["case_id"], data["variant_id"], strict=True))
                  if b in CONDITIONS}
        if len(lookup) != sum(val in CONDITIONS for val in data["variant_id"]):
            raise ValueError("Duplicate signed audio embedding variants")
        variants = data["edited"]
        edited = {k: variants[i] for k, i in lookup.items()}
    return base, edited


def peak_diff(a, b):
    return float(np.max(np.abs(a - b), initial=0.))


def position_changes(a, b):
    return int(np.count_nonzero(np.abs(a - b) > DIM_TOL))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def metric(a, b):
    delta = np.asarray(b, np.float64) - a
    spectrum = rms(a)
    return {
        "changed_dims_gt_1e_6": position_changes(a, b),
        "mae": float(np.abs(delta).mean()),
        "max_abs": float(np.max(np.abs(delta))),
        "delta_rms": rms(delta),
        "relative_rms": rms(delta) / spectrum if spectrum else None,
    }


def normalized_delta(delta, standard):
    usable = np.isfinite(standard) & (standard > 0)
    values = np.divide(delta, standard, out=np.zeros_like(delta, dtype=np.float64), where=usable)
    return values, usable


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(stage, workers):
    source, index, pairs, rejected, _ = audio_sources(AP)
    rows = source["source_rows"]
    row_positions = {key(row): i for i, row in enumerate(rows)}
    lane = FrozenValidationLane("MELD", workers)
    clean, names, standard = load_descriptors(rows)
    coordinates, _, raw_ranges = lane.parameters
    wanted_keys, changed_wavs, pcm_cache = [], [], {}
    for target, variant in pairs:
        original_idx = row_positions[key(target)]
        original = rows[original_idx]
        tup = (target["case_id"], variant["variant_id"])
        if original["audio_sha256"] != target["original_sha256"]:
            raise ValueError("A selected WAV does not bind its clean source row")
        if target["case_id"] not in pcm_cache:
            pcm_cache[target["case_id"]] = waveform_digest(asset(AP, target["clean_path"]), target["clean_sha256"],
                                                          target["clean_qc"]["pcm_sha256"])
        frames = waveform_digest(asset(AP, variant["path"]), variant["edited_sha256"], variant["qc"]["pcm_sha256"])
        if frames != pcm_cache[target["case_id"]] or pcm_cache[target["case_id"]] != variant["qc"]["sample_count"]:
            raise ValueError("Pitch or Timbre changed the output duration")
        changed_wavs.append(image_or_audio_overrides([original], {0: (
            asset(AP, variant["path"]), variant["edited_sha256"])}, "audio")[0])
        wanted_keys.append(tup)
    # Check one Clean waveform from each family against the historical ComParE bank.
    clean_spots = {"pitch": next(target for target, variant in pairs if variant["kind"] == "pitch")}
    clean_spots["timbre"] = next(target for target, variant in pairs
                                if variant["kind"] == "timbre" and key(target) != key(clean_spots["pitch"]))
    spot_rows = []
    for target in clean_spots.values():
        original = rows[row_positions[key(target)]]
        spot_rows.append(image_or_audio_overrides([original], {0: (
            asset(AP, target["clean_path"]), target["clean_sha256"])}, "audio")[0])
    replayed = lane.describe(spot_rows)
    if not exact(replayed, take(clean, [row_positions[key(t)] for t in clean_spots.values()])):
        raise ValueError("Independent Clean WAV extraction failed the signed ComParE cache")
    print(f"Verified Clean bank, re-extracting {len(changed_wavs)} Pitch/Timbre WAVs", flush=True)
    descriptor_edits = lane.describe(changed_wavs)
    corrupt = dict(zip(wanted_keys, zip(*descriptor_edits, strict=True), strict=True))

    archive_by_dialogue = {record["dialogue_id"]: record for record in index["files"]}
    row_groups = defaultdict(list)
    pair_groups = defaultdict(list)
    for i, row in enumerate(rows):
        row_groups[row["dialogue_id"]].append(i)
    for target, variant in pairs:
        pair_groups[target["dialogue_id"]].append((target, variant))
    baseline_bank = load_expected(source, AP, rows)
    bigru_std = baseline_bank[0][baseline_bank[1]].astype(np.float64).std(axis=0, ddof=1)
    metrics, features, diff_arrays = [], [], defaultdict(list)
    archive_diffs = []
    for dialog, group_pairs in pair_groups.items():
        positions = row_groups[dialog]
        source_rows = [rows[pos] for pos in positions]
        n = len(source_rows)
        clean_ctx = take(clean, positions)
        edited_ctx, target_positions = [], []
        for target, variant in group_pairs:
            pos = positions.index(row_positions[key(target)])
            target_positions.append(pos)
            alt = tuple(part.copy() for part in clean_ctx)
            values = corrupt[target["case_id"], variant["variant_id"]]
            for field, value in zip(alt, values, strict=True):
                field[pos] = value
            peers = [i for i in range(n) if i != pos]
            if not exact(take(clean_ctx, peers), take(alt, peers)) or not exact(clean_ctx[1:], alt[1:]):
                raise ValueError("Re-extraction changed peer audio descriptors or validity")
            edited_ctx.append(alt)
        clean_embedding, *edited_embeddings = lane.encode_contexts([clean_ctx, *edited_ctx], source_rows)
        archive_baseline, archived_edited = read_embeddings(AP, archive_by_dialogue[dialog], source_rows)
        archive_diffs.append(peak_diff(clean_embedding[0], archive_baseline[0]))
        if not exact(clean_embedding[1:], archive_baseline[1:]) or archive_diffs[-1] > AUDIO_TOL:
            raise ValueError("Frozen clean BiGRU replay differs from the signed pilot cache")
        for (target, variant), local, alt, embed in zip(group_pairs, target_positions, edited_ctx, edited_embeddings, strict=True):
            if not exact(embed[1:], clean_embedding[1:]):
                raise ValueError("BiGRU audio validity drifted on the edited source")
            pair_key = (target["case_id"], variant["variant_id"])
            archive_diffs.append(peak_diff(embed[0], archived_edited[pair_key]))
            if archive_diffs[-1] > AUDIO_TOL:
                raise ValueError("Re-extracted full-context BiGRU disagrees with the signed pilot archive")
            raw0, raw1 = clean_ctx[0][local], alt[0][local]
            sel0, sel1 = raw0[coordinates], raw1[coordinates]
            mm0 = candidate.selected_values(raw0[None, :], np.ones(1, dtype=np.bool_), lane.parameters)[0]
            mm1 = candidate.selected_values(raw1[None, :], np.ones(1, dtype=np.bool_), lane.parameters)[0]
            normalized, usable = normalized_delta(raw1.astype(np.float64) - raw0, standard)
            total_energy = float(np.dot(normalized, normalized))
            scaled0, selected_usable = normalized_delta(mm0, standard[coordinates] / raw_ranges)
            scaled1, _ = normalized_delta(mm1, standard[coordinates] / raw_ranges)
            normal_selected = normalized[coordinates][selected_usable]
            normal_scaled = (scaled1 - scaled0)[selected_usable]
            energy_selected = float(np.dot(normal_selected, normal_selected))
            peers = [p for p in range(n) if p != local and clean_embedding[1][p]]
            max_peer = np.max(np.abs(embed[0] - clean_embedding[0]), axis=1)
            qc = variant["qc"]
            acoustic = {"f0_shift_st": qc["f0_change_semitones"]}
            for i, ratio in enumerate(qc["formant_ratios_f1_f2_f3"]):
                acoustic[f"f{i+1}_ratio"] = ratio
            bigru_z, bigru_usable = normalized_delta(embed[0][local].astype(np.float64) - clean_embedding[0][local], bigru_std)
            record = {
                "case_id": pair_key[0], "condition": pair_key[1], **dict(zip(KEYS, key(target))),
                "kind": variant["kind"], "parameter": variant["parameter"], **acoustic,
                "raw": metric(raw0, raw1), "l2": metric(sel0, sel1), "minmax": metric(mm0, mm1),
                "bigru_target": metric(clean_embedding[0][local], embed[0][local]),
                "raw_std_delta_rms": rms(normalized[usable]), "l2_std_delta_rms": rms(normal_selected),
                "minmax_std_delta_rms": rms(normal_scaled),
                "l2_retained_normalized_energy": energy_selected / total_energy if total_energy else None,
                "l2_kept_exactly_changed_dims": int(np.count_nonzero(sel0 != sel1)),
                "minmax_exactly_changed_dims": int(np.count_nonzero(mm0 != mm1)),
                "minmax_finite_precision_collapses": int(np.count_nonzero((sel0 != sel1) & (mm0 == mm1))),
                "minmax_values_outside_unit_interval": int(np.count_nonzero((mm1 < 0.) | (mm1 > 1.))),
                "minmax_affine_relation_max_abs_error": float(np.max(
                    np.abs((mm1.astype(np.float64) - mm0) - ((sel1.astype(np.float64) - sel0) / raw_ranges))
                )),
                "bigru_target_std_delta_rms": rms(bigru_z[bigru_usable]),
                "minmax_scaled_absolute_delta_ratio": rms(mm1.astype(np.float64) - mm0) / rms(sel1.astype(np.float64) - sel0),
                "native_scale_used_columns": int(usable.sum()), "context_rows": n,
                "valid_peer_count": len(peers), "peer_changed_count": int(sum(max_peer[p] > DIM_TOL for p in peers)),
                "peer_max_abs": float(np.max(max_peer[peers], initial=0)),
                "peer_delta_rms": rms((embed[0] - clean_embedding[0])[peers]) if peers else None,
                "peer_differences": [{"key": key(source_rows[p]), "max_abs": float(max_peer[p]),
                                      "rms": rms(embed[0][p] - clean_embedding[0][p])} for p in peers],
            }
            metrics.append(record)
            features.append((raw0, raw1, normalized))
            for group in (variant["kind"], variant["variant_id"]):
                diff_arrays[group].append((np.abs(raw1.astype(np.float64) - raw0), np.abs(normalized)))
    if len(metrics) != len(pairs):
        raise ValueError("Every admitted Pitch/Timbre pair requires a layer trace")
    summary = {"role": "validation", "test_inputs_opened": False, "seeded_wavs_reextracted": len(metrics),
               "analysis_groups": dict(Counter(r["condition"] for r in metrics)),
               "objective_qc_exclusions": {f"{k[0]}/{k[1]}": n for k, n in sorted(rejected.items())},
               "clean_target_wav_replay_bitwise": True, "peer_descriptors_reused_bitwise": True,
               "full_dialogue_embeddings_recomputed": True, "bigru_archive_max_abs_difference": max(archive_diffs),
               "clean_compare_validation_sha256": minimal.RAW_SHA["validation"], "frontend": lane.proof,
               "signed_pilot_feature_index_sha256": sha256(AP / "MELD_feature_index.json")}
    with (stage / "layer_records.jsonl").open("x", encoding="utf-8") as stream:
        for row in metrics:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    np.savez_compressed(stage / "target_audio_descriptors.npz",
                        raw_clean=np.stack([t[0] for t in features]), raw_corrupted=np.stack([t[1] for t in features]),
                        case_id=[r["case_id"] for r in metrics], condition=[r["condition"] for r in metrics])
    write_json(stage / "layer_receipt.json", summary)
    selected = set(map(int, coordinates.tolist()))
    table = []
    for kind in KINDS:
        values = np.stack([sample[0] for sample in diff_arrays[kind]])
        units = np.stack([sample[1] for sample in diff_arrays[kind]])
        for i, feature in enumerate(names):
            table.append({"kind": kind, "original_column_zero_based": i, "feature": feature,
                          "kept_by_frozen_l2": i in selected, "pairs": len(values),
                          "pairs_abs_change_gt_1e_6": int((values[:, i] > DIM_TOL).sum()),
                          "mean_abs_native_change": float(values[:, i].mean()),
                          "median_abs_native_change": float(np.median(values[:, i])),
                          "mean_abs_clean_validation_std_change": float(units[:, i].mean()) if standard[i] > 0 else ""})
    write_csv(stage / "COMPARE_6373_FIELD_CHANGES.csv", table)
    print(f"Audited {len(metrics)} changed WAVs and full-context BiGRU replays, archive Δ={max(archive_diffs):.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=PRIVATE)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if stage != PRIVATE and PRIVATE not in stage.parents:
        raise ValueError("Write sensitive intermediates only under the ignored diagnostic stage")
    stage.mkdir(parents=True, exist_ok=True)
    if (stage / "layer_records.jsonl").exists():
        raise FileExistsError("Use a fresh private diagnostic output directory")
    run(stage, args.workers)


if __name__ == "__main__":
    main()
