"""Check the released IEMOCAP audio coordinates against PCM and openSMILE recipes."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as digest
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np
from scipy.optimize import linear_sum_assignment

from canonical_split.verify_split import read_pickle_slots
from extractor_reconstruction.audio.pipeline import (
    ASSETS, PROFILES, RELEASE_HASH, RELEASE_NAME, commands_assets, functionals,
    measure_row, preprocess, write_json, write_npz,
)
from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, REPO, open_gate, read_json, sha256, verify_arrays,
)


DATASET = "IEMOCAP"
ROLES = ("train", "validation")
RUNTIME = REPO / "features_reconstructed_v2/full_generation"
OUTPUT = REPO / "features_reconstructed_v2/av_rebuild_20261204/iemocap_audio"
V2_MANIFEST = REPO / "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json"
V2_MANIFEST_SHA = "bc4df148bd613ef9146096a69aaf6846ab46749ca029ec9576461d770ed5ee78"
REFERENCE = REPO / "data/IEMOCAP_features.pkl"
REFERENCE_SHA = "ceb5cc9a45d1792998438e27f86a12642320aa6315546e4425316140ea503fb3"
TOOLS = ASSETS / "open_smile_assets.json"
TOOLS_SHA = "5c04b073964ce8e81a0af9a72cf9146924ad4a41c1eec70c933a4555cf24affa"
FFMPEG_SHA = "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
STANDARD_FIELDS_SHA = "17a1b9e72fd0f3cef6119b41a4e7f3f7928adbe80d5b02ef4e28c2c9c297636c"
OLDER_ARCHIVE = "opensmile-3.0-linux-x64.tar.gz"
OLDER_ARCHIVE_SHA = "3bcf2cf063f2e9ebc5abd95c013424df968f3c57e2680275fac69ace8ef53591"
OLDER_ENGINE_SHA = "c62113aa7b35f974673227a3da930b2aeac6340562d69f4646ab54d36458ae01"
OLDER_RELEASE_URL = "https://github.com/audeering/opensmile/releases/tag/v3.0.0"
NORMALIZERS = ("affine", "zscore")
PARAMETER_NAMES = {"slope", "offset", "mean", "standard_deviation"}


def checked_file(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch at {path}")
    return path


def frozen_tools():
    known = read_json(checked_file(TOOLS, TOOLS_SHA))
    release = ASSETS / RELEASE_NAME
    ffmpeg, = [Path(path) for path, value in known["files"].items() if value == FFMPEG_SHA]
    current = commands_assets(release, ffmpeg)
    if current["files"] != known["files"]:
        raise ValueError("The frozen openSMILE configuration/include tree differs")
    return release, ffmpeg, current


def build_lines(executable):
    result = subprocess.run([str(executable), "-h"], capture_output=True, text=True, check=True)
    return [line.strip() for line in (result.stdout + result.stderr).splitlines()
            if "openSMILE version " in line or "Build date" in line]


def assets(older):
    release, ffmpeg, current = frozen_tools()
    archive = checked_file(older.parent / OLDER_ARCHIVE, OLDER_ARCHIVE_SHA)
    engine = checked_file(older / "bin/SMILExtract", OLDER_ENGINE_SHA)
    older_config = {
        str(path.relative_to(older)): sha256(path)
        for path in sorted((older / "config").rglob("*")) if path.is_file()
    }
    return release, ffmpeg, {
        "frozen": {"release_archive_sha256": RELEASE_HASH, "complete_tool_receipt_sha256": TOOLS_SHA,
                   "binary": build_lines(release / "bin/SMILExtract"), "ffmpeg_version": current["ffmpeg_version"],
                   "ffmpeg_sha256": FFMPEG_SHA, "sha256": current["files"]},
        "older": {"url": OLDER_RELEASE_URL, "github_asset_id": 27310206,
                  "archive_bytes": archive.stat().st_size, "archive_sha256": OLDER_ARCHIVE_SHA,
                  "binary_sha256": OLDER_ENGINE_SHA,
                  "binary": build_lines(engine),
                  "config_include_tree_sha256": older_config},
    }


def media_headers(rows):
    counts = Counter()
    for row in rows:
        with wave.open(row["audio_path"], "rb") as source:
            counts[(source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getcomptype())] += 1
    return [{"sample_rate_hz": rate, "channels": channels, "pcm_width_bytes": width, "compression": comp, "rows": n}
            for (rate, channels, width, comp), n in sorted(counts.items())]


def read_reference(groups):
    with checked_file(REFERENCE, REFERENCE_SHA).open("rb") as stream:
        ids, audio = read_pickle_slots(stream, (0, 4))
    values = {}
    for role, rows in groups.items():
        vectors = []
        for row in rows:
            dialogue, index = row["dialogue_id"], row["source_utterance_index"]
            if ids[dialogue][index] != row["utterance_id"] or len(ids[dialogue]) != len(audio[dialogue]):
                raise ValueError(f"Official IEMOCAP sequence mismatch at {dialogue}/{index}")
            vectors.append(audio[dialogue][index])
        vector = np.asarray(vectors)
        if vector.shape != (len(rows), 1582) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid IEMOCAP official cached audio at {role}")
        values[role] = vector
    return values


def read_frozen(runtime, role, rows, records, *, arrays_with_keys=False):
    proof = records["shards"][f"IEMOCAP/audio/{role}"]
    receipt = read_json(checked_file(runtime / proof["receipt"], proof["receipt_sha256"]))
    if (receipt["execution"]["profile"] != "is10" or receipt["execution"]["raw_field_sha256"] != STANDARD_FIELDS_SHA
            or receipt["feature_sha256"] != proof["sha256"] or receipt["execution"]["ffmpeg_sha256"] != FFMPEG_SHA):
        raise ValueError(f"Unexpected frozen IEMOCAP recipe at {role}")
    with np.load(checked_file(runtime / proof["path"], proof["sha256"]), allow_pickle=False) as stream:
        arrays = {field: stream[field] for field in stream.files}
    verify_arrays(arrays, DATASET, "audio", rows)
    if not arrays["valid"].all():
        raise ValueError(f"Unexpected missing rows in the frozen IS10 {role} shard")
    return arrays if arrays_with_keys else arrays["features"], proof


def duration_sample(rows, budget):
    ordered = sorted(range(len(rows)), key=lambda i: (
        rows[i]["utterance_end_seconds"] - rows[i]["utterance_start_seconds"],
        rows[i]["dialogue_id"], rows[i]["utterance_id"]))
    n = min(budget, len(ordered))
    return sorted(ordered[(2 * k + 1) * len(ordered) // (2 * n)] for k in range(n))


def summary(array):
    return {"shape": list(array.shape), "dtype": str(array.dtype), "nonzero_rows": int(np.any(array != 0, axis=1).sum()),
            "coordinate_mean_quantiles": quantiles(array.mean(axis=0, dtype=np.float64)),
            "coordinate_sd_quantiles": quantiles(array.std(axis=0, dtype=np.float64)),
            "row_l2_quantiles": quantiles(np.linalg.norm(array.astype(np.float64), axis=1))}


def quantiles(values):
    return np.quantile(values, (0.05, 0.5, 0.95)).tolist() if len(values) else []


def compare(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    delta = x - y
    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    correlations = np.divide(np.sum(x * y, axis=1), norms, out=np.zeros_like(norms), where=norms != 0)
    return {"mae": float(np.abs(delta).mean()), "rmse": float(np.sqrt(np.square(delta).mean())),
            "maximum_absolute_error": float(np.abs(delta).max()),
            "cosine_quantiles": quantiles(correlations[norms != 0]),
            "exact_rows": int(np.all(x == y, axis=1).sum()),
            "close_rows": int(np.isclose(x, y, atol=1e-5, rtol=1e-5).all(axis=1).sum())}


def scales(x, y):
    sx, sy = x.std(axis=0, dtype=np.float64), y.std(axis=0, dtype=np.float64)
    moving = (sx > 0) & (sy > 0)
    x, y = x.astype(np.float64), y.astype(np.float64)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    covariance = (x * y).mean(axis=0)
    return {"sd_ratio_official_to_frozen": quantiles(sy[moving] / sx[moving]),
            "same_index_pearson": quantiles(covariance[moving] / (sx[moving] * sy[moving])),
            "connected_nonconstant_fields": int(moving.sum())}


def fit_scalers(raw_train, official_train):
    x = raw_train.astype(np.float64)
    y = official_train.astype(np.float64)
    mean = x.mean(axis=0)
    mean_y = y.mean(axis=0)
    deviation = x.std(axis=0)
    if np.any(deviation == 0):
        raise ValueError("A frozen IS10 coordinate is constant on the Train fit cohort")
    slope = np.mean((x - mean) * (y - mean_y), axis=0) / deviation ** 2
    return {"mean": mean, "standard_deviation": deviation, "slope": slope, "offset": mean_y - slope * mean}


def transform(features, valid, parameters, method):
    if (method not in NORMALIZERS or features.dtype != np.float32 or features.shape != (valid.size, 1582)
            or valid.dtype != np.bool_ or valid.shape != (len(features),)):
        raise ValueError("Expected Canonical IS10 rows with an aligned validity vector")
    values = features[valid].astype(np.float64)
    if method == "affine":
        values = parameters["slope"] * values + parameters["offset"]
    else:
        values = (values - parameters["mean"]) / parameters["standard_deviation"]
    output = np.zeros_like(features)
    output[valid] = values
    if not np.isfinite(output).all():
        raise ValueError("The frozen audio map generated a non-finite descriptor")
    return output


def read_parameters(path, checksum):
    with np.load(checked_file(path, checksum), allow_pickle=False) as stream:
        params = {key: stream[key] for key in stream.files}
    if (set(params) != PARAMETER_NAMES
            or not all(value.dtype == np.float64 and value.shape == (1582,) and np.isfinite(value).all()
                       for value in params.values()) or np.any(params["standard_deviation"] <= 0)):
        raise ValueError("Invalid signed normalization parameters")
    return params


def verify_test_lock(path, checksum, normalization_receipt, parameter_sha):
    lock = read_json(checked_file(path, checksum))
    lane = lock.get("lanes", {}).get("IEMOCAP/audio", {})
    if (lock.get("status") != "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE"
            or lock.get("canonical_sha256") != CANONICAL_SHA
            or lock.get("downstream_selection_count") != 80 or lock.get("test_labels_accessed") is not False
            or lane.get("approved") is not True or lane.get("weight_sha256") != parameter_sha
            or lane.get("validation_receipt_sha256") != sha256(normalization_receipt)
            or lane.get("code_sha256") != sha256(__file__)):
        raise ValueError("Test inference requires the frozen label-free media permit for the signed IS10 map")


def apply_shard(runtime, role, method, parameters, parameter_sha, output):
    gate, grouped = open_gate(runtime)
    rows = grouped[DATASET, role]
    manifest = read_json(checked_file(V2_MANIFEST, V2_MANIFEST_SHA))
    arrays, raw_proof = read_frozen(runtime, role, rows, manifest, arrays_with_keys=True)
    arrays["features"] = transform(arrays["features"], arrays["valid"], parameters, method)
    verify_arrays(arrays, DATASET, "audio", rows)
    write_npz(output, **arrays)
    receipt = {
        "role": role, "dataset": DATASET, "method": method, "fit_role": "train",
        "normalizer_sha256": parameter_sha, "raw_shard_sha256": raw_proof["sha256"],
        "output_sha256": sha256(output), "shape": list(arrays["features"].shape),
        "canonical_sha256": gate["canonical_sha256"], "test_labels_accessed": False,
    }
    write_json(output.with_suffix(".json"), receipt)
    return arrays["features"], receipt


def normalize(runtime, output):
    gate, grouped = open_gate(runtime)
    rows = {role: grouped[DATASET, role] for role in ROLES}
    official = read_reference(rows)
    manifest = read_json(checked_file(V2_MANIFEST, V2_MANIFEST_SHA))
    raw, proof = read_frozen(runtime, "train", rows["train"], manifest)
    parameters = fit_scalers(raw, official["train"])
    asset = output / "IS10_TRAIN_NORMALIZATION.npz"
    write_npz(asset, **parameters)
    parameter_sha = sha256(asset)
    receipt = {
        "fit_role": "train", "fit_rows": len(raw), "canonical_sha256": gate["canonical_sha256"],
        "official_cache_sha256": REFERENCE_SHA, "fit_raw_shard_sha256": proof["sha256"],
        "descriptor_fields_sha256": STANDARD_FIELDS_SHA, "normalizer_sha256": parameter_sha,
        "code_sha256": sha256(__file__), "candidate_recipes": {}, "test_data_and_labels_accessed": False,
    }
    for method in NORMALIZERS:
        receipt["candidate_recipes"][method] = {}
        for role in ROLES:
            values, evidence = apply_shard(runtime, role, method, parameters, parameter_sha,
                                           output / method / f"{role}.npz")
            evidence["vs_official"] = compare(values, official[role])
            receipt["candidate_recipes"][method][role] = evidence
    write_json(output / "NORMALIZATION_RECEIPT.json", receipt)


def extract_wav(wav, expected_sha, parameters, parameter_sha, method, output):
    release, ffmpeg, _ = frozen_tools()
    row = {"audio_path": str(wav), "utterance_id": wav.stem, "audio_sha256": expected_sha}
    with tempfile.TemporaryDirectory(prefix="iemocap-frozen-smile-") as scratch:
        fields, values, source_sha, why = measure_row(row, release, ffmpeg, "is10", scratch)
    if fields is not None and digest("\n".join(fields).encode()).hexdigest() != STANDARD_FIELDS_SHA:
        raise ValueError("The frozen raw IEMOCAP field fingerprint changed")
    valid = np.asarray([not why], dtype=bool)
    features = np.zeros((1, 1582), dtype=np.float32) if values is None else values[None, :]
    output_values = transform(features, valid, parameters, method)
    write_npz(output, features=output_values, valid=valid, missing_reason=np.asarray([why]),
              input_sha256=np.asarray([source_sha]))
    write_json(output.with_suffix(".json"), {
        "normalizer_sha256": parameter_sha, "output_sha256": sha256(output), "source_sha256": source_sha,
        "codec": "signed PCM16 mono at 16000 Hz", "extractor": "audEERING v3.0.2 IS10_paraling.conf",
        "fields_sha256": STANDARD_FIELDS_SHA, "normalizer": method, "valid": bool(valid[0]), "missing_reason": why,
    })


def coordinate_diagnostic(train, official_train, validation, official_validation):
    train_x, train_y = train.astype(np.float64), official_train.astype(np.float64)
    mx, my = train_x.mean(axis=0), train_y.mean(axis=0)
    train_x -= mx
    train_y -= my
    lx, ly = np.linalg.norm(train_x, axis=0), np.linalg.norm(train_y, axis=0)
    divisor = lx[:, None] * ly
    similarity = np.divide(train_x.T @ train_y, divisor, out=np.zeros_like(divisor), where=divisor > 0)
    left, right = linear_sum_assignment(np.abs(similarity), maximize=True)
    slope = np.divide(np.sum(train_x * train_y, axis=0), lx ** 2, out=np.zeros_like(lx), where=lx != 0)
    affine = (validation - mx) * slope + my
    return {"fit_role": "train", "assessment_role": "validation",
            "assignment_same_index_fields": int(np.sum(left == right)), "fields": len(left),
            "train_affine_slope_quantiles": quantiles(slope),
            "validation_after_train_affine_diagnostic_only": compare(affine, official_validation)}


def pcm(path):
    with wave.open(str(path), "rb") as stream:
        payload = stream.readframes(stream.getnframes())
    frames = np.frombuffer(payload, dtype="<i2")
    active = np.flatnonzero(frames)
    return payload, {"total_frames": len(frames), "zero_frames": int((frames == 0).sum()),
                     "first_nonzero": int(active[0]) if active.size else None,
                     "last_nonzero": int(active[-1]) if active.size else None}


def run_row(row, release, ffmpeg, older):
    source = checked_file(Path(row["audio_path"]), row["audio_sha256"])
    with tempfile.TemporaryDirectory(prefix="iemocap-pcm-") as temp:
        scratch = Path(temp)
        converted = scratch / "pcm.wav"
        preprocess(source, converted, ffmpeg)
        raw_wave, zeros = pcm(source)
        converted_wave, converted_zeros = pcm(converted)
        recipes = {
            "frozen_standard_302": (release, "is10", converted),
            "native_pcm_standard_302": (release, "is10", source),
            "legacy_compat_302": (release, "is10_compat", converted),
            "standard_300": (older, "is10", converted),
            "legacy_compat_300": (older, "is10_compat", converted),
        }
        samples = {}
        for name, (binary, profile, wav) in recipes.items():
            fields, vector = functionals(binary, profile, wav, scratch / f"{name}.csv")
            samples[name] = (fields, vector)
        return samples, {"raw_wav_sha256": row["audio_sha256"], "converted_wav_sha256": sha256(converted),
                         "raw_pcm_sha256": digest(raw_wave).hexdigest(), "converted_pcm_sha256": digest(converted_wave).hexdigest(),
                         "same_pcm": raw_wave == converted_wave, "raw_silence": zeros,
                         "same_silence": zeros == converted_zeros}


def evaluate_role(rows, v2, official, output, tools, workers):
    release, ffmpeg, older = tools
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda row: run_row(row, release, ffmpeg, older), rows))
    first = results[0][0]
    audit = {}
    for name, (fields, _) in first.items():
        if not all(result[0][name][0] == fields for result in results):
            raise ValueError(f"Unstable field order for {name}")
        values = np.stack([result[0][name][1] for result in results])
        path = output / f"{name}.npz"
        write_npz(path, features=values, columns=np.asarray(fields),
                  dialogue_id=np.asarray([row["dialogue_id"] for row in rows]),
                  utterance_id=np.asarray([row["utterance_id"] for row in rows]),
                  source_utterance_index=np.asarray([row["source_utterance_index"] for row in rows]),
                  source_wav_sha256=np.asarray([result[1]["raw_wav_sha256"] for result in results]),
                  normalized_wav_sha256=np.asarray([result[1]["converted_wav_sha256"] for result in results]))
        standard = first["frozen_standard_302"][0]
        audit[name] = {"sha256": sha256(path), "fields_sha256": digest("\n".join(fields).encode()).hexdigest(),
                       "same_field_names_as_frozen": len(set(fields) & set(standard)),
                       "same_field_positions_as_frozen": sum(a == b for a, b in zip(fields, standard)),
                       "statistics": summary(values), "vs_v2": compare(values, v2), "vs_official": compare(values, official)}
    if (audit["frozen_standard_302"]["fields_sha256"] != STANDARD_FIELDS_SHA
            or audit["frozen_standard_302"]["vs_v2"]["exact_rows"] != len(rows)):
        raise ValueError("Re-extracted standard IS10 is incompatible with the previous frozen feature space")
    pcm_records = [result[1] for result in results]
    write_json(output / "pcm_audit.json", [
        {"dialogue_id": row["dialogue_id"], "utterance_id": row["utterance_id"],
         "source_utterance_index": row["source_utterance_index"], **record}
        for row, record in zip(rows, pcm_records)
    ])
    return {"rows": len(rows), "pcm_audit_sha256": sha256(output / "pcm_audit.json"),
            "same_pcm_rows": sum(record["same_pcm"] for record in pcm_records),
            "same_zero_and_edge_silence_counts": sum(record["same_silence"] for record in pcm_records),
            "fully_silent_rows": sum(record["raw_silence"]["first_nonzero"] is None for record in pcm_records),
            "candidates": audit}


def audit(args):
    if args.rows_per_role < 2 or args.workers < 1:
        raise ValueError("Use a positive worker budget and at least two utterances per role")
    args.output.mkdir(parents=True, exist_ok=False)
    os.chdir(args.output)
    gate, rows = open_gate(args.runtime)
    groups = {role: rows[DATASET, role] for role in ROLES}
    manifest = read_json(checked_file(V2_MANIFEST, V2_MANIFEST_SHA))
    with_reference = read_reference(groups)
    older = args.older_release.resolve()
    release, ffmpeg, provenance = assets(older)
    frozen = {}
    report = {"dataset": DATASET, "roles": {}, "test_media_and_labels_used": False,
              "canonical_sha256": gate["canonical_sha256"], "signed_input_sha256": gate["inference_input_sha256"],
              "published_audio_slot": 4, "published_sha256": REFERENCE_SHA, "frozen_v2_manifest_sha256": V2_MANIFEST_SHA,
              "driver_sha256": sha256(__file__), "tool_provenance": provenance,
              "sampling": "deterministic equal-duration-rank sampling, same input and original identity for every candidate"}
    for role, group in groups.items():
        frozen[role], frozen_proof = read_frozen(args.runtime, role, group, manifest)
        reference = with_reference[role]
        print(f"{role}: validated {len(group)} released and rebuilt pairs", flush=True)
        sampled = duration_sample(group, args.rows_per_role)
        part = args.output / role
        report["roles"][role] = {
            "full_media_headers": media_headers(group), "role_frozen_source": frozen_proof,
            "full_reference": summary(reference), "full_frozen": summary(frozen[role]),
            "full_comparison": compare(frozen[role], reference), "full_scale_and_column_diagnostic": scales(frozen[role], reference),
            "matched_raw_wav_diagnostic": evaluate_role(
                [group[index] for index in sampled], frozen[role][sampled], reference[sampled], part,
                (release, ffmpeg, older), args.workers)}
    with tempfile.TemporaryDirectory(prefix="iemocap-is13-") as scratch:
        path = Path(scratch)
        row = groups["train"][0]
        fields, vector = functionals(release, "compare", checked_file(Path(row["audio_path"]), row["audio_sha256"]),
                                     path / "compare.csv")
        report["appendix_is13_interface_only"] = {"shape": list(vector.shape),
            "fields_sha256": digest("\n".join(fields).encode()).hexdigest(), "raw_wav_sha256": row["audio_sha256"],
            "ranked_as_cmerc_candidate": False}
    report["coordinated_scale_diagnostic"] = coordinate_diagnostic(
        frozen["train"], with_reference["train"], frozen["validation"], with_reference["validation"])
    write_json(args.output / "IEMOCAP_AUDIO_RECONSTRUCTION_RECEIPT.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="audit", choices=("audit", "fit", "apply", "wav"))
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--older-release", type=Path, default=OUTPUT / "assets/opensmile-3.0-linux-x64")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows-per-role", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--normalizer", type=Path)
    parser.add_argument("--normalizer-sha256")
    parser.add_argument("--method", choices=NORMALIZERS, default="affine")
    parser.add_argument("--role", choices=(*ROLES, "test"))
    parser.add_argument("--media-permit", type=Path)
    parser.add_argument("--media-permit-sha256")
    parser.add_argument("--normalization-receipt", type=Path)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--wav-sha256")
    args = parser.parse_args()
    args.output, args.runtime, args.older_release = args.output.resolve(), args.runtime.resolve(), args.older_release.resolve()
    if args.mode == "audit":
        audit(args)
        return
    if args.mode == "fit":
        args.output.mkdir(parents=True, exist_ok=False)
        normalize(args.runtime, args.output)
        return
    if not args.normalizer or not args.normalizer_sha256:
        parser.error("Supply the frozen parameters and their SHA-256")
    if args.output.suffix != ".npz":
        parser.error("Use an .npz output path")
    parameters = read_parameters(args.normalizer, args.normalizer_sha256)
    if args.mode == "apply":
        if not args.role:
            parser.error("Specify the role whose signed raw shard is being transformed")
        if args.role == "test":
            if not all((args.media_permit, args.media_permit_sha256, args.normalization_receipt)):
                parser.error("Test requires a frozen media permit, its SHA-256, and the Train normalization receipt")
            verify_test_lock(args.media_permit, args.media_permit_sha256, args.normalization_receipt, args.normalizer_sha256)
        apply_shard(args.runtime, args.role, args.method, parameters, args.normalizer_sha256, args.output)
        return
    if not args.wav:
        parser.error("Specify the source WAV")
    wav = args.wav.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output.parent)
    extract_wav(wav, args.wav_sha256, parameters, args.normalizer_sha256, args.method, args.output)


if __name__ == "__main__":
    main()
