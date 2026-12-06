"""Execute the six registered visual edits on Validation speaker-aligned face crops."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
from tempfile import mkdtemp
from time import monotonic

import numpy as np

from audio_visual_reconstruction import downstream_data as graph
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256
from text_adjective_masking_pilot.assets import open_validation, row_key
from visual_pilot.crops import (_sha_json, _verify_video_bytes, extract_iemocap, frozen_encoder,
                               write_review)
from visual_pilot.pixels import CONDITIONS, apply_condition, require_frozen_normalization

LOCAL = Path(__file__).resolve().parent / "local"
BASE = "21e3c0b64a64ab41855c3c74bc40b56a16e04b02"
VISUAL_TOLERANCE = 1e-5
CONTEXT_FIELDS = ("dialogue_id", "utterance_id", "source_utterance_index")
FRAME_SHAPE = (64, 64)
WIDTH = 342
V2 = REPO / "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json"
V2_RUNTIME = REPO / "features_reconstructed_v2/full_generation"


def write_json_atomic(path, value):
    temporary = path.with_suffix(".pending")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def signed_rows(dataset):
    """Rebuild the signed Validation join without selecting a Pilot quota."""
    data, overall = open_validation()
    current = data[dataset]
    canonical = current["canonical_rows"]
    alignment_sha, aligned = graph.read_manifest(Path(current["group"]["aligned"]))
    spec = aligned["sources"][f"{dataset}/visual"]["validation"]
    with np.load(graph.matches(spec), allow_pickle=False) as shard:
        index = "source_utterance_index" if "source_utterance_index" in shard else "utterance_index"
        frozen = dict(zip(zip(shard["dialogue_id"].tolist(), shard["utterance_id"].tolist(),
                              shard[index].tolist(), strict=True),
                          zip(shard["input_sha256"].tolist(), shard["valid"].tolist(),
                              shard["features"], strict=True), strict=True))
    model_visual = {}
    for item in current["items"]:
        keys = [(item["dialogue_id"], utt, position)
                for utt, position in zip(item["utterance_ids"], item["utterance_indices"], strict=True)]
        for key, valid, features in zip(keys, item["valid"]["visual"].numpy(),
                                        item["features"]["visual"].numpy(), strict=True):
            if key in model_visual:
                raise ValueError("Duplicate frozen downstream visual identity")
            model_visual[key] = (valid, features)
    if len(canonical) != len(frozen) or len(frozen) != len(model_visual):
        raise ValueError("Validation visual roster does not match the two frozen feature views")

    rows, reference, excluded = [], [], Counter()
    for row in canonical:
        if row["dataset"] != dataset or row["split"] != "validation":
            raise ValueError("Only signed Canonical Validation may be processed")
        key = row_key(row)
        media_key = (*key[:2], row[index])
        media_hash, raw_ok, raw_values = frozen[media_key]
        model_ok, model_values = model_visual[key]
        if (media_hash != (row["video_sha256"] or "")
                or (model_ok and (not raw_ok or not np.array_equal(raw_values, model_values)))):
            raise ValueError("Frozen visual media or values failed signed input join")
        if row["label"] is None:
            excluded["UNKNOWN_LABEL"] += 1
        elif not row["video_path"]:
            excluded["MISSING_SIGNED_VIDEO"] += 1
        elif not raw_ok:
            excluded["FROZEN_REBUILT_VISUAL_INVALID"] += 1
        elif not model_ok:
            excluded["FROZEN_COMMON_VISUAL_INVALID"] += 1
        else:
            rows.append({**row, "case_id": f"{dataset.lower()}-{len(rows)+1:04d}"})
            reference.append(model_values)

    if len(rows) != {"IEMOCAP": 600, "MELD": 421}[dataset]:
        raise ValueError("Full-Validation eligible visual roster changed since the protocol audit")
    return canonical, rows, np.stack(reference), {
        "validation_utterances": len(canonical),
        "eligible_known_common_valid": len(rows),
        "eligible_dialogues": len({row["dialogue_id"] for row in rows}),
        "pre_edit_exclusions": dict(excluded),
        "canonical_sha256": overall["canonical_split_sha256"],
        "frozen_alignment_sha256": alignment_sha,
        "rebuilt_validation_visual_sha256": spec["sha256"],
        "signed_train_validation_roster_sha256": overall["raw_roster_sha256"],
    }


def meld_crops(canonical, rows, stage):
    """Reuse the full, original signed matcher archive and its saved crop boundaries."""
    from extractor_reconstruction_v2.full_generation.meld_visual import embeddings as original

    _verify_video_bytes(rows)
    _, asset_hashes = original.checked_assets()
    receipt = read_json(V2)["shards"]["MELD/visual/validation"]["execution"]
    historical = V2_RUNTIME / "meld_visual/parity_validation"
    if (sha256(historical / "raw.json") != receipt["raw_matcher_receipt_sha256"]
            or asset_hashes != receipt["frozen_assets"]):
        raise ValueError("MELD Validation speaker-match frame archive no longer has its original signature")

    # The existing strict read_crops verifier expects the original directory structure.
    virtual_root = stage / "meld_frozen"
    raw_archive = virtual_root / "meld_visual/validation"
    raw_archive.parent.mkdir(parents=True, exist_ok=True)
    if not raw_archive.is_symlink():
        raw_archive.symlink_to(historical.resolve(), target_is_directory=True)
    if raw_archive.resolve() != historical.resolve():
        raise ValueError("MELD archive link no longer references the signed Validation crop archive")

    projected = [{name: row[name] for name in original.INPUT_FIELDS} for row in canonical]
    all_crops, offsets, reasons, raw_receipt = original.read_crops(
        virtual_root, "validation", projected, asset_hashes)
    signed_index = {row_key(row): i for i, row in enumerate(canonical)}
    selected = []
    for row in rows:
        i = signed_index[row_key(row)]
        a, b = offsets[i:i+2]
        selected.append((all_crops[a:b], {
            "case_id": row["case_id"], "speaker": row["speaker"], "video_sha256": row["video_sha256"],
            "missing_reason": str(reasons[i]), "raw_archive_offsets": [int(a), int(b)],
            "source_key": list(row_key(row)), "raw_archive_receipt_sha256": sha256(historical / "raw.json"),
        }))
    return selected, {
        "source": "original_signed_full_validation_speaker_match_crop_archive",
        "raw_archive_receipt_sha256": receipt["raw_matcher_receipt_sha256"],
        "raw_member_count": len(raw_receipt["members"]),
        "raw_archive_rows": len(canonical),
        "raw_archive_frames": len(all_crops),
        "raw_cv2": raw_receipt["opencv"],
        "raw_numpy": raw_receipt["numpy"],
        "frontend_sha256": asset_hashes,
    }


def frame_valid(row, frames, track):
    if (frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[1:] != FRAME_SHAPE
            or track["case_id"] != row["case_id"] or track["speaker"] != row["speaker"]
            or track["video_sha256"] != row["video_sha256"]):
        raise ValueError("Frozen visual crop peer identity, source hash or shape changed")
    if bool(len(frames)) == bool(track["missing_reason"]):
        raise ValueError("Frozen visual crop frame count and missing reason disagree")
    if "frame_indices" in track:
        indices = np.asarray(track["frame_indices"], dtype=np.int64)
        if (len(indices) != len(frames) or np.any(indices < 0)
                or np.any(indices >= track["sampled_frames"]) or np.any(np.diff(indices) <= 0)):
            raise ValueError("Unexpected change in IEMOCAP frozen direct track frame index")
    return bool(len(frames))


def record_failure(row, condition, reason, **fields):
    return {"key": list(row_key(row)), "label": row["label"], "condition": condition,
            "valid": False, "reason": reason, "clean_sha256": None, "edited_sha256": None,
            "start": None, "stop": None, "feature_keys": [], **fields}


def condition_embeddings(name, blocks, offsets, forward, repeat_all):
    edits, receipts = [], []
    for block in blocks:
        edited, receipt = apply_condition(block, name)
        replay, compare = apply_condition(block, name)
        if (edited.shape != block.shape or compare != receipt
                or not np.array_equal(replay, edited)):
            raise ValueError("Visual pixel replay changed its frozen grid or recipe")
        edits.append(edited)
        receipts.append(receipt)
    alternate_pixels = np.concatenate(edits)
    recorded = forward(alternate_pixels, offsets)
    if repeat_all and not np.array_equal(recorded, forward(alternate_pixels, offsets), equal_nan=True):
        raise ValueError("Edited frozen DenseFace forward changed across repetitions")
    return alternate_pixels, recorded, receipts


def meld_forward_job(args):
    from extractor_reconstruction_v2.full_generation.meld_visual import embeddings as original

    path, offsets, first, last = args
    original.FRAMES = np.load(path, mmap_mode="r", allow_pickle=False)
    original.OFFSETS = offsets
    return original.part_embedding((first, last))


class PartitionedMeldForward:
    """Apply the original CPU encoder at unchanged global 16-frame boundaries."""

    def __init__(self, workers, stage, weights):
        from extractor_reconstruction_v2.full_generation.meld_visual import embeddings as original

        paths, expected = original.checked_assets()
        if expected != weights["frozen_assets"]:
            raise ValueError("Partitioned MELD inference changed its original frozen assets")
        self.stage = stage
        self.workers = workers
        self.sweep = 0
        gray = read_json(paths["meld_visual_config"])["gray_normalization"]
        self.pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"), initializer=original.init_worker,
            initargs=(paths["meld_visual_weights"], weights["weight_sha256"], gray))
        self.repeat_samples = []

    def __call__(self, frames, offsets):
        n = len(offsets) - 1
        width = 32
        path = self.stage / f"frames_{self.sweep}.npy"
        self.sweep += 1
        with path.open("xb") as stream:
            np.save(stream, frames, allow_pickle=False)
        spans = [(path, offsets, i, min(i + width, n)) for i in range(0, n, width)]
        probes = np.unique(np.linspace(0, n - 1, min(12, n), dtype=int))
        replay = [(path, offsets, int(i), int(i) + 1) for i in probes]
        parts = list(self.pool.map(meld_forward_job, [*spans, *replay], chunksize=1))
        all_rows = np.concatenate(parts[:len(spans)])
        repeated = np.concatenate(parts[len(spans):])
        if not np.array_equal(all_rows[probes], repeated, equal_nan=True):
            raise ValueError("Partitioned MELD DenseFace replay changed the sampled frozen features")
        self.repeat_samples.append(len(probes))
        path.unlink()
        return all_rows

    def shutdown(self):
        self.pool.shutdown(wait=True)


def publish(dataset, rows, reference, crops, base_proof, crop_proof, stage, started,
            *, frozen=None, repeat_all=True):
    retained, retained_index, failures = [], [], []
    for i, (row, (pixels, track)) in enumerate(zip(rows, crops, strict=True)):
        if frame_valid(row, pixels, track):
            retained.append((row, pixels, track))
            retained_index.append(i)
        else:
            failures.extend(record_failure(row, name, track["missing_reason"]) for name in CONDITIONS)
    if not retained:
        raise ValueError("No frozen direct target tracks passed raw crop validation")

    selected_rows, blocks, tracks = zip(*retained, strict=True)
    offsets = np.r_[0, np.cumsum([len(x) for x in blocks], dtype=np.int64)]
    original = np.concatenate(blocks)
    forward, weights = frozen or frozen_encoder(dataset)
    require_frozen_normalization(weights["gray_mean"], weights["gray_std"])
    clean = forward(original, offsets)
    signed = reference[retained_index]
    absolute = np.max(np.abs(clean.astype(np.float64) - signed), axis=1)
    clean_ok = np.isfinite(clean).all(axis=1) & np.any(clean != 0, axis=1) & (absolute <= VISUAL_TOLERANCE)
    if clean.dtype != np.float32 or clean.shape != (len(retained), WIDTH):
        raise ValueError("Malformed frozen Clean DenseFace return")
    if repeat_all and not np.array_equal(clean[clean_ok], forward(original, offsets)[clean_ok]):
        raise ValueError("Clean replay changed the frozen DenseFace result")
    print(f"{dataset}: {int(clean_ok.sum())}/{len(rows)} signed Clean features matched", flush=True)

    record_lookup = {}
    output_rows = []
    physical = {}
    count = Counter()
    pixels_file = stage / f"{dataset}_visual_pixels.npz"
    feature_file = stage / f"{dataset}_visual.npy"
    clean_file = stage / f"{dataset}_visual_clean_pixels.npz"
    track_file = stage / f"{dataset}_visual_tracks.json"
    review_file = stage / f"{dataset}_VISUAL_HUMAN_REVIEW.csv"

    edited_pixels = {}
    entries = [{"case_id": row["case_id"], "variants": []} for row in selected_rows]
    track_hashes = [_sha_json(track) for track in tracks]
    for name in CONDITIONS:
        alternate_pixels, alternate, edit_receipts = condition_embeddings(
            name, blocks, offsets, forward, repeat_all)
        if alternate.dtype != np.float32 or alternate.shape != clean.shape:
            raise ValueError("Malformed edited DenseFace return")
        for i, (row, vector, receipt, track_sha) in enumerate(
                zip(selected_rows, alternate, edit_receipts, track_hashes, strict=True)):
            clean_sha, edited_sha = receipt["clean_pixels_sha256"], receipt["edited_pixels_sha256"]
            key = row_key(row)
            delta = (float(np.abs(vector.astype(np.float64) - clean[i]).max())
                     if np.isfinite(vector).all() and np.isfinite(clean[i]).all() else None)
            reason = (
                "CLEAN_VISUAL_REPLAY_OUTSIDE_TOLERANCE" if not clean_ok[i]
                else "INVALID_OR_ZERO_VISUAL_EMBEDDING" if delta is None or not np.any(vector)
                else "NO_EFFECTIVE_PIXEL_OR_EMBEDDING_CHANGE" if (
                    not receipt["changed_frames"] or clean_sha == edited_sha or not delta
                    or np.array_equal(vector, signed[i])) else ""
            )
            if reason:
                record = record_failure(row, name, reason)
                record.update(clean_sha256=clean_sha, edited_sha256=edited_sha)
            else:
                physical_key = (key, edited_sha)
                if physical_key not in physical:
                    physical[physical_key] = len(output_rows)
                    output_rows.append(vector.copy())
                index = physical[physical_key]
                if not np.array_equal(vector, output_rows[index]):
                    raise ValueError("Identical visual input hashes produced distinct feature vectors")
                record = {"key": list(key), "label": row["label"], "condition": name,
                          "valid": True, "reason": "", "clean_sha256": clean_sha, "edited_sha256": edited_sha,
                          "start": index, "stop": index + 1, "feature_keys": [list(key)]}
                count[name] += 1
            record.update(source_video_sha256=row["video_sha256"], source_frame_identity_sha256=track_sha,
                          target_embedding_max_abs_delta=delta, crop_frames=len(blocks[i]),
                          changed_frames=receipt["changed_frames"])
            entries[i]["variants"].append({"variant_id": name, "valid": record["valid"],
                                           "reason": record["reason"]})
            record_lookup[key, name] = record
        edited_pixels[name] = alternate_pixels
        print(f"{dataset}: {name} {count[name]}/{len(rows)} valid", flush=True)

    record_lookup.update({(tuple(record["key"]), record["condition"]): record for record in failures})
    records = [record_lookup[row_key(row), condition] for row in rows for condition in CONDITIONS]
    if len({(tuple(row["key"]), row["condition"]) for row in records}) != len(records):
        raise ValueError("Coverage records are not unique")
    for path in (pixels_file, feature_file, clean_file, track_file, review_file):
        if path.exists():
            raise FileExistsError(path)
    with clean_file.open("xb") as stream:
        np.savez(stream, gray=original, offsets=offsets)
    with pixels_file.open("xb") as stream:
        np.savez(stream, **edited_pixels, offsets=offsets)
    with feature_file.open("xb") as stream:
        np.save(stream, np.stack(output_rows), allow_pickle=False)
    write_json_atomic(track_file, {"tracks": tracks, "frame_order_unchanged_all_conditions": True})
    write_review(review_file, selected_rows, entries, offsets, clean_file.name, pixels_file.name)
    archives = {file.name: sha256(file) for file in (feature_file, clean_file, pixels_file, track_file, review_file)}
    result = {
        "dataset": dataset, "role": "validation", "modality": "visual", "records": records,
        "test_inputs_opened": False, "human_review_status": "PENDING_HUMAN_REVIEW",
        "evidence": {
            **base_proof, **crop_proof, "encoder": weights, "conditions": list(CONDITIONS),
            "technical_pass_rows_by_condition": dict(count),
            "raw_crops_passed": len(retained), "clean_features_passed": int(clean_ok.sum()),
            "clean_feature_max_abs_error": float(absolute[np.isfinite(absolute)].max(initial=0)),
            "clean_feature_tolerance": VISUAL_TOLERANCE, "clean_edited_replay_bitwise": True,
            "denseface_repeat_scope": ("all_valid_tracks" if repeat_all else
                                       "12_evenly_spaced_rows_per_condition_exact_16_frame_boundaries"),
            "denseface_repeat_counts_per_sweep": ([len(retained)] * (1 + len(CONDITIONS)) if repeat_all
                                                else forward.repeat_samples),
            "cpu_batch_partition_workers": 0 if repeat_all else forward.workers,
            "source_frames": len(original), "actual_distinct_feature_rows": len(output_rows),
            "fixed_original_speaker_track_frames_order_and_availability": True,
            "original_container_and_other_modalities_unmodified": True,
            "private_artifacts_sha256": archives, "elapsed_seconds": round(monotonic() - started, 2),
        },
    }
    write_json_atomic(stage / f"{dataset}_visual.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("IEMOCAP", "MELD"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cpu-part-workers", type=int, default=10)
    parser.add_argument("--stage", type=Path, default=LOCAL)
    args = parser.parse_args()
    stage = args.stage.resolve()
    if not stage.is_relative_to(LOCAL.resolve()) or args.workers < 1 or not 1 <= args.cpu_part_workers <= 12:
        raise ValueError("Visual outputs must remain within ignored local project outputs")
    stage.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (stage / f"{args.dataset}_visual.json").exists():
        raise FileExistsError("This full-Validation visual lane has already completed")
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], cwd=REPO, check=True)
    started = monotonic()
    canonical, rows, reference, base_proof = signed_rows(args.dataset)
    print(f"{args.dataset}: {len(rows)} eligible signed visual targets", flush=True)
    if args.dataset == "IEMOCAP":
        crops, crop_proof = extract_iemocap(rows, args.workers)
        crop_proof["source"] = "deterministic_frozen_direct_track_replay_from_original_avi"
    else:
        crops, crop_proof = meld_crops(canonical, rows, stage)
    print(f"{args.dataset}: loaded {sum(len(frames) for frames, _ in crops)} frozen Clean frames", flush=True)
    if args.dataset == "IEMOCAP":
        publish(args.dataset, rows, reference, crops, base_proof, crop_proof, stage, started)
    else:
        _, weights = frozen_encoder(args.dataset)
        intermediate = Path(mkdtemp(prefix="meld_cpu_worker_frames_", dir=stage))
        print(f"MELD: {args.cpu_part_workers} CPU workers × 2 threads; global 16-frame batch boundaries "
              "and original utterance pooling; 12 exact repeat samples per sweep", flush=True)
        forward = PartitionedMeldForward(args.cpu_part_workers, intermediate, weights)
        try:
            publish(args.dataset, rows, reference, crops, base_proof, crop_proof, stage, started,
                    frozen=(forward, weights), repeat_all=False)
        finally:
            forward.shutdown()


if __name__ == "__main__":
    main()
