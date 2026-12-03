"""Recover and load the official IEMOCAP DenseFace lane by signed utterance ID."""
import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from canonical_split.verify_split import check_partition, ordered_split_sha256, read_pickle_slots, read_verified_source
from downstream_v2.data import FEATURE_MANIFEST_SHA, prepare_dialogues
from downstream_v2.run import FEATURES, MANIFEST, REPO
from extractor_reconstruction.prepare_inputs import TRANSCRIPT, text_file
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, KEYS, ROLE, open_gate, read_json, sha256, verify_arrays, write_json


DATASET = "IEMOCAP"
VISUAL_WIDTH = 342
C100_ROOT = REPO / "features_reconstructed_v2/denseface_20261203"
ALIGNED = C100_ROOT / "aligned"
ALIGNMENT_RECEIPT = "ALIGNMENT_RECEIPT.json"
ALIGNMENT_SEAL = "ALIGNMENT_RECEIPT.sha256"
ARMS = ("c100", "denseface")
PUBLISHED_VISUAL = "IEMOCAP_features.pkl"
PUBLISHED_SPLIT = "iemocap_features_roberta.pkl"
CANONICAL = REPO / "canonical_split/canonical_split_manifest.json"


def published_lanes(feature_dir, spec):
    """Read only the selected data slots from two byte-verified release containers."""
    slots, checked_raw = read_verified_source(feature_dir / PUBLISHED_VISUAL, spec["source_files"][PUBLISHED_VISUAL],
                                              lambda stream: read_pickle_slots(stream, (0, 1, 5, 7, 8)))
    roles, checked_roberta = read_verified_source(feature_dir / PUBLISHED_SPLIT, spec["source_files"][PUBLISHED_SPLIT],
                                                  lambda stream: read_pickle_slots(stream, (7, 9, 8)))
    ids, speakers, visual, raw_train, raw_test = slots
    if set(speakers) != set(ids) or set(visual) != set(ids):
        raise ValueError("Released visual, speaker and identity dialogues differ")
    release_splits = dict(zip(ROLE, roles))
    partition = check_partition(release_splits, set(ids), DATASET)
    if (any(not isinstance(ordered, list) or ordered != spec["splits"][role]["dialogue_ids"]
            for role, ordered in release_splits.items())
            or ordered_split_sha256(release_splits) != spec["ordered_split_sha256"]
            or len(raw_train) != 120 or len(raw_test) != 31
            or set(raw_train) != set(release_splits["train"]) | set(release_splits["validation"])
            or set(raw_test) != set(release_splits["test"])):
        raise ValueError("Official split identity or order differs from the Canonical freeze")
    checked_raw.update(slot_utterance_ids=0, slot_speakers=1, slot_visual=5, slot_train_pool=7, slot_test_pool=8)
    checked_roberta.update(slot_train=7, slot_validation=9, slot_test=8)
    return (ids, speakers, visual), {PUBLISHED_VISUAL: checked_raw, PUBLISHED_SPLIT: checked_roberta}, partition


def c100_validity(runtime, manifest_record, role, rows):
    entry = manifest_record["shards"][f"{DATASET}/visual/{role}"]
    relative = Path(DATASET, "visual", f"{role}.npz")
    if entry["path"] != relative.as_posix() or sha256(runtime / relative) != entry["sha256"]:
        raise ValueError(f"Accepted C100 {role} shard drifted")
    with np.load(runtime / relative, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    verify_arrays(arrays, DATASET, "visual", rows)
    return arrays["valid"], entry["sha256"]


def check_transcript(dialogue, rows, ids):
    paths = {Path(row["text_source"]) for row in rows}
    if len(paths) != 1:
        raise ValueError(f"Missing unique signed transcript path for {dialogue}")
    path = paths.pop()
    digest = sha256(path)
    if (path.name != f"{dialogue}.txt" or path.parent.name != "transcriptions"
            or {row["text_source_sha256"] for row in rows} != {digest}):
        raise ValueError(f"Released transcript hash or path drift: {dialogue}")
    spans = text_file(path, TRANSCRIPT, 1, lambda match: (float(match[2]), float(match[3]), match[4]), set(ids))
    if set(spans) != set(ids) or any(spans[row["utterance_id"]] != (row["utterance_start_seconds"],
                                                                 row["utterance_end_seconds"], row["text"])
                                    for row in rows):
        raise ValueError(f"Transcript does not verify all Canonical rows for {dialogue}")
    return digest


def aligned_role(rows, raw, c100):
    ids, speakers, visual = raw
    frames, source_pos, transcript_hashes = [], [], []
    reordered_dialogues = reordered_rows = 0
    counts = Counter()
    for dialogue, group in groupby(rows, key=lambda row: row["dialogue_id"]):
        chunk = list(group)
        official_ids = list(ids[dialogue])
        canonical_ids = [row["utterance_id"] for row in chunk]
        by_id = {utt: i for i, utt in enumerate(official_ids)}
        if len(by_id) != len(official_ids) or set(by_id) != set(canonical_ids):
            raise ValueError(f"Released and Canonical utterance keys differ for {dialogue}")
        indices = np.asarray([by_id[key] for key in canonical_ids], dtype=np.int64)
        if indices.tolist() != [row["source_utterance_index"] for row in chunk]:
            raise ValueError(f"Released positions differ from signed source identity for {dialogue}")
        if len(speakers[dialogue]) != len(chunk) or any(speakers[dialogue][index] != row["speaker"]
                                                     for index, row in zip(indices, chunk)):
            raise ValueError(f"Released speaker identity differs for {dialogue}")
        original = np.stack(visual[dialogue])
        if (original.dtype != np.float64 or original.shape != (len(chunk), VISUAL_WIDTH)
                or not np.isfinite(original).all() or not np.isfinite(original.astype(np.float32)).all()):
            raise ValueError(f"Invalid published DenseFace values or dtype for {dialogue}")
        aligned = original[indices]
        if not np.array_equal(aligned[np.argsort(indices)].view(np.uint64), original.view(np.uint64)):
            raise ValueError(f"Original float64 DenseFace bytes changed for {dialogue}")
        moved = int((indices != np.arange(len(chunk))).sum())
        reordered_dialogues += bool(moved)
        reordered_rows += moved
        counts.update(("dialogues",))
        digest = check_transcript(dialogue, chunk, official_ids)
        source_pos.extend(indices)
        transcript_hashes.extend([digest] * len(chunk))
        frames.append(aligned)
    features = np.concatenate(frames)
    denseface = (features != 0).any(axis=1)
    common = c100 & denseface
    arrays = {**{field: np.array([row[field] for row in rows]) for field in KEYS},
              "source_utterance_index": np.asarray(source_pos, dtype=np.int64),
              "transcript_sha256": np.asarray(transcript_hashes, dtype="U64"),
              "features": features, "denseface_native_valid": denseface,
              "c100_native_valid": c100, "shared_valid": common}
    stats = {"dialogues": counts["dialogues"], "utterances": len(rows),
             "source_order_different_dialogues": reordered_dialogues, "source_order_moved_rows": reordered_rows,
             "official_id_joins": len(rows), "speaker_matches": len(rows), "transcript_verified_utterances": len(rows),
             "denseface_native_valid": int(denseface.sum()), "denseface_all_zero": int((~denseface).sum()),
             "c100_native_valid": int(c100.sum()), "shared_valid": int(common.sum()),
             "released_features_shape": list(features.shape), "released_features_dtype": features.dtype.name,
             "official_float64_roundtrip_bitwise_equal": True,
             "max_abs_float32_cast_error": float(np.max(np.abs(features - features.astype(np.float32))))}
    return arrays, stats


def recover(feature_dir, output, runtime=FEATURES, manifest=MANIFEST):
    """Publish label-free visual artifacts to a fresh derived directory."""
    feature_dir, output, runtime = map(Path, (feature_dir, output, runtime))
    if output.exists():
        raise FileExistsError(f"Aligned artifacts already exist: {output}")
    if sha256(CANONICAL) != CANONICAL_SHA or sha256(manifest) != FEATURE_MANIFEST_SHA:
        raise ValueError("Canonical split or frozen V2 manifest drift")
    gate, groups = open_gate(runtime)
    spec = read_json(CANONICAL)["datasets"][DATASET]
    manifest_record = read_json(manifest)
    if manifest_record["inference_input_sha256"] != gate["inference_input_sha256"]:
        raise ValueError("V2 feature release and signed inference metadata differ")
    raw, sources, partition = published_lanes(feature_dir, spec)
    receipt = {"schema": "iemocap_denseface_aligned_v1", "dataset": DATASET, "canonical_sha256": CANONICAL_SHA,
               "feature_manifest_sha256": FEATURE_MANIFEST_SHA, "inference_input_sha256": gate["inference_input_sha256"],
               "recovery_source_sha256": sha256(__file__), "sources": sources, "partition": partition,
               "shared_rule": "intersection of C100 native validity and nonzero released DenseFace vector",
               "test_label_access": False, "roles": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="denseface_recovery_", dir=output.parent) as scratch:
        staged = Path(scratch) / "aligned"
        staged.mkdir()
        for role in ROLE:
            rows = groups[(DATASET, role)]
            c100, c100_sha = c100_validity(runtime, manifest_record, role, rows)
            values, stats = aligned_role(rows, raw, c100)
            path = staged / f"{role}.npz"
            np.savez_compressed(path, **values)
            with np.load(path, allow_pickle=False) as reloaded:
                if not np.array_equal(reloaded["features"].view(np.uint64), values["features"].view(np.uint64)):
                    raise ValueError(f"Recovered float64 values changed on storage for {role}")
            receipt["roles"][role] = {**stats, "c100_shard_sha256": c100_sha, "shard_sha256": sha256(path)}
        target = staged / ALIGNMENT_RECEIPT
        write_json(target, receipt)
        (staged / ALIGNMENT_SEAL).write_text(sha256(target) + "\n", encoding="ascii")
        staged.rename(output)
    return receipt


def load_alignment(aligned):
    root = Path(aligned)
    path = root / ALIGNMENT_RECEIPT
    receipt_hash = sha256(path)
    if (root / ALIGNMENT_SEAL).read_text(encoding="ascii").strip() != receipt_hash:
        raise ValueError("Derived visual alignment receipt seal mismatch")
    receipt = read_json(path)
    if (receipt["schema"] != "iemocap_denseface_aligned_v1" or receipt["canonical_sha256"] != CANONICAL_SHA
            or receipt["feature_manifest_sha256"] != FEATURE_MANIFEST_SHA or receipt["test_label_access"] is not False
            or set(receipt["roles"]) != set(ROLE)):
        raise ValueError("DenseFace alignment receipt provenance drift")
    return receipt


def prepare(role, arm, *, observation="shared", aligned=ALIGNED, runtime=FEATURES, manifest=MANIFEST):
    """Load one arm with explicit native/shared visual validity and unchanged V2 supervision."""
    if role not in ROLE or arm not in ARMS or observation not in ("shared", "native"):
        raise ValueError("Unknown DenseFace comparison role, arm or visual observation policy")
    receipt = load_alignment(aligned)
    released = receipt["sources"][PUBLISHED_VISUAL]["actual_sha256"]
    path = Path(aligned) / f"{role}.npz"
    if sha256(path) != receipt["roles"][role]["shard_sha256"]:
        raise ValueError(f"Derived visual shard changed: {role}")
    inputs = prepare_dialogues(runtime, manifest, DATASET, role)
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    dense, c100, common = (arrays[key] for key in ("denseface_native_valid", "c100_native_valid", "shared_valid"))
    if not np.array_equal(common, dense & c100) or any(x.dtype != np.bool_ for x in (dense, c100, common)):
        raise ValueError("Derived shared visual mask differs from native intersection")
    original = arrays["features"]
    if (original.dtype != np.float64 or original.shape != (len(dense), VISUAL_WIDTH)
            or not np.isfinite(original).all() or not np.array_equal((original != 0).any(axis=1), dense)):
        raise ValueError("Released visual payload does not match its native mask")
    offset = 0
    for item in inputs:
        size = len(item["utterance_ids"])
        portion = slice(offset, offset + size)
        if (arrays["dialogue_id"][portion].tolist() != [item["dialogue_id"]] * size
                or arrays["utterance_id"][portion].tolist() != item["utterance_ids"]
                or not np.array_equal(arrays["utterance_index"][portion], item["utterance_indices"])
                or not np.array_equal(c100[portion], item["valid"]["visual"].numpy())):
            raise ValueError("Derived visual keys or C100 native mask differ from V2")
        native = (c100 if arm == "c100" else dense)[portion]
        shared = common[portion]
        observed = native if observation == "native" else shared
        item["visual_native_valid"] = torch.from_numpy(native.copy())
        item["visual_shared_valid"] = torch.from_numpy(shared.copy())
        item["valid"]["visual"] = torch.from_numpy(observed.copy())
        if arm == "denseface":
            payload = torch.from_numpy(original[portion].astype(np.float32))
            reasons = np.where(native, "", "released_all_zero_vector")
            item["input_sha256"]["visual"] = np.full(size, released, dtype="U64")
        else:
            payload = item["features"]["visual"].clone()
            reasons = item["missing_reason"]["visual"]
        payload[~item["valid"]["visual"]] = 0
        item["features"]["visual"] = payload
        item["missing_reason"]["visual"] = np.where(native & ~observed, "excluded_by_shared_visual_mask", reasons)
        offset += size
    if offset != len(original):
        raise ValueError("Derived visual shard has unmatched rows")
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=REPO / "data")
    parser.add_argument("--output", type=Path, default=ALIGNED)
    parser.add_argument("--runtime", type=Path, default=FEATURES)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    result = recover(args.feature_dir, args.output, args.runtime, args.manifest)
    for role, row in result["roles"].items():
        print(role, row["dialogues"], row["utterances"], row["c100_native_valid"], row["denseface_native_valid"], row["shared_valid"], flush=True)
    print(args.output / ALIGNMENT_RECEIPT, sha256(args.output / ALIGNMENT_RECEIPT), flush=True)


if __name__ == "__main__":
    main()
