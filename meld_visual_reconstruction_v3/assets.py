"""Read and authenticate MELD Train/Validation visual assets without inference.

Only the explicitly named Train/Validation archives are opened. The signed input
roster contains supervision, but rows are immediately projected to media/identity
fields; no label or text is returned. Crop pixels stay in their original archives.
"""

from collections import Counter
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import socket
import subprocess
import zipfile

import numpy as np


BASE = "0a910b3"
SPLITS = ("train", "validation")
COUNTS = {"train": 9989, "validation": 1109}
KEY_FIELDS = ("dialogue_id", "utterance_id", "source_utterance_index")
ROW_FIELDS = (*KEY_FIELDS, "utterance_index", "dataset", "split", "speaker", "video_path",
              "video_sha256", "media_start_seconds", "media_end_seconds")
GROUP_SEED = "LYX-MELD-visual-v3-dialogue-split-v1"
ROSTER = "features_reconstructed/train_validation_input_manifest.jsonl"
CANONICAL = "canonical_split/canonical_split_manifest.json"
FREEZE = "extractor_reconstruction_v2/formal/V2_EXTRACTOR_FREEZE_MANIFEST.json"
EVIDENCE = "audio_visual_reconstruction/evidence/meld_visual"
VISUAL_ROOT = "features_reconstructed_v2/av_rebuild_20261204/meld_visual"
ASSET_NAMES = (
    "meld_matcher_frozen_config", "meld_matcher_templates", "meld_matcher_sface",
    "meld_matcher_yunet", "meld_matcher_source", "meld_matcher_protocol", "meld_matcher_inference",
    "meld_visual_weights", "meld_visual_config", "meld_visual_encoder_source",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def row_key(row):
    return tuple(int(row[name]) for name in KEY_FIELDS)


def dialogue_group(split, dialogue_id, seed=GROUP_SEED):
    """Fix an outcome-blind development split at Dialogue granularity."""
    require(split in SPLITS, "Only Train/Validation grouping is permitted")
    digest = sha256(f"{seed}/{split}/{dialogue_id}".encode()).hexdigest()
    return "development" if int(digest, 16) % 5 == 0 else "confirmation"


def project_rows(path, canonical):
    rows = {split: [] for split in SPLITS}
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            source = json.loads(line)
            require(source["split"] in SPLITS, "Signed raw roster includes a forbidden split")
            if source["dataset"] != "MELD":
                continue
            row = {name: source[name] for name in ROW_FIELDS}
            identity = row["split"], row_key(row)
            require(identity not in seen, "Duplicate MELD Train/Validation identity")
            seen.add(identity)
            require(bool(row["video_path"]) == bool(row["video_sha256"]),
                    "MELD video path and source signature must co-occur")
            rows[row["split"]].append(row)
    for split in SPLITS:
        spec = canonical["datasets"]["MELD"]["splits"][split]
        rows[split].sort(key=row_key)
        require(len(rows[split]) == spec["utterance_count"] == COUNTS[split],
                f"MELD {split} Canonical row count changed")
        require({str(r["dialogue_id"]) for r in rows[split]} == set(map(str, spec["dialogue_ids"])),
                f"MELD {split} Canonical Dialogue membership changed")
    require(not ({r["dialogue_id"] for r in rows["train"]}
                 & {r["dialogue_id"] for r in rows["validation"]}),
            "Canonical Train/Validation Dialogue IDs overlap")
    return rows


def _keys(package, index):
    fields = ("dialogue_id", "utterance_id", index)
    result = [tuple(int(v) for v in key) for key in zip(*(package[k].tolist() for k in fields), strict=True)]
    require(len(result) == len(set(result)), "Duplicate visual archive identity")
    return result


def _array_header(path, name):
    with zipfile.ZipFile(path) as archive, archive.open(name + ".npy") as stream:
        format_version = np.lib.format.read_magic(stream)
        if format_version == (1, 0):
            return np.lib.format.read_array_header_1_0(stream)
        require(format_version == (2, 0), "Unsupported NPY format in signed crop archive")
        return np.lib.format.read_array_header_2_0(stream)


def read_crop_index(root, receipt, policy, rows, signed):
    """Verify metadata and return lazy per-row crop references, without pixels."""
    lookup = {row_key(r): r for r in rows}
    records = {}
    for entry in receipt["chunks"]:
        chunk_path = signed(root / entry["file"], entry["sha256"])
        chunk = json.loads(chunk_path.read_bytes())
        require(policy in chunk["members"], f"Missing frozen matcher policy: {policy}")
        path = signed(root / policy / chunk_path.with_suffix(".npz").name,
                      chunk["members"][policy]["sha256"])
        gray_shape, _, gray_dtype = _array_header(path, "gray")
        require(len(gray_shape) == 3 and gray_shape[1:] == (64, 64) and gray_dtype == np.uint8,
                "Invalid frozen grayscale crop layout")
        with np.load(path, allow_pickle=False) as package:
            keys = _keys(package, "source_utterance_index")
            offsets = package["offsets"]
            reasons = package["reasons"]
            media = package["input_sha256"]
            require(offsets.dtype == np.int64 and offsets.shape == (len(keys) + 1,)
                    and offsets[0] == 0 and offsets[-1] == gray_shape[0]
                    and np.all(np.diff(offsets) >= 0) and reasons.shape == (len(keys),)
                    and reasons.dtype.kind == "U" and media.shape == (len(keys),)
                    and np.array_equal(np.diff(offsets) > 0, reasons == "")
                    and len(keys) == chunk["end"] - chunk["begin"],
                    "Frozen crop offsets/validity metadata disagree")
            require(Counter(reasons.tolist()) == Counter(chunk["members"][policy]["reasons"]),
                    "Frozen crop reason summary differs")
            for i, key in enumerate(keys):
                require(key in lookup and key not in records
                        and str(media[i]) == (lookup[key]["video_sha256"] or ""),
                        "Frozen crop media/row identity differs from signed roster")
                records[key] = {"path": str(path), "sha256": chunk["members"][policy]["sha256"],
                                "row": i, "start": int(offsets[i]), "stop": int(offsets[i + 1]),
                                "reason": str(reasons[i])}
    require(set(records) == set(lookup), "Frozen crop archives lost Canonical rows")
    expected = Counter(receipt["policies"][policy]["missing_reasons"])
    expected[""] = receipt["policies"][policy]["accepted"]
    require(Counter(r["reason"] for r in records.values()) == expected,
            "Frozen crop policy summary differs")
    return records


def _visual_archive(path, rows):
    with np.load(path, allow_pickle=False) as package:
        keys = _keys(package, "utterance_index")
        positions = {key: i for i, key in enumerate(keys)}
        target = [(int(r["dialogue_id"]), int(r["utterance_id"]), int(r["utterance_index"])) for r in rows]
        require(set(positions) == set(target), "Frozen DenseFace Canonical identities differ")
        order = np.asarray([positions[k] for k in target])
        features = package["features"][order].copy()
        valid = package["valid"][order].copy()
        reasons = package["missing_reason"][order].copy()
        media = package["input_sha256"][order]
        require(features.shape == (len(rows), 342) and features.dtype == np.float32
                and np.isfinite(features).all() and valid.dtype == np.bool_
                and valid.shape == reasons.shape == (len(rows),)
                and np.array_equal(valid, reasons == "") and np.all(features[~valid] == 0)
                and media.tolist() == [r["video_sha256"] or "" for r in rows],
                "Frozen DenseFace features, mask or media signature differ")
    return features, valid, reasons


def _official_mask(path, rows):
    with np.load(path, allow_pickle=False) as package:
        positions = {key: i for i, key in enumerate(_keys(package, "source_utterance_index"))}
        require(set(positions) == {row_key(r) for r in rows}, "Official visual mask row identity differs")
        order = np.array([positions[row_key(r)] for r in rows])
        mask = package["visual_valid"][order].copy()
        require(mask.dtype == np.bool_ and mask.shape == (len(rows),), "Invalid official visual mask")
        # Deliberately do not open the archive's labels, text, or other modalities.
        return mask


def _runtime():
    packages = {}
    for name in ("numpy", "opencv-python", "opencv-contrib-python", "torch", "imageio-ffmpeg"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"host": socket.gethostname(), "python": platform.python_version(),
            "platform": platform.platform(), "packages": packages,
            "server_assignment": "local user23; inherited existing MELD visual experiment ownership",
            "model_or_video_execution_performed": False}


def load_assets(source_root, repo):
    """Load signed V0/V2 inputs and immutable lazy crop indices for both roles."""
    source_root, repo = Path(source_root).resolve(), Path(repo).resolve()
    sources = {}

    def tracked(relative):
        raw = subprocess.check_output(["git", "show", f"{BASE}:{relative}"], cwd=repo)
        sources[f"git:{BASE}:{relative}"] = sha256(raw).hexdigest()
        return json.loads(raw)

    def signed(path, expected):
        path = Path(path)
        require(path.resolve().is_relative_to(source_root) or path.resolve().is_relative_to(repo),
                "Asset escapes the approved source roots")
        actual = file_sha(path)
        require(actual == expected, f"Asset SHA-256 differs: {path}")
        sources[str(path)] = actual
        return path

    canonical = tracked(CANONICAL)
    canonical_sha = sources[f"git:{BASE}:{CANONICAL}"]
    freeze = tracked(FREEZE)
    require(freeze["canonical_manifest_sha256"] == canonical_sha, "Frozen extractor Canonical signature differs")
    roster_path = signed(source_root / ROSTER, freeze["assets"]["train_validation_input_index"]["sha256"])
    rows = project_rows(roster_path, canonical)
    paths = {}
    for name in ASSET_NAMES:
        spec = freeze["assets"][name]
        root = repo if (repo / spec["path"]).is_file() else source_root
        paths[name] = signed(root / spec["path"], spec["sha256"])
    paths.update(denseface_checkpoint=paths["meld_visual_weights"], yunet=paths["meld_matcher_yunet"],
                 sface=paths["meld_matcher_sface"], templates=paths["meld_matcher_templates"],
                 matcher_config=paths["meld_matcher_frozen_config"],
                 matcher_protocol=paths["meld_matcher_protocol"])
    # Pin the decoding utility config as well as the matcher and its weights.
    matcher_protocol = json.loads(paths["meld_matcher_protocol"].read_bytes())
    video_config = signed(source_root / "features_reconstructed/assets/visual/visual_extractor_config.json",
                          matcher_protocol["pinned_video_config_sha256"])
    paths["video_config"] = video_config
    feature_manifest = tracked("extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json")
    hybrid = tracked("hybrid_feature_reproduction/HYBRID_FEATURE_MANIFEST.json")
    require(feature_manifest["canonical_sha256"] == hybrid["canonical_sha256"] == canonical_sha,
            "Feature and official mask Canonical signatures disagree")
    baseline, features, crops, coverage, media = {}, {}, {}, {}, {}
    for split in SPLITS:
        evidence = {kind: tracked(f"{EVIDENCE}/{split.upper()}_{kind}.json")
                    for kind in ("RAW_RECEIPT", "HISTORICAL_PARITY")}
        receipt = evidence["RAW_RECEIPT"]
        require(receipt["split"] == split and receipt["role_count"] == len(rows[split])
                and receipt["canonical_sha256"] == canonical_sha
                and receipt["media_override_sha256"] is None,
                "Frozen matcher receipt changed scope or original media")
        for name in ASSET_NAMES:
            require(receipt["assets_sha256"][name] == freeze["assets"][name]["sha256"],
                    "Frozen crop assets do not match pinned extractor")
        thresholds = receipt["matcher_thresholds"]
        require(thresholds["v2"]["minimum_av_correlation"] == .15 and
                thresholds["finite_sync_010"] == {**thresholds["v2"], "minimum_av_correlation": .10},
                "Frozen V0/V2 policy differs beyond signed sync threshold")
        raw_root = source_root / VISUAL_ROOT / "raw" / split
        signed(raw_root / "receipt.json", sources[f"git:{BASE}:{EVIDENCE}/{split.upper()}_RAW_RECEIPT.json"])
        crops[split] = {arm: read_crop_index(raw_root, receipt, policy, rows[split], signed)
                        for arm, policy in (("v0", "v2"), ("v2", "finite_sync_010"))}
        feature_spec = feature_manifest["shards"][f"MELD/visual/{split}"]
        parity = evidence["HISTORICAL_PARITY"]
        require(parity["split"] == split and parity["test_accessed"] is False
                and feature_spec["sha256"] == parity["old_sha256"],
                "Frozen baseline feature archive differs from historical parity receipt")
        feature_path = signed(source_root / f"features_reconstructed_v2/full_generation/MELD/visual/{split}.npz",
                              feature_spec["sha256"])
        features[split], valid, reasons = _visual_archive(feature_path, rows[split])
        raw_reason = np.array([crops[split]["v0"][row_key(r)]["reason"] for r in rows[split]])
        require(np.array_equal(raw_reason, reasons), "Original V0 crop/feature validity differs")
        v2_reason = np.array([crops[split]["v2"][row_key(r)]["reason"] for r in rows[split]])
        official_spec = hybrid["datasets"]["MELD"]["roles"][split]
        official = _official_mask(signed(source_root / "features_reconstructed_v2/hybrid_text_20261204/aligned"
                                         / official_spec["path"], official_spec["sha256"]), rows[split])
        baseline[split] = {"v0_valid": valid, "v0_reasons": reasons, "v2_valid": v2_reason == "",
                           "v2_reasons": v2_reason, "official_valid": official,
                           "original_common_mask": valid & official}
        coverage[split] = {"rows": len(rows[split]), "v0_valid": int(valid.sum()),
                           "v2_valid": int(np.sum(v2_reason == "")), "v2_archive_complete": True,
                           "official_valid": int(official.sum()),
                           "original_common_mask": int(np.sum(valid & official)),
                           "groups": dict(Counter(dialogue_group(split, r["dialogue_id"]) for r in rows[split]))}
        present = [bool(r["video_path"]) and Path(r["video_path"]).is_file() for r in rows[split]]
        missing = sum(bool(r["video_path"]) and not exists for r, exists in zip(rows[split], present, strict=True))
        require(missing == 0, f"Nonempty original {split} MP4 paths are unavailable")
        media[split] = {"canonical_rows": len(rows[split]), "present_original_mp4": sum(present),
                        "canonical_empty_media": sum(not r["video_path"] for r in rows[split]),
                        "nonempty_paths_missing": missing, "verification": "path existence; signed source SHA retained; no decoding"}
    manifest = {"base_commit": BASE, "dataset": "MELD", "allowed_splits": list(SPLITS),
                "human_review_status": "PENDING_HUMAN_REVIEW", "test_accessed_by_loader": False,
                "supervision_returned": False, "rows_projected_to": list(ROW_FIELDS),
                "source_sha256": sources, "coverage": coverage, "media_availability": media,
                "runtime": _runtime(), "group_seed": GROUP_SEED,
                "group_rule": "int(sha256(seed+'/'+split+'/'+str(dialogue_id)).hexdigest(),16)%5==0: development; otherwise confirmation",
                "crop_pixel_policy": "Lazy paths and offsets only; signed NPZ grayscale array headers checked",
                "baseline_feature_policy": "Original frozen V0 float32 342D arrays reindexed without arithmetic; never overwritten"}
    return {"rows": rows, "baseline": baseline, "features": features, "crops": crops,
            "paths": paths, "manifest": manifest}
