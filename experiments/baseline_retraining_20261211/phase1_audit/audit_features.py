"""Read-only Train/Validation input audit; no official feature values or Test reads.

The runtime loader is exercised with synthetic official audio/visual placeholders.
Only the reconstructed feature arrays can reach the resulting dialogue items.
No network forward, optimizer, feature generation or checkpoint load is performed.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROLES = ("train", "validation")
GROUPS = {
    "IEMOCAP": "features_reconstructed_v2/av_rebuild_20261204/formal/aligned",
    "MELD": "features_reconstructed_v2/meld_scaler_ablation_20261204/arm_B/aligned",
}
FIELDS = ("dialogue_id", "utterance_id", "source_utterance_index")
FORBIDDEN = {"audio", "visual", "official_text"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def run(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    sys.path.insert(0, str(root))
    from audio_visual_reconstruction import downstream_data as runtime
    from hybrid_feature_reproduction import data as hybrid
    from downstream_v2.data import collate_dialogues
    import torch

    files, rows_by_role, seen_npz, official_values_synthesized = {}, {}, set(), []

    def record(path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Changed signed input: {path}")
        files[str(path)] = {"sha256": digest, "bytes": path.stat().st_size}
        return path

    def read_json(path):
        record(path)
        return json.loads(Path(path).read_bytes())

    def members(path, names, *, own_features=False):
        path = Path(path)
        if path.stem not in ROLES:
            raise ValueError("Audit NPZ reads are restricted to Train/Validation shards")
        if not own_features and FORBIDDEN.intersection(names):
            raise ValueError("Official feature-array deserialization is forbidden")
        seen_npz.add(str(path))
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in names}

    supervised = root / "features_reconstructed/train_validation_input_manifest.jsonl"
    record(supervised)
    for line in supervised.read_text().splitlines():
        row = json.loads(line)
        if row["split"] not in ROLES:
            raise ValueError("Train/Validation supervision file contains a held-out row")
        rows_by_role.setdefault((row["dataset"], row["split"]), []).append(row)

    alignment_path = root / "features_reconstructed_v2/hybrid_text_20261204/aligned/HYBRID_FEATURE_MANIFEST.json"
    alignment = read_json(alignment_path)
    alignment_root = alignment_path.parent
    shard_names = ("features", "valid", "dialogue_id", "utterance_id")
    rebuilt_cache, metadata_cache, role_results, row_hashes, raw_text_hashes = {}, {}, {}, {}, {}
    for dataset, relative in GROUPS.items():
        manifest_path = root / relative / runtime.MANIFEST
        manifest = read_json(manifest_path)
        record(alignment_path, manifest["reference"]["sha256"])
        for role in ROLES:
            signed = alignment["datasets"][dataset]["roles"][role]
            aligned_path = record(alignment_root / signed["path"], signed["sha256"])
            names = (*FIELDS, "canonical_utterance_index", "timestamps", "speakers", "cache_labels",
                     "masked_labels", "audio_valid", "visual_valid", "lyx_text", "lyx_text_valid",
                     "raw_text_sha256", "processed_text_sha256")
            metadata = members(aligned_path, names)
            metadata_cache[dataset, role] = metadata
            n = len(metadata["dialogue_id"])
            keys = list(zip(*(metadata[name].tolist() for name in FIELDS)))
            pairs = [(str(d), str(u)) for d, u, _ in keys]
            truth = rows_by_role[dataset, role]
            table = {(str(row["dialogue_id"]), str(row["utterance_id"])): row for row in truth}
            if len(keys) != len(set(keys)) or set(pairs) != set(table):
                raise ValueError("Signed/aligned identities do not bijectively match")
            expected_labels = np.asarray([-1 if table[key]["label"] is None else table[key]["label"] for key in pairs])
            if not np.array_equal(expected_labels, metadata["masked_labels"]):
                raise ValueError("Canonical Train/Validation labels disagree with aligned labels")
            expected_time = np.asarray([[table[key][name] for name in ("utterance_start_seconds", "utterance_end_seconds")]
                                        for key in pairs])
            if not np.array_equal(expected_time, metadata["timestamps"]):
                raise ValueError("Source onset/offset timestamps differ from signed canonical metadata")
            expected_speaker = np.asarray([table[key]["speaker_index"] for key in pairs])
            if (not np.isin(metadata["speakers"], (0, 1)).all()
                    or not np.array_equal(metadata["speakers"].sum(axis=1), np.ones(n))):
                raise ValueError("Real utterances do not contain exactly one active speaker")
            if not np.array_equal(metadata["speakers"].argmax(axis=1), expected_speaker):
                raise ValueError("Canonical speaker identity differs")
            same_dialogue = metadata["dialogue_id"][1:] == metadata["dialogue_id"][:-1]
            descending = same_dialogue & (np.diff(metadata["timestamps"][:, 0]) < 0)
            permutation = metadata["canonical_utterance_index"] != metadata["source_utterance_index"]
            unknown = metadata["masked_labels"] < 0
            classes = 6 if dataset == "IEMOCAP" else 7
            result = {
                "rows": n, "dialogues": len(set(metadata["dialogue_id"].tolist())),
                "known_raw_labels": int((~unknown).sum()), "unknown_raw_labels": int(unknown.sum()),
                "unknown_cache_label_zero": int(np.count_nonzero(unknown & (metadata["cache_labels"] == 0))),
                "raw_known_label_counts": np.bincount(metadata["masked_labels"][~unknown], minlength=classes).tolist(),
                "cache_label_counts": np.bincount(metadata["cache_labels"], minlength=classes).tolist(),
                "signed_identity_label_speaker_timestamp_checks_passed": True,
                "descending_adjacent_onsets": int(descending.sum()),
                "dialogues_with_descending_onsets": len(set(metadata["dialogue_id"][1:][descending].tolist())),
                "rows_reordered_relative_to_canonical": int(permutation.sum()),
                "timestamps_nonfinite": int((~np.isfinite(metadata["timestamps"])).sum()),
                "end_before_start": int((metadata["timestamps"][:, 1] < metadata["timestamps"][:, 0]).sum()),
                "modalities": {},
            }
            values = metadata["lyx_text"]
            if values.shape != (n, 4, 1024) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError("Invalid reconstructed COSMIC text")
            original_text_path = root / f"features_reconstructed_v2/hybrid_text_20261204/text/{dataset}/{role}.npz"
            record(original_text_path, signed["text_source_shard_sha256"])
            original_text = members(original_text_path, (*FIELDS, "features", "valid"), own_features=True)
            text_keys = list(zip(*(original_text[name].tolist() for name in FIELDS)))
            text_lookup = {key: j for j, key in enumerate(text_keys)}
            if len(text_lookup) != n or set(text_lookup) != set(keys):
                raise ValueError("COSMIC source text keys differ")
            text_order = [text_lookup[key] for key in keys]
            if not np.array_equal(original_text["features"][text_order], values):
                raise ValueError("Aligned text differs from original own COSMIC features")
            result["modalities"]["text"] = {"shape": list(values.shape), "dtype": str(values.dtype),
                "valid": int(metadata["lyx_text_valid"].sum()), "nonfinite": 0,
                "path": str(original_text_path), "sha256": signed["text_source_shard_sha256"],
                "original_LYX_text_exact_after_key_join": True,
                "effective_values_sha256": array_sha(values), "min": float(values.min()), "max": float(values.max())}
            row_hashes[dataset, role, "text"] = Counter(hashlib.sha256(row.tobytes()).hexdigest() for row in values)
            raw_text_hashes[dataset, role] = Counter(metadata["raw_text_sha256"].tolist())
            for modality, width in runtime.WIDTHS[dataset].items():
                entry = manifest["sources"][f"{dataset}/{modality}"][role]
                path = record(entry["path"], entry["sha256"])
                with np.load(path, allow_pickle=False) as archive:
                    index = "source_utterance_index" if "source_utterance_index" in archive.files else "utterance_index"
                rebuilt = members(path, (*shard_names, index), own_features=True)
                original_index = "source_utterance_index" if index == "source_utterance_index" else "canonical_utterance_index"
                wanted = list(zip(*(metadata[name].tolist() for name in ("dialogue_id", "utterance_id", original_index))))
                source_keys = list(zip(*(rebuilt[name].tolist() for name in ("dialogue_id", "utterance_id", index))))
                lookup = {key: j for j, key in enumerate(source_keys)}
                if len(lookup) != n or set(lookup) != set(wanted):
                    raise ValueError("Reconstructed shard does not bijectively match original identities")
                order = np.asarray([lookup[key] for key in wanted])
                vector, valid = rebuilt["features"][order], rebuilt["valid"][order]
                if vector.shape != (n, width) or vector.dtype != np.float32 or valid.dtype != np.bool_:
                    raise ValueError("Unexpected reconstructed shape/dtype")
                if not np.isfinite(vector).all() or np.any(vector[~valid] != 0) or np.any(~vector[valid].any(axis=1)):
                    raise ValueError("Nonfinite or invalid zero/missing reconstructed features")
                observed = metadata[f"{modality}_valid"]
                effective = valid & observed
                effective_vector = np.where(effective[:, None], vector, np.float32(0))
                result["modalities"][modality] = {"path": str(path), "sha256": entry["sha256"],
                    "shape": list(vector.shape), "dtype": str(vector.dtype), "nonfinite": 0,
                    "rebuilt_valid": int(valid.sum()), "official_mask_valid": int(observed.sum()),
                    "effective_valid": int(effective.sum()),
                    "reliable_rebuilt_suppressed_by_official_mask": int((valid & ~observed).sum()),
                    "effective_zero_rows": int((~effective).sum()), "invalid_nonzero_values": 0,
                    "valid_allzero_rows": 0, "min_valid": float(vector[valid].min()), "max_valid": float(vector[valid].max()),
                    "effective_values_sha256": array_sha(effective_vector), "mask_sha256": array_sha(effective)}
                rebuilt_cache[dataset, role, modality] = (vector, effective_vector, effective)
                row_hashes[dataset, role, modality] = Counter(hashlib.sha256(row.tobytes()).hexdigest() for row in vector[valid])
            role_results[f"{dataset}/{role}"] = result

    # Exercise the unchanged runtime loader without reading its official A/V values.
    # The shadow load function is ephemeral, restored on exit, and returns only
    # original identities/masks/Train-Val labels/LYX text plus synthetic A/V arrays.
    original_loader = hybrid.load_arrays
    sentinel = 0.0

    def projected(dataset, role, aligned, record_value, columns=None):
        if role not in ROLES or columns is None or "official_text" in columns:
            raise ValueError("Runtime probe requested forbidden official/Test values")
        entry = record_value["datasets"][dataset]["roles"][role]
        path = Path(aligned) / entry["path"]
        record(path, entry["sha256"])
        requested = tuple(columns)
        decoded = members(path, [name for name in requested if name not in FORBIDDEN])
        n = role_results[f"{dataset}/{role}"]["rows"]
        for name in ("audio", "visual"):
            if name in requested:
                decoded[name] = np.full((n, runtime.WIDTHS[dataset][name]), sentinel, dtype=np.float32)
                official_values_synthesized.append({"dataset": dataset, "split": role, "field": name,
                                                     "placeholder": sentinel})
        return decoded

    probe = {}
    try:
        hybrid.load_arrays = projected
        for dataset, relative in GROUPS.items():
            for role in ROLES:
                sentinel = 0.0
                baseline = runtime.prepare(role, "D", dataset, aligned=root / relative, validation_common=role == "validation")
                sentinel = 37.0
                changed = runtime.prepare(role, "D", dataset, aligned=root / relative, validation_common=role == "validation")
                if len(baseline) != len(changed):
                    raise ValueError("Official placeholder changed dialogue roster")
                for left, right in zip(baseline, changed, strict=True):
                    for name in ("labels", "label_mask", "speakers"):
                        if not torch.equal(left[name], right[name]):
                            raise ValueError("Official placeholder changed non-feature inputs")
                    for name in ("text", "audio", "visual"):
                        if not torch.equal(left["features"][name], right["features"][name]):
                            raise ValueError("Official feature values leaked into D inputs")
                tensor_modes = {}
                for modality in ("text", "audio", "visual"):
                    materialized = np.concatenate([item["features"][modality].numpy() for item in baseline])
                    expected = (metadata_cache[dataset, role]["lyx_text"] if modality == "text" else
                                rebuilt_cache[dataset, role, modality][1])
                    if not np.array_equal(materialized, expected):
                        raise ValueError("Runtime did not preserve reconstructed inputs")
                    tensor_modes[modality] = array_sha(materialized)
                falsely_supervised = 0
                total_supervised = 0
                padding = 0
                target = {(str(row["dialogue_id"]), str(row["utterance_id"])): row["label"]
                          for row in rows_by_role[dataset, role]}
                for start in range(0, len(baseline), 2):
                    items = baseline[start:start + 2]
                    batch = collate_dialogues(items)
                    real_supervision = batch["umask"] & batch["label_mask"]
                    total_supervised += int(real_supervision.sum())
                    padding += int((~batch["umask"]).sum())
                    if torch.any(batch["labels"][~batch["umask"]] != -1) or torch.any(batch["qmask"][~batch["umask"].T] != 0):
                        raise ValueError("Padding labels/speakers were not excluded")
                    for name in ("text", "audio", "visual"):
                        if torch.any(batch[name][~batch["umask"].T] != 0) or torch.any(batch["modality_valid"][name][~batch["umask"]]):
                            raise ValueError("Padding features/modality masks were not zero/false")
                    for j, item in enumerate(items):
                        for i, utterance in enumerate(item["utterance_ids"]):
                            is_unknown = target[str(item["dialogue_id"]), str(utterance)] is None
                            falsely_supervised += int(is_unknown and bool(real_supervision[j, i]))
                probe[f"{dataset}/{role}"] = {"runtime_role": role, "runtime_arm": "D", "dialogues": len(baseline),
                    "official_placeholder_independence_exact": True, "reconstructed_tensor_equality_exact": True,
                    "runtime_feature_sha256": tensor_modes, "actual_supervised_rows": total_supervised,
                    "unknown_raw_labels_in_actual_supervision": falsely_supervised,
                    "padding_positions_checked": padding, "padding_features_labels_masks_verified": True,
                    "model_forward_calls": 0, "optimizer_steps": 0}
                del baseline, changed
    finally:
        hybrid.load_arrays = original_loader

    overlap = {}
    for dataset in GROUPS:
        train_meta, val_meta = metadata_cache[dataset, "train"], metadata_cache[dataset, "validation"]
        overlap[dataset] = {
            "dialogue_overlap": len(set(train_meta["dialogue_id"].tolist()) & set(val_meta["dialogue_id"].tolist())),
            "raw_text_hash_overlap_distinct": len(raw_text_hashes[dataset, "train"].keys() & raw_text_hashes[dataset, "validation"].keys()),
            "feature_row_overlap_distinct": {mode: len(row_hashes[dataset, "train", mode].keys() & row_hashes[dataset, "validation", mode].keys())
                                             for mode in ("text", "audio", "visual")},
            "raw_media_sha256_overlap_distinct": {
                mode: len({row[f"{mode}_sha256"] for row in rows_by_role[dataset, "train"] if row.get(f"{mode}_sha256")}
                          & {row[f"{mode}_sha256"] for row in rows_by_role[dataset, "validation"] if row.get(f"{mode}_sha256")})
                for mode in ("audio", "video")},
            "note": "Repeated content/features alone is not proof of split leakage; Dialogue membership is disjoint.",
        }
    registry = read_json(root / "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json")
    # Registry contains paths/digests only, not held-out label values. Read only
    # the effective Train/Validation configuration file named by each run.
    run_bindings = []
    for group in registry["datasets"].values():
        dataset = group["dataset"]
        own_manifest = read_json(root / GROUPS[dataset] / runtime.MANIFEST)
        alignment_digest = runtime.dataset_digest(own_manifest, dataset)
        for seed in range(20261203, 20261208):
            for model in ("m3net", "cmerc"):
                entry = group["seeds"][str(seed)][model]
                path = record(entry["effective_config"], entry["effective_config_sha256"])
                config = read_json(path)
                if (config["dataset"] != dataset or config["model"] != model or config["seed"] != seed
                        or config["arm"] != "D" or config["arm_variant"] != {"audio": "rebuilt", "visual": "rebuilt"}
                        or config["alignment_sha256"] != alignment_digest):
                    raise ValueError("Effective run configuration differs from the audited reconstructed input group")
                run_bindings.append({"dataset": dataset, "model": model, "seed": seed,
                    "path": str(path), "sha256": entry["effective_config_sha256"], "runtime_arm": config["arm"],
                    "alignment_sha256": alignment_digest,
                    "configured_feature_widths": {name: config[name] for name in ("text", "audio", "visual")},
                    "input_origin": "LYX COSMIC text and rebuilt audiovisual values"})
    for relative in ("audio_visual_reconstruction/downstream_data.py", "hybrid_feature_reproduction/data.py",
                     "downstream_v2/data.py", "audio_visual_reconstruction/downstream.py",
                     "hybrid_feature_reproduction/train.py", "audio_visual_reconstruction/iemocap_audio.py",
                     "meld_scaler_ablation/candidate.py", "meld_scaler_ablation/MELD_MINMAX_FIT_RECEIPT.json",
                     "unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json"):
        record(root / relative)
    # Independently replay scaler arithmetic on original rebuilt Train/Val
    # descriptors. Affine diagnostic parameters referring to official values are
    # not read: the selected IEMOCAP path uses only rebuilt mean/std.
    normalization = {}
    normalizer = root / "features_reconstructed_v2/av_rebuild_20261204/iemocap_audio/normalization/IS10_TRAIN_NORMALIZATION.npz"
    record(normalizer, "53ae09a9bb6db01ca7e705eb364449b3fa619358050dbb29eadde17974c32028")
    with np.load(normalizer, allow_pickle=False) as archive:
        train_mean, train_sd = archive["mean"], archive["standard_deviation"]
    iem_norm = {}
    raw_hashes = {"train": "7f8f5ae1cec5fb5c61d0dfbc7967aa1bea952e3ecdfec69d02ec3eafad4d4b81",
                  "validation": "10909b23ad8cee6de75ea706bb15ba2d5bb6ea5e98914266c6fb4cf272affc04"}
    for role in ROLES:
        path = root / f"features_reconstructed_v2/full_generation/IEMOCAP/audio/{role}.npz"
        record(path, raw_hashes[role])
        raw = members(path, ("features", "valid"), own_features=True)
        if role == "train":
            x = raw["features"][raw["valid"]].astype(np.float64)
            if not np.array_equal(x.mean(axis=0), train_mean) or not np.array_equal(x.std(axis=0), train_sd):
                raise ValueError("IEMOCAP mean/std are not exactly the rebuilt Train moments")
        stored_path = role_results[f"IEMOCAP/{role}"]["modalities"]["audio"]["path"]
        stored = members(stored_path, ("features", "valid"), own_features=True)
        expected = np.zeros_like(raw["features"])
        expected[raw["valid"]] = (raw["features"][raw["valid"]].astype(np.float64) - train_mean) / train_sd
        if not np.array_equal(expected, stored["features"]):
            raise ValueError("Selected IEMOCAP zscore features differ from rebuilt-only Train scaler replay")
        iem_norm[role] = {"bitwise_zscore_replay": True, "max_absolute_error": 0.0,
                          "normalizer_fit_split": "train", "official_affine_parameters_used": False}
    normalization["IEMOCAP"] = iem_norm
    minmax = root / "features_reconstructed_v2/meld_scaler_ablation_20261204/minmax/scaler.npz"
    minmax_receipt = read_json(minmax.with_suffix(".json"))
    record(minmax, minmax_receipt["scaler_sha256"])
    with np.load(minmax, allow_pickle=False) as archive:
        coordinates, low, high, scale = (archive[name] for name in ("coordinates", "train_min", "train_max", "scale"))
    if not np.array_equal(scale, np.where(high == low, np.float32(1), high - low)):
        raise ValueError("MELD frozen scaler does not implement the declared MinMax formula")
    meld_norm = {}
    for role in ROLES:
        path = root / f"features_reconstructed/assets/audio/meld_fit/{role}_6373_aligned.npz"
        record(path, minmax_receipt["fit_source_sha256"] if role == "train" else minmax_receipt["diagnostics_source_sha256"][role])
        # This explicitly named cache is exclusively one allowed role.
        if path.name != f"{role}_6373_aligned.npz" or role not in ROLES:
            raise ValueError("Unexpected descriptor-cache role")
        seen_npz.add(str(path))
        with np.load(path, allow_pickle=False) as archive:
            raw, valid = archive["features"], archive["valid"]
        selected = raw[valid][:, coordinates]
        if role == "train" and (not np.array_equal(selected.min(axis=0), low) or not np.array_equal(selected.max(axis=0), high)):
            raise ValueError("MELD extrema are not exactly rebuilt Train extrema")
        scaled = (selected - low) / scale
        facts = {"fit_split": "train", "valid_rows": int(valid.sum()), "coordinates": len(coordinates),
                 "min_scaled": float(scaled.min()), "max_scaled": float(scaled.max()),
                 "values_below_0": int((scaled < 0).sum()), "values_above_1": int((scaled > 1).sum()),
                 "out_of_range_row_fraction": float(np.mean(np.any((scaled < 0) | (scaled > 1), axis=1))),
                 "clipped": False}
        for key in ("valid_rows", "min_scaled", "max_scaled", "values_below_0", "values_above_1", "out_of_range_row_fraction"):
            historical_key = "valid" if key == "valid_rows" else key
            if facts[key] != minmax_receipt["diagnostics"][role][historical_key]:
                raise ValueError(f"MELD scaler replay differs from signed diagnostics: {role}/{key}")
        meld_norm[role] = facts
    normalization["MELD"] = meld_norm
    evidence = {"audit_scope": "LYX rebuilt Train/Validation only", "role_allowlist": list(ROLES),
        "test_label_reads": 0, "test_feature_archive_reads": 0, "model_forwards": 0, "optimizer_steps": 0,
        "official_feature_array_deserializations": 0,
        "official_metadata_masks_retained": True, "official_placeholder_probe": "0 versus37, no official feature values decoded",
        "runtime_loader_probe": probe, "roles": role_results, "split_overlap": overlap,
        "normalization_replay": normalization, "effective_run_feature_bindings": run_bindings,
        "read_train_validation_archives": sorted(seen_npz), "sources": files}
    output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"roles": role_results, "runtime_probe": probe, "overlap": overlap}, ensure_ascii=False, indent=2))
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
