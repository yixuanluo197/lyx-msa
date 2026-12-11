"""Signed rebuilt-only inputs with Canonical supervision and historical ordering.

Only Train and Validation are addressable. Mixed aligned containers supply
identity, Canonical labels and frozen validity metadata; their official feature
members are never requested. All numerical model inputs come from independent
LYX rebuilt shards signed by the committed Phase 1 audit.
"""

from itertools import groupby
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


HISTORICAL_ROOT = Path("/data2/yb/paper/lyx-msa/CMERC")
PHASE1_EVIDENCE = Path(__file__).resolve().parents[1] / (
    "experiments/baseline_retraining_20261211/phase1_audit/FEATURE_EVIDENCE.json")
PHASE1_SHA256 = "9a4632263aef7bc5789d4115b960ef3f845c93f39561dc60b8d0cd3b0a56500b"
ROLES = ("train", "validation")
CLASSES = {"IEMOCAP": 6, "MELD": 7}
WIDTHS = {"IEMOCAP": {"text": (4, 1024), "audio": (1582,), "visual": (342,)},
          "MELD": {"text": (4, 1024), "audio": (300,), "visual": (342,)}}
FIELDS = ("dialogue_id", "utterance_id", "source_utterance_index")
METADATA_MEMBERS = (*FIELDS, "canonical_utterance_index", "timestamps", "speakers",
                    "masked_labels", "lyx_text_valid", "audio_valid", "visual_valid")
FORBIDDEN_MEMBERS = frozenset(("official_text", "audio", "visual", "cache_labels"))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _evidence():
    if sha256_file(PHASE1_EVIDENCE) != PHASE1_SHA256:
        raise ValueError("Committed Phase 1 input audit signature changed")
    return json.loads(PHASE1_EVIDENCE.read_bytes())


def _source_path(source_root, recorded_path):
    """Remap a signed machine root, never accept arbitrary input locations."""
    relative = Path(recorded_path).relative_to(HISTORICAL_ROOT)
    path = (Path(source_root).resolve() / relative).resolve()
    if not path.is_relative_to(Path(source_root).resolve()):
        raise ValueError("Signed input escaped the rebuilt source root")
    return path


def _members(path, names, expected_sha256, *, metadata=False):
    path = Path(path)
    if path.stem not in ROLES:
        raise ValueError("Only explicit Train/Validation shards are readable")
    if metadata and (not set(names) <= set(METADATA_MEMBERS) or FORBIDDEN_MEMBERS & set(names)):
        raise ValueError("Official feature or cache-label member requested")
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"Signed rebuilt input changed: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in names}


def _keys(values, index="source_utterance_index"):
    return [(str(d), str(u), int(i)) for d, u, i in zip(
        values["dialogue_id"].tolist(), values["utterance_id"].tolist(), values[index].tolist())]


def _join(metadata, shard):
    index = "source_utterance_index" if "source_utterance_index" in shard else "utterance_index"
    wanted_index = "source_utterance_index" if index == "source_utterance_index" else "canonical_utterance_index"
    wanted, original = _keys(metadata, wanted_index), _keys(shard, index)
    lookup = {key: j for j, key in enumerate(original)}
    if len(lookup) != len(original) or len(wanted) != len(original) or set(wanted) != set(lookup):
        raise ValueError("Rebuilt inputs do not bijectively match signed utterance identities")
    order = np.asarray([lookup[key] for key in wanted], dtype=np.int64)
    return shard["features"][order], shard["valid"][order]


def _check_metadata(dataset, metadata):
    n = len(metadata["dialogue_id"])
    if n < 1 or len(set(_keys(metadata))) != n:
        raise ValueError("Empty or repeated published utterance identities")
    labels = metadata["masked_labels"]
    if (labels.shape != (n,) or labels.dtype.kind not in "iu"
            or np.any((labels < -1) | (labels >= CLASSES[dataset]))):
        raise ValueError("Invalid Canonical known/unknown target array")
    time, speakers = metadata["timestamps"], metadata["speakers"]
    if time.shape != (n, 2) or not np.isfinite(time).all() or np.any(time[:, 1] < time[:, 0]):
        raise ValueError("Invalid signed utterance start/end times")
    if (speakers.shape != (n, 2 if dataset == "IEMOCAP" else 9)
            or not np.isin(speakers, (0, 1)).all() or not np.all(speakers.sum(axis=1) == 1)):
        raise ValueError("Invalid signed speaker observations")
    for name in ("lyx_text_valid", "audio_valid", "visual_valid"):
        if metadata[name].shape != (n,) or metadata[name].dtype != np.bool_:
            raise ValueError("Invalid frozen modality validity metadata")
    if not metadata["lyx_text_valid"].all():
        raise ValueError("The frozen released-text path requires every real text observation")


def _assemble(dataset, role, metadata, values, valid, hashes):
    """Preserve release traversal, including unknown rows as real context."""
    _check_metadata(dataset, metadata)
    n, offset, items, seen_dialogues = len(metadata["dialogue_id"]), 0, [], set()
    for dialogue, rows in groupby(metadata["dialogue_id"].tolist()):
        length = sum(1 for _ in rows)
        take = slice(offset, offset + length)
        if dialogue in seen_dialogues or not np.array_equal(metadata["source_utterance_index"][take], np.arange(length)):
            raise ValueError("Noncontiguous published Dialogue sequence")
        seen_dialogues.add(dialogue)
        labels = metadata["masked_labels"][take].astype(np.int64, copy=True)
        observed = {name: torch.from_numpy(valid[name][take].copy()) for name in WIDTHS[dataset]}
        item = {
            "dataset": dataset, "split": role, "dialogue_id": dialogue,
            "utterance_ids": metadata["utterance_id"][take].tolist(),
            "utterance_indices": metadata["source_utterance_index"][take].copy(),
            "canonical_utterance_indices": metadata["canonical_utterance_index"][take].copy(),
            "utterance_time_seconds": metadata["timestamps"][take].copy(),
            "speakers": torch.from_numpy(metadata["speakers"][take].astype(np.float32, copy=True)),
            "features": {name: torch.from_numpy(values[name][take].copy()) for name in WIDTHS[dataset]},
            "valid": observed,
            "missing_reason": {name: np.where(valid[name][take], "", "frozen_rebuilt_common_validity")
                               for name in WIDTHS[dataset]},
            "labels": torch.from_numpy(labels),
            "label_mask": torch.from_numpy(labels >= 0),
            "input_sha256": {name: np.full(length, hashes[name], dtype="U64") for name in WIDTHS[dataset]},
        }
        items.append(item)
        offset += length
    if offset != n:
        raise ValueError("Published traversal lost real context positions")
    return items


def load_dataset(source_root, dataset, role):
    """Return existing dialogue-item schema and aggregate source/mask receipt."""
    if dataset not in CLASSES or role not in ROLES:
        raise ValueError("Phase 2 permits only IEMOCAP/MELD Train and Validation")
    evidence = _evidence()
    expected = evidence["roles"][f"{dataset}/{role}"]
    recorded_metadata = HISTORICAL_ROOT / f"features_reconstructed_v2/hybrid_text_20261204/aligned/{dataset}/{role}.npz"
    metadata_path = _source_path(source_root, recorded_metadata)
    metadata_signature = evidence["sources"][str(recorded_metadata)]["sha256"]
    metadata = _members(metadata_path, METADATA_MEMBERS, metadata_signature, metadata=True)
    _check_metadata(dataset, metadata)
    if len(metadata["masked_labels"]) != expected["rows"]:
        raise ValueError("Canonical role cohort changed")
    values, valid, hashes, sources = {}, {}, {}, {}
    for name, shape in WIDTHS[dataset].items():
        record = expected["modalities"][name]
        path = _source_path(source_root, record["path"])
        # Archive member names may differ between frozen feature generations.
        if path.stem not in ROLES or sha256_file(path) != record["sha256"]:
            raise ValueError("Frozen rebuilt feature shard signature/role changed")
        with np.load(path, allow_pickle=False) as archive:
            index = "source_utterance_index" if "source_utterance_index" in archive.files else "utterance_index"
        shard = _members(path, ("dialogue_id", "utterance_id", index, "features", "valid"), record["sha256"])
        vector, observed = _join(metadata, shard)
        n = expected["rows"]
        if (vector.shape != (n, *shape) or vector.dtype != np.float32 or observed.shape != (n,)
                or observed.dtype != np.bool_ or not np.isfinite(vector).all()
                or np.any(vector[~observed] != 0)):
            raise ValueError("Rebuilt feature dimensions/dtypes/missing values changed")
        common = observed & metadata["lyx_text_valid" if name == "text" else f"{name}_valid"]
        broadcast = (n,) + (1,) * len(shape)
        effective = np.where(common.reshape(broadcast), vector, np.float32(0))
        digest = array_sha256(effective)
        if digest != record["effective_values_sha256"]:
            raise ValueError("Effective model values differ from the frozen Phase 1 baseline")
        values[name], valid[name], hashes[name] = effective, common, record["sha256"]
        sources[name] = {"path": str(path), "sha256": hashes[name], "effective_values_sha256": digest,
                         "shape": list(vector.shape), "valid_rows": int(common.sum())}
    items = _assemble(dataset, role, metadata, values, valid, hashes)
    labels = metadata["masked_labels"]
    known = labels >= 0
    if int(known.sum()) != expected["known_raw_labels"]:
        raise ValueError("Canonical supervision mask changed from signed Phase 1 findings")
    receipt = {
        "dataset": dataset, "role": role, "group": "D" if dataset == "IEMOCAP" else "MinMax_B_Visual_V0",
        "runtime_av_arm": "D", "visual": "V0", "phase1_evidence_sha256": PHASE1_SHA256,
        "metadata": {"path": str(metadata_path), "sha256": metadata_signature,
                     "decoded_members": list(METADATA_MEMBERS)},
        "sources": sources, "rows": len(labels), "dialogues": len(items),
        "known_supervised_rows": int(known.sum()), "unknown_context_rows": int((~known).sum()),
        "unknown_supervised_rows": 0, "supervised_label_counts": np.bincount(labels[known], minlength=CLASSES[dataset]).tolist(),
        "published_order_preserved": True, "timestamps_resorted": False,
        "all_real_context_positions_retained": True, "official_and_rebuilt_validity_preserved": True,
        "official_feature_values_decoded": False, "official_feature_values_as_inputs": False,
        "test_archives_opened": False, "feature_files_modified": False,
    }
    return items, receipt
