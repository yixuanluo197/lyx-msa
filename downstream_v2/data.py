"""Canonical V2 tensors with distinct sequence, speaker, modality and target masks."""

from collections import Counter
from itertools import groupby
from pathlib import Path
import csv

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from extractor_reconstruction.prepare_inputs import ANNOTATION, IEM_LABELS, MELD_LABELS
from extractor_reconstruction_v2.full_generation.store import (
    CANONICAL_SHA, KEYS, REPO, SPECS, open_gate, read_json, sha256,
)
from extractor_reconstruction_v2.full_generation.training_inputs import (
    CLASS_COUNT, SPEAKER_WIDTH, SUPERVISION_INDEX, iter_dialogues,
)


FEATURE_MANIFEST_SHA = "bc4df148bd613ef9146096a69aaf6846ab46749ca029ec9576461d770ed5ee78"
MODELS = ("m3net", "cmerc")
SEEDS = (20261203, 20261204, 20261205)


def _pinned_manifest(manifest):
    if sha256(manifest) != FEATURE_MANIFEST_SHA:
        raise ValueError("Downstream data must use the accepted ccee80b feature manifest")


def _tensor_dialogue(record):
    item = {name: value for name, value in record.items() if name != "features"}
    item["features"] = {}
    size = len(record["utterance_ids"])
    expected = SPECS[record["dataset"]]
    if (size <= 0 or not np.array_equal(record["utterance_indices"], np.arange(size))
            or len(set(record["utterance_ids"])) != size):
        raise ValueError("Non-Canonical sequence order or duplicate utterance")
    time = record["utterance_time_seconds"]
    if (time.shape != (size, 2) or not np.isfinite(time).all()
            or np.any(np.diff(time[:, 0]) < 0) or np.any(time[:, 1] < time[:, 0])):
        raise ValueError("Inconsistent utterance timestamps")
    speakers = record["speakers"]
    if (speakers.shape != (size, SPEAKER_WIDTH[record["dataset"]]) or not np.isin(speakers, (0, 1)).all()
            or not np.array_equal(speakers.sum(axis=1), np.ones(size))):
        raise ValueError("Real utterances require exactly one speaker slot")
    item["speakers"] = torch.from_numpy(np.array(speakers, dtype=np.float32, copy=True))
    for modality, shape in expected.items():
        features = record["features"][modality]
        valid = record["valid"][modality]
        reasons = record["missing_reason"][modality]
        broadcast_shape = (size,) + (1,) * len(shape)
        if (not isinstance(features, np.ma.MaskedArray) or features.shape != (size, *shape)
                or features.dtype != np.float32
                or valid.shape != (size,) or valid.dtype != np.bool_
                or not np.array_equal(np.ma.getmaskarray(features),
                                      np.broadcast_to((~valid).reshape(broadcast_shape), features.shape))
                or not np.array_equal(reasons != "", ~valid)):
            raise ValueError(f"Inconsistent {modality} feature tensor, mask or reason")
        # Materialize exact zeros only at absent positions and retain an independent boolean mask.
        item["features"][modality] = torch.from_numpy(np.array(features.filled(0), copy=True))
    item["valid"] = {
        modality: torch.from_numpy(np.array(valid, dtype=np.bool_, copy=True))
        for modality, valid in record["valid"].items()
    }
    mask = record["label_mask"]
    if mask.shape != (size,) or mask.dtype != np.bool_:
        raise ValueError("Invalid independent supervision mask")
    item["label_mask"] = torch.from_numpy(np.array(mask, dtype=np.bool_, copy=True))
    if record["split"] == "test":
        if mask.any() or "labels" in record:
            raise ValueError("Training input entry point received Test supervision")
    else:
        labels = record["labels"]
        if (labels.shape != (size,) or np.any(labels[~mask] != -1)
                or np.any((labels[mask] < 0) | (labels[mask] >= CLASS_COUNT[record["dataset"]]))):
            raise ValueError("Known and unknown targets do not match supervision mask")
        item["labels"] = torch.from_numpy(np.array(labels, dtype=np.int64, copy=True))
    return item


def prepare_dialogues(runtime, manifest, dataset, split, *, supervision_index=SUPERVISION_INDEX):
    """Verify accepted shards once and keep modality tensors and masks in CPU memory."""
    _pinned_manifest(manifest)
    return [
        _tensor_dialogue(item)
        for item in iter_dialogues(runtime, manifest, dataset, split, supervision_index=supervision_index)
    ]


def collate_dialogues(items):
    """Pad without removing any canonical row.

    Feature tensors and qmask are time-major. All masks and labels are
    batch-major. Dialogue and utterance metadata preserve the unpadded sequence.
    """
    if not items or any(item["dataset"] != items[0]["dataset"] or item["split"] != items[0]["split"] for item in items):
        raise ValueError("A batch requires at least one dialogue from a common dataset and role")
    def pad(values, batch_first, padding_value=0):
        return pad_sequence(values, batch_first=batch_first, padding_value=padding_value)

    keys = tuple(SPECS[items[0]["dataset"]])
    features = {modality: pad([item["features"][modality] for item in items], False) for modality in keys}
    qmask = pad([item["speakers"] for item in items], False)
    sizes = [len(item["utterance_ids"]) for item in items]
    labels = [
        item["labels"] if "labels" in item else torch.full((size,), -1, dtype=torch.long)
        for item, size in zip(items, sizes)
    ]
    return {
        **features,
        "text_layers": tuple(features["text"].unbind(dim=2)),
        "qmask": qmask,
        "umask": torch.arange(qmask.shape[0])[None, :] < torch.tensor(sizes)[:, None],
        "modality_valid": {modality: pad([item["valid"][modality] for item in items], True) for modality in keys},
        "label_mask": pad([item["label_mask"] for item in items], True),
        "labels": pad(labels, True, -1),
        "dataset": items[0]["dataset"],
        "split": items[0]["split"],
        "dialogue_ids": [item["dialogue_id"] for item in items],
        "utterance_ids": [item["utterance_ids"] for item in items],
        "utterance_indices": [item["utterance_indices"] for item in items],
        "utterance_time_seconds": [item["utterance_time_seconds"] for item in items],
        "missing_reason": {modality: [item["missing_reason"][modality] for item in items] for modality in keys},
        "input_sha256": {modality: [item["input_sha256"][modality] for item in items] for modality in keys},
    }


def move_batch(batch, device):
    """Move explicit masks together with inputs; regenerate text-layer views in place."""
    moved = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    moved["text_layers"] = tuple(moved["text"].unbind(dim=2))
    moved["modality_valid"] = {name: mask.to(device) for name, mask in batch["modality_valid"].items()}
    return moved


def verify_final_token(token, expected_sha256, manifest):
    """Gate actual Test targets on an externally SHA-pinned 12-checkpoint selection lock."""
    if sha256(token) != expected_sha256:
        raise ValueError("Final evaluation token changed or was not authorized")
    lock = read_json(token)
    _pinned_manifest(manifest)
    expected = {f"{model}/{dataset}/{seed}" for model in MODELS for dataset in SPECS for seed in SEEDS}
    if (lock.get("phase") != "FINAL_TEST_ONLY" or lock.get("feature_manifest_sha256") != FEATURE_MANIFEST_SHA
            or lock.get("canonical_sha256") != CANONICAL_SHA or set(lock.get("checkpoints", {})) != expected):
        raise ValueError("Final evaluation token lacks the fixed checkpoint roster or source provenance")
    for key, entry in lock["checkpoints"].items():
        model, dataset, seed = key.split("/")
        checkpoint, selection = Path(entry["path"]), Path(entry["selection_receipt"])
        if not checkpoint.is_absolute() or not selection.is_absolute():
            raise ValueError("Final evaluation token paths must be absolute")
        if sha256(checkpoint) != entry["sha256"] or sha256(selection) != entry["selection_receipt_sha256"]:
            raise ValueError(f"Final evaluation checkpoint or receipt drifted for {key}")
        receipt = read_json(selection)
        if (receipt.get("model") != model or receipt.get("dataset") != dataset or receipt.get("seed") != int(seed)
                or receipt.get("checkpoint_sha256") != entry["sha256"]
                or receipt.get("criterion") != "validation_weighted_f1"
                or receipt.get("test_labels_read") is not False
                or type(receipt.get("selected_epoch")) is not int or receipt["selected_epoch"] <= 0):
            raise ValueError(f"Checkpoint selection cannot authorize final evaluation for {key}")
    return lock


def _source_targets(rows, dataset, *, meld_csv=None):
    """Read original annotations for the supplied split only after the caller's authorization."""
    if not rows or dataset not in SPECS or any(row["dataset"] != dataset for row in rows):
        raise ValueError("A nonempty homogeneous source row list is required")
    inventory, targets = {}, {}
    if dataset == "IEMOCAP":
        for dialogue, members in groupby(rows, key=lambda row: row["dialogue_id"]):
            group = list(members)
            transcript = Path(group[0]["text_source"])
            annotation = transcript.parent.parent / "EmoEvaluation" / f"{dialogue}.txt"
            wanted = {row["utterance_id"] for row in group}
            inventory[str(annotation)] = sha256(annotation)
            with annotation.open(encoding="utf-8") as stream:
                for line in stream:
                    match = ANNOTATION.match(line)
                    if match is None or match[3] not in wanted:
                        continue
                    key = (dialogue, match[3])
                    if key in targets:
                        raise ValueError(f"Duplicate IEMOCAP target for {key}")
                    targets[key] = IEM_LABELS.index(match[4]) if match[4] in IEM_LABELS else -1
    else:
        sources = {row["text_source"] for row in rows}
        if len(sources) != 1:
            raise ValueError("MELD evaluation requires exactly one pinned official split CSV")
        source = Path(meld_csv) if meld_csv is not None else Path(next(iter(sources)))
        digest = sha256(source)
        if any(row["text_source_sha256"] != digest for row in rows):
            raise ValueError("MELD source CSV digest differs from the accepted transcript source")
        inventory[str(source)] = digest
        lookup = {(row["raw_dialogue_id"], row["utterance_id"]): row for row in rows}
        if len(lookup) != len(rows):
            raise ValueError("Duplicate signed MELD raw key")
        with source.open(encoding="utf-8-sig", newline="") as stream:
            for annotation in csv.DictReader(stream):
                raw_key = (int(annotation["Dialogue_ID"]), int(annotation["Utterance_ID"]))
                row = lookup[raw_key]
                key = (row["dialogue_id"], row["utterance_id"])
                if (key in targets or annotation["Speaker"] != row["speaker"]
                        or annotation["Utterance"] != row["text"]):
                    raise ValueError(f"MELD label row does not match the signed source transcript for {raw_key}")
                targets[key] = MELD_LABELS.index(annotation["Emotion"])
    keys = [(row["dialogue_id"], row["utterance_id"]) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(targets):
        raise ValueError(f"{dataset}: original label coverage differs from the canonical utterances")
    return [targets[key] for key in keys], inventory


def load_final_test_labels(items, dataset, token, *, token_sha256, runtime, manifest, meld_csv=None):
    """Join actual Test labels after selection is locked; return item copies and source provenance."""
    verify_final_token(token, token_sha256, manifest)
    _, groups = open_gate(runtime)
    rows = groups[(dataset, "test")]
    observed = [
        (item["dialogue_id"], utt, int(index))
        for item in items for utt, index in zip(item["utterance_ids"], item["utterance_indices"])
    ]
    if (any(item["dataset"] != dataset or item["split"] != "test" or item["label_mask"].any() or "labels" in item
            for item in items) or observed != [tuple(row[key] for key in KEYS) for row in rows]):
        raise ValueError("Final evaluation requires unchanged label-free Canonical Test inputs in order")
    if meld_csv is not None and dataset != "MELD":
        raise ValueError("A MELD CSV override cannot be used for IEMOCAP")
    targets, inventory = _source_targets(rows, dataset, meld_csv=meld_csv)
    labeled, offset = [], 0
    for item in items:
        limit = offset + len(item["utterance_ids"])
        labels = torch.tensor(targets[offset:limit], dtype=torch.long)
        labeled.append({**item, "labels": labels, "label_mask": labels >= 0})
        offset = limit
    return labeled, {
        "phase": "FINAL_TEST_ONLY", "token_sha256": token_sha256, "dataset": dataset,
        "source_files_sha256": inventory, "canonical_dialogues": len(items),
        "known_labels": sum(target >= 0 for target in targets),
        "unknown_labels": sum(target < 0 for target in targets),
    }
