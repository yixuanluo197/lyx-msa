"""Read accepted V2 features in Canonical dialogue and utterance order.

Use `iter_dialogues(runtime, release_manifest, dataset, split)` with the
published V2 manifest. Each item has the utterance IDs, order and times,
speaker one-hot matrix, a `label_mask`, and modality dictionaries
`features`, `valid`, `missing_reason` and `input_sha256`. Feature arrays
have shapes `(utterances, 4, 1024)` for text and `(utterances, width)` for
audio and visual. The leading axis of each feature array carries a NumPy
mask wherever its modality is missing. Preserve the corresponding Boolean
`valid` vector when adapting the data to a tensor backend. Backends such as
PyTorch may drop NumPy masks. `dense_if_complete` is available for consumers
that require a dense array and have no way to handle missing observations.

Only Train and Validation items include `labels`, with -1 placeholders
where `label_mask` is false. Test items never contain targets and their
label masks are entirely false. Speaker and supervision indicators are
independent of modality validity. The loader opens every modality shard
for one split, validates it against the accepted manifest and the signed
input index, and yields dialogues using those arrays.
"""
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .store import (
    CANONICAL_SHA, KEYS, REPO, ROLE, SPECS, TV_SHA, open_gate, read_json, sha256,
    verify_arrays,
)


STATUS = "READY_FOR_M3NET_CMERC_TRAINING"
SUPERVISION_INDEX = REPO / "features_reconstructed/train_validation_input_manifest.jsonl"
CLASS_COUNT = {"IEMOCAP": 6, "MELD": 7}
SPEAKER_WIDTH = {"IEMOCAP": 2, "MELD": 9}


def _labels(path, dataset, split, rows, expected_sha):
    if split not in ("train", "validation") or expected_sha != TV_SHA or sha256(path) != TV_SHA:
        raise ValueError("Supervision requires the pinned Train/Validation-only source")
    labels = []
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["split"] not in ("train", "validation"):
                raise ValueError("A non-supervision role entered the Train/Validation index")
            if (row["dataset"], row["split"]) != (dataset, split):
                continue
            label = row["label"]
            if label is not None and (type(label) is not int or not 0 <= label < CLASS_COUNT[dataset]):
                raise ValueError("Unregistered classification target")
            labels.append((tuple(row[key] for key in KEYS), label))
    if (len(labels) != len(rows)
            or any(key != tuple(row[field] for field in KEYS) or (label is not None) != row["label_mask"]
                   for (key, label), row in zip(labels, rows))):
        raise ValueError("Supervision IDs, order or unknown-label mask differ from the signed inputs")
    return np.asarray([label if label is not None else -1 for _, label in labels], dtype=np.int64)


def _shards(runtime, release, dataset, split, rows):
    arrays = {}
    for modality in SPECS[dataset]:
        entry = release["shards"][f"{dataset}/{modality}/{split}"]
        relative = Path(dataset, modality, f"{split}.npz")
        path = runtime / relative
        if Path(entry["path"]) != relative or sha256(path) != entry["sha256"]:
            raise ValueError(f"Accepted feature shard path or SHA-256 differs: {relative}")
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files}
        verify_arrays(values, dataset, modality, rows)
        arrays[modality] = values
    return arrays


def iter_dialogues(runtime, release_manifest, dataset, split, *, supervision_index=SUPERVISION_INDEX):
    """Yield V2 feature records with explicit modality and supervision masks."""
    if dataset not in SPECS or split not in ROLE:
        raise ValueError("Unregistered dataset or split")
    root = Path(runtime)
    release = read_json(release_manifest)
    expected = {f"{ds}/{modality}/{role}" for ds, modalities in SPECS.items()
                for modality in modalities for role in ROLE}
    if release["status"] != STATUS or set(release["shards"]) != expected:
        raise ValueError("All 18 feature shards must be accepted before loading them")
    gate, groups = open_gate(root)
    if (release["preflight_sha256"] != sha256(root / "preflight.json")
            or release["inference_input_sha256"] != gate["inference_input_sha256"]
            or release["canonical_sha256"] != CANONICAL_SHA):
        raise ValueError("Accepted manifest is not bound to the current signed generation")
    rows = groups[(dataset, split)]
    modalities = _shards(root, release, dataset, split, rows)
    labels = None
    if split != "test":
        labels = _labels(supervision_index, dataset, split, rows, gate["train_validation_supervision_source_sha256"])
    for dialogue_id, members in groupby(enumerate(rows), key=lambda record: record[1]["dialogue_id"]):
        current = list(members)
        index = slice(current[0][0], current[-1][0] + 1)
        datum = [row for _, row in current]
        speaker_indices = np.asarray([row["speaker_index"] for row in datum], dtype=np.int64)
        if np.any((speaker_indices < 0) | (speaker_indices >= SPEAKER_WIDTH[dataset])):
            raise ValueError("Unexpected Canonical speaker index")
        observation = {
            "dataset": dataset, "split": split, "dialogue_id": dialogue_id,
            "utterance_ids": [row["utterance_id"] for row in datum],
            "utterance_indices": np.asarray([row["utterance_index"] for row in datum], dtype=np.int64),
            "utterance_time_seconds": np.asarray(
                [(row["utterance_start_seconds"], row["utterance_end_seconds"]) for row in datum], dtype=np.float64),
            "speakers": np.eye(SPEAKER_WIDTH[dataset], dtype=np.float32)[speaker_indices],
            "label_mask": modalities["text"]["label_mask"][index],
            **{field: {key: values[field][index] for key, values in modalities.items()}
               for field in ("valid", "missing_reason", "input_sha256")},
            "features": {},
        }
        for modality, values in modalities.items():
            features = values["features"][index]
            mask = (~observation["valid"][modality]).reshape((-1,) + (1,) * (features.ndim - 1))
            observation["features"][modality] = np.ma.array(
                features, mask=np.broadcast_to(mask, features.shape), copy=False)
        if labels is not None:
            observation["labels"] = labels[index]
        yield observation


def dense_if_complete(dialogue, modality):
    """Return an unmasked modality only when every utterance has that observation."""
    if not dialogue["valid"][modality].all():
        raise ValueError(f"{modality} has missing rows; the training consumer must honor its validity mask")
    return np.asarray(dialogue["features"][modality])
