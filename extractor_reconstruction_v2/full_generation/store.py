"""Signed input gate and Canonical V2 feature shard contract."""
import hashlib
import json
import math
import os
from pathlib import Path
from functools import lru_cache
import tempfile

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROLE = ("train", "validation", "test")
SPECS = {
    "IEMOCAP": {"text": (4, 1024), "audio": (1582,), "visual": (100,)},
    "MELD": {"text": (4, 1024), "audio": (300,), "visual": (342,)},
}
COUNTS = {
    "IEMOCAP": ((108, 5163), (12, 647), (31, 1623)),
    "MELD": ((1038, 9989), (114, 1109), (280, 2610)),
}
CANONICAL_SHA = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
FREEZE_SHA = "6e168a380edeed7d645be23f2d47c41e8fc9bf733837033d42183474548d077e"
C100_SHA = "90b18fbc36ce43af8247e0a19b3026cc35a814f9161983dd29b03aaa551f8b71"
RAW_SHA = "b5d71e7652d71b16726a2889315271cc3873dba4b768609a00b60f064ae1f12a"
TV_SHA = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
FORBIDDEN = {"label", "labels", "label_source", "label_source_sha256", "source_emotion", "emotion", "sentiment"}
KEYS = ("dialogue_id", "utterance_id", "utterance_index")
ARRAYS = {*KEYS, "features", "valid", "missing_reason", "input_sha256", "label_mask"}
HEX = frozenset("0123456789abcdef")


def sha256(file):
    result = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, payload):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def digest_ok(value):
    return isinstance(value, str) and len(value) == 64 and all(char in HEX for char in value)


def rows_by_split(rows, canonical):
    groups = {(dataset, role): [] for dataset in SPECS for role in ROLE}
    for row in rows:
        key = (row["dataset"], row["split"])
        if key not in groups or FORBIDDEN.intersection(row):
            raise ValueError("Source records must use Canonical dataset/role and omit actual label fields")
        if type(row["label_mask"]) is not bool or (row["split"] == "test" and row["label_mask"]):
            raise ValueError("Unexpected supervision mask for the inference input")
        groups[key].append(row)
    for (dataset, role), current in groups.items():
        split = canonical["datasets"][dataset]["splits"][role]
        dialogues = list(dict.fromkeys(row["dialogue_id"] for row in current))
        if (dialogues != split["dialogue_ids"] or (len(dialogues), len(current)) != COUNTS[dataset][ROLE.index(role)]
                or len(current) != split["utterance_count"]):
            raise ValueError(f"{dataset}/{role}: Canonical Dialogue order or counts differ")
        positions, previous, distinct = {}, -1, set()
        ranks = {key:index for index,key in enumerate(dialogues)}
        for row in current:
            dialogue, utterance, index = (row[key] for key in KEYS)
            pair = (dialogue, utterance)
            if pair in distinct or index != positions.get(dialogue, 0) or ranks[dialogue] < previous:
                raise ValueError(f"{dataset}/{role}: duplicate key or utterance order drift")
            positions[dialogue] = index + 1
            previous = ranks[dialogue]
            distinct.add(pair)
    return groups


@lru_cache(maxsize=2)
def _opened(runtime, gate_sha, input_sha, canonical_sha):
    gate = read_json(runtime/"preflight.json")
    if (not gate["frozen_inference_only"] or gate["canonical_sha256"] != CANONICAL_SHA
            or gate["freeze_manifest_sha256"] != FREEZE_SHA or gate["iemocap_c100_config_sha256"] != C100_SHA
            or gate["raw_source_sha256"] != RAW_SHA or gate["inference_input_sha256"] != input_sha
            or canonical_sha != CANONICAL_SHA or gate["test_label_access"] is not False
            or gate["store_sha256"] != sha256(__file__)):
        raise ValueError("Frozen inference preflight mismatch")
    if set(gate["lanes"]) != {f"{dataset}/{modality}" for dataset in SPECS for modality in SPECS[dataset]}:
        raise ValueError("Preflight must authenticate all six lanes")
    canonical = read_json(REPO/"canonical_split/canonical_split_manifest.json")
    with (runtime/"inference_inputs.jsonl").open(encoding="utf-8") as stream:
        grouped = rows_by_split((json.loads(line) for line in stream), canonical)
    return gate, grouped


def open_gate(runtime):
    runtime = Path(runtime).resolve()
    seal = (runtime/"preflight.sha256").read_text().strip()
    actual = sha256(runtime/"preflight.json")
    if seal != actual:
        raise ValueError("Local approval SHA-256 differs from transferred preflight")
    return _opened(runtime, actual, sha256(runtime/"inference_inputs.jsonl"),
                   sha256(REPO/"canonical_split/canonical_split_manifest.json"))


def open_job(runtime, dataset, modality, split):
    gate, grouped = open_gate(runtime)
    if modality not in SPECS[dataset] or split not in ROLE or f"{dataset}/{modality}" not in gate["lanes"]:
        raise ValueError("Unregistered frozen inference job")
    return [row.copy() for row in grouped[(dataset, split)]]


def input_hash(row, modality):
    if modality == "text":
        return hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
    prefix = "audio" if modality == "audio" else "video"
    digest = row[f"{prefix}_sha256"]
    if digest is None and row[f"{prefix}_path"] is None:
        return ""
    if not digest_ok(digest):
        raise ValueError(f"Malformed raw {prefix} digest in approved input")
    return digest


def verify_arrays(arrays, dataset, modality, rows):
    if set(arrays) != ARRAYS:
        raise ValueError("Feature shard does not use the V2 contract")
    n = len(rows)
    for field in KEYS:
        value = arrays[field]
        want_kind = "iu" if dataset == "MELD" or field == "utterance_index" else "U"
        if value.shape != (n,) or value.dtype.kind not in want_kind or value.tolist() != [row[field] for row in rows]:
            raise ValueError(f"Canonical keys or order differ for {field}")
    features, valid, reasons = (arrays[key] for key in ("features", "valid", "missing_reason"))
    if features.dtype != np.float32 or features.shape != (n, *SPECS[dataset][modality]) or not np.isfinite(features).all():
        raise ValueError("Expected finite float32 features with registered dimensionality")
    if (valid.shape != (n,) or valid.dtype != np.bool_ or reasons.shape != (n,) or reasons.dtype.kind != "U"
            or np.any(valid == (np.char.str_len(reasons) > 0)) or np.any(features[~valid] != 0)):
        raise ValueError("Missing observations must have zero placeholders and explicit reasons")
    if np.any(~np.any(features[valid].reshape((int(valid.sum()), math.prod(features.shape[1:]))) != 0, axis=1)):
        raise ValueError("A valid feature has no observed activation")
    inputs, loss_mask = arrays["input_sha256"], arrays["label_mask"]
    if (inputs.dtype.kind != "U" or inputs.shape != (n,) or inputs.tolist() != [input_hash(row, modality) for row in rows]
            or np.any(valid & (inputs == ""))):
        raise ValueError("Raw per-utterance SHA-256 provenance differs")
    if loss_mask.dtype != np.bool_ or loss_mask.shape != (n,) or loss_mask.tolist() != [row["label_mask"] for row in rows]:
        raise ValueError("Canonical unknown-label mask was changed")


def verify_repeat(repeat, n):
    ix = repeat["indices"]
    error = repeat["max_absolute_error"]
    if (not ix or len(set(ix)) != len(ix) or any(type(i) is not int or not 0 <= i < n for i in ix)
            or type(repeat["bitwise_equal"]) is not bool or not math.isfinite(error) or not 0 <= error <= 1e-6
            or (repeat["bitwise_equal"] and error != 0) or not repeat["mode"]):
        raise ValueError("Repeat inference evidence fails the frozen feature tolerance")


def write_shard(runtime, dataset, modality, split, features, valid, missing_reason, *, repeat, execution):
    root = Path(runtime)
    rows = open_job(root, dataset, modality, split)
    gate, _ = open_gate(root)
    verify_repeat(repeat, len(rows))
    out = root/dataset/modality/f"{split}.npz"
    receipt = out.with_suffix(".json")
    if out.exists() or receipt.exists():
        raise FileExistsError(f"Refusing to overwrite output for {dataset}/{modality}/{split}")
    out.parent.mkdir(parents=True,exist_ok=True)
    arrays = {
        **{field: np.array([row[field] for row in rows]) for field in KEYS},
        "features": np.asarray(features), "valid": np.asarray(valid), "missing_reason": np.asarray(missing_reason, dtype=str),
        "input_sha256": np.array([input_hash(row,modality) for row in rows], dtype="U64"),
        "label_mask": np.array([row["label_mask"] for row in rows], dtype=bool),
    }
    verify_arrays(arrays,dataset,modality,rows)
    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=f".{split}.", suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        np.savez(handle, **arrays)
    try:
        os.link(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)
    reasons, counts = np.unique(arrays["missing_reason"][~arrays["valid"]],return_counts=True)
    result = {
        "dataset":dataset, "modality":modality, "split":split, "feature_sha256":sha256(out),
        "shape":list(arrays["features"].shape), "dtype":"float32", "rows":len(rows),
        "valid":int(arrays["valid"].sum()), "missing_reasons":dict(zip(reasons.tolist(),counts.tolist())),
        "supervised_rows":int(arrays["label_mask"].sum()),
        "inference_input_sha256":gate["inference_input_sha256"],"preflight_sha256":sha256(root/"preflight.json"),
        "frozen_lane":gate["lanes"][f"{dataset}/{modality}"],
        "row_input_hashes_sha256": hashlib.sha256(arrays["input_sha256"].tobytes()).hexdigest(),
        "test_labels_accessed":False, "repeat":repeat, "execution":execution,
    }
    write_json(receipt,result)
    return result
