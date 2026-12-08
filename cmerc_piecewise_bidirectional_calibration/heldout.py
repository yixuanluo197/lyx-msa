"""Blind projections and explicit freeze/prediction-seal gates for held-out use.

These helpers do not discover or open any real Test asset at import time.
Excluded JSON values are lexically skipped rather than deserialized. NumPy ZIP
members are requested individually, so label-bearing archive members stay closed.
"""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.special import expit


STATUS = "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM"
IDENTITY = {"dialogue_id", "utterance_id", "source_utterance_index",
            "utterance_index", "canonical_utterance_index"}
BLIND_NPZ_MEMBERS = IDENTITY | {"log_probabilities"}
PREDICTION_KEYS = {f"{dataset}/{seed}" for dataset in ("IEMOCAP", "MELD")
                   for seed in range(20261203, 20261208)}
PREDICTION_REQUIRED = {"dialogue_id", "utterance_id", "source_utterance_index", "clean_top1", "available",
                       "c0", "e1", "piecewise_bias", "logit_e2", "piecewise_e2"}
PREDICTION_OPTIONAL = {"s", "lambda", "lambda_score"}
_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
_HEX = frozenset(b"0123456789abcdefABCDEF")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _forbidden(name):
    lower = str(name).lower()
    return any(word in lower for word in ("label", "correct", "ground_truth", "metric")) or lower in {"known", "target", "targets"}


def _specification(allowed):
    if isinstance(allowed, dict):
        result = {}
        for name, spec in allowed.items():
            if not isinstance(name, str) or _forbidden(name):
                raise ValueError("A blind projection cannot request labels, correctness or metrics")
            if spec is True:
                result[name] = True
            elif isinstance(spec, dict):
                result[name] = _specification(spec)
            else:
                raise ValueError("Projection leaves must be True or nested field dictionaries")
        return result
    if isinstance(allowed, (str, bytes)):
        raise ValueError("Use a collection of field names, not a string")
    return _specification(dict.fromkeys(allowed, True))


class _Projection:
    def __init__(self, raw):
        self.raw = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)

    def ws(self, position):
        while position < len(self.raw) and self.raw[position] in b" \t\r\n":
            position += 1
        return position

    def string_end(self, position):
        if position >= len(self.raw) or self.raw[position] != 34:
            raise ValueError("Expected JSON string")
        position += 1
        while position < len(self.raw):
            char = self.raw[position]
            if char == 34:
                return position + 1
            if char < 32:
                raise ValueError("Unescaped control byte in JSON string")
            if char == 92:
                position += 1
                if position >= len(self.raw):
                    break
                escape = self.raw[position]
                if escape == 117:
                    if position + 4 >= len(self.raw) or any(c not in _HEX for c in self.raw[position+1:position+5]):
                        raise ValueError("Invalid JSON Unicode escape")
                    position += 4
                elif escape not in b'"\\/bfnrt':
                    raise ValueError("Invalid JSON escape")
            position += 1
        raise ValueError("Unterminated JSON string")

    def scalar_end(self, position):
        end = position
        while end < len(self.raw) and self.raw[end] not in b" \t\r\n,]}":
            end += 1
        token = self.raw[position:end]
        if token not in (b"true", b"false", b"null") and not _NUMBER.fullmatch(token):
            raise ValueError("Invalid JSON scalar token")
        return end

    def skip(self, position, depth=0):
        if depth > 256:
            raise ValueError("JSON nesting exceeds blind projection limit")
        position = self.ws(position)
        if position >= len(self.raw):
            raise ValueError("Missing JSON value")
        char = self.raw[position]
        if char == 34:
            return self.string_end(position)
        if char not in (91, 123):
            return self.scalar_end(position)
        close = 93 if char == 91 else 125
        position = self.ws(position+1)
        if position < len(self.raw) and self.raw[position] == close:
            return position+1
        while True:
            if char == 123:
                position = self.ws(self.string_end(position))
                if position >= len(self.raw) or self.raw[position] != 58:
                    raise ValueError("Missing JSON object colon")
                position += 1
            position = self.ws(self.skip(position, depth+1))
            if position >= len(self.raw):
                raise ValueError("Unterminated JSON container")
            if self.raw[position] == close:
                return position+1
            if self.raw[position] != 44:
                raise ValueError("Missing JSON container comma")
            position = self.ws(position+1)

    def take(self, position, spec, depth=0):
        if depth > 256:
            raise ValueError("JSON nesting exceeds blind projection limit")
        position = self.ws(position)
        if position >= len(self.raw):
            raise ValueError("Missing JSON value")
        char = self.raw[position]
        if isinstance(spec, dict):
            if char != 123:
                raise ValueError("Nested projection requires a JSON object")
            result, seen = {}, set()
            position = self.ws(position+1)
            if position < len(self.raw) and self.raw[position] == 125:
                return result, position+1
            while True:
                end = self.string_end(position)
                key = json.loads(self.raw[position:end])
                if key in seen:
                    raise ValueError("Duplicate JSON object key")
                seen.add(key)
                position = self.ws(end)
                if position >= len(self.raw) or self.raw[position] != 58:
                    raise ValueError("Missing JSON object colon")
                position += 1
                if key in spec:
                    result[key], position = self.take(position, spec[key], depth+1)
                else:
                    position = self.skip(position, depth+1)
                position = self.ws(position)
                if position >= len(self.raw):
                    raise ValueError("Unterminated JSON object")
                if self.raw[position] == 125:
                    return result, position+1
                if self.raw[position] != 44:
                    raise ValueError("Missing JSON object comma")
                position = self.ws(position+1)
        if char == 123:
            raise ValueError("Object-valued leaves require an explicit nested field whitelist")
        if char == 91:
            values = []
            position = self.ws(position+1)
            if position < len(self.raw) and self.raw[position] == 93:
                return values, position+1
            while True:
                value, position = self.take(position, True, depth+1)
                values.append(value)
                position = self.ws(position)
                if position >= len(self.raw):
                    raise ValueError("Unterminated JSON array")
                if self.raw[position] == 93:
                    return values, position+1
                if self.raw[position] != 44:
                    raise ValueError("Missing JSON array comma")
                position = self.ws(position+1)
        end = self.string_end(position) if char == 34 else self.scalar_end(position)
        return json.loads(self.raw[position:end]), end


def project_json(raw, allowed):
    """Decode only whitelisted fields; excluded values never reach json.loads.

    Iterable names select scalar/array leaves. Nested dictionaries select fields
    within an object. A whole object cannot be requested as a True leaf because
    it might contain undisclosed label-derived members.
    """
    parser = _Projection(raw)
    value, end = parser.take(0, _specification(allowed))
    if parser.ws(end) != len(parser.raw):
        raise ValueError("Trailing data after JSON object")
    return value


def read_npz_members(path, allowed):
    """Lazily request only identity arrays and raw log probabilities."""
    names = tuple(allowed)
    if not names or len(names) != len(set(names)) or not set(names) <= BLIND_NPZ_MEMBERS:
        raise ValueError("Blind NPZ reads permit identity and log_probabilities members only")
    with np.load(path, allow_pickle=False) as archive:
        if not set(names) <= set(archive.files):
            raise ValueError("Required blind NPZ member missing")
        return {name: archive[name].copy() for name in names}


def validate_frozen_lock(parameters_path, freeze_lock_path):
    """Validate Validation-only parameters before a held-out data read."""
    parameters_path, freeze_lock_path = map(Path, (parameters_path, freeze_lock_path))
    lock = json.loads(freeze_lock_path.read_bytes())
    required = {"status": STATUS, "fit_split": "validation", "test_assets_opened_before_freeze": False}
    if (any(lock.get(k) != value for k, value in required.items())
            or lock.get("test_assets_opened_before_freeze") is not False or not lock.get("sealed_at_utc")):
        raise ValueError("Missing or invalid pre-Test freeze lock")
    if lock.get("parameters_sha256") != sha256_file(parameters_path):
        raise ValueError("Frozen parameter bytes changed")
    parameters = json.loads(parameters_path.read_bytes())
    if parameters.get("status") != STATUS or parameters.get("fit_split") != "validation":
        raise ValueError("Frozen calibration parameters are outside Validation exploratory scope")
    return parameters, lock


def guarded_npz(path, allowed, *, parameters_path, freeze_lock_path, expected_sha256):
    validate_frozen_lock(parameters_path, freeze_lock_path)
    if sha256_file(path) != expected_sha256:
        raise ValueError("Blind Test prediction source SHA-256 mismatch")
    return read_npz_members(path, allowed)


def iter_projected_jsonl(path, allowed, *, parameters_path, freeze_lock_path, expected_sha256):
    """Verify the entire archive hash, then yield only blind projected records."""
    validate_frozen_lock(parameters_path, freeze_lock_path)
    if sha256_file(path) != expected_sha256:
        raise ValueError("Blind Test behavior source SHA-256 mismatch")
    with Path(path).open("rb") as stream:
        for line in stream:
            if line.strip():
                yield project_json(line, allowed)


def apply_frozen_e1(parameters, dataset, seed, checkpoint_sha256, confidence):
    """Apply the existing independent Clean E1 mapping without fitting."""
    if parameters.get("schema") != "lyx_clean_e1_logistic_v1" or parameters.get("fit_split") != "validation":
        raise ValueError("Expected frozen Clean Validation E1 parameters")
    key = f"{dataset}/cmerc/{seed}"
    record = parameters["calibrators"][key]
    expected = (dataset, "cmerc", int(seed), checkpoint_sha256, "success")
    if tuple(record.get(name) for name in ("dataset", "model", "seed", "checkpoint_sha256", "fit_status")) != expected:
        raise ValueError("E1 parameters do not match the frozen CMERC checkpoint")
    c0 = np.asarray(confidence, dtype=np.float64)
    a, b = float(record["a"]), float(record["b"])
    if (c0.ndim != 1 or not np.isfinite(c0).all() or np.any((c0 < 0) | (c0 > 1))
            or not all(math.isfinite(value) for value in (a,b))):
        raise ValueError("Invalid original Clean C0 or E1 coefficients")
    return expit(a+b*c0)


def _prediction_files(predictions):
    if set(predictions) != PREDICTION_KEYS:
        raise ValueError("Seal all two-dataset/five-seed predictions before labels")
    result, rosters, resolved = {}, {}, set()
    for key, path in predictions.items():
        path = Path(path).resolve()
        if path.suffix != ".npz" or path in resolved:
            raise ValueError("Prediction seal requires label-free NPZ exports")
        resolved.add(path)
        with np.load(path, allow_pickle=False) as archive:
            if any(_forbidden(name) for name in archive.files):
                raise ValueError("Prediction export contains a label-derived member")
            members = set(archive.files)
            if not PREDICTION_REQUIRED <= members or not members <= PREDICTION_REQUIRED | PREDICTION_OPTIONAL:
                raise ValueError("Seal every required blind prediction, identity and availability field")
            arrays = {name: archive[name] for name in archive.files}
        n = len(arrays["c0"])
        if not n or any(array.shape != (n,) for array in arrays.values()):
            raise ValueError("Prediction exports require aligned nonempty one-dimensional arrays")
        route = arrays["available"]
        if route.dtype != np.bool_:
            raise ValueError("Prediction availability must be an explicit boolean route")
        for name in ("c0", "e1", "piecewise_bias", "logit_e2", "piecewise_e2"):
            values = arrays[name]
            if values.dtype.kind not in "fiu" or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError("Sealed confidence arrays must contain finite probabilities")
            if name in {"piecewise_bias", "logit_e2", "piecewise_e2"} and not np.array_equal(values[~route], arrays["c0"][~route]):
                raise ValueError("Unavailable Test predictions must preserve original C0 exactly")
        dataset = str(key).split("/")[0]
        top1 = arrays["clean_top1"]
        if top1.dtype.kind not in "iu" or np.any((top1 < 0) | (top1 >= {"IEMOCAP":6,"MELD":7}[dataset])):
            raise ValueError("Invalid Clean predicted class in blind prediction export")
        keys = list(zip(*(arrays[name].tolist() for name in ("dialogue_id","utterance_id","source_utterance_index")), strict=True))
        if len(set(keys)) != n or (dataset in rosters and rosters[dataset] != keys):
            raise ValueError("Canonical prediction identities changed across seeds or contain duplicates")
        rosters[dataset] = keys
        for name in members & PREDICTION_OPTIONAL:
            values = arrays[name]
            if values.dtype.kind != "f" or not np.isfinite(values[route]).all() or not np.isnan(values[~route]).all():
                raise ValueError("Optional behavior scores must be finite only on the active route")
            if name == "s" and np.any((values[route] < 0) | (values[route] > 1)):
                raise ValueError("Invalid routed sigmoid score")
        result[str(key)] = {"path": str(path), "sha256": sha256_file(path), "n_rows": n,
                            "available_rows": int(route.sum()),
                            "row_keys_sha256": hashlib.sha256(json.dumps(keys,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()}
    return result


def create_prediction_seal(predictions, seal_path, *, parameters_path, freeze_lock_path):
    validate_frozen_lock(parameters_path, freeze_lock_path)
    seal_path = Path(seal_path)
    if seal_path.exists():
        raise FileExistsError("Preserve the existing prediction seal")
    files = _prediction_files(predictions)
    record = {"status": STATUS, "parameters_sha256": sha256_file(parameters_path),
              "freeze_lock_sha256": sha256_file(freeze_lock_path), "predictions": files,
              "labels_read_before_seal": False, "sealed_at_utc": datetime.now(timezone.utc).isoformat()}
    seal_path.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False)+"\n")
    return record


def verify_prediction_seal(seal_path, *, parameters_path, freeze_lock_path):
    validate_frozen_lock(parameters_path, freeze_lock_path)
    record = json.loads(Path(seal_path).read_bytes())
    if (record.get("status") != STATUS or record.get("labels_read_before_seal") is not False
            or record.get("parameters_sha256") != sha256_file(parameters_path)
            or record.get("freeze_lock_sha256") != sha256_file(freeze_lock_path)
            or not record.get("sealed_at_utc") or set(record.get("predictions", {})) != PREDICTION_KEYS):
        raise ValueError("Invalid pre-label prediction seal")
    for file in record["predictions"].values():
        if sha256_file(file["path"]) != file["sha256"]:
            raise ValueError("Sealed prediction bytes changed")
    return record


def read_test_labels_after_seal(path, expected_sha256, *, dataset, label_schema,
                                seal_path, parameters_path, freeze_lock_path):
    """The only label-deserializing entry point, gated by all sealed predictions."""
    verify_prediction_seal(seal_path, parameters_path=parameters_path, freeze_lock_path=freeze_lock_path)
    if sha256_file(path) != expected_sha256:
        raise ValueError("Post-seal Test label source SHA-256 mismatch")
    record = json.loads(Path(path).read_bytes())
    if label_schema == "av":
        values = record["datasets"][dataset]["raw"]
    elif label_schema == "masked":
        values = record["masked"]
    else:
        raise ValueError("Unsupported signed Test label schema")
    labels = np.asarray(values)
    classes = {"IEMOCAP": 6, "MELD": 7}[dataset]
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or np.any((labels < -1) | (labels >= classes)):
        raise ValueError("Invalid post-seal Test labels")
    return labels
