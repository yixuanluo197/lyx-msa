"""Portable per-utterance input manifests for a fixed Clean/Corrupted pair."""
from functools import lru_cache
from pathlib import Path, PurePosixPath

from extractor_reconstruction_v2.full_generation.store import digest_ok, sha256


MODALITIES = ("text", "audio", "visual")
QC = ("verified", "missing")


def checked_file(root, spec):
    if spec is None:
        return None
    if set(spec) != {"path", "sha256"} or not digest_ok(spec["sha256"]):
        raise ValueError("Expected a relative media path and SHA-256")
    name = PurePosixPath(spec["path"])
    if name.is_absolute() or ".." in name.parts or not name.parts or "\\" in spec["path"]:
        raise ValueError("Use a portable path within its configured data root")
    root = Path(root).resolve()
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or sha256(path) != spec["sha256"]:
        raise ValueError("Raw input escaped its root or its SHA-256 changed")
    return path


def file_spec(root, path):
    root, path = Path(root).resolve(), Path(path).resolve(strict=True)
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256(path)}


def validate_manifest(value, roots=None):
    if (value.get("schema") != "lyx_raw_input_pair_v1" or value.get("dataset") not in {"IEMOCAP", "MELD"}
            or value.get("role") not in {"train", "validation", "test"} or not value.get("rows")):
        raise ValueError("Invalid raw-input pair manifest")
    if type(value.get("dialogue_id")) is not (str if value["dataset"] == "IEMOCAP" else int):
        raise ValueError("Dialogue ID does not match its dataset")
    changed = set(value["condition_modalities"])
    if not changed or not changed.issubset(MODALITIES) or len(changed) != len(value["condition_modalities"]):
        raise ValueError("A condition must name unique target modalities")
    verify_once = lru_cache(maxsize=None)(lambda root, path, digest: checked_file(root, {"path": path, "sha256": digest}))
    identities, modified = {}, set()
    seen = set()
    for row in value["rows"]:
        index, utterance, modality = row["source_utterance_index"], row["utterance_id"], row["modality"]
        if (type(index) is not int or index < 0 or modality not in MODALITIES
                or type(utterance) is not (str if value["dataset"] == "IEMOCAP" else int)):
            raise ValueError("Malformed canonical utterance key")
        if identities.setdefault(index, utterance) != utterance or (index, modality) in seen:
            raise ValueError("Repeated or inconsistent canonical key")
        seen.add((index, modality))
        values, edit = (row["clean"], row["corrupted"]), row["perturbation"]
        if any(q not in QC for q in row["input_qc"].values()) or set(row["input_qc"]) != {"clean", "corrupted"}:
            raise ValueError("Input QC must cover both arms")
        for arm, spec in zip(("clean", "corrupted"), values, strict=True):
            actual_qc = "missing" if spec is None else "verified"
            if row["input_qc"][arm] != actual_qc:
                raise ValueError("QC and raw input presence disagree")
            availability = row["feature_availability"][arm]
            if (type(availability["valid"]) is not bool or availability["valid"] == bool(availability["missing_reason"])
                    or spec is None and availability["valid"]):
                raise ValueError("Availability, missing reason and source presence disagree")
            if spec is not None and (not digest_ok(spec["sha256"]) or PurePosixPath(spec["path"]).is_absolute()
                                     or ".." in PurePosixPath(spec["path"]).parts or "\\" in spec["path"]):
                raise ValueError("A portable input manifest cannot contain absolute or escaped paths")
            if roots is not None and spec is not None:
                root = roots[modality][arm if edit is not None else "clean"]
                verify_once(root, spec["path"], spec["sha256"])
        if edit is None:
            if values[0] != values[1] or row["feature_availability"]["clean"] != row["feature_availability"]["corrupted"]:
                raise ValueError("An untargeted input or its raw availability changed")
        elif (modality not in changed or any(spec is None for spec in values)
              or values[0]["sha256"] == values[1]["sha256"] or not edit.get("type")
              or not isinstance(edit.get("parameters"), dict)):
            raise ValueError("An edit must change a declared, observed raw input and record its parameters")
        else:
            modified.add(modality)
    if (set(identities) != set(range(len(identities))) or len(set(identities.values())) != len(identities)
            or len(seen) != len(identities) * len(MODALITIES) or modified != changed):
        raise ValueError("The pair must bind every dialogue row and declared modality")
    return identities
