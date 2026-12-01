"""Replay corrected MELD speaker crops and frozen FER+ features on the blind audit roster."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT_ROOT = REPO / "features_reconstructed_v2/formal/meld"
REFERENCE = HERE.parents[1] / "speaker/blind_reference_annotations.json"
INPUT_MANIFEST_SHA256 = "6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09"
ROLES = ("train", "validation")


def file_sha256(name):
    digest = sha256()
    with Path(name).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(name):
    return json.loads(name.read_bytes())


def write_json(name, data):
    with name.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def require_new_output(path):
    if not path.resolve().is_relative_to(OUT_ROOT.resolve()):
        raise ValueError("Write MELD formal outputs in features_reconstructed_v2/formal/meld")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def select_rows(path):
    if file_sha256(path) != INPUT_MANIFEST_SHA256:
        raise ValueError("Expected the frozen Canonical Train/Validation input manifest")
    reference = {
        (row["dialogue_id"], row["utterance_id"]): row
        for row in read_json(REFERENCE).values() if row["dataset"] == "MELD"
    }
    result = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] not in ROLES:
                raise ValueError("The input manifest contains a role outside Train/Validation")
            key = row["dialogue_id"], row["utterance_id"]
            if row["dataset"] == "MELD" and key in reference:
                if any(row[field] != reference[key][field] for field in ("split", "speaker", "video_sha256")):
                    raise ValueError("Speaker audit roster does not match the canonical row")
                row.pop("label", None)
                row.pop("label_source", None)
                row.pop("label_source_sha256", None)
                result.append(row)
    if len(result) != len(reference) or Counter(row["split"] for row in result) != dict.fromkeys(ROLES, 12):
        raise ValueError("Expected all 24 MELD reference audit utterances")
    return result


def raw(args):
    sys.path.insert(0, str(HERE.parent / "speaker"))
    from matcher import MeldSpeakerMatcher

    rows = select_rows(args.manifest)
    matcher = MeldSpeakerMatcher(args.templates, args.sface, detector_path=args.detector, config_path=args.matcher_config)
    frames = []
    offsets = [0]
    items = []
    for row in rows:
        if row["video_path"] and file_sha256(row["video_path"]) != row["video_sha256"]:
            raise ValueError("A raw video does not match the pinned manifest")
        faces, evidence = matcher.selected_faces(row)
        reason = evidence["missing_reason"]
        face_array = np.asarray(faces)
        if bool(len(faces)) != (not reason):
            raise ValueError("Expected an explicit missing reason for each empty face track")
        if len(faces) and (face_array.dtype != np.uint8 or face_array.shape[1:] != (64, 64)):
            raise ValueError("Expected matched 64×64 grayscale frames")
        frames.extend(faces)
        offsets.append(len(frames))
        items.append({name: row[name] for name in ("split", "dialogue_id", "utterance_id", "utterance_index",
                                                   "video_sha256")} | {"missing_reason": reason})
    arrays = np.stack(frames) if frames else np.empty((0, 64, 64), dtype=np.uint8)
    with args.output.open("xb") as handle:
        np.savez(handle, frames=arrays, offsets=np.asarray(offsets, dtype=np.int64))
    write_json(args.output.with_suffix(".json"), {
        "scope": "24_fixed_Canonical_Train_Validation_blind_reference_utterances",
        "canonical_input_manifest_sha256": INPUT_MANIFEST_SHA256,
        "reference_sha256": file_sha256(REFERENCE),
        "matcher_config_sha256": file_sha256(args.matcher_config),
        "matcher_source_sha256": file_sha256(HERE.parent / "speaker/matcher.py"),
        "templates_sha256": file_sha256(args.templates),
        "sface_sha256": file_sha256(args.sface),
        "detector_sha256": file_sha256(args.detector),
        "faces_sha256": file_sha256(args.output),
        "frames": len(frames),
        "rows": items,
    })


def embed(args):
    import torch

    sys.path.insert(0, str(HERE.parents[1] / "meld"))
    from denseface import DenseFace, load_npz_state
    from extract_smoke import embed as readout

    train = read_json(args.training_receipt)
    recipe = read_json(HERE / "train_config.json")
    if (train["state"] != "training_completed" or train["training_scope"] != ["Training", "PublicTest"]
            or train["recipe_sha256"] != file_sha256(HERE / "train_config.json")
            or train["backend_sha256"] != file_sha256(HERE.parents[1] / "meld/denseface.py")
            or train["class_order"] != recipe["ferplus_annotations"]["order"][:8]
            or train["epochs_completed"] <= 1):
        raise ValueError("Expected a completed FER+ Train and Validation-selected checkpoint receipt")
    receipt = read_json(args.faces.with_suffix(".json"))
    if (receipt["faces_sha256"] != file_sha256(args.faces)
            or receipt["canonical_input_manifest_sha256"] != INPUT_MANIFEST_SHA256
            or receipt["reference_sha256"] != file_sha256(REFERENCE)
            or receipt["matcher_source_sha256"] != file_sha256(HERE.parent / "speaker/matcher.py")):
        raise ValueError("Face package SHA-256 mismatch")
    rows = receipt["rows"]
    if Counter(row["split"] for row in rows) != dict.fromkeys(ROLES, 12):
        raise ValueError("Only the fixed held-in/audit Train/Validation sample is accepted")
    with np.load(args.faces, allow_pickle=False) as source:
        frames, offsets = source["frames"], source["offsets"]
    if (frames.shape != (receipt["frames"], 64, 64) or frames.dtype != np.uint8
            or len(offsets) != len(rows) + 1 or offsets.dtype != np.int64
            or offsets[0] != 0 or offsets[-1] != len(frames) or np.any(np.diff(offsets) < 0)):
        raise ValueError("Unexpected face package layout")
    torch.set_num_threads(2)
    model = load_npz_state(DenseFace(), args.weight, train["weight_sha256"])
    features = readout(model, frames, offsets, recipe["gray_normalization"])
    replay = readout(model, frames, offsets, recipe["gray_normalization"])
    valid = np.diff(offsets) > 0
    reasons = np.asarray([item["missing_reason"] for item in rows])
    if (features.dtype != np.float32 or features.shape != (len(rows), 342) or not np.isfinite(features).all()
            or not np.array_equal(features, replay) or not np.array_equal(valid, reasons == "")
            or np.any(features[~valid] != 0) or np.any(~np.any(features[valid], axis=1))):
        raise ValueError("Frozen DenseFace outputs do not match the native embedding and repeat contract")
    counts = Counter(row["split"] for row, keep in zip(rows, valid) if keep)
    if not set(ROLES).issubset(counts):
        raise ValueError("Need at least one corrected-track accepted utterance in each smoke role")
    identifiers = {name: np.asarray([item[name] for item in rows])
                   for name in ("split", "dialogue_id", "utterance_id", "utterance_index")}
    with args.output.open("xb") as handle:
        np.savez(handle, embedding=features, valid=valid, missing_reason=reasons, **identifiers)
    write_json(args.output.with_suffix(".json"), {
        "scope": "24_fixed_Canonical_Train_Validation_blind_reference_utterances",
        "weight_sha256": train["weight_sha256"],
        "training_receipt_sha256": file_sha256(args.training_receipt),
        "face_package_receipt_sha256": file_sha256(args.faces.with_suffix(".json")),
        "matcher_config_sha256": receipt["matcher_config_sha256"],
        "feature_sha256": file_sha256(args.output),
        "dtype": "float32", "shape": [len(rows), 342], "valid_per_role": dict(counts),
        "missing": dict(Counter(reason for reason in reasons if reason)),
        "repeat_bitwise_equal": True, "torch": str(torch.__version__), "numpy": np.__version__,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("raw", "embedding"))
    parser.add_argument("--output", required=True, type=Path)
    for name in ("manifest", "templates", "sface", "detector", "matcher-config", "faces", "weight", "training-receipt"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    needed = ("manifest", "templates", "sface", "detector", "matcher_config") if args.stage == "raw" else (
        "faces", "weight", "training_receipt")
    if any(getattr(args, name) is None for name in needed):
        parser.error(f"Missing required {args.stage} assets: {', '.join(needed)}")
    require_new_output(args.output)
    (raw if args.stage == "raw" else embed)(args)
