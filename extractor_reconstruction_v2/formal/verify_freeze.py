"""Check the V2 encoder freeze manifest before a separate feature-generation run."""

import argparse
import hashlib
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
LANES = {f"{dataset}/{modality}" for dataset in ("IEMOCAP", "MELD")
         for modality in ("text", "audio", "visual")}
CANONICAL_HASH = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
FIT_SCOPES = {"canonical_train", "ferplus_train", "public_pretrained", "no_fit"}
SELECTION_SCOPES = {"canonical_validation", "ferplus_validation", "source_provenance", "no_selection"}
FEATURE_SHAPES = {
    "IEMOCAP/text": {(4, 1024)}, "MELD/text": {(4, 1024)},
    "IEMOCAP/audio": {(1582,)}, "MELD/audio": {(300,)},
    "IEMOCAP/visual": {(100,), (512,)}, "MELD/visual": {(342,)},
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(manifest, *, require_ready=False):
    lanes = manifest["lanes"]
    if set(lanes) != LANES:
        raise ValueError("The freeze manifest must enumerate all six dataset/modality lanes")
    if (manifest["canonical_manifest_sha256"] != CANONICAL_HASH
            or sha256(REPO / "canonical_split/canonical_split_manifest.json") != CANONICAL_HASH):
        raise ValueError("Canonical Split manifest differs from the frozen protocol")
    if manifest["test_usage"] != {"fit": False, "selection": False, "matching_thresholds": False}:
        raise ValueError("Test may not enter fitting, selection, or matching thresholds")

    assets = manifest["assets"]
    input_index = assets["generation_input_index"]
    if (input_index["kind"] != "metadata"
            or input_index["sha256"] != manifest["raw_input_manifest_sha256"]):
        raise ValueError("Raw input index is not bound to its verified asset")
    for key, record in assets.items():
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{key}: expected a repository-relative artifact path")
        path = REPO / relative
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"{key}: file size or SHA-256 mismatch")

    unfrozen = []
    for name, lane in lanes.items():
        fit = set(lane["fit_scopes"])
        selection = set(lane["selection_scopes"])
        if not fit or not selection or not fit <= FIT_SCOPES or not selection <= SELECTION_SCOPES:
            raise ValueError(f"{name}: unsupported fitting or selection scope")
        references = lane["verified_assets"]
        if not references or not set(references) <= assets.keys():
            raise ValueError(f"{name}: missing asset references")
        if lane["state"] != "frozen":
            unfrozen.append(name)
            continue
        kinds = {assets[key]["kind"] for key in references}
        required = {"config", "repeat_receipt", "engine" if name == "IEMOCAP/audio" else "weights"}
        if name == "MELD/visual":
            required.update(("matcher_config", "matcher_receipt"))
        if (not required <= kinds or tuple(lane["feature_shape"]) not in FEATURE_SHAPES[name]
                or lane["dtype"] != "float32"):
            raise ValueError(f"{name}: freeze lacks the selected shape, dtype, or required assets")

    ready = not unfrozen
    if manifest["formal_generation_ready"] is not ready:
        raise ValueError("Readiness disagrees with lane states")
    if require_ready and not ready:
        raise ValueError(f"V2 generation awaits: {', '.join(unfrozen)}")
    return {"asset_count": len(assets), "frozen_lane_count": len(lanes) - len(unfrozen),
            "formal_generation_ready": ready, "unfrozen_lanes": unfrozen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    try:
        result = check(json.loads(args.manifest.read_bytes()), require_ready=args.require_ready)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"V2 freeze check failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
