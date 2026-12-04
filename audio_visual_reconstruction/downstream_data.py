"""Pinned feature joins for the matched-availability audio/visual experiment."""
from hashlib import sha256 as hash_bytes
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, ROLE, read_json, sha256, write_json
from hybrid_feature_reproduction import data as hybrid
from iemocap_denseface_reproduction.evaluate import keys_sha256

ARMS = {
    "A": {"audio": "official", "visual": "official"},
    "B": {"audio": "rebuilt", "visual": "official"},
    "C": {"audio": "official", "visual": "rebuilt"},
    "D": {"audio": "rebuilt", "visual": "rebuilt"},
}
WIDTHS = {"IEMOCAP": {"audio": 1582, "visual": 342}, "MELD": {"audio": 300, "visual": 342}}
DATASETS = tuple(WIDTHS)
MODALITIES = ("audio", "visual")
SELECTION_ROLES = ROLE[:2]
REFERENCE = hybrid.ALIGNED
MANIFEST = "AV_COMPARISON_INPUTS.json"
MANIFEST_SHA = "AV_COMPARISON_INPUTS.sha256"
MATCHING_RULE = "official AND rebuilt validity, corresponding old/new observations excluded in all arms"


def file_record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def matches(record):
    path = Path(record["path"])
    if sha256(path) != record["sha256"]:
        raise ValueError(f"Pinned file digest changed: {path}")
    return path


def prepare_manifest(recipe_path, reference, aligned, purpose):
    recipe_path = Path(recipe_path)
    recipe = read_json(recipe_path)
    if purpose not in ("candidate", "bridge", "formal") or set(recipe) != set(DATASETS):
        raise ValueError("A recipe must define both Canonical datasets")
    reference = Path(reference).resolve()
    hybrid.read_alignment(reference)
    lanes = {}
    for dataset, modality in product(DATASETS, MODALITIES):
        spec = recipe[dataset][modality]
        if spec == "official":
            if purpose == "formal":
                raise ValueError("The formal factorial requires a rebuilt path for every dataset/modality")
            lanes[f"{dataset}/{modality}"] = spec
            continue
        if not isinstance(spec, dict) or set(spec) != set(ROLE):
            raise ValueError(f"{dataset}/{modality}: register Train, Validation and held-out Test paths")
        lanes[f"{dataset}/{modality}"] = {
            **{role: file_record(spec[role]) for role in SELECTION_ROLES},
            # Opening/hashing this archive is deferred to the checkpoint barrier.
            "test_path": str(Path(spec["test"]).absolute()),
        }
    eligible = [dataset for dataset in DATASETS
                if all(isinstance(lanes[f"{dataset}/{modality}"], dict) for modality in MODALITIES)]
    if purpose == "bridge" and len(eligible) != 1:
        raise ValueError("An early bridge must bind one complete dataset and defer the other")
    manifest = {"version": 1, "purpose": purpose, "canonical_sha256": CANONICAL_SHA,
                "cohort_rule": MATCHING_RULE, "reference": file_record(reference / hybrid.ALIGNMENT_RECEIPT),
                "source_recipe": file_record(recipe_path), "sources": lanes, "coverage": {}, "eligible": eligible,
                "test_labels_read": False, "test_features_read": False}
    for dataset, role in product(DATASETS, SELECTION_ROLES):
        _, _, coverage = _merge(dataset, role, manifest)
        manifest["coverage"][f"{dataset}/{role}"] = coverage
    aligned = Path(aligned)
    aligned.mkdir(parents=True, exist_ok=True)
    path = aligned / MANIFEST
    write_json(path, manifest)
    digest = sha256(path)
    with (aligned / MANIFEST_SHA).open("x", encoding="utf-8") as stream:
        stream.write(digest + "\n")
    return digest


def read_manifest(aligned):
    path = Path(aligned) / MANIFEST
    digest = sha256(path)
    if digest != path.with_name(MANIFEST_SHA).read_text().strip():
        raise ValueError("AV Train/Validation manifest digest mismatch")
    value = read_json(path)
    if (value.get("version") != 1 or value["canonical_sha256"] != CANONICAL_SHA
            or value["cohort_rule"] != MATCHING_RULE or value["test_labels_read"] is not False
            or value["test_features_read"] is not False):
        raise ValueError("Unexpected AV availability or Test isolation policy")
    matches(value["reference"])
    matches(value["source_recipe"])
    return digest, value


def dataset_digest(manifest, dataset):
    """The same dataset binds to identical TV observations in bridge and joint manifests."""
    if dataset not in DATASETS:
        raise ValueError("A registered Canonical dataset is required")
    payload = {"dataset": dataset, "version": manifest["version"], "canonical_sha256": manifest["canonical_sha256"],
               "cohort_rule": manifest["cohort_rule"], "reference": manifest["reference"],
               "sources": {mode: manifest["sources"][f"{dataset}/{mode}"] for mode in MODALITIES},
               "coverage": {role: manifest["coverage"][f"{dataset}/{role}"] for role in SELECTION_ROLES}}
    return hash_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def reference_folder(manifest):
    return Path(manifest["reference"]["path"]).parent


def _matched_rows(path, source, width):
    identifiers = ("dialogue_id", "utterance_id")
    with np.load(path, allow_pickle=False) as archive:
        forbidden = {"label", "labels", "cache_labels", "masked_labels", "emotion"}
        if forbidden.intersection(archive.files):
            raise ValueError(f"Extractor shard contains supervision: {path}")
        use_source_idx = "source_utterance_index" in archive
        index = "source_utterance_index" if use_source_idx else "utterance_index"
        rebuilt = list(zip(archive["dialogue_id"].tolist(), archive["utterance_id"].tolist(),
                           archive[index].tolist(), strict=True))
        original_index = "source_utterance_index" if use_source_idx else "canonical_utterance_index"
        official = list(zip(*(source[key].tolist() for key in (*identifiers, original_index)), strict=True))
        rows = {key: i for i, key in enumerate(rebuilt)}
        if len(rows) != len(rebuilt) or len(rows) != len(official) or set(rows) != set(official):
            raise ValueError(f"Extractor keys do not bijectively match the pinned utterances: {path}")
        order = np.array([rows[key] for key in official], dtype=np.int64)
        features, valid = archive["features"], archive["valid"]
        size = len(official)
        if (features.shape != (size, width) or features.dtype != np.float32 or not np.isfinite(features).all()
                or valid.shape != (size,) or valid.dtype != np.bool_ or np.any(features[~valid] != 0)
                or np.any(~np.any(features[valid] != 0, axis=1))):
            raise ValueError(f"Invalid feature layout, validity dtype or zero placeholders: {path}")
        output = features[order], valid[order]
    return output


def _merge(dataset, role, manifest, test_sources=None):
    reference = reference_folder(manifest)
    base = hybrid.read_alignment(reference)
    metadata = hybrid.load_arrays(dataset, role, reference, base,
                                  columns=(*hybrid.TEXT_KEYS, "canonical_utterance_index",
                                           "audio", "audio_valid", "visual", "visual_valid"))
    result, coverage = {}, {}
    for modality, width in WIDTHS[dataset].items():
        official = metadata[modality].astype(np.float32, copy=False)
        observed = metadata[f"{modality}_valid"]
        lane = f"{dataset}/{modality}"
        record = manifest["sources"][lane]
        if record == "official":
            replacement, available = official, observed
            source_digest = base["datasets"][dataset]["roles"][role]["sha256"]
        else:
            shard = test_sources[lane] if role == "test" else record[role]
            path = matches(shard)
            replacement, available = _matched_rows(path, metadata, width)
            source_digest = shard["sha256"]
        common = observed & available
        ids = list(zip(*(metadata[name].tolist() for name in hybrid.TEXT_KEYS), strict=True))
        coverage[modality] = {"rows": len(common), "official_valid": int(observed.sum()),
                              "rebuilt_valid": int(available.sum()), "common_valid": int(common.sum()),
                              "common_keys_sha256": keys_sha256([key for key, keep in zip(ids, common) if keep])}
        result[modality] = {"official": official, "rebuilt": replacement, "common": common,
                            "rebuilt_sha256": source_digest}
    return metadata, result, coverage


def lock_test_features(manifest):
    """Bind held-out feature files without opening any held-out labels."""
    if manifest["purpose"] != "formal":
        raise ValueError("A Validation candidate cannot open held-out features")
    test_sources = {lane: file_record(record["test_path"]) for lane, record in manifest["sources"].items()}
    coverage = {}
    for dataset in DATASETS:
        _, _, coverage[dataset] = _merge(dataset, "test", manifest, test_sources)
    return {"sources": test_sources, "coverage": coverage}


def prepare(role, arm, dataset, *, aligned, validation_common=False, test_binding=None):
    """Preserve every released dialogue and label; mask only observations."""
    if role == "test" and test_binding is None:
        raise ValueError("Test features require a completed checkpoint lock")
    if role not in ROLE or arm not in ARMS or dataset not in DATASETS:
        raise ValueError("Unknown AV comparison role, arm or dataset")
    _, manifest = read_manifest(aligned)
    if manifest["purpose"] == "bridge" and dataset not in manifest["eligible"]:
        raise ValueError(f"{dataset}: this early bridge does not register both frozen rebuilt modalities")
    test_sources = None if test_binding is None else test_binding["sources"]
    metadata, audiovisual, coverage = _merge(dataset, role, manifest, test_sources)
    expected = (test_binding["coverage"][dataset] if role == "test"
                else manifest["coverage"][f"{dataset}/{role}"])
    if expected != coverage:
        raise ValueError("Shared availability cohort changed")
    base = hybrid.prepare(role, "B", dataset, aligned=reference_folder(manifest),
                          validation_common=validation_common)
    start = 0
    for item in base:
        size = len(item["utterance_ids"])
        rows = slice(start, start + size)
        if (metadata["dialogue_id"][rows].tolist() != [item["dialogue_id"]] * size
                or metadata["utterance_id"][rows].tolist() != item["utterance_ids"]
                or not np.array_equal(metadata["source_utterance_index"][rows], item["utterance_indices"])):
            raise ValueError("Released dialogue traversal changed after key join")
        for modality in MODALITIES:
            values = audiovisual[modality]
            choice = ARMS[arm][modality]
            valid = values["common"][rows]
            item["features"][modality] = torch.from_numpy(np.where(valid[:, None], values[choice][rows], np.float32(0)))
            item["valid"][modality] = torch.from_numpy(valid)
            item["missing_reason"][modality] = np.where(valid, "", "outside_common_availability")
            if choice == "rebuilt":
                item["input_sha256"][modality] = np.full(size, values["rebuilt_sha256"], dtype="U64")
        start += size
    if start != len(metadata["dialogue_id"]):
        raise ValueError("Feature join lost an utterance")
    return base
