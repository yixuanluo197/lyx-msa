"""Audit the original 1,611-coordinate range without reading the third pickle split."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
ORIGINAL = Path("/data2/yb/OpenDataLab___MELD/raw/MELD/MELD.Features.Models") / (
    "features/audio_embeddings_feature_selection_emotion.pkl"
)
SOURCE_SHA256 = "0cda206983988ab61de5b30ec32b8ac652e133f84cda4d3d8105a2db8fea363e"
CANONICAL_SHA256 = "f691929b5daf2ddce560ce7533dfdea4f005725a5b5427a113100024a0a867e2"
ROLES = ("train", "validation")
WIDTH = 1611
RAW_KEYS_SHA256 = {
    "train": "198c3c3deef3350d0daa23ec0b536de087b2d498849a6d3528e379a84ee1ae0d",
    "validation": "cea0761357d0cad5c34bfe2d2930b4befcff4df29738bfcb5505675cd9b66163",
}


def verify_sha(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected artifact SHA-256 for {path}")


class ReachedNextSplit(Exception):
    """Two complete dictionaries have been read. The third is still empty."""


class CoordinateReader(pickle._Unpickler):
    dispatch = pickle._Unpickler.dispatch.copy()

    def find_class(self, module, name):
        if (module, name) not in {
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"),
        }:
            raise pickle.UnpicklingError(f"Unexpected pickle symbol {module}.{name}")
        return super().find_class(module, name)

    def load_empty_dictionary(self):
        # The release is a list whose three dictionaries are appended together.
        if self.metastack == [[[]]] and len(self.stack) == 2 and all(
            type(split) is dict for split in self.stack
        ):
            raise ReachedNextSplit(tuple(self.stack))
        super().load_empty_dictionary()

    dispatch[pickle.EMPTY_DICT[0]] = load_empty_dictionary


def read_coordinates():
    verify_sha(ORIGINAL, SOURCE_SHA256)
    with ORIGINAL.open("rb", buffering=0) as source:
        try:
            CoordinateReader(source).load()
        except ReachedNextSplit as boundary:
            return boundary.args[0], source.tell()
    raise ValueError("The source does not use the expected split container")


def endpoint_counts(features):
    atol = 1e-12
    column_zero_count = np.isclose(features, 0, atol=atol, rtol=0).sum(axis=0)
    column_one_count = np.isclose(features, 1, atol=atol, rtol=0).sum(axis=0)
    return {
        "features_min": float(features.min()),
        "features_max": float(features.max()),
        "rows_nonzero": features.shape[0],
        "columns_min_zero": int((column_zero_count > 0).sum()),
        "columns_max_one": int((column_one_count > 0).sum()),
        "columns_min_zero_unique": int((column_zero_count == 1).sum()),
        "columns_max_one_unique": int((column_one_count == 1).sum()),
        "rows_min_zero": int(np.isclose(features.min(axis=1), 0, atol=atol, rtol=0).sum()),
        "rows_max_one": int(np.isclose(features.max(axis=1), 1, atol=atol, rtol=0).sum()),
    }


def run():
    canonical = PROJECT / "canonical_split/canonical_split_manifest.json"
    verify_sha(canonical, CANONICAL_SHA256)
    manifests = json.loads(canonical.read_text())["datasets"]["MELD"]["splits"]
    splits, stop_offset = read_coordinates()
    report = {
        "source_sha256": SOURCE_SHA256,
        "canonical_sha256": CANONICAL_SHA256,
        "pickle_stop_offset": stop_offset,
        "method": "Validated asset bytes by SHA-256 and stopped payload parsing before any key of the third dictionary",
        "endpoints_abs_tolerance": 1e-12,
        "roles": {},
    }
    active = []
    for role, data in zip(ROLES, splits, strict=True):
        raw = PROJECT / f"features_reconstructed/assets/audio/meld_fit/{role}_6373_aligned.npz"
        verify_sha(raw, RAW_KEYS_SHA256[role])
        manifest = manifests[role]
        with np.load(raw, allow_pickle=False) as payload:
            dialogues = payload["dialogue_id"].tolist()
            if list(dict.fromkeys(dialogues)) != manifest["dialogue_ids"]:
                raise ValueError(f"Frozen {role} dialogue IDs do not match")
            offset = manifest["feature_id_offset"]
            keys = [f"{did - offset}_{uid}" for did, uid in zip(
                dialogues, payload["utterance_id"].tolist(), strict=True
            )]
        if len(keys) != manifest["utterance_count"] or len(set(keys)) != len(keys):
            raise ValueError(f"Frozen {role} utterance IDs do not match")
        if set(keys) != data.keys():
            raise ValueError(f"Original cache and Canonical utterance keys differ for {role}")
        features = np.stack([data[key] for key in keys])
        if features.shape != (len(keys), WIDTH) or not np.isfinite(features).all():
            raise ValueError(f"Invalid coordinates for {role}")
        observed = features[np.any(features != 0, axis=1)]
        active.append(observed)
        report["roles"][role] = {
            "rows_keyed": len(keys),
            "rows_all_zero": int(len(keys) - len(observed)),
            **endpoint_counts(observed),
        }
    report["train_validation_union"] = endpoint_counts(np.concatenate(active))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    result = run()
    with options.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
