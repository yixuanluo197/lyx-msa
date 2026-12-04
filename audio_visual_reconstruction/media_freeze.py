"""Authorize label-free Test media processing after the factorial Validation lock."""

import argparse
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256, write_json

from . import downstream, downstream_data


STATUS = "FROZEN_FOR_LABEL_FREE_MEDIA_INFERENCE"
LANES = {f"{dataset}/{modality}" for dataset, modality in product(("IEMOCAP", "MELD"), ("audio", "visual"))}


def file_evidence(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def verified_lanes(spec):
    if set(spec) != LANES:
        raise ValueError("All four rebuilt raw lanes need their selected recipe evidence")
    lanes = {}
    for name, recipe in spec.items():
        weight = file_evidence(recipe["weights"])
        source = file_evidence(recipe["source"])
        validation = file_evidence(recipe["validation_receipt"])
        lanes[name] = {"approved": True, "recipe": recipe["recipe"],
                       "validation_receipt_sha256": validation["sha256"], "weight_sha256": weight["sha256"],
                       "code_sha256": source["sha256"], "validation_receipt": validation,
                       "weights": weight, "source": source}
    return lanes


def build(root, aligned, spec):
    if (root / downstream.LABEL_NAME).exists() or (root / downstream.LOCK_NAME).exists():
        raise ValueError("Validation media permit must be sealed before the final evaluation lock and target access")
    _, alignment = downstream_data.read_manifest(aligned)
    if alignment["purpose"] != "formal" or set(alignment["sources"]) != LANES:
        raise ValueError("Only a complete rebuilt-audio/visual feature comparison can authorize Test media")
    args = SimpleNamespace(root=root, aligned=aligned)
    with downstream.inherited_trainer():
        selections = downstream.roster_records(args)
        binding = downstream.binding(args)
    if len(selections) != 80 or binding["canonical_sha256"] != CANONICAL_SHA:
        raise ValueError("All 80 formal Validation selections must pass independent replay verification")
    return {"status": STATUS, "stage": "label_free_test_media", "canonical_sha256": CANONICAL_SHA,
            "downstream_selection_count": len(selections), "test_labels_accessed": False,
            "downstream_binding": binding, "lanes": verified_lanes(read_json(spec)),
            "downstream_selections": selections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "aligned", "selected-lanes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    receipt = build(args.root, args.aligned, args.selected_lanes)
    write_json(args.output, receipt)
    digest = sha256(args.output)
    with args.output.with_suffix(".sha256").open("x", encoding="ascii") as stream:
        stream.write(digest + "\n")
    print(digest, flush=True)


if __name__ == "__main__":
    main()
