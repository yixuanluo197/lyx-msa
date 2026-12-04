"""Pin and evaluate the MELD-only, Train/Validation audio comparison."""

import argparse
from pathlib import Path

from audio_visual_reconstruction import downstream_data
from extractor_reconstruction_v2.full_generation.store import REPO, write_json


def prepare(args):
    args.aligned.mkdir(parents=True, exist_ok=True)
    blocked = str((args.aligned / "held_out_not_registered.npz").resolve())
    paths = {
        "audio": {"train": str(args.audio_train.resolve()), "validation": str(args.audio_validation.resolve()),
                  "test": blocked},
        "visual": {"train": str(args.visual_train.resolve()), "validation": str(args.visual_validation.resolve()),
                   "test": blocked},
    }
    recipe = args.aligned / "MELD_SELECTION_RECIPE.json"
    write_json(recipe, {"MELD": paths})
    original_datasets = downstream_data.DATASETS
    try:
        downstream_data.DATASETS = ("MELD",)
        return downstream_data.prepare_manifest(recipe, args.reference, args.aligned, "bridge")
    finally:
        downstream_data.DATASETS = original_datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio-train", "audio-validation", "visual-train", "visual-validation", "aligned"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REPO / "features_reconstructed_v2/hybrid_text_20261204/aligned")
    print(prepare(parser.parse_args()), flush=True)


if __name__ == "__main__":
    main()
