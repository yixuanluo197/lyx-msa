"""Reaudit and copy the archived Validation-selected model roster into a local run."""
import argparse
import json
from pathlib import Path

from cmerc_test_selection_diagnostic.scripts.audit_assets import build_manifest
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json

from .pipeline import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=ROOT / "local")
    args = parser.parse_args()
    release = REPO / "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
    current = json.loads(json.dumps(build_manifest(), allow_nan=False))
    if current != read_json(release):
        raise ValueError("The 20 original checkpoint and input records differ from their signed source audit")
    args.stage.mkdir(parents=True, exist_ok=True)
    output = args.stage / "frozen_source_assets.json"
    write_json(output, current)
    print(f"Match for 20 Validation-selected checkpoint records: {sha256(output)}")


if __name__ == "__main__":
    main()
