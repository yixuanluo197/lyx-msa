"""Audit historical 1611-coordinate identity on held-out MELD Validation."""

import argparse
from pathlib import Path

import numpy as np

from audio_visual_reconstruction import meld_audio as base
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256, write_json


def check(output):
    rows, roles = base.load_inputs()
    legacy = base.legacy_coordinates(rows, roles)
    selector = base.FROZEN / "standard_selector/selector_1611.npz"
    base.verify(selector, base.CASES["standard_l2"][1])
    l2 = base.load_npz(selector)
    masks = {role: row["valid"] & np.any(legacy[role][0] != 0, axis=1) for role, row in rows.items()}
    original = {role: legacy[role][0][mask] for role, mask in masks.items()}
    unchanged = {role: base.personal_coordinates(rows[role], l2, "standard")[mask] for role, mask in masks.items()}
    raw = {role: rows[role]["features"][mask] for role, mask in masks.items()}
    older = base.REPO / "audio_visual_reconstruction/evidence/meld_audio/SELECTOR_AND_BIGRU_VALIDATION.json"
    pca = read_json(older)["coordinate_recovery"]["standardized_pca_affine_alignment"]
    direct = np.isclose(unchanged["validation"], original["validation"], rtol=1e-5, atol=1e-5)
    receipt = {"canonical_sha256": CANONICAL_SHA, "fit_role": "train", "comparison_role": "validation",
               "test_media_or_label_values_used": False, "key": "Canonical Dialogue_ID and original Utterance_ID",
               "rows": {role: int(mask.sum()) for role, mask in masks.items()}, "atol": 1e-5, "rtol": 1e-5,
               "released_selected_sha256": base.HISTORICAL_FILES["selected"][1], "raw_input_sha256": base.RAW_SHA,
               "standard_l2_sha256": sha256(selector), "original_order": "compare release-coordinate positions without remapping",
               "l2_direct": {**base.compare(unchanged["validation"], original["validation"]),
                             "columns_allclose": int(direct.all(axis=0).sum())},
               "l2_train_affine_remapping_diagnostic": base.coordinate_probe(
                   unchanged["train"], unchanged["validation"], original["train"], original["validation"]),
               "any_6373_column_train_affine_remapping_diagnostic": base.coordinate_probe(
                   raw["train"], raw["validation"], original["train"], original["validation"]),
               "previous_pca_audit_only": {"receipt_sha256": sha256(older), "metrics": pca},
               "old_hdf5_invoked": False}
    write_json(output, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    check(parser.parse_args().output)
