"""Validate clean visual artifacts, rerun a fixed subset, and summarize both spaces."""

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from extract_visual import sha256


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def matches_archive(artifact, source, rows, valid):
    with source.open("rb") as handle:
        archive = pickle.load(handle, encoding="latin1")
    official_ids, official_visual = archive[0], archive[5]
    official = np.stack([
        official_visual[row["dialogue_id"]][list(official_ids[row["dialogue_id"]]).index(row["utterance_id"])]
        for row in rows
    ])
    assert official.shape == artifact["features"].shape and np.isfinite(official).all()
    local = artifact["features"][valid].astype(np.float64)
    old_valid = official[valid].astype(np.float64)
    local_norm = np.linalg.norm(local, axis=1)
    old_norm = np.linalg.norm(old_valid, axis=1)
    cosine_rows = (local_norm > 0) & (old_norm > 0)
    cosine = np.sum(local[cosine_rows] * old_valid[cosine_rows], axis=1)
    cosine /= local_norm[cosine_rows] * old_norm[cosine_rows]
    return {
        "source_sha256": sha256(source),
        "source_shape": list(official.shape),
        "source_dtype": str(official.dtype),
        "source_zero_rows": int(np.count_nonzero(~np.any(official, axis=1))),
        "aligned_valid_new_rows": len(local),
        "new_valid_l2_median": float(np.median(local_norm)) if local.size else None,
        "source_l2_median_on_same_rows": float(np.median(old_norm)) if old_valid.size else None,
        "cross_space_coordinate_mae": float(np.mean(np.abs(local - old_valid))) if local.size else None,
        "cross_space_cosine_eligible_rows": int(cosine_rows.sum()),
        "cross_space_cosine_median": float(np.median(cosine)) if cosine.size else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.run_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = repo / "features_reconstructed"
    assets = base / "assets" / "visual"
    inputs = base / "clean_smoke_input_manifest.jsonl"
    rows = read_rows(inputs)
    assert rows and all(row["split"] in {"train", "validation"} for row in rows)
    canonical = json.loads((repo / "canonical_split/canonical_split_manifest.json").read_text(encoding="utf-8"))
    evidence = {"input_manifest_sha256": sha256(inputs), "runs": {}}
    for dataset, archive_name in (("IEMOCAP", "IEMOCAP_features.pkl"), ("MELD", "MELD_features_raw1.pkl")):
        archive = repo / "data" / archive_name
        expected_sha = canonical["datasets"][dataset]["source_files"][archive_name]["sha256"]
        if sha256(archive) != expected_sha:
            raise ValueError(f"Published comparison archive SHA-256 mismatch: {archive}")
        for split in ("train", "validation"):
            selected = [r for r in rows if r["dataset"] == dataset and r["split"] == split]
            smoke_path = base / dataset / "visual" / f"smoke_{split}.npz"
            with np.load(smoke_path, allow_pickle=False) as reopened:
                smoke = dict(reopened.items())
            valid = smoke["valid"]
            features = smoke["features"]
            assert features.shape == (len(selected), 342) and features.dtype == np.float32
            assert valid.dtype == np.bool_ and np.isfinite(features).all()
            assert np.array_equal(valid, np.any(features != 0, axis=1))
            assert np.array_equal(valid, smoke["missing_reason"] == "")
            for field in ("dialogue_id", "utterance_id", "utterance_index"):
                assert smoke[field].tolist() == [r[field] for r in selected]
            sidecars = read_rows(smoke_path.with_suffix(".rows.jsonl"))
            for row, sidecar, success in zip(selected, sidecars, valid, strict=True):
                for field in ("dataset", "split", "dialogue_id", "utterance_id", "utterance_index", "video_sha256"):
                    assert row[field] == sidecar[field]
                assert sidecar["valid"] == success
            indices = sorted([*np.flatnonzero(valid)[:2], *np.flatnonzero(~valid)[:1]])
            stem = f"{dataset}_{split}"
            rerun_input = output / f"{stem}.jsonl"
            rerun_output = output / f"{stem}.npz"
            rerun_input.write_text("".join(json.dumps(selected[i], ensure_ascii=False) + "\n" for i in indices),
                                   encoding="utf-8")
            command = [sys.executable, "-B", str(Path(__file__).with_name("extract_visual.py")),
                       "--manifest", str(rerun_input), "--config", str(assets / "visual_extractor_config.json"),
                       "--dataset", dataset, "--split", split, "--output", str(rerun_output)]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            with np.load(rerun_output, allow_pickle=False) as rerun:
                for key in smoke:
                    assert np.array_equal(rerun[key], smoke[key][indices]), (stem, key)
            evidence["runs"][stem] = {
                "initial": json.loads((assets / "smoke_logs" / f"{stem}.json").read_text(encoding="utf-8")),
                "rerun": json.loads(result.stdout),
                "ordered_fields_match": True,
                "finite_features": True,
                "rerun_bitwise_equal": True,
                "published_comparison": matches_archive(smoke, archive, selected, valid),
            }
    (output / "smoke_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")


if __name__ == "__main__":
    main()
