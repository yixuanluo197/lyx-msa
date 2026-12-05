"""Register the final MELD Test evidence without reading label values."""

import argparse
from pathlib import Path

from audio_visual_reconstruction import downstream_data as data
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256
from iemocap_denseface_reproduction.evaluate import write_exclusive

from meld_minmax_final import evaluate as evaluation, report


def register(path):
    return {"path": str(path.relative_to(REPO)), "sha256": sha256(path), "bytes": path.stat().st_size}


def summarize(stage):
    if not (stage / "TEST_SCORING_COMPLETE").is_file():
        raise ValueError("The locked Test evaluation has not completed")
    lock, digest, models = evaluation.read_lock(stage)
    forecasts, predictions_sha = evaluation.seal_read(stage / evaluation.PREDICTIONS_LOCK)
    private = stage / evaluation.LABELS
    target_sha = sha256(private)
    if (private.stat().st_mode & 0o077 or target_sha != private.with_suffix(".sha256").read_text().strip()
            or forecasts["test_labels_read"] is not False or forecasts["lock_sha256"] != digest):
        raise ValueError("The probability or private target seal changed")
    if forecasts["records"] != evaluation.certified_predictions(stage, lock, digest, models):
        raise ValueError("The label-blind Test predictions differ from the signed roster")
    receipts, _, sizes, identity = report.verified_receipts(stage)
    if ((identity["lock_sha256"], identity["prediction_lock_sha256"], identity["target_sha256"])
            != (digest, predictions_sha, target_sha)):
        raise ValueError("The reported cohort belongs to a different test run")
    records = {}
    for spec, value in receipts.items():
        model_key = evaluation.key(*spec)
        record = forecasts["records"][model_key]
        if (value["test_labels_read"] is not True or value["labels_used_for"] != "final_metrics_only"
                or value["checkpoint_sha256"] != record["checkpoint_sha256"]
                or value["predictions_sha256"] != record["predictions_sha256"]):
            raise ValueError(f"Test metrics do not use their frozen predictions: {model_key}")
        records[model_key] = {"predictions": register(evaluation.prediction_path(stage, spec)),
                              "metrics": register(stage / "evaluation" / model_key / "test_metrics.json")}
    audio = read_json(evaluation.AUDIO_MANIFEST)
    for entry in (*audio["assets"].values(), *audio["outputs"].values()):
        path = REPO / entry["path"]
        if sha256(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"The final Test audio artifact changed: {path}")
    for filename, expected in audio["frontend_files"].items():
        if sha256(filename) != expected:
            raise ValueError(f"The frozen audio frontend file changed: {filename}")
    for binding in lock["bindings"].values():
        for file in binding["sources"].values():
            data.matches(file)
    initial = stage.parent
    earlier = None
    if (initial / "test_run.exit").is_file():
        if ((initial / evaluation.LABELS).exists() or (initial / "predictions").exists()
                or (initial / "test_run.exit").read_text().strip() != "4"):
            raise ValueError("The stopped pre-inference attempt no longer has label-blind provenance")
        paths = (initial / evaluation.LOCK, initial / "test_run.log", *sorted(initial.glob("predict_gpu*.log")))
        earlier = {"stage": "before_model_construction", "test_labels_read": False,
                   "reason": "The new wrapper called the historical A/B-only configuration resolver outside the original AV C/D registration context.",
                   "recovery": "Use the existing AV registration context and verify exact equality with all 30 signed effective configurations before re-locking. Frozen parameters and assets are unchanged.",
                   "files": [register(path) for path in paths]}
    deliverables = (evaluation.AUDIO_MANIFEST, report.OUT / report.CSV, report.OUT / report.REPORT,
                    report.OUT / report.DECISION)
    publish = [*deliverables, *sorted(report.OUT.glob("*.py")), *sorted(report.OUT.glob("*.sh"))]
    write_exclusive(report.OUT / "MELD_AUDIO_FINAL_SHA256.json", {
        "schema": "lyx_meld_minmax_audio_final_test_v1", "status": "FROZEN_MINMAX_B",
        "base_commit": evaluation.REVISION, "canonical_split_sha256": evaluation.CANONICAL_SHA,
        "test_labels_used_for": "metrics_only_after_input_and_prediction_seals", "models_retrained": 0,
        "normalization_refitted": False, "affected_modality": "MELD/audio", "preinference_attempt": earlier,
        "cohort_rows": sizes, "cohort_identity": identity, "completion": register(stage / "TEST_SCORING_COMPLETE"),
        "input_lock": {"file": register(stage / evaluation.LOCK), "details": lock},
        "validation_models_lock": {"file": register(stage / evaluation.MODELS_LOCK), "details": models},
        "prediction_lock": register(stage / evaluation.PREDICTIONS_LOCK), "private_targets_sha256": target_sha,
        "evaluation": records, "audio_assets": audio["assets"], "published": [register(path) for path in publish],
    })
    print(f"Final MELD SHA-256 manifest binds {len(receipts)} Test evaluations and {len(publish)} published files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    summarize(parser.parse_args().stage.resolve())


if __name__ == "__main__":
    main()
