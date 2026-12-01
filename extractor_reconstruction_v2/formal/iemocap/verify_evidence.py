"""Verify IEMOCAP training receipts and bounded frozen replay assets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]
RUNTIME = REPO / "features_reconstructed_v2/formal/iemocap"
ARTIFACTS = {
    "weights_sha256": "frozen_best.npz",
    "checkpoint_best_sha256": "checkpoint_best.pt",
    "checkpoint_last_sha256": "checkpoint_last.pt",
    "epoch_metrics_sha256": "epoch_metrics.jsonl",
}


def read_json(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    with path.open("rb") as handle:
        digest = sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_metrics(metrics, targets):
    confusion = np.asarray(metrics["confusion"], dtype=np.int64)
    assert confusion.shape == (6, 6)
    assert np.array_equal(confusion.sum(axis=1), targets)
    predicted = confusion.sum(axis=0)
    f1 = 2*confusion.diagonal()/np.maximum(targets+predicted, 1)
    assert np.allclose(metrics["class_f1"], f1, atol=1e-12, rtol=1e-12)
    for key, result in (("accuracy", np.trace(confusion)/targets.sum()),
                        ("macro_f1", f1.mean()), ("weighted_f1", np.dot(f1, targets)/targets.sum())):
        assert np.isclose(metrics[key], result, atol=1e-12, rtol=1e-12)


def verify_profile(runtime, protocol, original_code):
    cache_path = runtime/"cache/receipt.json"
    cache = read_json(cache_path)
    source_prepare = original_code/"prepare_video.py"
    assert cache["protocol_sha256"] == fingerprint(protocol)
    assert cache["implementation_sha256"] == fingerprint(source_prepare)
    assert len(cache["dialogues"]) == 120
    assert all(fingerprint(runtime/"cache"/entry["path"]) == entry["sha256"]
               for entry in cache["dialogues"])
    targets = np.zeros(6, dtype=np.int64)
    for entry in cache["dialogues"]:
        if entry["role"] == "validation":
            for cls, n in entry["usable_by_class"].items():
                targets[int(cls)] += n
    assert targets.sum() == 646
    replay_path = runtime/"smoke/frozen_smoke_receipt.json"
    replay = read_json(replay_path)
    assert replay["implementation_sha256"] == fingerprint(original_code/"frozen_smoke.py")
    results = {}
    for width in (100, 512):
        run = runtime/"runs"/str(width)
        receipt_path = run/"training_receipt.json"
        receipt = read_json(receipt_path)
        assert receipt["fit_sha256"] == fingerprint(original_code/"fit.py")
        assert receipt["cache_receipt_sha256"] == fingerprint(cache_path)
        assert receipt["protocol_sha256"] == fingerprint(protocol)
        assert receipt["train_usable"] == 5112 and receipt["validation_usable"] == 646
        assert (runtime/"logs"/f"{width}.exit").read_text().strip() == "0"
        digests = {name: fingerprint(run/file) for name, file in ARTIFACTS.items()}
        assert all(receipt[name] == digest for name, digest in digests.items())
        epochs = [json.loads(line) for line in (run/"epoch_metrics.jsonl").read_text().splitlines()]
        assert len(epochs) == receipt["epochs_completed"] == read_json(protocol)["epochs"]
        for i, row in enumerate(epochs, 1):
            assert row["epoch"] == i and np.isfinite(row["train_loss"])
            assert row["validation"]["windows"] == 2406
            check_metrics(row["validation"], targets)
        best = max(epochs, key=lambda row: (row["validation"]["macro_f1"],
                                            row["validation"]["weighted_f1"], -row["epoch"]))
        assert best == receipt["selected"]
        candidate = replay["candidates"][str(width)]
        assert candidate["bitwise_repeat"] and candidate["weights_sha256"] == digests["weights_sha256"]
        assert candidate["training_receipt_sha256"] == fingerprint(receipt_path)
        for trial in ("initial", "replay"):
            for role, row in candidate["splits"].items():
                piece = runtime/"smoke"/str(width)/trial/f"{role}.npz"
                assert fingerprint(piece) == row["sha256"]
                assert fingerprint(piece.with_suffix(".jsonl")) == row["row_evidence_sha256"]
                with np.load(piece, allow_pickle=False) as arrays:
                    assert "labels" not in arrays and arrays["features"].dtype == np.float32
                    assert arrays["features"].shape == (8, width) and arrays["valid"].all()
                    assert np.isfinite(arrays["features"]).all()
        results[str(width)] = {
            "selected": best,
            "run": run.relative_to(REPO).as_posix(),
            "receipt_sha256": fingerprint(receipt_path), "artifacts": digests,
            "gpu": receipt["gpu"], "host_gpu_index": receipt["host_gpu_index"],
            "model_parameters": receipt["parameters"], "epochs": epochs,
        }
    return {
        "cache_receipt_sha256": fingerprint(cache_path),
        "protocol_sha256": fingerprint(protocol),
        "log_sha256": {str(width): fingerprint(runtime/"logs"/f"{width}.log") for width in (100, 512)},
        "frozen_smoke_relative_path": replay_path.relative_to(REPO).as_posix(),
        "frozen_smoke_sha256": fingerprint(replay_path),
        "reference_config_sha256": cache["reference_config_sha256"],
        "validation_target_counts": targets.tolist(),
        "candidates": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    first = verify_profile(RUNTIME, CODE/"protocol.json", RUNTIME/"source_baseline")
    second = verify_profile(RUNTIME/"sensitivity48", CODE/"protocol_48px.json", CODE)
    assert first["validation_target_counts"] == second["validation_target_counts"]
    result = {"scope": "IEMOCAP_native_3DCNN_Train_Validation", "profiles": {"32px": first, "48px": second}}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
