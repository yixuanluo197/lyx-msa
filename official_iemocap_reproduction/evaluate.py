"""Score the IEMOCAP factorial and bind all final Test targets to a verified run lock."""
import argparse
import csv
import json
from math import isclose
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from downstream_v2.evaluate import load_selected
from downstream_v2.run import REPO, check_logits, device, seed_everything
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, read_json, sha256
from iemocap_denseface_reproduction.evaluate import canonical_rows, keys_sha256, write_exclusive
from scripts.evaluate_checkpoint import classification_metrics, dataset_config

from . import data, train


DATASET = "IEMOCAP"
MODELS = ("m3net", "cmerc")
CLASSES = dataset_config(DATASET).class_names
ROLE_COUNTS = {"train": (108, 5163, 5112), "validation": (12, 647, 646), "test": (31, 1623, 1622)}
LOCK_NAME = "FINAL_TEST_ONLY.json"
LOCK_SHA_NAME = "FINAL_TEST_ONLY.sha256"
LABEL_NAME = "FINAL_TEST_LABELS.json"
LABEL_SHA_NAME = "FINAL_TEST_LABELS.sha256"


def roster():
    return tuple((arm, model, seed) for arm in train.ARMS for model in MODELS for seed in train.SEEDS)


def tag(arm, model, seed):
    return f"{arm}_{model}_{seed}"


def proof(args):
    return {
        "canonical_sha256": CANONICAL_SHA,
        "alignment_sha256": train.alignment_sha(args.aligned),
        "training_source_sha256": keys_sha256(sorted(train.source_hashes().items())),
        "evaluation_source_sha256": sha256(__file__),
    }


def selected(args, arm, model, seed):
    return train.selection(args.root, arm, model, seed, args.aligned)


def verify_targets(role, keys, raw, cache):
    dialogues, utterances, known = ROLE_COUNTS[role]
    if (len(keys) != utterances or len(set(keys)) != utterances
            or len({(d, u) for d, u, _ in keys}) != utterances
            or len({d for d, _, _ in keys}) != dialogues):
        raise ValueError(f"{role}: role coverage or utterance identity changed")
    raw, cache = np.asarray(raw), np.asarray(cache)
    if (raw.shape != cache.shape or raw.shape != (utterances,)
            or raw.dtype.kind not in "iu" or cache.dtype.kind not in "iu"
            or not np.all((raw >= -1) & (raw < len(CLASSES)))
            or not np.all((cache >= 0) & (cache < len(CLASSES)))):
        raise ValueError(f"{role}: invalid frozen target data")
    valid = raw >= 0
    if valid.sum() != known or not np.array_equal(raw[valid], cache[valid]):
        raise ValueError(f"{role}: public label cases or known-row agreement changed")
    return raw, cache


def evaluated_roles(args, role, target_record):
    if role == "test":
        if target_record is None:
            raise ValueError("Test inputs cannot be scored without globally locked labels")
        items = data.prepare(role, "masked", aligned=args.aligned)
        keys = canonical_rows(items)
        if (any("labels" in row or row["label_mask"].any() for row in items)
                or keys_sha256(keys) != target_record["keys_sha256"]):
            raise ValueError("Test input label access or traversal differs from the signed seal")
        raw, cache = verify_targets(role, keys, target_record["masked"], target_record["cache"])
        return items, keys, raw, cache
    if role not in ("train", "validation"):
        raise ValueError("A fixed IEMOCAP role is required")
    items = data.prepare(role, "masked", aligned=args.aligned, validation_common=False)
    other = data.prepare(role, "cache", aligned=args.aligned, validation_common=False)
    keys = canonical_rows(items)
    if keys != canonical_rows(other):
        raise ValueError(f"{role}: label policies violate the same-utterance comparison")
    raw = torch.cat([item["labels"] for item in items]).numpy()
    cache = torch.cat([item["labels"] for item in other]).numpy()
    raw, cache = verify_targets(role, keys, raw, cache)
    mask = torch.cat([item["label_mask"] for item in items]).numpy()
    other_mask = torch.cat([item["label_mask"] for item in other]).numpy()
    if not np.array_equal(raw >= 0, mask) or not other_mask.all():
        raise ValueError(f"{role}: supervision masks do not align to the two label paths")
    return items, keys, raw, cache


def cohort_proof(keys, raw):
    return {
        "canonical_utterance_keys_sha256": keys_sha256(keys),
        "raw_known_keys_sha256": keys_sha256([key for key, known in zip(keys, raw >= 0) if known]),
        "official_cache_keys_sha256": keys_sha256(keys),
    }


def validated_pretest(args, arm, model, seed, checkpoint, receipt, expected):
    directory = args.root / "pretest" / tag(arm, model, seed)
    path = directory / "validation_metrics.json"
    predictions = directory / "validation_predictions.csv"
    record = read_json(path)
    selection = checkpoint.parent / "selection.json"
    if ((record["arm"], record["model"], record["seed"], record["role"]) != (arm, model, seed, "validation")
            or record["checkpoint_sha256"] != receipt["checkpoint_sha256"]
            or record["selection_sha256"] != sha256(selection)
            or record["selected_epoch"] != receipt["selected_epoch"]
            or any(record.get(key) != value for key, value in {**proof(args), **expected}.items())
            or record["rows"] != ROLE_COUNTS["validation"][1]
            or record["raw_known"]["num_samples"] != ROLE_COUNTS["validation"][2]
            or record["official_cache"]["num_samples"] != ROLE_COUNTS["validation"][1]
            or record["prediction_sha256"] != sha256(predictions)
            or record["label_seal_sha256"] is not None or record["final_lock_sha256"] is not None
            or not isclose(record["raw_known"]["weighted_f1"] / 100, receipt["selected_validation_weighted_f1"],
                           rel_tol=0, abs_tol=1e-8)):
        raise ValueError(f"Common Validation evidence does not match the locked selection: {path}")
    return path, predictions


def locked_entries(args, validation_proof):
    entries = {}
    for arm, model, seed in roster():
        checkpoint, receipt = selected(args, arm, model, seed)
        candidate, predictions = validated_pretest(args, arm, model, seed, checkpoint, receipt, validation_proof)
        entries[f"{arm}/{model}/{seed}"] = {
            "checkpoint_sha256": receipt["checkpoint_sha256"],
            "selection_sha256": sha256(checkpoint.parent / "selection.json"),
            "selected_epoch": receipt["selected_epoch"],
            "pretest_metrics_sha256": sha256(candidate),
            "pretest_predictions_sha256": sha256(predictions),
        }
    if len(entries) != 40:
        raise ValueError("Final Test requires all forty paired factorial checkpoint selections")
    return entries


def create_barrier(args):
    lock_path, sidecar = args.root / LOCK_NAME, args.root / LOCK_SHA_NAME
    if lock_path.exists() or sidecar.exists() or (args.root / LABEL_NAME).exists():
        raise FileExistsError("Final Test lock or supervision is already present")
    _, keys, raw, _ = evaluated_roles(args, "validation", None)
    cohort = cohort_proof(keys, raw)
    entries = locked_entries(args, cohort)
    write_exclusive(lock_path, {**proof(args), **cohort, "phase": "FINAL_TEST_ONLY", "checkpoints": entries,
                               "validation_rows": len(keys), "raw_known_validation_rows": int((raw >= 0).sum()),
                               "test_labels_opened_at_lock": False})
    lock_sha = sha256(lock_path)
    with sidecar.open("x", encoding="ascii") as handle:
        handle.write(lock_sha + "\n")
    print("Final Test barrier", lock_sha, flush=True)


def verify_barrier(args, *, all_members):
    lock_path, sidecar = args.root / LOCK_NAME, args.root / LOCK_SHA_NAME
    if args.lock_sha256 != sidecar.read_text().strip() or args.lock_sha256 != sha256(lock_path):
        raise ValueError("Final evaluation requires the externally supplied immutable Test barrier digest")
    lock = read_json(lock_path)
    if (lock.get("phase") != "FINAL_TEST_ONLY" or lock.get("test_labels_opened_at_lock") is not False
            or any(lock.get(key) != value for key, value in proof(args).items())
            or set(lock["checkpoints"]) != {f"{a}/{m}/{s}" for a, m, s in roster()}
            or lock["validation_rows"] != ROLE_COUNTS["validation"][1]
            or lock["raw_known_validation_rows"] != ROLE_COUNTS["validation"][2]):
        raise ValueError("Official IEMOCAP Test lock provenance or run matrix changed")
    if all_members:
        _, keys, raw, _ = evaluated_roles(args, "validation", None)
        cohort = cohort_proof(keys, raw)
        if (any(lock.get(key) != value for key, value in cohort.items())
                or lock["checkpoints"] != locked_entries(args, cohort)):
            raise ValueError("A checkpoint, selection, or Common Validation receipt changed after lock")
    return lock


def gather_test_labels(args):
    path, sidecar = args.root / LABEL_NAME, args.root / LABEL_SHA_NAME
    claim = path.with_suffix(".reading")
    with claim.open("x"):
        pass
    try:
        if path.exists() or sidecar.exists():
            raise FileExistsError("Test supervision was already captured for this experiment")
        lock = verify_barrier(args, all_members=True)
        targets = data.test_targets(args.official_feature_dir, aligned=args.aligned, verify_lock=lambda: lock)
        keys = [tuple(key) for key in targets["utterance_keys"]]
        raw, cache = verify_targets("test", keys, targets["masked"], targets["cache"])
        if len(targets["annotation_sha256"]) != ROLE_COUNTS["test"][0]:
            raise ValueError("All original Session 5 annotation sources must be recorded")
        write_exclusive(path, {**proof(args), "phase": "FINAL_TEST_ONLY", "lock_sha256": args.lock_sha256,
                               "keys_sha256": keys_sha256(keys), "masked": raw.tolist(), "cache": cache.tolist(),
                               "annotation_sha256": targets["annotation_sha256"]}, private=True)
        result_sha = sha256(path)
        with sidecar.open("x", encoding="ascii") as handle:
            handle.write(result_sha + "\n")
        print("Final Test supervision sealed", result_sha, flush=True)
    finally:
        claim.unlink()


def sealed_targets(args):
    path, sidecar = args.root / LABEL_NAME, args.root / LABEL_SHA_NAME
    actual = sha256(path)
    if actual != sidecar.read_text().strip() or path.stat().st_mode & 0o077:
        raise ValueError("Private Test label seal digest or access permissions changed")
    record = read_json(path)
    if (record.get("phase") != "FINAL_TEST_ONLY" or record.get("lock_sha256") != args.lock_sha256
            or any(record.get(key) != value for key, value in proof(args).items())):
        raise ValueError("Private targets do not belong to this locked experiment")
    return record, actual


@torch.no_grad()
def score(args, adapter, model, config, location, checkpoint, receipt, folder, role, target_record, label_seal_sha):
    items, keys, raw, cache = evaluated_roles(args, role, target_record)
    chunks = []
    for batch in train.official_batches(items, range(len(items)), config, location):
        logits = check_logits(adapter.forward_batch(model, batch), batch, config["classes"])[batch["umask"]]
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite logits in {role}: {checkpoint}")
        chunks.append(logits.argmax(dim=1).cpu().numpy())
    prediction = np.concatenate(chunks)
    if prediction.shape != raw.shape:
        raise ValueError(f"{role}: model output cannot be joined by ordered utterance ID")
    known = raw >= 0
    destination = folder / f"{role}_predictions.csv"
    with destination.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["dialogue_id", "utterance_id", "utterance_index", "raw_known", "predicted_class"])
        for key, include, cls in zip(keys, known, prediction):
            writer.writerow([*key, int(include), CLASSES[cls]])
    payload = {**proof(args), **cohort_proof(keys, raw),
               "arm": args.arm, "model": args.model, "seed": args.seed, "dataset": DATASET, "role": role,
               "rows": len(keys), "dialogue_count": len(items), "checkpoint_sha256": receipt["checkpoint_sha256"],
               "selection_sha256": sha256(checkpoint.parent / "selection.json"), "selected_epoch": receipt["selected_epoch"],
               "prediction_sha256": sha256(destination), "final_lock_sha256": args.lock_sha256 if args.mode == "evaluate" else None,
               "label_seal_sha256": label_seal_sha if role == "test" else None,
               "raw_known": classification_metrics(raw[known], prediction[known], CLASSES),
               "official_cache": classification_metrics(cache, prediction, CLASSES)}
    write_exclusive(folder / f"{role}_metrics.json", payload)
    print(args.arm, args.model, args.seed, role, payload["raw_known"]["weighted_f1"], flush=True)


def run_metrics(args):
    checkpoint, receipt = selected(args, args.arm, args.model, args.seed)
    target_record = label_seal_sha = None
    if args.mode == "evaluate":
        lock = verify_barrier(args, all_members=False)
        key = f"{args.arm}/{args.model}/{args.seed}"
        entry = lock["checkpoints"][key]
        if (entry["checkpoint_sha256"] != receipt["checkpoint_sha256"]
                or entry["selection_sha256"] != sha256(checkpoint.parent / "selection.json")
                or entry["selected_epoch"] != receipt["selected_epoch"]):
            raise ValueError(f"The requested selection changed after Test lock: {key}")
        target_record, label_seal_sha = sealed_targets(args)
    location, _ = device(args.host_gpu, args.gpu_uuid)
    seed_everything(args.seed)
    config = train.configuration(args.arm, args.model, args.seed)
    adapter = train.adapter_for(args.arm, args.model)
    model = load_selected(adapter.build_model(DATASET, config).to(location), checkpoint, receipt)
    stage = "pretest" if args.mode == "pretest" else "evaluation"
    destination = args.root / stage / tag(args.arm, args.model, args.seed)
    if destination.exists():
        raise FileExistsError(f"Retaining prior result: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    roles = ("validation",) if args.mode == "pretest" else tuple(ROLE_COUNTS)
    with TemporaryDirectory(prefix="official_iemocap_evaluate_", dir=destination.parent) as scratch:
        work = Path(scratch) / "results"
        work.mkdir()
        for role in roles:
            score(args, adapter, model, config, location, checkpoint, receipt, work, role, target_record, label_seal_sha)
        work.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pretest", "barrier", "labels", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--official-feature-dir", "--feature-dir", type=Path, default=REPO / "data")
    parser.add_argument("--arm", choices=train.ARMS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=train.SEEDS)
    parser.add_argument("--host-gpu", type=int)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--lock-sha256")
    args = parser.parse_args()
    args.aligned = args.aligned or args.root / "aligned"
    if args.mode in ("labels", "evaluate") and not args.lock_sha256:
        parser.error("Supply the SHA-256 of the globally verified forty-checkpoint Test lock")
    if args.mode in ("pretest", "evaluate") and any(value is None for value in
            (args.arm, args.model, args.seed, args.host_gpu, args.gpu_uuid)):
        parser.error("Scoring requires an arm, model, fixed seed, healthy GPU ID and UUID")
    if args.mode == "barrier":
        create_barrier(args)
    elif args.mode == "labels":
        gather_test_labels(args)
    else:
        run_metrics(args)


if __name__ == "__main__":
    main()
