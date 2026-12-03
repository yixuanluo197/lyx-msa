"""Score paired visual arms and defer source Test targets until every selection is locked."""
import argparse
import csv
from hashlib import sha256 as digest
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
import torch

from downstream_v2 import cmerc_adapter, metrics
from downstream_v2.data import _source_targets
from downstream_v2.evaluate import VIEW_NAMES, load_selected
from downstream_v2.run import FEATURES, MANIFEST, PROTOCOL, batches, check_logits, device, seed_everything
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, KEYS, open_gate, read_json, sha256

from . import data, train

DATASET = "IEMOCAP"
ARMS = ("c100", "denseface")
MODELS = ("m3net", "cmerc")
ROLES = ("train", "validation", "test")
LOCK_NAME = "FINAL_TEST_ONLY.json"
LABEL_NAME = "FINAL_TEST_LABELS.json"
LABEL_SHA_NAME = "FINAL_TEST_LABELS.sha256"


def roster():
    return tuple(product(ARMS, MODELS, read_json(PROTOCOL)["seeds"]))


def tag(arm, model, seed):
    return f"{arm}_{model}_{seed}"


def write_exclusive(path, payload, *, private=False):
    """Publish a complete file atomically, and preserve any prior evidence."""
    pending = path.with_name(f".{path.name}.{os.getpid()}.part")
    fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if private else 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.link(pending, path)
    finally:
        pending.unlink()


def canonical_rows(items):
    return [(row["dialogue_id"], utt, int(index)) for row in items
            for utt, index in zip(row["utterance_ids"], row["utterance_indices"])]


def keys_sha256(keys):
    return digest(json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def provenance(args):
    alignment = args.aligned / data.ALIGNMENT_RECEIPT
    value = read_json(alignment)
    current = {"feature_manifest_sha256": sha256(args.manifest), "canonical_sha256": CANONICAL_SHA,
               "alignment_manifest_sha256": train.alignment_sha(args.aligned), "protocol_sha256": sha256(PROTOCOL),
               "evaluation_source_sha256": sha256(__file__)}
    if (value["canonical_sha256"] != CANONICAL_SHA
            or value["feature_manifest_sha256"] != current["feature_manifest_sha256"]):
        raise ValueError("Canonical or V2 feature lineage differs")
    return current


def selected(args, arm, model, seed):
    return train.selection(args.root, arm, model, seed, args.manifest, args.aligned)


def validated_pretest(args, arm, model, seed, checkpoint, selection):
    path = args.root / "pretest" / tag(arm, model, seed) / "shared_validation_metrics.json"
    record = read_json(path)
    identity = (record["arm"], record["model"], record["seed"], record["role"], record["observation"])
    if (identity != (arm, model, seed, "validation", "shared")
            or record["checkpoint_sha256"] != selection["checkpoint_sha256"]
            or record["selected_epoch"] != selection["selected_epoch"]
            or any(record.get(key) != value for key, value in provenance(args).items())
            or record["prediction_sha256"] != sha256(path.with_name("shared_validation_predictions.csv"))
            or record["final_selection_lock_sha256"] is not None):
        raise ValueError(f"Pre-Test common cohort receipt does not match selection: {checkpoint}")
    return path, record


def create_barrier(args):
    lock_path = args.root / LOCK_NAME
    lock_hash_path = args.root / "FINAL_TEST_ONLY.sha256"
    if lock_path.exists() or lock_hash_path.exists():
        raise FileExistsError("The final selection barrier already exists")
    validation = data.prepare("validation", "c100", observation="shared", aligned=args.aligned,
                              runtime=args.runtime, manifest=args.manifest)
    mask = torch.cat([item["label_mask"] & item["visual_shared_valid"] for item in validation]).tolist()
    canonical = canonical_rows(validation)
    shared_keys = [key for key, include in zip(canonical, mask) if include]
    common_sha, common_count = keys_sha256(shared_keys), len(shared_keys)
    entries = {}
    for arm, model, seed in roster():
        checkpoint, receipt = selected(args, arm, model, seed)
        pretest, record = validated_pretest(args, arm, model, seed, checkpoint, receipt)
        selection = checkpoint.parent / "selection.json"
        if (record["metric_include_sha256"] != common_sha
                or record["classification"]["labeled_rows"] != common_count
                or record["canonical_utterance_keys_sha256"] != keys_sha256(canonical)):
            raise ValueError(f"Unofficial Validation cohort for {arm}/{model}/{seed}")
        entries[f"{arm}/{model}/{seed}"] = {
            "checkpoint_sha256": receipt["checkpoint_sha256"], "selected_epoch": receipt["selected_epoch"],
            "selection_sha256": sha256(selection), "common_validation_receipt_sha256": sha256(pretest),
        }
    if len(entries) != 12:
        raise ValueError("Test lock requires twelve selections compared on identical common Validation IDs")
    write_exclusive(lock_path, {**provenance(args), "phase": "FINAL_TEST_ONLY", "checkpoints": entries,
                               "test_labels_opened_at_lock": False,
                               "common_validation_include_sha256": common_sha,
                               "common_validation_scored_rows": common_count})
    with lock_hash_path.open("x", encoding="utf-8") as handle:
        handle.write(sha256(lock_path) + "\n")
    print("Final Test barrier", sha256(lock_path), flush=True)


def verify_barrier(args):
    lock_path = args.root / LOCK_NAME
    lock_sha = sha256(lock_path)
    if lock_sha != args.lock_sha256:
        raise ValueError("Final evaluation requires the externally supplied Test barrier SHA-256")
    record = read_json(lock_path)
    if (any(record.get(key) != value for key, value in provenance(args).items())
            or record["phase"] != "FINAL_TEST_ONLY" or record["test_labels_opened_at_lock"] is not False
            or set(record["checkpoints"]) != {f"{a}/{m}/{s}" for a, m, s in roster()}):
        raise ValueError("Final Test barrier source or roster differs")
    for arm, model, seed in roster():
        checkpoint, receipt = selected(args, arm, model, seed)
        path, pretest = validated_pretest(args, arm, model, seed, checkpoint, receipt)
        item = record["checkpoints"][f"{arm}/{model}/{seed}"]
        if (item["checkpoint_sha256"] != receipt["checkpoint_sha256"]
                or item["selected_epoch"] != receipt["selected_epoch"]
                or item["selection_sha256"] != sha256(checkpoint.parent / "selection.json")
                or item["common_validation_receipt_sha256"] != sha256(path)
                or pretest["metric_include_sha256"] != record["common_validation_include_sha256"]
                or pretest["classification"]["labeled_rows"] != record["common_validation_scored_rows"]):
            raise ValueError(f"Locked selection altered for {arm}/{model}/{seed}")
    return record


def gather_test_labels(args):
    verify_barrier(args)
    path = args.root / LABEL_NAME
    sidecar = args.root / LABEL_SHA_NAME
    claim = path.with_suffix(".reading")
    with claim.open("x"):
        pass
    try:
        if path.exists() or sidecar.exists():
            raise FileExistsError("Original Test annotations already captured for this lock")
        _, groups = open_gate(args.runtime)
        rows = groups[(DATASET, "test")]
        if len(rows) != 1623 or len({row["dialogue_id"] for row in rows}) != 31:
            raise ValueError("Signed IEMOCAP Test rows differ from the fixed denominator")
        keys = [tuple(row[key] for key in KEYS) for row in rows]
        values, source = _source_targets(rows, DATASET)
        if len(values) != len(keys) or not all(v in range(-1, len(metrics.CLASSES[DATASET])) for v in values):
            raise ValueError("Original IEMOCAP Test label recovery does not match the signed IDs")
        write_exclusive(path, {**provenance(args), "phase": "FINAL_TEST_ONLY", "lock_sha256": args.lock_sha256,
                               "keys_sha256": keys_sha256(keys), "values": values,
                               "source_files_sha256": source, "known_labels": sum(v >= 0 for v in values)},
                        private=True)
        target_sha = sha256(path)
        with sidecar.open("x", encoding="utf-8") as handle:
            handle.write(target_sha + "\n")
        print("Final Test supervision sealed", target_sha, flush=True)
    finally:
        claim.unlink()


def attach_test_labels(items, args, record):
    path = args.root / LABEL_NAME
    labels = record["values"]
    keys = canonical_rows(items)
    if (record.get("phase") != "FINAL_TEST_ONLY" or record.get("lock_sha256") != args.lock_sha256
            or any(record.get(key) != value for key, value in provenance(args).items())
            or record.get("keys_sha256") != keys_sha256(keys) or len(labels) != len(keys)
            or record["known_labels"] != sum(v >= 0 for v in labels)
            or not all(type(v) is int and v in range(-1, len(metrics.CLASSES[DATASET])) for v in labels)
            or any(item["split"] != "test" or item["label_mask"].any() or "labels" in item for item in items)):
        raise ValueError("Test supervision, signed utterance order or barrier does not match")
    indexed = []
    left = 0
    for item in items:
        right = left + len(item["utterance_ids"])
        target = torch.tensor(labels[left:right], dtype=torch.long)
        indexed.append({**item, "labels": target, "label_mask": target >= 0})
        left = right
    return indexed, {"target_seal_sha256": sha256(path), "source_files_sha256": record["source_files_sha256"],
                     "known_labels": record["known_labels"], "unknown_labels": len(labels) - record["known_labels"]}


def predict(adapter, model, items, config, location):
    logits, targets, masks = [], [], []
    removed = {name: [] for name in metrics.VIEWS}
    for batch in batches(items, range(len(items)), config, location):
        full = check_logits(adapter.forward_batch(model, batch), batch, config["classes"])
        real = batch["umask"]
        targets.append(batch["labels"][real].cpu())
        masks.append(batch["label_mask"][real].cpu())
        logits.append(full[real].cpu())
        for view, values in cmerc_adapter.paper_views(model, batch, forward_fn=adapter.forward_batch).items():
            if view in ("text", "audio", "visual"):
                values = torch.where(batch["modality_valid"][view].unsqueeze(-1), values, full)
            removed[VIEW_NAMES[view]].append(torch.log_softmax(values[real], dim=-1).cpu())
    scores = torch.log_softmax(torch.cat(logits), dim=-1).numpy()
    removal = {name: torch.cat(values).numpy() for name, values in removed.items()}
    if not np.isfinite(scores).all() or not all(np.isfinite(value).all() for value in removal.values()):
        raise ValueError("Non-finite model probabilities")
    return scores, torch.cat(targets).numpy(), torch.cat(masks).numpy(), removal


@torch.no_grad()
def score(args, adapter, model, config, location, receipt, role, observation, folder, target_record=None):
    items = data.prepare(role, args.arm, observation=observation, aligned=args.aligned,
                         runtime=args.runtime, manifest=args.manifest)
    label_audit = None
    if role == "test":
        items, label_audit = attach_test_labels(items, args, target_record)
    keys = canonical_rows(items)
    shared = torch.cat([item["visual_shared_valid"] for item in items]).numpy()
    native = torch.cat([item["visual_native_valid"] for item in items]).numpy()
    visual = torch.cat([item["valid"]["visual"] for item in items]).numpy()
    if not np.array_equal(visual, shared if observation == "shared" else native) or np.any(shared & ~native):
        raise ValueError("Runtime visual mask differs from the requested observation cohort")
    logp, labels, known, removal = predict(adapter, model, items, config, location)
    include = known & shared if observation == "shared" else known
    if len(keys) != len(logp) or len(keys) != len(set(keys)) or len(keys) != len(include):
        raise ValueError("Evaluation output is not aligned to Canonical utterances")
    probs = np.exp(logp)
    result = metrics.evaluate(labels, probs, dataset=DATASET, label_mask=include, log_probabilities=logp,
                              removed_log_probabilities=removal)
    names = metrics.CLASSES[DATASET]
    prefix = f"{observation}_{role}"
    predictions = folder / f"{prefix}_predictions.csv"
    with predictions.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["dialogue_id", "utterance_id", "utterance_index", "label_mask", "metric_include",
                         "visual_valid", "visual_native_valid", "visual_shared_valid", "predicted_class",
                         *[f"p_{name}" for name in names]])
        for key, observed, metric, valid, raw_valid, common_valid, prob in zip(keys, known, include, visual, native, shared, probs):
            writer.writerow([*key, int(observed), int(metric), int(valid), int(raw_valid), int(common_valid),
                             names[prob.argmax()], *[format(float(p), ".9g") for p in prob]])
    payload = {"arm": args.arm, "model": args.model, "seed": args.seed, "dataset": DATASET, "role": role,
               "observation": observation, "rows": len(keys), "dialogue_count": len(items),
               "known_rows": int(known.sum()), "visual_valid_rows": int(visual.sum()),
               "native_visual_valid_rows": int(native.sum()), "shared_visual_valid_rows": int(shared.sum()),
               "metric_include_sha256": keys_sha256([key for key, use in zip(keys, include) if use]),
               "canonical_utterance_keys_sha256": keys_sha256(keys), **provenance(args),
               "checkpoint_sha256": receipt["checkpoint_sha256"], "selected_epoch": receipt["selected_epoch"],
               "final_selection_lock_sha256": args.lock_sha256 if target_record is not None else None,
               "prediction_sha256": sha256(predictions), "label_audit": label_audit, **result}
    write_exclusive(folder / f"{prefix}_metrics.json", payload)
    print(args.arm, args.model, args.seed, observation, role, result["classification"]["weighted_f1"], flush=True)


def run_metrics(args):
    target_record = None
    if args.mode == "evaluate":
        verify_barrier(args)
        target_path = args.root / LABEL_NAME
        if sha256(target_path) != (args.root / LABEL_SHA_NAME).read_text().strip():
            raise ValueError("Final Test supervision seal was modified")
        target_record = read_json(target_path)
    checkpoint, receipt = selected(args, args.arm, args.model, args.seed)
    location, _ = device(args.host_gpu, args.gpu_uuid)
    seed_everything(args.seed)
    config = train.configuration(args.arm, args.model, args.seed)
    adapter = train.adapter_for(args.model)
    model = load_selected(adapter.build_model(DATASET, config).to(location), checkpoint, receipt)
    stage = "pretest" if args.mode == "pretest" else "evaluation"
    folder = args.root / stage / tag(args.arm, args.model, args.seed)
    folder.mkdir(parents=True, exist_ok=False)
    jobs = (("validation", "shared"),) if args.mode == "pretest" else tuple(product(ROLES, ("shared", "native")))
    for role, observation in jobs:
        score(args, adapter, model, config, location, receipt, role, observation, folder, target_record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pretest", "barrier", "labels", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--runtime", type=Path, default=FEATURES)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=read_json(PROTOCOL)["seeds"])
    parser.add_argument("--host-gpu", type=int)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--lock-sha256")
    args = parser.parse_args()
    args.aligned = args.aligned or args.root / "aligned"
    if args.mode in ("labels", "evaluate") and not args.lock_sha256:
        parser.error("Supply --lock-sha256 from the verified twelve-checkpoint barrier")
    if args.mode in ("pretest", "evaluate") and any(value is None for value in
            (args.arm, args.model, args.seed, args.host_gpu, args.gpu_uuid)):
        parser.error("Scoring requires an arm, model, seed, healthy GPU ID and UUID")
    if args.mode == "barrier":
        create_barrier(args)
    elif args.mode == "labels":
        gather_test_labels(args)
    else:
        run_metrics(args)


if __name__ == "__main__":
    main()
