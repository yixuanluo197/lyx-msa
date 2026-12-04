"""Lock every hybrid selection before opening Test targets or scoring held-out rows."""

import argparse
import csv
from itertools import product
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from downstream_v2 import metrics
from downstream_v2.evaluate import VIEW_NAMES, load_selected
from downstream_v2.run import check_logits, seed_everything
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, read_json, sha256
from iemocap_denseface_reproduction.evaluate import keys_sha256, write_exclusive
from official_iemocap_reproduction import train as reference

from . import data, train


REFERENCE_ROOT = REPO / "features_reconstructed_v2/official_iemocap_20261203"
REFERENCE_MANIFEST = REPO / "official_iemocap_reproduction/OFFICIAL_RUN_SHA256.json"
LOCK_NAME = "FINAL_TEST_ONLY.json"
LABEL_NAME = "FINAL_TEST_LABELS.json"
COUNTS = {
    "IEMOCAP": {"validation": (12, 647, 646), "test": (31, 1623, 1622)},
    "MELD": {"validation": (114, 1109, 1109), "test": (280, 2610, 2610)},
}


def run_tag(dataset, model, seed):
    return f"{model}_{dataset}_{seed}"


def run_key(arm, dataset, model, seed):
    return f"{arm}/{dataset}/{model}/{seed}"


def roster(arm):
    datasets = train.DATASETS if arm == "B" else ("IEMOCAP",)
    return product(datasets, train.MODELS, train.SEEDS)


def binding(args):
    return {
        "canonical_sha256": CANONICAL_SHA,
        "alignment_sha256": train.alignment_sha(args.aligned),
        "training_source_sha256": keys_sha256(sorted(train.source_hashes().items())),
        "evaluation_source_sha256": sha256(__file__),
        "historical_IEMOCAP_reference_manifest_sha256": sha256(REFERENCE_MANIFEST),
    }


def selection(args, arm, dataset, model, seed):
    if arm == "B":
        return train.selection(args.root, arm, model, seed, args.aligned, dataset)
    if arm != "A" or dataset != "IEMOCAP":
        raise ValueError("The matching official-cache archive covers IEMOCAP A only")
    path, receipt = reference.selection(
        args.historical_iemocap_root, "official_cache", model, seed, args.historical_iemocap_root / "aligned"
    )
    published = read_json(REFERENCE_MANIFEST)["runs"][f"official_cache/{model}/{seed}"]
    if published["best"] != receipt["checkpoint_sha256"] or published["selection"] != sha256(path.parent / "selection.json"):
        raise ValueError(f"Archived A selection differs from the published receipt: {model}/{seed}")
    return path, receipt


def selection_record(args, arm, dataset, model, seed):
    checkpoint, receipt = selection(args, arm, dataset, model, seed)
    directory = checkpoint.parent
    last = sha256(directory / "checkpoint_last.pt")
    if last != receipt["last_checkpoint_sha256"] or receipt["test_labels_read"] is not False:
        raise ValueError(f"Final checkpoint or Test isolation differs: {directory}")
    record = {
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "last_checkpoint_sha256": last,
        "selection_sha256": sha256(directory / "selection.json"),
        "effective_config_sha256": sha256(directory / "effective.json"),
        "selected_epoch": receipt["selected_epoch"],
    }
    if arm == "B":
        pretest = args.root / "pretest" / arm / run_tag(dataset, model, seed)
        metrics_path = pretest / "validation_metrics.json"
        report = read_json(metrics_path)
        classification = report["raw_known"]["classification"]
        dialogues, utterances, supervised = COUNTS[dataset]["validation"]
        if ((report["arm"], report["dataset"], report["model"], report["seed"], report["role"])
                != (arm, dataset, model, seed, "validation")
                or any(report.get(field) != record[field] for field in ("checkpoint_sha256", "selection_sha256", "selected_epoch"))
                or any(report.get(field) != value for field, value in binding(args).items())
                or (report["dialogue_count"], report["rows"], classification["labeled_rows"])
                != (dialogues, utterances, supervised)
                or report["official_cache"]["classification"]["labeled_rows"] != utterances
                or report["final_lock_sha256"] is not None or report["label_seal_sha256"] is not None
                or report["prediction_sha256"] != sha256(pretest / "validation_predictions.csv")
                or report["evaluation_npz_sha256"] != sha256(pretest / "validation_evaluation.npz")
                or not isclose(classification["weighted_f1"] / 100, receipt["selected_validation_weighted_f1"],
                               rel_tol=0, abs_tol=1e-9)):
            raise ValueError(f"Validation replay or feature cohort evidence changed: {pretest}")
        record.update(pretest_metrics_sha256=sha256(metrics_path),
                      pretest_predictions_sha256=report["prediction_sha256"],
                      pretest_raw_known_keys_sha256=report["raw_known_keys_sha256"])
    if model == "cmerc":
        difficulty = receipt["difficulty"]
        if arm == "B":
            difficulty_path = train.difficulty_path(args.root, arm, seed, dataset)
            teacher, teacher_receipt = selection(args, arm, dataset, "m3net", seed)
            source = read_json(difficulty_path)
            if (sha256(difficulty_path) != difficulty["sha256"]
                    or difficulty["teacher_sha256"] != teacher_receipt["checkpoint_sha256"]
                    or source["m3net_checkpoint_sha256"] != teacher_receipt["checkpoint_sha256"]
                    or source["m3net_selection_sha256"] != sha256(teacher.parent / "selection.json")
                    or source["test_labels_read"] is not False or source["role"] != "train"):
                raise ValueError(f"CMERC difficulty changed or has the wrong Train teacher: {directory}")
        record["difficulty"] = difficulty
    return record


def lock_records(args, arm):
    return {run_key(arm, *run): selection_record(args, arm, *run) for run in roster(arm)}


def sidecar(path):
    return path.with_suffix(".sha256")


def write_seal(path, record, private=False):
    write_exclusive(path, record, private=private)
    digest = sha256(path)
    with sidecar(path).open("x", encoding="ascii") as out:
        out.write(digest + "\n")
    return digest


def create_barrier(args):
    lock = args.root / LOCK_NAME
    if any(path.exists() for path in (lock, sidecar(lock), args.root / LABEL_NAME)):
        raise FileExistsError("A selection barrier or Test targets already exist")
    hybrid = lock_records(args, "B")
    reference_records = lock_records(args, "A")
    if len(hybrid) != 20 or len(reference_records) != 10:
        raise ValueError("The final barrier needs the complete frozen selection roster")
    for dataset in train.DATASETS:
        if len({row["pretest_raw_known_keys_sha256"] for key, row in hybrid.items() if key.split("/")[1] == dataset}) != 1:
            raise ValueError(f"Validation replays use different known-label cohorts for {dataset}")
    digest = write_seal(lock, {
        **binding(args), "phase": "FINAL_TEST_ONLY", "test_labels_opened_at_lock": False,
        "checkpoints": hybrid, "historical_IEMOCAP_reference_checkpoints": reference_records,
    })
    print(f"Test barrier {digest}", flush=True)


def verify_barrier(args, *, all_members=False):
    path = args.root / LOCK_NAME
    if args.lock_sha256 != sha256(path) or args.lock_sha256 != sidecar(path).read_text().strip():
        raise ValueError("The expected external Test barrier SHA-256 is required")
    value = read_json(path)
    if (value.get("phase") != "FINAL_TEST_ONLY" or value.get("test_labels_opened_at_lock") is not False
            or any(value.get(key) != expected for key, expected in binding(args).items())
            or set(value["checkpoints"]) != {run_key("B", *run) for run in roster("B")}
            or set(value["historical_IEMOCAP_reference_checkpoints"]) != {run_key("A", *run) for run in roster("A")}):
        raise ValueError("The current experiment differs from the frozen Test barrier")
    if all_members and (value["checkpoints"] != lock_records(args, "B")
                        or value["historical_IEMOCAP_reference_checkpoints"] != lock_records(args, "A")):
        raise ValueError("A configuration, checkpoint, selection, or difficulty changed after locking")
    return value


def source_key(dialogue, utterance, source_index):
    dialogue = dialogue.item() if isinstance(dialogue, np.generic) else dialogue
    utterance = utterance.item() if isinstance(utterance, np.generic) else utterance
    return dialogue, utterance, int(source_index)


def ordered_keys(items):
    return [source_key(item["dialogue_id"], utterance, index) for item in items
            for utterance, index in zip(item["utterance_ids"], item["utterance_indices"], strict=True)]


def verify_targets(dataset, role, keys, raw, cache):
    dialogues, utterances, supervised = COUNTS[dataset][role]
    raw, cache = np.asarray(raw), np.asarray(cache)
    classes = len(metrics.CLASSES[dataset])
    if (len(keys) != utterances or len(set(keys)) != utterances or len({key[:2] for key in keys}) != utterances
            or len({key[0] for key in keys}) != dialogues or raw.shape != cache.shape or raw.shape != (utterances,)
            or raw.dtype.kind not in "iu" or cache.dtype.kind not in "iu"
            or not np.all((raw >= -1) & (raw < classes)) or not np.all((cache >= 0) & (cache < classes))):
        raise ValueError(f"{dataset}/{role} target or source-key coverage differs from Canonical")
    known = raw >= 0
    if known.sum() != supervised or not np.array_equal(raw[known], cache[known]):
        raise ValueError(f"{dataset}/{role} raw-known and cache label agreement differs")
    return raw, cache


def gather_test_labels(args):
    path = args.root / LABEL_NAME
    claim = path.with_suffix(".reading")
    with claim.open("x"):
        pass
    try:
        if path.exists() or sidecar(path).exists():
            raise FileExistsError("Existing private Test labels are retained")
        verify_barrier(args, all_members=True)
        by_dataset = {}

        def verified_callback():
            verify_barrier(args)
            return True

        for dataset in train.DATASETS:
            target = data.test_targets(dataset, args.official_feature_dir, aligned=args.aligned,
                                       verify_lock=verified_callback)
            keys = [source_key(*key) for key in target["utterance_keys"]]
            raw, cache = verify_targets(dataset, "test", keys, target["masked"], target["cache"])
            if not target["annotation_sha256"]:
                raise ValueError("The Test annotation provenance is missing")
            by_dataset[dataset] = {
                "keys_sha256": keys_sha256(keys), "masked": raw.tolist(), "cache": cache.tolist(),
                "annotation_sha256": target["annotation_sha256"],
                "official_target_archive_sha256": target["official_target_archive_sha256"],
            }
        digest = write_seal(path, {
            **binding(args), "phase": "FINAL_TEST_ONLY", "lock_sha256": args.lock_sha256, "datasets": by_dataset,
        }, private=True)
        print(f"Private Test targets sealed {digest}", flush=True)
    finally:
        claim.unlink()


def sealed_targets(args):
    path = args.root / LABEL_NAME
    actual = sha256(path)
    if actual != sidecar(path).read_text().strip() or path.stat().st_mode & 0o077:
        raise ValueError("The private target seal permissions or hash differ")
    value = read_json(path)
    if (value.get("phase") != "FINAL_TEST_ONLY" or value.get("lock_sha256") != args.lock_sha256
            or any(value.get(key) != expected for key, expected in binding(args).items())):
        raise ValueError("Private targets do not belong to this selection barrier")
    return value["datasets"][args.dataset], actual


def evaluation_inputs(args, role, target):
    items = data.prepare(role, args.arm, args.dataset, aligned=args.aligned, validation_common=False)
    keys = ordered_keys(items)
    if role == "test":
        if (target is None or keys_sha256(keys) != target["keys_sha256"]
                or any("labels" in item or item["label_mask"].any() for item in items)):
            raise ValueError("Test input traversal or label isolation differs from the sealed targets")
        raw, cache = target["masked"], target["cache"]
    else:
        common = data.prepare(role, args.arm, args.dataset, aligned=args.aligned, validation_common=True)
        if keys != ordered_keys(common):
            raise ValueError("Validation label cohorts have inconsistent source keys")
        cache = torch.cat([item["labels"] for item in items]).numpy()
        label_mask = torch.cat([item["label_mask"] for item in common]).numpy()
        raw = np.where(label_mask, cache, -1)
        common_targets = torch.cat([item["labels"] for item in common]).numpy()
        if not np.array_equal(common_targets[label_mask], cache[label_mask]):
            raise ValueError("Validation labels differ between shared and cache policies")
    raw, cache = verify_targets(args.dataset, role, keys, raw, cache)
    return items, keys, raw, cache


@torch.no_grad()
def probabilities(items, adapter, model, config, location, expected_keys):
    full, removed = [], {name: [] for name in VIEW_NAMES.values()}
    keys = []
    for batch in train.official_batches(items, range(len(items)), config, location):
        real = batch["umask"].bool()
        result = check_logits(adapter.forward_batch(model, batch), batch, config["classes"])
        full.append(torch.log_softmax(result[real], dim=-1).cpu())
        views = adapter.paper_views(model, batch)
        for name, title in VIEW_NAMES.items():
            values = check_logits({"logits": views[name]}, batch, config["classes"])
            removed[title].append(torch.log_softmax(values[real], dim=-1).cpu())
        for dialogue, utterances, indices in zip(batch["dialogue_ids"], batch["utterance_ids"], batch["utterance_indices"], strict=True):
            keys.extend(source_key(dialogue, u, i) for u, i in zip(utterances, indices, strict=True))
    if keys != expected_keys:
        raise ValueError("Evaluation batch identities do not follow the registered source utterance order")
    return torch.cat(full).numpy(), {name: torch.cat(parts).numpy() for name, parts in removed.items()}


def score(args, *, adapter, model, config, location, checkpoint, receipt, folder, role, target, target_sha):
    items, keys, raw, cache = evaluation_inputs(args, role, target)
    logs, removed = probabilities(items, adapter, model, config, location, keys)
    probs = np.exp(logs.astype(np.float64))
    metric_args = {
        "dataset": args.dataset, "log_probabilities": logs, "removed_log_probabilities": removed,
    }
    known = raw >= 0
    common_metric = metrics.evaluate(raw, probs, **metric_args)
    cache_metric = metrics.evaluate(cache, probs, **metric_args)
    observed = common_metric["classification"]["weighted_f1"]
    expected = receipt["selected_validation_weighted_f1"] * 100 if role == "validation" else None
    if args.arm == "B" and expected is not None and not isclose(observed, expected, rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"Replayed shared Validation score {observed} differs from selected {expected}")

    names = metrics.CLASSES[args.dataset]
    destination = folder / f"{role}_predictions.csv"
    with destination.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["dataset", "split", "dialogue_id", "utterance_id", "source_utterance_index", "raw_known",
                         "predicted_class", *[f"p_{name}" for name in names]])
        for key, present, prob in zip(keys, known, probs, strict=True):
            writer.writerow([args.dataset, role, *key, int(present), names[prob.argmax()],
                             *[format(float(value), ".9g") for value in prob]])
    archive = folder / f"{role}_evaluation.npz"
    columns = {"label_mask": known, "log_probabilities": logs,
               **{f"logp_{name}": values for name, values in removed.items()}}
    if role == "validation":
        columns.update(labels=raw, official_cache_labels=cache)
    np.savez_compressed(archive, **columns)
    payload = {
        **binding(args), "dataset": args.dataset, "arm": args.arm, "model": args.model, "seed": args.seed,
        "role": role, "rows": len(keys), "dialogue_count": len(items),
        "canonical_utterance_keys_sha256": keys_sha256(keys),
        "official_cache_keys_sha256": keys_sha256(keys),
        "raw_known_keys_sha256": keys_sha256([key for key, include in zip(keys, known) if include]),
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "selection_sha256": sha256(checkpoint.parent / "selection.json"), "selected_epoch": receipt["selected_epoch"],
        "prediction_sha256": sha256(destination), "evaluation_npz_sha256": sha256(archive),
        "evaluation_device": {"host_gpu": args.host_gpu, "uuid": args.gpu_uuid, "torch": str(torch.__version__)},
        "final_lock_sha256": args.lock_sha256 if args.mode == "evaluate" else None,
        "label_seal_sha256": target_sha if role == "test" else None,
        "validation_selection_replay_delta_pp": observed - expected if expected is not None else None,
        "raw_known": common_metric, "official_cache": cache_metric,
    }
    write_exclusive(folder / f"{role}_metrics.json", payload)
    print(args.arm, args.dataset, args.model, args.seed, role, observed, flush=True)


def run_metrics(args):
    target = target_sha = None
    if args.mode == "evaluate":
        lock = verify_barrier(args)
        key = run_key(args.arm, args.dataset, args.model, args.seed)
        compartment = "checkpoints" if args.arm == "B" else "historical_IEMOCAP_reference_checkpoints"
        if selection_record(args, args.arm, args.dataset, args.model, args.seed) != lock[compartment].get(key):
            raise ValueError(f"Requested selection changed after the Test barrier: {key}")
        target, target_sha = sealed_targets(args)
    checkpoint, receipt = selection(args, args.arm, args.dataset, args.model, args.seed)
    location, _ = train.device(args.host_gpu, args.gpu_uuid)
    seed_everything(args.seed)
    if args.arm == "A":
        config = reference.configuration("official_cache", args.model, args.seed)
        adapter = reference.adapter_for("official_cache", args.model)
    else:
        config = train.configuration(args.arm, args.model, args.seed, args.dataset)
        adapter = train.adapter_for(args.arm, args.model)
    model = load_selected(adapter.build_model(args.dataset, config).to(location), checkpoint, receipt)
    stage = "pretest" if args.mode == "pretest" else "evaluation"
    folder = args.root / stage / args.arm / run_tag(args.dataset, args.model, args.seed)
    if folder.exists():
        raise FileExistsError(f"Prior evidence is retained: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="hybrid_evaluate_", dir=folder.parent) as scratch:
        temporary = Path(scratch) / "metrics"
        temporary.mkdir()
        roles = ("validation",) if args.mode == "pretest" else ("validation", "test")
        for role in roles:
            score(args, adapter=adapter, model=model, config=config, location=location, checkpoint=checkpoint,
                  receipt=receipt, folder=temporary, role=role, target=target, target_sha=target_sha)
        temporary.rename(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pretest", "barrier", "labels", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--official-feature-dir", type=Path, default=REPO / "data")
    parser.add_argument("--historical-iemocap-root", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--arm", choices=("A", "B"), default="B")
    parser.add_argument("--dataset", choices=train.DATASETS)
    parser.add_argument("--model", choices=train.MODELS)
    parser.add_argument("--seed", type=int, choices=train.SEEDS)
    parser.add_argument("--host-gpu", type=int)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--lock-sha256")
    args = parser.parse_args()
    args.aligned = args.aligned or args.root / "aligned"
    if args.mode in ("labels", "evaluate") and not args.lock_sha256:
        parser.error("Supply the SHA-256 from the globally verified 20-checkpoint Test barrier")
    if args.mode in ("pretest", "evaluate"):
        if any(value is None for value in (args.dataset, args.model, args.seed, args.host_gpu, args.gpu_uuid)):
            parser.error("Scoring requires a dataset, model, seed and assigned Titan XP index/UUID")
        if args.arm == "A" and args.dataset != "IEMOCAP":
            parser.error("Matching A replay weights are available for IEMOCAP")
    operations = {"barrier": create_barrier, "labels": gather_test_labels,
                  "pretest": run_metrics, "evaluate": run_metrics}
    operations[args.mode](args)


if __name__ == "__main__":
    main()
