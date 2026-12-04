"""Run the paired A/B/C/D comparison using matched audio and visual availability."""
import argparse
from contextlib import contextmanager
import csv
from functools import partial
from itertools import product
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from downstream_v2 import cmerc_adapter, m3net_adapter, metrics
from downstream_v2.cmerc_graph import graph_forward
from downstream_v2.evaluate import load_selected
from downstream_v2.run import seed_everything
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, read_json, sha256
from hybrid_feature_reproduction import adapters as hybrid_adapters, data as hybrid_data, evaluate as hybrid_eval, train
from iemocap_denseface_reproduction.evaluate import keys_sha256, write_exclusive
from official_iemocap_reproduction import adapters as official_adapters
from scripts.evaluate_checkpoint import classification_metrics

from . import downstream_data as data

DATASETS = data.DATASETS
ARMS = tuple(data.ARMS)
MODELS, SEEDS = train.MODELS, train.SEEDS
LOCK_NAME, LABEL_NAME = hybrid_eval.LOCK_NAME, hybrid_eval.LABEL_NAME
TRAIN_PHASES = ("smoke", "train", "difficulty")
_BASE_CONFIGURATION = train.configuration
_BASE_SOURCE_HASHES = train.source_hashes


class MatchedAvailabilityAdapter(hybrid_adapters.OfficialCacheAdapter):
    """Retain released text processing and gate modality projections and edges."""

    def forward_batch(self, model, batch):
        real, lengths, speakers, valid, layers = m3net_adapter._inputs(model, batch)
        if not torch.equal(valid["text"], real):
            raise ValueError("All real rows require the identical frozen text features")
        time, size, width = layers[0].shape
        norms = (model.normBNa, model.normBNb, model.normBNc, model.normBNd)
        normalized = [norm(raw.transpose(0, 1).reshape(-1, width)).reshape(size, time, width).transpose(0, 1)
                      for raw, norm in zip(layers, norms)]
        text = (normalized[0] + normalized[1] + normalized[2] + normalized[3]) / 4
        if model.dataset == "IEMOCAP":
            text = model.linear_l(text)
        text = model.gru_l(text)[0].transpose(0, 1)[real]
        audio = m3net_adapter._selected_transform(batch["audio"].transpose(0, 1), valid["audio"], model.linear_a)[real]
        visual = m3net_adapter._selected_transform(batch["visual"].transpose(0, 1), valid["visual"], model.linear_v)[real]
        observed = {name: mask[real] for name, mask in valid.items()}
        hidden = graph_forward(model.graph_model, audio, visual, text, observed, lengths, speakers,
                               context=batch.get("context"))
        scores = model.smax_fc(F.relu(model.dropout_(hidden)))
        logits = scores.new_zeros((*real.shape, scores.shape[-1]))
        logits[real] = scores
        return {"logits": logits, "hidden": hidden}

    @torch.no_grad()
    def paper_views(self, model, batch):
        previous_mode = model.training
        model.eval()
        try:
            layers = tuple(official_adapters._official_means(raw) for raw in batch["text_layers"])
            changed = {"text": dict(batch, text_layers=layers, text=torch.stack(layers, dim=-2))}
            for mode in data.MODALITIES:
                changed[mode] = dict(batch, **{mode: cmerc_adapter._mean_view(batch[mode], batch["modality_valid"][mode])})
            changed["intra"] = dict(batch, context="intra")
            changed["inter"] = dict(batch, context="inter")
            return {name: self.forward_batch(model, view)["logits"] for name, view in changed.items()}
        finally:
            model.train(previous_mode)


def configuration(arm, model, seed, dataset):
    return {**_BASE_CONFIGURATION(arm, model, seed, dataset), "forward_behavior": "released_text_matched_availability",
            "availability_rule": data.MATCHING_RULE, "arm_variant": data.ARMS[arm]}


def adapter_for(arm, model):
    if arm not in ARMS or model not in MODELS:
        raise ValueError("Unknown AV factorial arm or model")
    return MatchedAvailabilityAdapter(model, compatibility=False)


def source_hashes():
    local = (Path(__file__), Path(data.__file__))
    return {**_BASE_SOURCE_HASHES(), **{path.relative_to(REPO).as_posix(): sha256(path) for path in local}}


def load(role, arm, aligned, dataset, selection=False):
    if role not in data.SELECTION_ROLES:
        raise ValueError("The trainer exposes only Train and Validation")
    return data.prepare(role, arm, dataset, aligned=aligned, validation_common=selection)


def alignment_sha(aligned, dataset=None):
    joint, manifest = data.read_manifest(aligned)
    return joint if dataset is None else data.dataset_digest(manifest, dataset)


@contextmanager
def inherited_trainer(dataset=None):
    """Bind the unchanged f880336 training/checkpoint loop to the four feature arms."""
    bindings = {"ARMS": ARMS, "configuration": configuration, "adapter_for": adapter_for,
                "source_hashes": source_hashes, "load": load,
                "alignment_sha": partial(alignment_sha, dataset=dataset)}
    original = {key: getattr(train, key) for key in bindings}
    try:
        for key, value in bindings.items():
            setattr(train, key, value)
        yield
    finally:
        for key, value in original.items():
            setattr(train, key, value)


def key_for(arm, dataset, model, seed):
    return hybrid_eval.run_key(arm, dataset, model, seed)


def roster():
    return product(ARMS, DATASETS, MODELS, SEEDS)


def binding(args, dataset=None):
    return {"canonical_sha256": CANONICAL_SHA, "alignment_sha256": alignment_sha(args.aligned, dataset),
            "training_source_sha256": keys_sha256(sorted(source_hashes().items()))}


def selected(args, arm, dataset, model, seed):
    # A joint Test barrier must verify the same dataset fingerprint used during fit.
    with inherited_trainer(dataset):
        return train.selection(args.root, arm, model, seed, args.aligned, dataset)


def run_dir(args, phase, arm, dataset, model, seed):
    return args.root / phase / arm / hybrid_eval.run_tag(dataset, model, seed)


def checkpoint_record(args, arm, dataset, model, seed):
    checkpoint, receipt = selected(args, arm, dataset, model, seed)
    folder = run_dir(args, "pretest", arm, dataset, model, seed)
    pretest = read_json(folder / "validation_metrics.json")
    if ((pretest["arm"], pretest["dataset"], pretest["model"], pretest["seed"], pretest["role"])
            != (arm, dataset, model, seed, "validation")
            or pretest["lock_sha256"] is not None or pretest["target_sha256"] is not None
            or any(pretest.get(key) != value for key, value in binding(args, dataset).items())
            or pretest["checkpoint_sha256"] != receipt["checkpoint_sha256"]
            or pretest["predictions_sha256"] != sha256(folder / "validation_predictions.npz")
            or not isclose(pretest["all_known"]["classification"]["weighted_f1"] / 100,
                           receipt["selected_validation_weighted_f1"], abs_tol=1e-8, rel_tol=0)):
        raise ValueError(f"Validation replay mismatch: {arm}/{dataset}/{model}/{seed}")
    return {"checkpoint_sha256": receipt["checkpoint_sha256"],
            "selection_sha256": sha256(checkpoint.parent / "selection.json"),
            "last_checkpoint_sha256": receipt["last_checkpoint_sha256"],
            "epochs_sha256": receipt["epochs_sha256"], "selected_epoch": receipt["selected_epoch"],
            "effective_config_sha256": receipt["effective_config_sha256"], "difficulty": receipt["difficulty"],
            "validation_receipt_sha256": sha256(folder / "validation_metrics.json"),
            "validation_predictions_sha256": pretest["predictions_sha256"],
            "validation_keys_sha256": pretest["keys_sha256"],
            "validation_known_keys_sha256": pretest["known_keys_sha256"],
            "validation_common_visual_keys_sha256": pretest["common_visual_keys_sha256"]}


def roster_records(args):
    return {key_for(*run): checkpoint_record(args, *run) for run in roster()}


def create_barrier(args):
    path = args.root / LOCK_NAME
    if any(candidate.exists() for candidate in (path, path.with_suffix(".sha256"), args.root / LABEL_NAME)):
        raise FileExistsError("An existing final selection seal is retained")
    _, manifest = data.read_manifest(args.aligned)
    if manifest["purpose"] != "formal":
        raise ValueError("Validation-only candidate runs cannot enter Test")
    records = roster_records(args)
    for dataset in DATASETS:
        varied = [row for k, row in records.items() if k.split("/")[1] == dataset]
        for key in ("validation_keys_sha256", "validation_known_keys_sha256", "validation_common_visual_keys_sha256"):
            if len({row[key] for row in varied}) != 1:
                raise ValueError(f"{dataset}: scoring cohorts differ across experimental arms")
    test_features = data.lock_test_features(manifest)
    digest = hybrid_eval.write_seal(path, {**binding(args), "phase": "FINAL_TEST_ONLY",
                                          "checkpoints": records, "test_features": test_features,
                                          "test_labels_opened_at_lock": False})
    print("Test barrier", digest, flush=True)


def verify_barrier(args, *, check_all=False):
    path = args.root / LOCK_NAME
    if args.lock_sha256 != sha256(path) or args.lock_sha256 != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Test requires the previously recorded global selection digest")
    lock = read_json(path)
    if (lock["phase"] != "FINAL_TEST_ONLY" or lock["test_labels_opened_at_lock"] is not False
            or set(lock["checkpoints"]) != {key_for(*run) for run in roster()}
            or any(lock.get(key) != value for key, value in binding(args).items())):
        raise ValueError("The selection seal does not match this 80-checkpoint experiment")
    if check_all:
        _, manifest = data.read_manifest(args.aligned)
        if roster_records(args) != lock["checkpoints"] or data.lock_test_features(manifest) != lock["test_features"]:
            raise ValueError("Frozen checkpoint or held-out feature lineage changed")
    return lock


def collect_labels(args):
    path = args.root / LABEL_NAME
    if path.exists() or path.with_suffix(".sha256").exists():
        raise FileExistsError("Existing private Test labels are retained")
    verify_barrier(args, check_all=True)
    _, manifest = data.read_manifest(args.aligned)

    def gate():
        verify_barrier(args)
        return True

    output = {}
    for dataset in DATASETS:
        target = hybrid_data.test_targets(dataset, args.official_feature_dir, aligned=data.reference_folder(manifest),
                                          verify_lock=gate)
        keys = [hybrid_eval.source_key(*key) for key in target["utterance_keys"]]
        raw, cache = hybrid_eval.verify_targets(dataset, "test", keys, target["masked"], target["cache"])
        output[dataset] = {"keys_sha256": keys_sha256(keys), "raw": raw.tolist(), "cache": cache.tolist(),
                           "annotation_sha256": target["annotation_sha256"],
                           "official_target_archive_sha256": target["official_target_archive_sha256"]}
    digest = hybrid_eval.write_seal(path, {**binding(args), "lock_sha256": args.lock_sha256,
                                          "datasets": output, "phase": "FINAL_TEST_ONLY"}, private=True)
    print("Private Test target digest", digest, flush=True)


def targets(args, items, keys, role):
    if role == "validation":
        cache = torch.cat([item["labels"] for item in items]).numpy()
        known_items = load(role, args.arm, args.aligned, args.dataset, selection=True)
        if hybrid_eval.ordered_keys(known_items) != keys:
            raise ValueError("Validation caches disagree about utterance order")
        raw = torch.cat([item["labels"] for item in known_items]).numpy()
        return (*hybrid_eval.verify_targets(args.dataset, role, keys, raw, cache), None)

    path = args.root / LABEL_NAME
    digest = sha256(path)
    if digest != path.with_suffix(".sha256").read_text().strip() or path.stat().st_mode & 0o077:
        raise ValueError("Private label seal digest or permissions differ")
    record = read_json(path)
    subset = record["datasets"][args.dataset]
    if (record["phase"] != "FINAL_TEST_ONLY" or record["lock_sha256"] != args.lock_sha256
            or any(record.get(key) != value for key, value in binding(args).items())
            or subset["keys_sha256"] != keys_sha256(keys)
            or any("labels" in item or item["label_mask"].any() for item in items)):
        raise ValueError("Held-out targets or sealed utterance order differ")
    return (*hybrid_eval.verify_targets(args.dataset, role, keys, subset["raw"], subset["cache"]), digest)


def evaluate(args):
    final = args.command == "evaluate"
    role = "test" if final else "validation"
    lock = verify_barrier(args) if final else None
    arm, dataset, model, seed = args.arm, args.dataset, args.model, args.seed
    checkpoint, receipt = selected(args, arm, dataset, model, seed)
    if final and checkpoint_record(args, arm, dataset, model, seed) != lock["checkpoints"][key_for(arm, dataset, model, seed)]:
        raise ValueError("This selection changed after freezing Test")
    folder = run_dir(args, "evaluation" if final else "pretest", arm, dataset, model, seed)
    if folder.exists():
        raise FileExistsError(folder)
    items = data.prepare(role, arm, dataset, aligned=args.aligned, test_binding=lock["test_features"] if final else None)
    keys = hybrid_eval.ordered_keys(items)
    raw, cache, target_sha = targets(args, items, keys, role)
    location, gpu = train.device(args.host_gpu, args.gpu_uuid)
    seed_everything(seed)
    config = configuration(arm, model, seed, dataset)
    adapter = adapter_for(arm, model)
    network = load_selected(adapter.build_model(dataset, config).to(location), checkpoint, receipt)
    logs, removed = hybrid_eval.probabilities(items, adapter, network, config, location, keys)
    prob = np.exp(logs.astype(np.float64))
    availability = {m: torch.cat([item["valid"][m] for item in items]).numpy() for m in data.MODALITIES}
    for mode, observed in availability.items():
        # CEL must not attribute an indirect contextual change to a missing modality.
        removed[mode][~observed] = logs[~observed]
    known = raw >= 0
    common_visual = known & availability["visual"]
    values = {}
    for cohort, labels, kept in (("all_known", raw, known), ("official_cache", cache, np.ones(len(keys), dtype=bool)),
                                 ("common_visual_known", raw, common_visual)):
        values[cohort] = (metrics.evaluate(labels, prob, dataset=dataset, label_mask=kept, log_probabilities=logs,
                                           removed_log_probabilities=removed) if kept.any() else None)
    w_f1 = values["all_known"]["classification"]["weighted_f1"]
    if not final and not isclose(w_f1 / 100, receipt["selected_validation_weighted_f1"], abs_tol=1e-8, rel_tol=0):
        raise ValueError("Replayed Validation Weighted-F1 differs from the selected checkpoint")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as scratch:
        output = Path(scratch) / "finished"
        output.mkdir()
        predictions_path = output / f"{role}_predictions.npz"
        fields = dict(zip(hybrid_data.TEXT_KEYS, (np.array(seq) for seq in zip(*keys))))
        np.savez_compressed(predictions_path, **fields, known=known, common_visual_known=common_visual,
                            log_probabilities=logs, **{f"logp_{name}": value for name, value in removed.items()})
        write_exclusive(output / f"{role}_metrics.json", {
            **binding(args, None if final else dataset), "arm": arm, "dataset": dataset, "model": model,
            "seed": seed, "role": role,
            "rows": len(keys), "dialogues": len(items), "gpu": gpu,
            "checkpoint_sha256": receipt["checkpoint_sha256"], "selected_epoch": receipt["selected_epoch"],
            "keys_sha256": keys_sha256(keys), "known_keys_sha256": keys_sha256([k for k, ok in zip(keys, known) if ok]),
            "common_visual_keys_sha256": keys_sha256([k for k, ok in zip(keys, common_visual) if ok]),
            "predictions_sha256": sha256(predictions_path), "target_sha256": target_sha,
            "lock_sha256": args.lock_sha256 if final else None, **values})
        output.rename(folder)
    print(arm, dataset, model, seed, role, f"{w_f1:.3f}", flush=True)


def validation_csv(args):
    if not args.output:
        raise ValueError("Supply an output CSV path")
    fields = ("dataset", "arm", "model", "seed", "chosen_epoch", "cohort", "rows",
              "accuracy", "weighted_f1", "macro_f1", "checkpoint_sha256")
    rows = []
    for arm, dataset, model, seed in roster():
        folder = run_dir(args, "pretest", arm, dataset, model, seed)
        path = folder / "validation_metrics.json"
        if not path.exists():
            continue
        proof = read_json(path)
        if any(proof.get(k) != v for k, v in binding(args, dataset).items()) or proof["role"] != "validation":
            raise ValueError("Unregistered metric data")
        for cohort in ("all_known", "official_cache", "common_visual_known"):
            report = proof[cohort]
            if report is None:
                continue
            score = report["classification"]
            rows.append({"dataset": dataset, "arm": arm, "model": model, "seed": seed,
                         "chosen_epoch": proof["selected_epoch"], "cohort": cohort, "rows": score["labeled_rows"],
                         **{key: score[key] for key in ("accuracy", "weighted_f1", "macro_f1")},
                         "checkpoint_sha256": proof["checkpoint_sha256"]})
    if not rows:
        raise ValueError("No completed Validation predictions")
    with Path(args.output).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), args.output, flush=True)


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in TRAIN_PHASES:
        scope = argparse.ArgumentParser(add_help=False)
        scope.add_argument("--dataset", choices=DATASETS)
        training_arguments, _ = scope.parse_known_args(sys.argv[2:])
        with inherited_trainer(training_arguments.dataset):
            train.main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "barrier", "labels", "pretest", "evaluate", "validation-csv"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--aligned", type=Path, required=True)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--reference", type=Path, default=data.REFERENCE)
    parser.add_argument("--purpose", choices=("candidate", "bridge", "formal"), default="formal")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--host-gpu", type=int)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--lock-sha256")
    parser.add_argument("--official-feature-dir", type=Path, default=REPO / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.recipe is None:
            parser.error("Supply the preselected extractor shard recipe")
        print("Train/Validation input digest", data.prepare_manifest(args.recipe, args.reference, args.aligned, args.purpose), flush=True)
        return
    if args.root is None:
        parser.error("Supply an isolated output root")
    if args.command in ("labels", "evaluate") and not args.lock_sha256:
        parser.error("Supply the global checkpoint lock digest")
    if args.command in ("pretest", "evaluate") and any(getattr(args, name) is None for name in
            ("arm", "dataset", "model", "seed", "host_gpu", "gpu_uuid")):
        parser.error("A run requires arm, dataset, model, seed and Titan XP binding")
    operation = {"barrier": create_barrier, "labels": collect_labels, "pretest": evaluate,
                 "evaluate": evaluate, "validation-csv": validation_csv}[args.command]
    with inherited_trainer():
        operation(args)


if __name__ == "__main__":
    main()
