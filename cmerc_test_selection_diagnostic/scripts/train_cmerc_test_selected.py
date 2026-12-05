"""Run CMERC on the archived Train recipe and select on Test for diagnosis."""

import argparse
import fcntl
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from audio_visual_reconstruction import downstream as av, downstream_data as data
from extractor_reconstruction_v2.full_generation.store import read_json, sha256, write_json
from hybrid_feature_reproduction import train as historical
from iemocap_denseface_reproduction.evaluate import keys_sha256
from downstream_v2 import run

from .evaluate_epoch import evaluate_epoch, prepare_test, select_best


DIR = Path(__file__).resolve().parents[1]
ASSETS = DIR / "manifests/SOURCE_ASSETS.json"
LOCAL = DIR / "local"
CRITERION = "test_weighted_f1_full_precision_earliest_on_tie"
CODE = (Path(__file__), Path(__file__).with_name("evaluate_epoch.py"))


def record(path):
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def enrolled(group_key, seed, expected_assets):
    if sha256(ASSETS) != expected_assets:
        raise ValueError("Required source asset manifest differs from the launch plan")
    manifest = read_json(ASSETS)
    group = manifest["datasets"][group_key]
    entry = group["seeds"][str(seed)]
    if group["arm"] != "D" or group["epochs"] != {"IEMOCAP": 80, "MELD": 40}[group["dataset"]]:
        raise ValueError("Unexpected archived CMERC training budget or feature arm")
    if entry["cmerc"]["epoch_archive"]["full_epoch_archive_available"]:
        raise ValueError("Complete historical per-Epoch weights exist and should be evaluated instead of rerunning")
    args = argparse.Namespace(root=Path(group["root"]), aligned=Path(group["aligned"]))
    for name in ("m3net", "cmerc"):
        registered = entry[name]
        actual = av.checkpoint_record(args, group["arm"], group["dataset"], name, seed)
        if any(registered[field] != value for field, value in actual.items()):
            raise ValueError(f"A historical checkpoint, config or selection changed: {group_key}/{seed}/{name}")
        data.matches(registered["test_metrics"])
        data.matches(registered["test_predictions"])
    data.matches(entry["difficulty"])
    return group, entry, args


def train_epoch(model, teacher, optimizer, adapter, items, order, config, location):
    # Identical train mode, batches, objective, update sequence and loss accumulation to historical.fit.
    teacher.load_state_dict(model.state_dict(), strict=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    sums, count, utterances, supervised = {}, 0, 0, 0
    for batch in historical.official_batches(items, order, config, location):
        if batch["split"] != "train":
            raise ValueError("Only Canonical Train can contribute gradients")
        optimizer.zero_grad(set_to_none=True)
        prediction = adapter.forward_batch(model, batch)
        run.check_logits(prediction, batch, config["classes"])
        terms = run.step_loss(adapter, model, batch, prediction, config, teacher)
        if not torch.isfinite(terms["loss"]):
            raise ValueError("Non-finite archived CMERC objective")
        terms["loss"].backward()
        optimizer.step()
        for name, value in terms.items():
            sums[name] = sums.get(name, 0.0) + float(value.detach())
        count += 1
        utterances += int(batch["umask"].sum())
        supervised += int(batch["label_mask"].sum())
        del terms, prediction
    return {"train": {name: value / count for name, value in sums.items()}, "train_batches": count,
            "train_dialogues": len(order), "train_utterances": utterances, "train_supervised": supervised}


def save_predictions(out, epoch, keys, labels, logs):
    target = out / "predictions" / f"epoch_{epoch:03d}.npz"
    scratch = target.with_suffix(".part")
    cols = dict(zip(("dialogue_id", "utterance_id", "source_utterance_index"), map(np.array, zip(*keys)), strict=True))
    with scratch.open("wb") as file:
        np.savez_compressed(file, **cols, known=labels >= 0, log_probabilities=logs)
    scratch.replace(target)
    return sha256(target)


def immutable_effective(group, entry, seed, gpu, assets_sha, config):
    teacher = entry["m3net"]
    cmerc = entry["cmerc"]
    return {"name": "CMERC_TEST_SELECTED_DIAGNOSTIC", "config": config, "source_asset_manifest_sha256": assets_sha,
            "historical_effective_config_sha256": cmerc["effective_config_sha256"],
            "historical_cmerc_sha256": cmerc["checkpoint_sha256"], "m3net_checkpoint_sha256": teacher["checkpoint_sha256"],
            "m3net_original_validation_selected_epoch": teacher["selected_epoch"], "seed": seed, "group": group["dataset"],
            "difficulty": cmerc["difficulty"], "criteria": CRITERION, "gradient_split": "train", "selection_split": "test",
            "validation_runs": 0, "m3net_trainings": 0, "m3net_test_evaluations": 0,
            "torch": str(torch.__version__), "gpu": gpu, "host": platform.node(),
            "source_digests": {source.name: sha256(source) for source in CODE}}


def restore(out, model, optimizer, effective):
    raw = torch.load(out / "checkpoint_last.pt", map_location="cpu")
    ignore = ("gpu",)
    old = raw["effective"]
    if (read_json(out / "effective.json") != old
            or any(old[k] != x for k, x in effective.items() if k not in ignore)):
        raise ValueError("Resume cannot change the experiment provenance, protocol or software")
    history = raw["history"]
    picked = select_best(history)
    if raw["epoch"] != len(history) or raw["selected_epoch"] != picked["epoch"]:
        raise ValueError("Last checkpoint has inconsistent epoch history or Test selection")
    if sha256(historical.candidate_checkpoint(out, picked["epoch"])) != raw["best_checkpoint_sha256"]:
        raise ValueError("The saved best epoch differs from the authenticated restart snapshot")
    for row in history:
        artifact = out / "predictions" / f"epoch_{row['epoch']:03d}.npz"
        if sha256(artifact) != row["predictions_sha256"]:
            raise ValueError(f"Replayed local prediction archive changed: {artifact}")
    model.load_state_dict(raw["model"], strict=True)
    optimizer.load_state_dict(raw["optimizer"])
    historical.restore_best_link(out, raw)
    historical.restore_epoch_log(out, history)
    historical.set_rng_state(raw["rng"])
    return history


def run_group(args):
    group, entry, origin = enrolled(args.group, args.seed, args.asset_sha256)
    dataset, arm = group["dataset"], group["arm"]
    with av.inherited_trainer(dataset):
        config = av.configuration(arm, "cmerc", args.seed, dataset)
        cmerc_path = Path(entry["cmerc"]["checkpoint"])
        if sha256(cmerc_path.parent / "effective.json") != entry["cmerc"]["effective_config_sha256"]:
            raise ValueError("Archived CMERC effective configuration failed integrity")
        old_effective = read_json(cmerc_path.parent / "effective.json")
        if any(old_effective[name] != setting for name, setting in config.items()) or config["epochs"] != group["epochs"]:
            raise ValueError("Training configuration drifts from the signed original")
        source_train = av.load("train", arm, origin.aligned, dataset)
        rank, lineage = historical.verified_difficulty(origin.root, arm, args.seed, origin.aligned, dataset, source_train)
    if (len(source_train) != group["train_dialogues"] or any(item["split"] != "train" for item in source_train)
            or lineage != entry["cmerc"]["difficulty"] or lineage["sha256"] != entry["difficulty"]["sha256"]):
        raise ValueError("Train Difficulty no longer matches the verified M³Net or Canonical Train")
    previous_epochs = cmerc_path.parent / "epochs.jsonl"
    if sha256(previous_epochs) != entry["cmerc"]["epochs_sha256"]:
        raise ValueError("Historical training trajectory receipt changed")
    reference_rows = [json.loads(line) for line in previous_epochs.read_text().splitlines()]
    if [row["epoch"] for row in reference_rows] != list(range(1, group["epochs"] + 1)):
        raise ValueError("Historical CMERC training record is incomplete")
    test_data = prepare_test(group)
    _, keys, labels = test_data
    known_keys = [k for k, keep in zip(keys, labels >= 0, strict=True) if keep]
    if (keys_sha256(keys) != group["test_keys_sha256"] or len(keys) != group["test_utterances"]
            or len(known_keys) != group["test_known_utterances"] or keys_sha256(known_keys) != group["known_keys_sha256"]):
        raise ValueError("Test denominator or row identity changed from the archived evaluation")

    location, gpu = historical.device(args.host_gpu, args.gpu_uuid)
    run.seed_everything(args.seed)
    adapter = av.adapter_for(arm, "cmerc")
    model = adapter.build_model(dataset, config).to(location)
    optimizer = historical.optimizer_for(model, config)
    # The CMERC training teacher snapshots its own student each Epoch exactly as in historical.fit.
    # The separate M³Net model supplies only the already signed Difficulty.
    teacher = adapter.build_model(dataset, config).to(location).eval().requires_grad_(False)
    effective = immutable_effective(group, entry, args.seed, gpu, args.asset_sha256, config)
    out = LOCAL / "runs" / args.group / str(args.seed)
    if args.resume:
        if (out / "selection.json").exists():
            raise FileExistsError("The completed diagnostic selection is immutable")
        history = restore(out, model, optimizer, effective)
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "predictions").mkdir()
        write_json(out / "effective.json", effective)
        history = []

    picked = select_best(history) if history else None
    for epoch in range(len(history) + 1, group["epochs"] + 1):
        start = time.monotonic()
        run.seed_everything(args.seed)
        order, ratio = historical.order_for_training(source_train, config, rank, epoch)
        trained = train_epoch(model, teacher, optimizer, adapter, source_train, order, config, location)
        match = ("train_batches", "train_dialogues", "train_utterances", "train_supervised")
        if (any(trained[field] != reference_rows[epoch-1][field] for field in match)
                or ratio != reference_rows[epoch-1]["course_ratio"]):
            raise ValueError(f"CMERC batch or curriculum shape differs from the archived Epoch {epoch}")
        run.seed_everything(args.seed)
        tested, logs = evaluate_epoch(adapter, model, config, location, test_data)
        if tested["rows"] != group["test_known_utterances"]:
            raise ValueError("The Test scoring denominator changed")
        improves = picked is None or tested["weighted_f1"] > picked["test"]["weighted_f1"]
        row = {"epoch": epoch, **trained, "course_ratio": ratio, "test": tested,
               "chosen_epoch": epoch if improves else picked["epoch"],
               "predictions_sha256": save_predictions(out, epoch, keys, labels, logs),
               "ordered_train_dialogues_sha256": keys_sha256([(source_train[i]["dialogue_id"],) for i in order]),
               "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
               "epoch_seconds": time.monotonic() - start}
        if improves:
            picked = row
            best = historical.candidate_checkpoint(out, epoch)
            run.tensor_save(best, {"model": model.state_dict(), "epoch": epoch, "effective": read_json(out / "effective.json"),
                                   "test": tested, "predictions_sha256": row["predictions_sha256"]})
        history.append(row)
        best = historical.candidate_checkpoint(out, picked["epoch"])
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": historical.rng_state(),
                 "epoch": epoch, "selected_epoch": picked["epoch"], "history": history, "effective": read_json(out / "effective.json"),
                 "best_checkpoint_sha256": sha256(best)}
        run.tensor_save(out / "checkpoint_last.pt", state)
        historical.restore_best_link(out, state)
        historical.restore_epoch_log(out, history)
        del state
        print(json.dumps(row, allow_nan=False), flush=True)

    picked = select_best(history)
    result = {"experiment": "CMERC_TEST_SELECTED_DIAGNOSTIC", "group": args.group, "dataset": dataset,
              "model": "cmerc", "seed": args.seed, "criterion": CRITERION, "selected_epoch": picked["epoch"],
              "weighted_f1": picked["test"]["weighted_f1"], "epochs_completed": len(history),
              "checkpoint_sha256": sha256(out / "checkpoint_best.pt"), "last_checkpoint_sha256": sha256(out / "checkpoint_last.pt"),
              "epochs_sha256": sha256(out / "epochs.jsonl"), "effective_config_sha256": sha256(out / "effective.json"),
              "difficulty": lineage, "selected_predictions_sha256": picked["predictions_sha256"],
              "m3net_checkpoint_sha256": entry["m3net"]["checkpoint_sha256"], "gradients_roles": ["train"],
              "test_participated_in_epoch_selection": True, "validation_participated_in_epoch_selection": False,
              "source_assets_sha256": args.asset_sha256, "known_keys_sha256": group["known_keys_sha256"],
              "training_mode": "fresh_cmerc_only"}
    write_json(out / "selection.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("iemocap_d", "meld_minmax_b"), required=True)
    parser.add_argument("--seed", type=int, choices=av.SEEDS, required=True)
    parser.add_argument("--host-gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--asset-sha256", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    claims = LOCAL / "locks"
    claims.mkdir(parents=True, exist_ok=True)
    with (claims / f"{args.group}_{args.seed}.lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_group(args)


if __name__ == "__main__":
    main()
