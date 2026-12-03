"""Canonical IEMOCAP training with the released stable batch and curriculum order."""
import argparse
import math
from pathlib import Path
import platform
import time

import torch

from downstream_v2 import run as v2
from downstream_v2.data import FEATURE_MANIFEST_SHA
from downstream_v2.evaluate import load_selected, selection as frozen_selection
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json

from . import adapters, data

DATASET = "IEMOCAP"
ARMS = ("official_cache", "official_lyx", "mask_cache", "mask_lyx")
MODELS = ("m3net", "cmerc")
SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)


def configuration(arm, model, seed):
    if arm not in ARMS or model not in MODELS or seed not in SEEDS:
        raise ValueError("Non-protocol IEMOCAP run")
    args = read_json(v2.PROTOCOL)
    forward, label_policy = arm.split("_")
    return {**args["base"], **args["dataset"][DATASET], "dataset": DATASET, "visual": 342,
            "arm": arm, "forward_behavior": forward, "label_policy": label_policy,
            "batch_order": "published_order_stable_curriculum", "epoch_reseed": True,
            "validation_selection_label_policy": "shared_raw_known", "seed": seed, "model": model}


def adapter_for(arm, model):
    return adapters.adapter(model, arm.split("_")[0])


def run_dir(root, arm, model, seed):
    return root / arm / "runs" / f"{model}_{DATASET}_{seed}"


def difficulty_path(root, arm, seed):
    return root / arm / "difficulty" / f"{seed}.json"


def alignment_sha(aligned):
    data.read_alignment(aligned)
    return sha256(aligned / "ALIGNMENT_RECEIPT.json")


def source_hashes():
    files = [Path(__file__), Path(data.__file__), Path(adapters.__file__)]
    return {**v2.source_hashes(), **{path.relative_to(REPO).as_posix(): sha256(path) for path in files}}


def load(role, arm, aligned, selection=False):
    if role not in ("train", "validation", "test") or arm not in ARMS:
        raise ValueError("Unregistered feature view")
    policy = "cache" if arm.endswith("_cache") else "masked"
    return data.prepare(role, policy, aligned=aligned, validation_common=bool(selection))


def selection(root, arm, model, seed, aligned):
    best, receipt = frozen_selection(root / arm, model, DATASET, seed, FEATURE_MANIFEST_SHA)
    effective = read_json(best.parent / "effective.json")
    config = configuration(arm, model, seed)
    if (any(effective.get(k) != value for k, value in config.items())
            or effective.get("alignment_sha256") != alignment_sha(aligned)
            or effective.get("code_sha256") != source_hashes()
            or effective.get("started_from_baseline_weights") is not False):
        raise ValueError(f"Selection/config provenance changed: {arm}/{model}/{seed}")
    return best, receipt


def official_batches(items, order, config, location):
    size = config["batch_size"]
    for i in range(0, len(order), size):
        length = sum(len(items[j]["utterance_ids"]) for j in order[i:i+size])
        if length > config["max_utterances"]:
            raise ValueError("Released graph slot capacity would change the fixed official batch partition")
    return v2.batches(items, order, config, location)


def verified_difficulty(root, arm, seed, aligned, items):
    best, picked = selection(root, arm, "m3net", seed, aligned)
    path = difficulty_path(root, arm, seed)
    record = read_json(path)
    expected = {"dataset": DATASET, "arm": arm, "seed": seed, "role": "train", "model": "m3net",
                "alignment_sha256": alignment_sha(aligned), "m3net_checkpoint_sha256": picked["checkpoint_sha256"],
                "m3net_selection_sha256": sha256(best.parent / "selection.json"), "test_labels_read": False}
    if any(record.get(k) != value for k, value in expected.items()):
        raise ValueError("Requires the new same-arm, same-Seed M³Net difficulty")
    rows = record["dialogues"]
    keys = [(item["dialogue_id"], len(item["utterance_ids"])) for item in items]
    if ([(row["id"], row["utterances"]) for row in rows] != keys
            or not all(math.isfinite(row["difficulty"]) for row in rows)):
        raise ValueError("Invalid canonical sequence or difficulty")
    ranked = sorted(range(len(items)), key=lambda i: rows[i]["difficulty"])
    return ranked, {"sha256": sha256(path), "teacher_sha256": picked["checkpoint_sha256"]}


@torch.no_grad()
def prepare_difficulty(args, aligned, config, model, adapter, location):
    best, receipt = selection(args.root, args.arm, "m3net", args.seed, aligned)
    model = load_selected(model, best, receipt)
    items = load("train", args.arm, aligned)
    rows = []
    for batch in official_batches(items, list(range(len(items))), {**config, "batch_size": 1}, location):
        result = adapter.difficulty_batch(model, batch, adapter.forward_batch(model, batch))
        if not all(torch.isfinite(result[name]).all() for name in ("score", "rank_modal", "rank_context")):
            raise ValueError("Non-finite difficulty")
        rows.append({"id": batch["dialogue_ids"][0], "utterances": int(batch["umask"].sum()),
                     "difficulty": float(result["score"][0]), "modality_rank": float(result["rank_modal"][0]),
                     "context_rank": float(result["rank_context"][0])})
    if len(rows) != 108:
        raise ValueError("Difficulty must cover 108 Train dialogues")
    target = difficulty_path(args.root, args.arm, args.seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    write_json(target, {"dataset": DATASET, "arm": args.arm, "seed": args.seed, "model": "m3net", "role": "train",
                        "m3net_checkpoint_sha256": receipt["checkpoint_sha256"],
                        "m3net_selection_sha256": sha256(best.parent / "selection.json"),
                        "alignment_sha256": alignment_sha(aligned), "test_labels_read": False, "dialogues": rows})
    print(target, len(rows), sha256(target), flush=True)


def fit(args, aligned, config, model, adapter, location, gpu):
    train, valid = (load(role, args.arm, aligned, selection=(role == "validation")) for role in ("train", "validation"))
    if (len(train), len(valid), sum(int(item["label_mask"].sum()) for item in valid)) != (108, 12, 646):
        raise ValueError("IEMOCAP fitting/selection cohort differs")
    ranked, lineage = (verified_difficulty(args.root, args.arm, args.seed, aligned, train)
                       if args.model == "cmerc" else (None, None))
    code = source_hashes()
    effective = {**config, "gpu": gpu, "host": platform.node(), "torch": str(torch.__version__),
                 "feature_manifest_sha256": FEATURE_MANIFEST_SHA, "alignment_sha256": alignment_sha(aligned),
                 "code_sha256": code, "difficulty": lineage, "test_labels_read": False,
                 "started_from_baseline_weights": False}
    output = run_dir(args.root, args.arm, args.model, args.seed)
    output.mkdir(parents=True, exist_ok=args.resume)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    teacher = (adapter.build_model(DATASET, config).to(location).eval().requires_grad_(False)
               if ranked is not None else None)
    best, epoch_best, previous_epoch = -1.0, 0, 0
    start = time.monotonic()
    if args.resume:
        archive = torch.load(output / "checkpoint_last.pt", map_location="cpu")
        ignore = {"gpu", "host"}
        if ({k: v for k, v in effective.items() if k not in ignore} !=
                {k: v for k, v in archive["effective"].items() if k not in ignore}
                or (output / "selection.json").exists()
                or len((output / "epochs.jsonl").read_text().splitlines()) != archive["epoch"]):
            raise ValueError("Resume needs the same complete checkpoint, log and semantic configuration")
        model.load_state_dict(archive["model"], strict=True)
        optimizer.load_state_dict(archive["optimizer"])
        best, epoch_best, previous_epoch = archive["best"], archive["selected_epoch"], archive["epoch"]
    else:
        write_json(output / "effective.json", effective)
    for epoch in range(previous_epoch + 1, config["epochs"] + 1):
        started = time.monotonic()
        v2.seed_everything(args.seed)
        ratio = 1.0
        order = list(range(len(train)))
        if ranked is not None:
            ratio = min(1.0, round(config["course_ratio"] * epoch, 2))
            order = sorted(ranked[:int(ratio * len(train))])
            teacher.load_state_dict(model.state_dict(), strict=True)
        model.train()
        sums, count, utterances, supervised = {}, 0, 0, 0
        for batch in official_batches(train, order, config, location):
            optimizer.zero_grad(set_to_none=True)
            prediction = adapter.forward_batch(model, batch)
            v2.check_logits(prediction, batch, 6)
            terms = v2.step_loss(adapter, model, batch, prediction, config, teacher)
            if not torch.isfinite(terms["loss"]):
                raise ValueError("Non-finite objective")
            terms["loss"].backward()
            optimizer.step()
            for name, value in terms.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach())
            count += 1
            utterances += int(batch["umask"].sum())
            supervised += int(batch["label_mask"].sum())
        v2.seed_everything(args.seed)
        val = v2.validate(adapter, model, valid, config, location)
        if val["weighted_f1"] > best:
            best, epoch_best = val["weighted_f1"], epoch
            v2.tensor_save(output / "checkpoint_best.pt",
                           {"model": model.state_dict(), "epoch": epoch, "effective": effective, "validation": val})
        v2.tensor_save(output / "checkpoint_last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "epoch": epoch, "effective": effective, "best": best, "selected_epoch": epoch_best})
        v2.emit_log(output / "epochs.jsonl", {"epoch": epoch, "train": {key: value / count for key, value in sums.items()},
                    "train_batches": count, "train_dialogues": len(order), "train_utterances": utterances,
                    "train_supervised": supervised, "course_ratio": ratio, "validation": val, "selected_epoch": epoch_best,
                    "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "epoch_seconds": time.monotonic() - started})
    record = {"model": args.model, "dataset": DATASET, "arm": args.arm, "seed": args.seed, "selected_epoch": epoch_best,
              "selected_validation_weighted_f1": best, "epochs_completed": config["epochs"],
              "checkpoint_sha256": sha256(output / "checkpoint_best.pt"),
              "last_checkpoint_sha256": sha256(output / "checkpoint_last.pt"),
              "epochs_sha256": sha256(output / "epochs.jsonl"), "criterion": v2.SELECTION_FIELD,
              "test_labels_read": False, "feature_manifest_sha256": FEATURE_MANIFEST_SHA,
              "effective_config_sha256": sha256(output / "effective.json"), "difficulty": lineage,
              "elapsed_seconds": time.monotonic() - start}
    write_json(output / "selection.json", record)
    print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "difficulty"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--host-gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    aligned = args.root / "aligned"
    config = configuration(args.arm, args.model, args.seed)
    location, gpu = v2.device(args.host_gpu, args.gpu_uuid)
    v2.seed_everything(args.seed)
    adapter = adapter_for(args.arm, args.model)
    model = adapter.build_model(DATASET, config).to(location)
    if args.stage == "difficulty":
        if args.model != "m3net" or args.resume:
            parser.error("Difficulty must be generated from a selected M³Net")
        prepare_difficulty(args, aligned, config, model, adapter, location)
    else:
        fit(args, aligned, config, model, adapter, location, gpu)


if __name__ == "__main__":
    main()
