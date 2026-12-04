"""Train the official-cache input comparison on single local Titan XP devices."""
import argparse
import ctypes
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import SubsetRandomSampler

from downstream_v2 import run as v2
from downstream_v2.evaluate import load_selected, selection as base_selection
from downstream_v2.objectives import classification_loss
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json
from official_iemocap_reproduction import adapters as official_adapters
from official_iemocap_reproduction.train import official_batches

from . import adapters, data

ARMS = ("A", "B")
DATASETS = ("IEMOCAP", "MELD")
MODELS = ("m3net", "cmerc")
SEEDS = (20261203, 20261204, 20261205, 20261206, 20261207)
COUNTS = {"IEMOCAP": (108, 12, 646), "MELD": (1038, 114, 1109)}
MODEL_BASE = "901e1dd"
TEXT_BASE = "7a87f7b"


def configuration(arm, model, seed, dataset):
    if arm not in ARMS or model not in MODELS or seed not in SEEDS or dataset not in DATASETS:
        raise ValueError("Unregistered experiment settings")
    protocol = read_json(v2.PROTOCOL)
    order = ("published_order_stable_curriculum" if dataset == "IEMOCAP" else
             "published_members_then_released_subset_random_sampler")
    return {**protocol["base"], **protocol["dataset"][dataset], "dataset": dataset, "visual": 342,
            "arm": arm, "seed": seed, "model": model, "forward_behavior": "official", "label_policy": "cache",
            "batch_order": order, "epoch_reseed": True, "validation_batch_order": "stable_published_order",
            "validation_selection_label_policy": "shared_raw_known" if dataset == "IEMOCAP" else "cache",
            "baseline_initialization": "independent", "model_reference": MODEL_BASE, "lyx_text_reference": TEXT_BASE}


def adapter_for(arm, model):
    if arm not in ARMS:
        raise ValueError("Unknown feature arm")
    return adapters.adapter(model)


def run_dir(root, arm, model, seed, dataset):
    return root / arm / "runs" / f"{model}_{dataset}_{seed}"


def smoke_dir(root, arm, model, dataset):
    return root / arm / "smoke" / f"{model}_{dataset}"


def difficulty_path(root, arm, seed, dataset):
    return root / arm / "difficulty" / f"{dataset}_{seed}.json"


def alignment_sha(aligned):
    data.read_alignment(aligned)
    return sha256(aligned / "HYBRID_FEATURE_MANIFEST.json")


def source_hashes():
    fixed = (Path(__file__), Path(data.__file__), Path(adapters.__file__), Path(official_adapters.__file__))
    return {**v2.source_hashes(), **{path.relative_to(REPO).as_posix(): sha256(path) for path in fixed}}


def pci_address(value):
    domain, bus, address = value.lower().split(":")
    return int(domain, 16), int(bus, 16), address


def device(host_gpu, expected_uuid):
    if (host_gpu not in range(4) or os.environ.get("CUDA_VISIBLE_DEVICES") != str(host_gpu)
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or torch.cuda.device_count() != 1):
        raise ValueError("Expected a single explicitly assigned local Titan XP")
    query = ["nvidia-smi", "-i", str(host_gpu), "--query-gpu=uuid,name,pci.bus_id,driver_version",
             "--format=csv,noheader"]
    uuid, name, pci, driver = map(str.strip, subprocess.check_output(query, text=True).strip().split(","))
    if uuid != expected_uuid or name != "NVIDIA TITAN Xp" or torch.cuda.get_device_capability(0) != (6, 1):
        raise ValueError("GPU UUID, model or compute capability differs from the experiment")
    runtime_dir = Path(torch.__file__).parent / "lib"
    runtime = next(runtime_dir.glob("libcudart*.so*"), None)
    if runtime is None:
        raise RuntimeError("Cannot locate CUDA runtime in the pinned PyTorch package")
    address = ctypes.create_string_buffer(32)
    if ctypes.CDLL(str(runtime)).cudaDeviceGetPCIBusId(address, len(address), 0) != 0:
        raise RuntimeError("CUDA device PCI query failed")
    if pci_address(pci) != pci_address(address.value.decode("ascii")):
        raise ValueError("Logical CUDA device PCI address differs from the assigned host GPU")
    free, total = torch.cuda.mem_get_info()
    return "cuda:0", {"index": host_gpu, "uuid": uuid, "name": name, "pci_bus_id": pci,
                      "driver": driver, "compute_capability": [6, 1], "free_bytes_at_entry": free,
                      "total_bytes": total, "torch_cuda": torch.version.cuda}


def load(role, arm, aligned, dataset, selection=False):
    if role not in ("train", "validation"):
        raise ValueError("The training entry point exposes only Train and Validation")
    return data.prepare(role, arm, dataset, aligned=aligned, validation_common=selection)


def selection(root, arm, model, seed, aligned, dataset):
    digest = alignment_sha(aligned)
    best, receipt = base_selection(root / arm, model, dataset, seed, digest)
    effective = read_json(best.parent / "effective.json")
    if (receipt["arm"] != arm or receipt["last_checkpoint_sha256"] != sha256(best.parent / "checkpoint_last.pt")
            or any(effective.get(key) != value for key, value in configuration(arm, model, seed, dataset).items())
            or effective["code_sha256"] != source_hashes()
            or effective["alignment_sha256"] != digest or effective["started_from_baseline_weights"] is not False):
        raise ValueError(f"Selection, Last checkpoint or code provenance differs for {arm}/{dataset}/{model}/{seed}")
    if model == "cmerc":
        difficulty = read_json(difficulty_path(root, arm, seed, dataset))
        mod_path = run_dir(root, arm, "m3net", seed, dataset)
        lineage = receipt["difficulty"]
        if (lineage != effective["difficulty"]
                or lineage["sha256"] != sha256(difficulty_path(root, arm, seed, dataset))
                or lineage["teacher_sha256"] != difficulty["m3net_checkpoint_sha256"]
                or difficulty["m3net_checkpoint_sha256"] != sha256(mod_path / "checkpoint_best.pt")
                or difficulty["m3net_selection_sha256"] != sha256(mod_path / "selection.json")):
            raise ValueError("CMERC curriculum no longer matches its paired M³Net")
    return best, receipt


def order_for_training(items, config, ranked, epoch):
    ratio = 1.0
    order = list(range(len(items)))
    if ranked is not None:
        ratio = min(1.0, round(config["course_ratio"] * epoch, 2))
        order = sorted(ranked[:int(ratio * len(items))])
    if config["dataset"] == "MELD":
        # Match DataLoader's CPU RNG base seed draw before SubsetRandomSampler.
        torch.empty((), dtype=torch.int64).random_()
        order = list(SubsetRandomSampler(order))
    return order, ratio


def optimizer_for(model, config):
    return torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state()}


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def optimizer_steps(optimizer):
    return sorted({int(value["step"]) for value in optimizer.state.values()})


def same_adam_state(first, second):
    return (first["param_groups"] == second["param_groups"]
            and first["state"].keys() == second["state"].keys()
            and all(values.keys() == second["state"][key].keys()
                    and all(torch.equal(value, second["state"][key][name].cpu()) for name, value in values.items())
                    for key, values in first["state"].items()))


def _check_gradients(model):
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if (not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients)
            or not any(torch.count_nonzero(gradient) for gradient in gradients)):
        raise ValueError("The full backward path produced invalid gradients")


def probe_rng():
    return (random.random(), float(np.random.random()), torch.rand(4).tolist(), torch.rand(4, device="cuda:0").tolist())


def _read_cohorts(args, aligned):
    train = load("train", args.arm, aligned, args.dataset)
    validation = load("validation", args.arm, aligned, args.dataset, selection=True)
    counts = len(train), len(validation), sum(int(item["label_mask"].sum()) for item in validation)
    if counts != COUNTS[args.dataset]:
        raise ValueError(f"Fit and selection roles changed for {args.dataset}: {counts}")
    return train, validation


@torch.no_grad()
def _validation(adapter, model, items, config, location):
    model.eval()
    classes = config["classes"]
    confusion = np.zeros((classes, classes), dtype=np.int64)
    losses = []
    for batch in official_batches(items, range(len(items)), config, location):
        logits = v2.check_logits(adapter.forward_batch(model, batch), batch, classes)
        if not torch.isfinite(logits).all():
            raise ValueError("Validation model produced non-finite class scores")
        active = batch["label_mask"] & batch["umask"]
        np.add.at(confusion, (batch["labels"][active].cpu().numpy(), logits[active].argmax(-1).cpu().numpy()), 1)
        losses.append(float(classification_loss(logits, batch["labels"], active, config["dataset"])))
    return {**v2.selection_scores(confusion), "classification_batch_mean": float(np.mean(losses)),
            "batches": len(losses)}


def smoke(args, aligned, config, adapter, model, location, gpu):
    train, validation = _read_cohorts(args, aligned)
    enumerated = list(range(len(train)))
    order, _ = order_for_training(train, config, None, 1)
    size = config["batch_size"]
    cold = [order[start:start + size] for start in range(0, len(order), size)]
    stable = [enumerated[start:start + size] for start in range(0, len(enumerated), size)]
    # Stress both the packed graph size and the longest padded timestamp.
    groups = sorted(cold + stable, key=lambda group: sum(len(train[index]["utterance_ids"]) for index in group))
    def padded(group):
        return len(group) * max(len(train[index]["utterance_ids"]) for index in group)
    stress = (groups[-1], max(groups, key=padded))
    output = smoke_dir(args.root, args.arm, args.model, args.dataset)
    output.mkdir(parents=True, exist_ok=False)
    optimizer = optimizer_for(model, config)
    teacher = adapter.build_model(args.dataset, config).to(location).eval().requires_grad_(False) if args.model == "cmerc" else None
    if teacher is not None:
        teacher.load_state_dict(model.state_dict(), strict=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for group in stress:
        batch = next(official_batches(train, group, config, location))
        optimizer.zero_grad(set_to_none=True)
        outputs = adapter.forward_batch(model, batch)
        v2.check_logits(outputs, batch, config["classes"])
        loss = v2.step_loss(adapter, model, batch, outputs, config, teacher)
        if not torch.isfinite(loss["loss"]):
            raise ValueError("Non-finite train loss")
        loss["loss"].backward()
        _check_gradients(model)
        optimizer.step()
        loss_value = float(loss["loss"].detach())
        del batch, outputs, loss
    selected = _validation(adapter, model, validation, config, location)
    checkpoint = output / "checkpoint_last.pt"
    archived = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(),
                "epoch": 1, "selected_epoch": 1}
    v2.tensor_save(checkpoint, archived)
    next_values = probe_rng()
    steps = optimizer_steps(optimizer)
    del archived, optimizer, model, teacher
    gc.collect()
    torch.cuda.empty_cache()

    archive = torch.load(checkpoint, map_location="cpu")
    restored = adapter.build_model(args.dataset, config).to(location)
    restored.load_state_dict(archive["model"], strict=True)
    optimizer = optimizer_for(restored, config)
    optimizer.load_state_dict(archive["optimizer"])
    set_rng_state(archive["rng"])
    comparable = _validation(adapter, restored, validation, config, location)
    if ((archive["epoch"], archive["selected_epoch"]) != (1, 1)
            or not steps or optimizer_steps(optimizer) != steps or not same_adam_state(archive["optimizer"], optimizer.state_dict())
            or probe_rng() != next_values or comparable["confusion"] != selected["confusion"]
            or not math.isclose(comparable["classification_batch_mean"], selected["classification_batch_mean"],
                                rel_tol=1e-5, abs_tol=1e-6)):
        raise ValueError("Complete checkpoint restore failed Adam, epoch, RNG or validation replay")
    report = {**config, "gpu": gpu, "checkpoint_sha256": sha256(checkpoint),
              "alignment_sha256": alignment_sha(aligned), "code_sha256": source_hashes(),
              "test_labels_read": False, "roles": ["train", "validation"], "finite_backward": True,
              "restored_adam": True, "restored_rng": True, "restored_epoch": 1, "optimizer_steps": steps,
              "replayed_validation_confusion": True, "validation": comparable, "train_loss": loss_value,
              "stress_max_packed_rows": sum(len(train[index]["utterance_ids"]) for index in stress[0]),
              "stress_max_padded_rows": padded(stress[1]), "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
              "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(), "seconds": time.monotonic() - started}
    write_json(output / "smoke_receipt.json", report)
    print(json.dumps(report), flush=True)


def require_smoke(args, aligned):
    path = smoke_dir(args.root, args.arm, args.model, args.dataset) / "smoke_receipt.json"
    receipt = read_json(path)
    if (receipt["arm"] != args.arm or receipt["dataset"] != args.dataset or receipt["model"] != args.model
            or receipt["alignment_sha256"] != alignment_sha(aligned) or receipt["code_sha256"] != source_hashes()
            or receipt["test_labels_read"] is not False
            or not all(receipt[name] is True for name in ("finite_backward", "restored_rng", "restored_adam"))
            or receipt["checkpoint_sha256"] != sha256(path.parent / "checkpoint_last.pt")):
        raise ValueError("Formal run requires matching input-bound forward, backward and restore evidence")
    return sha256(path)


def verified_difficulty(root, arm, seed, aligned, dataset, items):
    best, picked = selection(root, arm, "m3net", seed, aligned, dataset)
    path = difficulty_path(root, arm, seed, dataset)
    record = read_json(path)
    expected = {"dataset": dataset, "arm": arm, "seed": seed, "role": "train", "model": "m3net",
                "alignment_sha256": alignment_sha(aligned), "m3net_checkpoint_sha256": picked["checkpoint_sha256"],
                "m3net_selection_sha256": sha256(best.parent / "selection.json"), "test_labels_read": False}
    if any(record.get(k) != value for k, value in expected.items()):
        raise ValueError("Requires freshly computed same-arm, same-Seed M³Net difficulty")
    rows = record["dialogues"]
    keys = [(item["dialogue_id"], len(item["utterance_ids"])) for item in items]
    if ([(row["id"], row["utterances"]) for row in rows] != keys
            or not all(math.isfinite(row["difficulty"]) for row in rows)):
        raise ValueError("Difficulty has incomplete or non-finite Train coverage")
    return sorted(range(len(items)), key=lambda i: rows[i]["difficulty"]), {
        "sha256": sha256(path), "teacher_sha256": picked["checkpoint_sha256"]}


@torch.no_grad()
def prepare_difficulty(args, aligned, config, adapter, model, location):
    best, receipt = selection(args.root, args.arm, "m3net", args.seed, aligned, args.dataset)
    model = load_selected(model, best, receipt)
    items = load("train", args.arm, aligned, args.dataset)
    rows = []
    for batch in official_batches(items, list(range(len(items))), {**config, "batch_size": 1}, location):
        result = adapter.difficulty_batch(model, batch, adapter.forward_batch(model, batch))
        if not all(torch.isfinite(result[name]).all() for name in ("score", "rank_modal", "rank_context")):
            raise ValueError("Non-finite curriculum difficulty")
        rows.append({"id": batch["dialogue_ids"][0], "utterances": int(batch["umask"].sum()),
                     "difficulty": float(result["score"][0]), "modality_rank": float(result["rank_modal"][0]),
                     "context_rank": float(result["rank_context"][0])})
    if len(rows) != COUNTS[args.dataset][0]:
        raise ValueError("Difficulty must cover only all Canonical Train dialogues")
    target = difficulty_path(args.root, args.arm, args.seed, args.dataset)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, {"dataset": args.dataset, "arm": args.arm, "seed": args.seed, "model": "m3net", "role": "train",
                        "m3net_checkpoint_sha256": receipt["checkpoint_sha256"],
                        "m3net_selection_sha256": sha256(best.parent / "selection.json"),
                        "alignment_sha256": alignment_sha(aligned), "test_labels_read": False, "dialogues": rows})
    print(target, len(rows), sha256(target), flush=True)


def candidate_checkpoint(output, epoch):
    return output / f"best_epoch_{epoch:03}.pt"


def restore_best_link(output, state):
    latest = candidate_checkpoint(output, state["selected_epoch"])
    best = output / "checkpoint_best.pt"
    if not best.exists() or not best.samefile(latest):
        temporary = best.with_suffix(".link")
        temporary.unlink(missing_ok=True)
        os.link(latest, temporary)
        temporary.replace(best)
    for previous in output.glob("best_epoch_*.pt"):
        if previous != latest:
            previous.unlink()


def restore_epoch_log(output, history):
    path = output / "epochs.jsonl"
    pending = path.with_suffix(".part")
    pending.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history), encoding="utf-8")
    pending.replace(path)


def fit(args, aligned, config, adapter, model, location, gpu):
    smoke_receipt = require_smoke(args, aligned)
    train, validation = _read_cohorts(args, aligned)
    ranked, lineage = (verified_difficulty(args.root, args.arm, args.seed, aligned, args.dataset, train)
                       if args.model == "cmerc" else (None, None))
    digest = alignment_sha(aligned)
    effective = {**config, "gpu": gpu, "host": platform.node(), "torch": str(torch.__version__),
                 "feature_manifest_sha256": digest, "alignment_sha256": digest, "code_sha256": source_hashes(),
                 "difficulty": lineage, "test_labels_read": False, "started_from_baseline_weights": False,
                 "smoke_receipt_sha256": smoke_receipt}
    output = run_dir(args.root, args.arm, args.model, args.seed, args.dataset)
    output.mkdir(parents=True, exist_ok=args.resume)
    optimizer = optimizer_for(model, config)
    teacher = adapter.build_model(args.dataset, config).to(location).eval().requires_grad_(False) if ranked is not None else None
    best, epoch_best, previous_epoch, history = -1.0, 0, 0, []
    started = time.monotonic()
    if args.resume:
        archive = torch.load(output / "checkpoint_last.pt", map_location="cpu")
        fixed = set(effective) - {"gpu"}
        if (any(effective[key] != archive["effective"][key] for key in fixed)
                or read_json(output / "effective.json") != archive["effective"]
                or (output / "selection.json").exists()):
            raise ValueError("Resume requires a completed native epoch snapshot and unchanged effective settings")
        effective = archive["effective"]
        model.load_state_dict(archive["model"], strict=True)
        optimizer.load_state_dict(archive["optimizer"])
        best, epoch_best, previous_epoch, history = (archive[key] for key in ("best", "selected_epoch", "epoch", "history"))
        if [row["epoch"] for row in history] != list(range(1, previous_epoch + 1)):
            raise ValueError("Checkpoint does not contain its matching complete epoch history")
        if sha256(candidate_checkpoint(output, epoch_best)) != archive["best_checkpoint_sha256"]:
            raise ValueError("Last checkpoint's selected weight digest changed")
        restore_best_link(output, archive)
        restore_epoch_log(output, history)
        set_rng_state(archive["rng"])
        del archive
    else:
        write_json(output / "effective.json", effective)
    for epoch in range(previous_epoch + 1, config["epochs"] + 1):
        start = time.monotonic()
        v2.seed_everything(args.seed)
        order, ratio = order_for_training(train, config, ranked, epoch)
        if teacher is not None:
            teacher.load_state_dict(model.state_dict(), strict=True)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        sums, count, utterances, supervised = {}, 0, 0, 0
        for batch in official_batches(train, order, config, location):
            optimizer.zero_grad(set_to_none=True)
            prediction = adapter.forward_batch(model, batch)
            v2.check_logits(prediction, batch, config["classes"])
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
            del terms, prediction
        v2.seed_everything(args.seed)
        valid = _validation(adapter, model, validation, config, location)
        if valid["weighted_f1"] > best:
            best, epoch_best = valid["weighted_f1"], epoch
            v2.tensor_save(candidate_checkpoint(output, epoch),
                           {"model": model.state_dict(), "epoch": epoch, "effective": effective, "validation": valid})
        epoch_log = {"epoch": epoch, "train": {name: value / count for name, value in sums.items()},
                     "train_batches": count, "train_dialogues": len(order), "train_utterances": utterances,
                     "train_supervised": supervised, "course_ratio": ratio, "validation": valid, "selected_epoch": epoch_best,
                     "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
                     "epoch_seconds": time.monotonic() - start}
        history.append(epoch_log)
        archive = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(),
                   "epoch": epoch, "selected_epoch": epoch_best, "best": best, "effective": effective, "history": history,
                   "best_checkpoint_sha256": sha256(candidate_checkpoint(output, epoch_best))}
        v2.tensor_save(output / "checkpoint_last.pt", archive)
        restore_best_link(output, archive)
        restore_epoch_log(output, history)
        del archive
        print(json.dumps(epoch_log), flush=True)
    record = {"model": args.model, "dataset": args.dataset, "arm": args.arm, "seed": args.seed,
              "selected_epoch": epoch_best, "selected_validation_weighted_f1": best, "epochs_completed": config["epochs"],
              "checkpoint_sha256": sha256(output / "checkpoint_best.pt"),
              "last_checkpoint_sha256": sha256(output / "checkpoint_last.pt"),
              "epochs_sha256": sha256(output / "epochs.jsonl"), "criterion": v2.SELECTION_FIELD,
              "test_labels_read": False, "feature_manifest_sha256": digest,
              "effective_config_sha256": sha256(output / "effective.json"), "difficulty": lineage,
              "elapsed_seconds": time.monotonic() - started}
    write_json(output / "selection.json", record)
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "difficulty"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="B")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--host-gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and args.stage != "train":
        parser.error("Only the formal training phase can resume")
    if args.stage == "difficulty" and args.model != "m3net":
        parser.error("Course difficulty requires a selected M³Net checkpoint")
    args.root = args.root.resolve()
    if (args.root / "FINAL_TEST_ONLY.json").exists():
        raise ValueError("All training and difficulty generation are closed by the final Test seal")
    lock = args.root / "locks" / f"{args.arm}_{args.dataset}_{args.model}_{args.seed}_{args.stage}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        aligned = args.aligned.resolve() if args.aligned else args.root / "aligned"
        alignment_sha(aligned)
        config = configuration(args.arm, args.model, args.seed, args.dataset)
        location, gpu = device(args.host_gpu, args.gpu_uuid)
        v2.seed_everything(args.seed)
        adapter = adapter_for(args.arm, args.model)
        model = adapter.build_model(args.dataset, config).to(location)
        if args.stage == "difficulty":
            prepare_difficulty(args, aligned, config, adapter, model, location)
        else:
            (smoke if args.stage == "smoke" else fit)(args, aligned, config, adapter, model, location, gpu)


if __name__ == "__main__":
    main()
