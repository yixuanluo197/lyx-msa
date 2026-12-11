"""Source-frozen, rebuilt-only single-Seed Train/Validation execution.

Smoke, benchmark and Pilot use distinct new directories. No phase accepts Test,
an alternative Seed, an LR override, official feature values or old checkpoints.
"""

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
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
from torch.nn import functional as F

from audio_visual_reconstruction.downstream import MatchedAvailabilityAdapter
from downstream_v2 import metrics
from downstream_v2.run import check_logits, seed_everything, tensor_save
from hybrid_feature_reproduction.train import order_for_training
from official_iemocap_reproduction.train import official_batches
from .data import load_dataset
from .objectives import classification_loss, difficulty_batch, gradient_diagnostics, training_terms
from .protocol import SEED, STATUS, configuration, jobs
from .provenance import capture_runtime_modules, sha256, verify_source


ROOT = Path(__file__).resolve().parents[1]
HEALTHY_LOCAL_UUIDS = {
    "GPU-7ff18ebb-100e-98fe-038b-a98bd4f94248",
    "GPU-eed2f34f-b4c0-7b7a-498e-71a026e30c5a",
    "GPU-d17e4326-9d3b-2025-fbf8-c9b0d16623a0",
    "GPU-e53c5e2b-cabd-d4e7-ab11-b12f94557456",
}


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.writing")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def append(path, row):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def case_path(private, dataset, objective):
    configuration(dataset, "m3net", objective)
    return Path(private) / "cases" / dataset / objective


def device(uuid):
    if uuid not in HEALTHY_LOCAL_UUIDS or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("Bind exactly one preverified local healthy GPU UUID")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (6, 1):
        raise ValueError("The frozen local TITAN Xp device is required")
    raw = subprocess.check_output(["nvidia-smi", "-i", uuid,
        "--query-gpu=uuid,index,name,pci.bus_id,driver_version", "--format=csv,noheader"], text=True).strip()
    actual, index, name, pci, driver = map(str.strip, raw.split(","))
    if actual != uuid or int(index) not in range(4) or name != "NVIDIA TITAN Xp":
        raise ValueError("Scheduled GPU identity changed")
    library = next((Path(torch.__file__).parent / "lib").glob("libcudart*.so*"))
    address = ctypes.create_string_buffer(32)
    if ctypes.CDLL(str(library)).cudaDeviceGetPCIBusId(address, len(address), 0) != 0:
        raise ValueError("Unable to verify logical CUDA PCI identity")
    # Device/function notation includes a decimal point, so compare normalized
    # domain width while retaining the exact bus and device/function suffix.
    def pci_key(value):
        domain, bus, tail = value.lower().split(":")
        return int(domain, 16), int(bus, 16), tail
    if pci_key(pci) != pci_key(address.value.decode()):
        raise ValueError("Logical cuda:0 is not the selected host GPU")
    return "cuda:0", {"uuid": uuid, "host_index": int(index), "name": name,
        "pci_bus_id": pci, "driver": driver, "logical_device": "cuda:0", "host": platform.node()}


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def rng_probe():
    result = [random.random(), float(np.random.rand()), torch.rand(3).tolist()]
    if torch.cuda.is_available():
        result.append(torch.rand(3, device="cuda:0").cpu().tolist())
    return result


def finite_gradients(model):
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or any(not torch.isfinite(g).all() for g in gradients):
        raise ValueError("Actual total backward has missing/nonfinite gradients")
    norm = float(torch.stack([g.detach().float().norm().double().square() for g in gradients]).sum().sqrt())
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Actual total backward gradient is zero or nonfinite")
    return norm


def assert_batch(batch):
    if batch["split"] not in ("train", "validation"):
        raise ValueError("Test is prohibited in Phase 2")
    expected = batch["umask"].bool() & (batch["labels"] >= 0)
    if not torch.equal(batch["label_mask"].bool() & batch["umask"].bool(), expected):
        raise ValueError("Canonical knownness was lost in collation")
    return int(expected.sum())


def validation_replay(first, second):
    """Require identical decisions/schema, allowing measured GPU rounding only."""
    approximate = {"ece", "nll", "classification_batch_mean"}
    if first.keys() != second.keys() or not approximate.issubset(first):
        raise ValueError("Validation replay schema changed")
    deltas = {}
    for name in first:
        if name in approximate:
            a, b = first[name], second[name]
            if not (math.isfinite(a) and math.isfinite(b) and
                    math.isclose(a, b, abs_tol=1e-6, rel_tol=0)):
                raise ValueError(f"Validation replay numerical tolerance exceeded: {name}")
            deltas[name] = abs(a-b)
        elif first[name] != second[name]:
            raise ValueError(f"Validation replay exact field changed: {name}")
    return {"absolute_tolerance": 1e-6, "relative_tolerance": 0,
            "metric_absolute_deltas": deltas, "max_absolute_metric_delta": max(deltas.values()),
            "exact_fields": sorted(set(first)-approximate)}


@torch.no_grad()
def validate(adapter, model, items, config, location, export=None):
    model.eval()
    labels, logits, classification = [], [], []
    for batch in official_batches(items, range(len(items)), config, location):
        assert_batch(batch)
        score = check_logits(adapter.forward_batch(model, batch), batch, config["classes"])
        if not torch.isfinite(score).all():
            raise ValueError("Validation produced nonfinite logits")
        real = batch["umask"].bool()
        labels.append(batch["labels"][real].cpu().numpy())
        logits.append(F.log_softmax(score[real], dim=-1).cpu().numpy())
        classification.append(float(classification_loss(score, batch["labels"], batch["label_mask"] & real,
                                                       config["dataset"], config["objective"])))
    y, logp = np.concatenate(labels), np.concatenate(logits)
    evaluated = metrics.evaluate(y, np.exp(logp.astype(np.float64)), dataset=config["dataset"],
                                 label_mask=y >= 0, log_probabilities=logp.astype(np.float64))
    c, cal = evaluated["classification"], evaluated["calibration"]
    result = {"weighted_f1": c["weighted_f1"]/100, "accuracy": c["accuracy"]/100,
              "macro_f1": c["macro_f1"]/100, "ece": cal["ece"]/100, "nll": cal["nll"],
              "known": c["labeled_rows"], "confusion": c["confusion_matrix"],
              "classification_batch_mean": float(np.mean(classification)), "batches": len(classification),
              "canonical_rows": len(y), "unknown_context_rows": int((y < 0).sum())}
    if export is not None:
        # Private outputs only; no ground-truth labels are duplicated here.
        np.savez_compressed(export, log_probabilities=logp, known=y >= 0,
            dialogue_id=np.asarray([str(item["dialogue_id"]) for item in items for _ in item["utterance_ids"]]),
            utterance_id=np.asarray([str(u) for item in items for u in item["utterance_ids"]]))
    return result


def stress_groups(items, config):
    order = list(range(len(items)))
    groups = [order[i:i+config["batch_size"]] for i in range(0, len(order), config["batch_size"])]
    packed = max(groups, key=lambda g: sum(len(items[i]["utterance_ids"]) for i in g))
    padded = max(groups, key=lambda g: len(g) * max(len(items[i]["utterance_ids"]) for i in g))
    return packed, padded


def record_diagnostics(path, rows, config, phase, epoch, batch_index):
    for row in rows:
        if not row["loss_finite"] or not row["gradient_finite"]:
            raise ValueError("Nonfinite per-component gradient diagnostic")
        if any(v["canonical_unknown_eligible"] for v in row["view_support"].values()):
            raise ValueError("An unknown Canonical label reached an auxiliary objective")
        append(path, {"dataset": config["dataset"], "model": config["model"],
            "objective": config["objective"], "seed": SEED, "phase": phase,
            "epoch": epoch, "batch": batch_index, "status": STATUS, **row})


def step(adapter, model, teacher, batch, optimizer, config, diagnostic_path, phase, epoch, index):
    if assert_batch(batch) == 0:
        # Context is retained in the input collection; no target means no Adam
        # update (including weight decay) for this particular whole batch.
        return None
    optimizer.zero_grad(set_to_none=True)
    output = adapter.forward_batch(model, batch)
    check_logits(output, batch, config["classes"])
    terms, supports = training_terms(model, batch, output, config["objective"], teacher=teacher, adapter=adapter)
    rows = gradient_diagnostics(terms, model, supports)
    record_diagnostics(diagnostic_path, rows, config, phase, epoch, index)
    terms["loss"].backward()
    norm = finite_gradients(model)
    total = next(row for row in rows if row["component"] == "loss")
    if not math.isclose(norm, total["raw_gradient_l2"], rel_tol=3e-5, abs_tol=1e-6):
        raise ValueError("Diagnostic total gradient changed the actual optimizer backward")
    optimizer.step()
    return {"terms": {k: float(v.detach()) for k, v in terms.items()}, "supports": supports,
            "total_gradient_l2": norm}


def make_teacher(adapter, model, config, location):
    if config["model"] != "cmerc":
        return None
    teacher = adapter.build_model(config["dataset"], config).to(location).eval().requires_grad_(False)
    teacher.load_state_dict(model.state_dict(), strict=True)
    return teacher


def smoke(adapter, model, train, valid, config, location, output, binding):
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    teacher = make_teacher(adapter, model, config, location)
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    model.train()
    losses = []
    for index, group in enumerate(stress_groups(train, config), 1):
        batch = next(official_batches(train, group, config, location))
        losses.append(step(adapter, model, teacher, batch, optimizer, config,
                           output/"gradient_diagnostics.jsonl", "smoke", 1, index))
    seed_everything(SEED)
    result = validate(adapter, model, valid, config, location)
    path = output/"checkpoint_last.pt"
    tensor_save(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "rng": rng_state(), "epoch": 1, "binding": binding})
    expected_rng = rng_probe()
    saved = torch.load(path, map_location="cpu")
    restored = adapter.build_model(config["dataset"], config).to(location)
    restored.load_state_dict(saved["model"], strict=True)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    restored_optimizer.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"])
    replay = validate(adapter, restored, valid, config, location)
    replay_check = validation_replay(result, replay)
    original_state, restored_state = model.state_dict(), restored.state_dict()
    if (original_state.keys() != restored_state.keys() or
            any(not torch.equal(value, restored_state[name]) for name, value in original_state.items())):
        raise ValueError("Smoke checkpoint model parameter/buffer restore failed")
    if rng_probe() != expected_rng or saved["epoch"] != 1:
        raise ValueError("Smoke checkpoint/RNG/Validation replay failed")
    before = optimizer.state_dict(); after = restored_optimizer.state_dict()
    if before["param_groups"] != after["param_groups"] or before["state"].keys() != after["state"].keys():
        raise ValueError("Smoke Adam groups/state inventory changed")
    for key, state in before["state"].items():
        for name, value in state.items():
            other = after["state"][key][name]
            if torch.is_tensor(value):
                if not torch.equal(value.cpu(), other.cpu()):raise ValueError("Smoke Adam moments changed")
            elif value != other:raise ValueError("Smoke Adam scalar state changed")
    receipt = {**binding, "status": STATUS, "phase": "smoke", "config": config,
        "finite_backward": True, "restored_adam": True, "restored_rng": True,
        "restored_epoch": 1, "restored_model_exactly": True,
        "validation_replay_verified": True, "validation_replay": replay_check, "validation": result,
        "checkpoint_sha256": sha256(path), "optimizer_steps": 2,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(), "seconds": time.monotonic()-begin}
    dump(output/"smoke_receipt.json", receipt)
    return receipt


def require_smoke(case, model, binding):
    path = case/"smoke"/model/"smoke_receipt.json"
    receipt = json.loads(path.read_bytes())
    if (any(receipt.get(k) != v for k, v in binding.items())
            or not all(receipt.get(k) is True for k in
                       ("finite_backward", "restored_adam", "restored_rng", "restored_model_exactly",
                        "validation_replay_verified"))
            or sha256(path.parent/"checkpoint_last.pt") != receipt["checkpoint_sha256"]):
        raise ValueError("Pilot requires the exact source/input/config-bound real smoke")
    return sha256(path)


def require_all_smokes(private, binding):
    """All eight source-bound acceptance checks precede the first Pilot."""
    for dataset, objective, model in jobs():
        case = case_path(private, dataset, objective)
        inputs = json.loads((case/"INPUT_MANIFEST.json").read_bytes())
        expected = {**binding, "input_sha256": digest(inputs),
                    "config_sha256": digest(configuration(dataset, model, objective))}
        require_smoke(case, model, expected)


def selected_m3(case, config, binding):
    path = case/"runs"/"m3net"
    receipt = json.loads((path/"selection.json").read_bytes())
    if (receipt["dataset"] != config["dataset"] or receipt["objective"] != config["objective"]
            or receipt["seed"] != SEED or receipt["model"] != "m3net"
            or receipt["source_lock_sha256"] != binding["source_lock_sha256"]
            or receipt["input_sha256"] != binding["input_sha256"]
            or receipt["checkpoint_sha256"] != sha256(path/"checkpoint_best.pt")):
        raise ValueError("Difficulty teacher must be the corresponding newly selected M3Net")
    return path, receipt


@torch.no_grad()
def difficulty(adapter, model, train, config, location, case, binding):
    if config["model"] != "m3net":raise ValueError("Only the matched M3Net generates difficulty")
    target = case/"difficulty.json"
    if target.exists():raise FileExistsError("Preserve frozen Train-only difficulty")
    path, receipt = selected_m3(case, config, binding)
    saved = torch.load(path/"checkpoint_best.pt", map_location="cpu")
    model.load_state_dict(saved["model"], strict=True);model.eval()
    rows = []
    for batch in official_batches(train, range(len(train)), {**config, "batch_size": 1}, location):
        assert_batch(batch)
        output = adapter.forward_batch(model, batch)
        values = difficulty_batch(model, batch, output, adapter)
        if any(not torch.isfinite(value).all() for value in values.values()):
            raise ValueError("Nonfinite canonical-masked difficulty")
        rows.append({"id": str(batch["dialogue_ids"][0]), "utterances": int(batch["umask"].sum()),
                     "known": int(batch["label_mask"].sum()), "difficulty": float(values["score"][0]),
                     "modality_rank": float(values["rank_modal"][0]), "context_rank": float(values["rank_context"][0])})
    if len(rows) != len(train):raise ValueError("Train difficulty lost context Dialogues")
    result = {"dataset": config["dataset"], "objective": config["objective"], "seed": SEED,
        "model": "m3net", "role": "train", "status": STATUS, **binding,
        "m3net_checkpoint_sha256": receipt["checkpoint_sha256"],
        "m3net_selection_sha256": sha256(path/"selection.json"),
        "known_supervised_rows": sum(r["known"] for r in rows),
        "context_rows": sum(r["utterances"] for r in rows), "unknown_supervised_rows": 0,
        "test_labels_read": False, "dialogues": rows}
    dump(target, result)
    return result


def ranked_train(case, train, config, binding):
    if config["model"] != "cmerc":return None, None
    _, selected = selected_m3(case, config, binding)
    path = case/"difficulty.json";record = json.loads(path.read_bytes())
    if (record["role"] != "train" or record["seed"] != SEED or record["objective"] != config["objective"]
            or record["m3net_checkpoint_sha256"] != selected["checkpoint_sha256"]
            or record["source_lock_sha256"] != binding["source_lock_sha256"]
            or record["input_sha256"] != binding["input_sha256"]
            or record["unknown_supervised_rows"] != 0 or record["test_labels_read"] is not False):
        raise ValueError("CMERC difficulty provenance or Canonical eligibility changed")
    rows = record["dialogues"]
    if [(r["id"], r["utterances"]) for r in rows] != [(str(x["dialogue_id"]), len(x["utterance_ids"])) for x in train]:
        raise ValueError("Difficulty must match complete published Train context order")
    if not all(math.isfinite(r["difficulty"]) for r in rows):raise ValueError("Invalid difficulty")
    return sorted(range(len(rows)), key=lambda i: rows[i]["difficulty"]), {
        "sha256": sha256(path), "teacher_checkpoint_sha256": selected["checkpoint_sha256"]}


def train_pilot(adapter, model, train, valid, config, location, case, binding, *, resume=False):
    require_all_smokes(case.parents[2], binding)
    smoke_sha = require_smoke(case, config["model"], binding)
    ranked, lineage = ranked_train(case, train, config, binding)
    output = case/"runs"/config["model"]
    output.mkdir(parents=True, exist_ok=resume)
    if (output/"selection.json").exists():raise FileExistsError("Completed Pilot is immutable")
    effective = {"config": config, **binding, "difficulty": lineage, "smoke_receipt_sha256": smoke_sha,
                 "started_from_baseline_weights": False, "test_labels_read": False}
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    teacher = make_teacher(adapter, model, config, location)
    start_epoch, best, selected_epoch, history = 1, -1., 0, []
    elapsed_before = 0.
    if resume:
        saved = torch.load(output/"checkpoint_last.pt", map_location="cpu")
        if saved["effective"] != effective or json.loads((output/"effective.json").read_bytes()) != effective:
            raise ValueError("Complete resume requires unchanged source/config/inputs/teacher")
        model.load_state_dict(saved["model"], strict=True);optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        start_epoch, best, selected_epoch, history = saved["epoch"]+1, saved["best"], saved["selected_epoch"], saved["history"]
        if [r["epoch"] for r in history] != list(range(1,start_epoch)):
            raise ValueError("Incomplete checkpoint epoch history")
        if sha256(output/"checkpoint_best.pt") != saved["best_checkpoint_sha256"]:
            raise ValueError("Selected checkpoint changed before resume")
        elapsed_before = saved["elapsed_seconds"]
        # Discard only uncommitted diagnostic rows after the last complete epoch.
        diag_path = output/"gradient_diagnostics.jsonl"
        if diag_path.exists():
            rows = [json.loads(line) for line in diag_path.read_text().splitlines()]
            diag_path.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows if r["epoch"] < start_epoch))
    else:
        dump(output/"effective.json", effective)
    begin = time.monotonic();optimizer_updates = sum(row["optimizer_updates"] for row in history)
    for epoch in range(start_epoch, config["epochs"]+1):
        tick = time.monotonic();seed_everything(SEED)
        order, ratio = order_for_training(train, config, ranked, epoch)
        if teacher is not None:teacher.load_state_dict(model.state_dict(), strict=True)
        model.train();torch.cuda.reset_peak_memory_stats()
        sums, updates, real_count, known_count, skipped = {}, 0, 0, 0, 0
        for index, batch in enumerate(official_batches(train, order, config, location), 1):
            real_count += int(batch["umask"].sum());known_count += int(batch["label_mask"].sum())
            result = step(adapter,model,teacher,batch,optimizer,config,output/"gradient_diagnostics.jsonl","train",epoch,index)
            if result is None:skipped += 1;continue
            for name,value in result["terms"].items():sums[name] = sums.get(name,0.)+value
            updates += 1
        if not updates:raise ValueError("An epoch has no known-label optimizer updates")
        optimizer_updates += updates
        seed_everything(SEED);validation = validate(adapter,model,valid,config,location)
        if validation["weighted_f1"] > best:
            best, selected_epoch = validation["weighted_f1"], epoch
            tensor_save(output/"checkpoint_best.pt", {"model":model.state_dict(),"epoch":epoch,
                "effective":effective,"validation":validation})
        row = {"epoch":epoch,"train":{k:v/updates for k,v in sums.items()},"validation":validation,
            "train_dialogues":len(order),"train_utterances":real_count,"train_supervised":known_count,
            "optimizer_updates":updates,"skipped_unsupervised_batches":skipped,"course_ratio":ratio,
            "selected_epoch":selected_epoch,"epoch_seconds":time.monotonic()-tick,
            "peak_gpu_bytes":torch.cuda.max_memory_allocated(),"peak_gpu_reserved_bytes":torch.cuda.max_memory_reserved()}
        history.append(row)
        elapsed = elapsed_before+time.monotonic()-begin
        tensor_save(output/"checkpoint_last.pt", {"model":model.state_dict(),"optimizer":optimizer.state_dict(),
            "rng":rng_state(),"epoch":epoch,"best":best,"selected_epoch":selected_epoch,"history":history,
            "effective":effective,"best_checkpoint_sha256":sha256(output/"checkpoint_best.pt"),"elapsed_seconds":elapsed})
        (output/"epochs.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in history))
        print(json.dumps({"dataset":config["dataset"],"model":config["model"],"objective":config["objective"],**row}),flush=True)
    saved = torch.load(output/"checkpoint_best.pt", map_location="cpu")
    model.load_state_dict(saved["model"], strict=True);seed_everything(SEED)
    selected = validate(adapter,model,valid,config,location,output/"validation_predictions.npz")
    replay_check = validation_replay(history[selected_epoch-1]["validation"], selected)
    record = {"dataset":config["dataset"],"objective":config["objective"],"model":config["model"],"seed":SEED,
        "status":STATUS,**binding,"selected_epoch":selected_epoch,"selected_validation_weighted_f1":best,
        "selected_validation":selected,"epochs_completed":len(history),"optimizer_updates":optimizer_updates,
        "checkpoint_sha256":sha256(output/"checkpoint_best.pt"),"last_checkpoint_sha256":sha256(output/"checkpoint_last.pt"),
        "effective_config_sha256":sha256(output/"effective.json"),"epochs_sha256":sha256(output/"epochs.jsonl"),
        "diagnostics_sha256":sha256(output/"gradient_diagnostics.jsonl"),"difficulty":lineage,
        "test_labels_read":False,"criterion":"validation_weighted_f1",
        "validation_replay_verified":True,"validation_replay":replay_check,
        "elapsed_seconds":elapsed_before+time.monotonic()-begin}
    dump(output/"selection.json",record)
    return record


def benchmark(adapter,model,train,config,location,output,binding):
    output.mkdir(parents=True,exist_ok=False)
    optimizer=torch.optim.Adam(model.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
    teacher=make_teacher(adapter,model,config,location);model.train()
    group=stress_groups(train,config)[0]
    durations=[];torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        batch=next(official_batches(train,group,config,location));torch.cuda.synchronize();tick=time.monotonic()
        step(adapter,model,teacher,batch,optimizer,config,output/"gradient_diagnostics.jsonl","benchmark",1,i+1)
        torch.cuda.synchronize()
        if i>=2:durations.append(time.monotonic()-tick)
    result={**binding,"phase":"benchmark","status":STATUS,"measured_steps":4,"warmup_steps":2,
        "step_seconds":durations,"mean_step_seconds":float(np.mean(durations)),
        "steps_per_second":4/sum(durations),"peak_gpu_bytes":torch.cuda.max_memory_allocated(),
        "peak_gpu_reserved_bytes":torch.cuda.max_memory_reserved(),"test_labels_read":False}
    dump(output/"benchmark_receipt.json",result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("smoke","train","difficulty","benchmark"),required=True)
    parser.add_argument("--source-root",type=Path,required=True);parser.add_argument("--private",type=Path,required=True)
    parser.add_argument("--dataset",choices=("IEMOCAP","MELD"),required=True)
    parser.add_argument("--objective",choices=("weighted_nll","legacy","ce","focal"),required=True)
    parser.add_argument("--model",choices=("m3net","cmerc"),required=True);parser.add_argument("--gpu-uuid",required=True)
    parser.add_argument("--tag",default="default");parser.add_argument("--resume",action="store_true")
    args=parser.parse_args();config=configuration(args.dataset,args.model,args.objective)
    lock=verify_source(ROOT)
    private=args.private.resolve()
    if private.is_relative_to(ROOT) or private.is_relative_to(Path(lock["mutable_repository"]).resolve()):
        raise ValueError("Private binary outputs must be outside both source worktrees")
    if args.resume and args.phase!="train":raise ValueError("Only a complete Pilot checkpoint can resume")
    if not args.tag.replace("_","").replace("-","").isalnum():raise ValueError("Unsafe benchmark tag")
    location,gpu=device(args.gpu_uuid);seed_everything(SEED)
    train,train_receipt=load_dataset(args.source_root,args.dataset,"train")
    valid,valid_receipt=load_dataset(args.source_root,args.dataset,"validation")
    inputs={"train":train_receipt,"validation":valid_receipt}
    binding={"source_lock_sha256":sha256(ROOT/"SOURCE_LOCK.json"),"source_commit":lock["git_commit"],
        "input_sha256":digest(inputs),"config_sha256":digest(config),"test_labels_read":False}
    case=case_path(private,args.dataset,args.objective);case.mkdir(parents=True,exist_ok=True)
    input_path=case/"INPUT_MANIFEST.json"
    if input_path.exists() and json.loads(input_path.read_bytes())!=inputs:raise ValueError("Input manifest changed")
    if not input_path.exists():dump(input_path,inputs)
    adapter=MatchedAvailabilityAdapter(args.model,False)
    model=adapter.build_model(args.dataset,config).to(location)
    invocation={"phase":args.phase,"dataset":args.dataset,"objective":args.objective,"model":args.model,
        "tag":args.tag,"gpu":gpu,"pid":os.getpid(),"started_at_utc":datetime.now(timezone.utc).isoformat(),**binding}
    target=private/"invocations";target.mkdir(exist_ok=True)
    invocation_path=target/f"{args.phase}_{args.dataset}_{args.objective}_{args.model}_{args.tag}_{os.getpid()}.json"
    dump(invocation_path,invocation)
    if args.phase=="smoke":result=smoke(adapter,model,train,valid,config,location,case/"smoke"/args.model,binding)
    elif args.phase=="train":result=train_pilot(adapter,model,train,valid,config,location,case,binding,resume=args.resume)
    elif args.phase=="difficulty":result=difficulty(adapter,model,train,config,location,case,binding)
    else:result=benchmark(adapter,model,train,config,location,private/"benchmark"/args.tag,binding)
    imports=capture_runtime_modules(ROOT,forbidden_project_roots=(args.source_root,),lock=lock,include_external=True)
    dump(invocation_path.with_name(invocation_path.stem+"_imports.json"),imports)
    invocation.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),result_sha256=digest(result),success=True)
    dump(invocation_path,invocation)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
