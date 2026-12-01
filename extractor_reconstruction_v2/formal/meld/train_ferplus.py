"""Train the exact V2 DenseFace backbone with only FER+ Training and PublicTest."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import random
import shutil
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "meld"))
from denseface import DenseFace, save_npz_state, sha256_file


def read_ferplus(pixels, votes, recipe):
    for name, path in (("fer2013_pixels", pixels), ("ferplus_annotations", votes)):
        if sha256_file(path) != recipe[name]["sha256"]:
            raise ValueError(f"Unexpected input SHA-256 for {name}")
    roles = recipe["split_rows_before_filter"]
    total = sum(roles.values())
    counts, skipped = Counter(), Counter()
    images = {role: [] for role in roles}
    labels = {role: [] for role in roles}
    names = recipe["ferplus_annotations"]["order"]
    with pixels.open(newline="", encoding="utf-8-sig") as image_file, votes.open(newline="", encoding="utf-8-sig") as vote_file:
        pairs = zip(csv.DictReader(image_file), csv.DictReader(vote_file))
        for index, (image, vote) in enumerate(islice(pairs, total)):
            role = "Training" if index < roles["Training"] else "PublicTest"
            if image["Usage"].strip() != role or vote["Usage"].strip() != role:
                raise ValueError(f"Unexpected usage at source row {index}")
            counts[role] += 1
            counts_by_class = [int(vote[name] or 0) for name in names]
            if any(value < 0 for value in counts_by_class):
                raise ValueError(f"Negative label votes at {index}")
            winner = int(np.argmax(counts_by_class))
            if not any(counts_by_class) or winner >= 8:
                skipped[role] += 1
                continue
            row = np.fromstring(image["pixels"], sep=" ", dtype=np.uint8)
            if row.size != 48 * 48:
                raise ValueError(f"Invalid image shape at {index}")
            images[role].append(row.reshape(48, 48))
            labels[role].append(winner)
    if dict(counts) != roles or any(set(values) != set(range(8)) for values in labels.values()):
        raise ValueError("Expected every image row and all eight classes in allowed FER+ roles")
    evidence = {role: {"input_rows": count, "kept": len(labels[role]), "skipped": skipped[role],
                       "label_support": np.bincount(labels[role], minlength=8).tolist()}
                for role, count in counts.items()}
    train_pixels = {sha256(pixels.tobytes()).digest() for pixels in images["Training"]}
    selector = torch.tensor([sha256(pixels.tobytes()).digest() not in train_pixels
                             for pixels in images["PublicTest"]], dtype=torch.bool)
    if set(np.asarray(labels["PublicTest"])[selector.numpy()].tolist()) != set(range(8)):
        raise ValueError("Every class must be available for clean Validation selection")
    evidence["PublicTest"]["selection_rows"] = int(selector.sum())
    evidence["PublicTest"]["exact_training_pixel_duplicates_excluded_from_selection"] = int((~selector).sum())
    packaged = {
        role: (torch.from_numpy(np.stack(images[role]))[:, None], torch.tensor(labels[role]))
        for role in roles
    }
    return packaged, selector, evidence


def score_matrix(matrix):
    tp = torch.diag(matrix).double()
    support = matrix.sum(1)
    denominator = support + matrix.sum(0)
    f1 = 2 * tp / denominator.clamp(min=1)
    return {"accuracy": float(tp.sum() / support.sum()), "macro_f1": float(f1.mean()),
            "weighted_f1": float((f1 * support).sum() / support.sum()),
            "per_class_f1": f1.tolist(), "support": support.tolist(), "confusion": matrix.tolist()}


def augment(images, size, pad, flip_probability):
    count = len(images)
    if pad:
        padded = F.pad(images[:, None], (pad,) * 4, mode="reflect")[:, 0]
        offsets = torch.randint(2 * pad + 1, (2, count, 1), device=images.device)
        base = torch.arange(size, device=images.device)
        images = padded[torch.arange(count, device=images.device)[:, None, None],
                        (offsets[0] + base)[:, :, None], (offsets[1] + base)[:, None, :]]
    mirrored = torch.rand(count, device=images.device) < flip_probability
    return torch.where(mirrored[:, None, None], images.flip(-1), images)


def run_epoch(model, pictures, target, recipe, optimizer, scaler, selection_mask=None):
    training = optimizer is not None
    model.train(training)
    count = len(pictures)
    chunks = (torch.randperm(count, device=pictures.device) if training
              else torch.arange(count, device=pictures.device)).split(recipe["batch_size"])
    sums = torch.zeros((), device=pictures.device)
    matrix = torch.zeros((8, 8), dtype=torch.long, device=pictures.device)
    if selection_mask is not None:
        selection_matrix = torch.zeros_like(matrix)
    size = recipe["input_size"]
    mean, std = (recipe["gray_normalization"][key] for key in ("mean", "std"))
    augment_recipe = recipe["augment_train"]
    for indices in chunks:
        with torch.set_grad_enabled(training):
            images = F.interpolate(pictures[indices].float(), (size, size), mode="bilinear", align_corners=False)
            if training:
                images = augment(images[:, 0], size, augment_recipe["reflect_pad"],
                                 augment_recipe["random_horizontal_flip"])[:, None]
                optimizer.zero_grad(set_to_none=True)
            images = ((images - mean) / std).contiguous(memory_format=torch.channels_last)
            labels = target[indices]
            with torch.cuda.amp.autocast(enabled=training, dtype=torch.float16):
                logits = model(images)
                loss = F.cross_entropy(logits.float(), labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        sums += loss.detach() * len(indices)
        pairs = labels * 8 + logits.detach().argmax(1)
        matrix += torch.bincount(pairs, minlength=64).reshape(8, 8)
        if selection_mask is not None:
            selection_matrix += torch.bincount(pairs[selection_mask[indices]], minlength=64).reshape(8, 8)
    result = {**score_matrix(matrix.cpu()), "loss": float(sums / count)}
    if selection_mask is not None:
        result["without_Training_pixel_duplicates"] = score_matrix(selection_matrix.cpu())
    return result


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".pending")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main(args):
    recipe = json.loads(args.config.read_bytes())
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Bind the training process to a single preverified GPU")
    seed = recipe["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    data, selection_mask, split_evidence = read_ferplus(args.pixels, args.annotations, recipe)
    device = torch.device("cuda")
    data = {role: (pixels.to(device), target.to(device)) for role, (pixels, target) in data.items()}
    selection_mask = selection_mask.to(device)
    model = DenseFace().to(device=device, memory_format=torch.channels_last)
    optimizer_recipe, schedule_recipe = recipe["optimizer"], recipe["scheduler"]
    optimizer = torch.optim.Adam(model.parameters(), lr=optimizer_recipe["learning_rate"],
                                 weight_decay=optimizer_recipe["weight_decay"], foreach=True)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, **schedule_recipe)
    scaler = torch.cuda.amp.GradScaler()
    model_path = HERE.parents[1] / "meld/denseface.py"
    history, best, last = [], -1.0, None
    anchor = {"recipe_sha256": sha256_file(args.config), "trainer_sha256": sha256_file(__file__),
              "backend_sha256": sha256_file(model_path), "split_policy": split_evidence,
              "training_scope": list(data), "excluded_roles": ["PrivateTest", "MELD"],
              "device_index": os.environ.get("CUDA_VISIBLE_DEVICES"), "hardware_uuid": args.gpu_uuid,
              "torch": str(torch.__version__), "numpy": str(np.__version__),
              "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    write_json(output / "run_start.json", anchor)
    print(json.dumps(anchor), flush=True)

    for epoch in range(1, recipe["epochs"] + 1):
        t0 = monotonic()
        lr = optimizer.param_groups[0]["lr"]
        train = run_epoch(model, *data["Training"], recipe, optimizer, scaler)
        val = run_epoch(model, *data["PublicTest"], recipe, None, None, selection_mask)
        history.append({"epoch": epoch, "learning_rate": lr, "train": train, "validation": val,
                        "seconds": monotonic() - t0})
        print(json.dumps(history[-1], allow_nan=False), flush=True)
        metric = val["without_Training_pixel_duplicates"]["macro_f1"]
        if metric > best:
            best = metric
            weights = output / f"selected_epoch_{epoch:03d}.npz"
            save_npz_state(model, weights)
            last = (epoch, weights)
        schedule.step()
        stage = output / "last_state.pending"
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": schedule.state_dict(), "grad_scaler": scaler.state_dict(),
                    "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state_all()}, stage)
        stage.replace(output / "last_state.pt")
        write_json(output / "history.json", history)
        if epoch - last[0] >= recipe["early_stop_patience"]:
            break

    epoch, selected = last
    frozen = output / "denseface_ferplus_frozen.npz"
    shutil.copyfile(selected, frozen)
    write_json(output / "training_receipt.json", {**anchor, "state": "training_completed",
               "input_sha256": {"images": recipe["fer2013_pixels"]["sha256"],
                                "labels": recipe["ferplus_annotations"]["sha256"]},
               "class_order": recipe["ferplus_annotations"]["order"][:8],
               "selected_epoch": epoch, "epochs_completed": len(history),
               "selection_metric": recipe["selection_metric"],
               "selected_validation": history[epoch - 1]["validation"]["without_Training_pixel_duplicates"],
               "selected_validation_official": history[epoch - 1]["validation"],
               "history_sha256": sha256_file(output / "history.json"),
               "weight_sha256": sha256_file(frozen),
               "last_state_sha256": sha256_file(output / "last_state.pt")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pixels", "annotations", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    main(parser.parse_args())
