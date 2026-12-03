"""Train and recompute paired IEMOCAP curriculum using only Train and Validation."""
import argparse
from importlib import import_module
from pathlib import Path

import torch

from downstream_v2 import run as v2
from downstream_v2.evaluate import load_selected, selection as v2_selection
from extractor_reconstruction_v2.full_generation.store import REPO, read_json, sha256, write_json

from . import data


DATASET = "IEMOCAP"
ARMS = {"c100": 100, "denseface": 342}
MODELS = ("m3net", "cmerc")
SEEDS = tuple(read_json(v2.PROTOCOL)["seeds"])
OBSERVATION = "shared"
ALIGNMENT_FILENAME = "ALIGNMENT_RECEIPT.json"


def configuration(arm, model, seed):
    if arm not in ARMS or model not in MODELS or seed not in SEEDS:
        raise ValueError("Run is outside the paired IEMOCAP protocol")
    protocol = read_json(v2.PROTOCOL)
    return {**protocol["base"], **protocol["dataset"][DATASET], "dataset": DATASET,
            "arm": arm, "visual_observation": OBSERVATION, "visual": ARMS[arm],
            "model": model, "seed": seed}


def adapter_for(model):
    if model not in MODELS:
        raise ValueError("Unregistered model")
    return import_module(f"downstream_v2.{model}_adapter")


def run_dir(root, arm, model, seed):
    return root / arm / "runs" / f"{model}_{DATASET}_{seed}"


def smoke_receipt(root, arm, model):
    return root / arm / "smoke" / f"{model}_{DATASET}_{SEEDS[0]}" / "smoke_receipt.json"


def difficulty_path(root, arm, seed):
    return root / arm / "difficulty" / DATASET / f"{seed}.json"


def alignment_sha(aligned):
    actual = sha256(aligned / ALIGNMENT_FILENAME)
    if (aligned / "ALIGNMENT_RECEIPT.sha256").read_text().split()[0] != actual:
        raise ValueError("Alignment manifest digest differs from its sealed SHA-256")
    return actual


def configuration_with_provenance(arm, model, seed, aligned):
    return {**configuration(arm, model, seed), "alignment_manifest_sha256": alignment_sha(aligned)}


def source_hashes():
    directory = Path(__file__).resolve().parent
    files = (directory / "data.py", directory / "train.py",
             REPO / "extractor_reconstruction_v2/full_generation/store.py",
             REPO / "extractor_reconstruction_v2/full_generation/training_inputs.py")
    return {**v2.source_hashes(), **{path.relative_to(REPO).as_posix(): sha256(path) for path in files}}


def selection(root, arm, model, seed, manifest, aligned):
    """Select by Validation, rehash weights/history and bind identity to the visual arm."""
    expected = configuration_with_provenance(arm, model, seed, aligned)
    checkpoint, receipt = v2_selection(root / arm, model, DATASET, seed, sha256(manifest))
    effective = read_json(checkpoint.parent / "effective.json")
    if any(effective.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Checkpoint configuration does not match {arm}/{model}/{seed}")
    if effective.get("started_from_baseline_weights") is not False:
        raise ValueError("Controlled arm must start from fresh random weights")
    return checkpoint, receipt


def _difficulty_identity(args):
    return {"arm": args.arm, "visual_observation": OBSERVATION,
            "alignment_manifest_sha256": alignment_sha(args.aligned)}


def _verify_difficulty(args):
    teacher, selected = selection(args.root, args.arm, "m3net", args.seed, args.manifest, args.aligned)
    record = read_json(args.difficulty)
    expected = {**_difficulty_identity(args), "m3net_checkpoint_path": str(teacher.resolve()),
                "m3net_checkpoint_sha256": selected["checkpoint_sha256"],
                "m3net_validation_selection_sha256": sha256(teacher.parent / "selection.json"),
                "dataset": DATASET, "seed": args.seed, "model": "m3net", "role": "train",
                "test_labels_read": False}
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("Difficulty must originate from the new same-arm, same-seed M³Net")


@torch.no_grad()
def _generate_difficulty(args, adapter, network, config, location, load):
    for arm in ARMS:
        for seed in SEEDS:
            selection(args.root, arm, "m3net", seed, args.manifest, args.aligned)
    from downstream_v2.cmerc_adapter import difficulty_batch

    checkpoint, receipt = selection(args.root, args.arm, args.model, args.seed, args.manifest, args.aligned)
    model = load_selected(network, checkpoint, receipt)
    items = load(args.runtime, args.manifest, DATASET, "train")
    entries = []
    for batch in v2.batches(items, range(len(items)), {**config, "batch_size": 1}, location):
        scores = difficulty_batch(model, batch, adapter.forward_batch(model, batch), forward_fn=adapter.forward_batch)
        if any(not torch.isfinite(scores[name]).all() for name in ("score", "rank_modal", "rank_context")):
            raise ValueError("Non-finite original CMERC difficulty or component")
        entries.append({"id": batch["dialogue_ids"][0], "utterances": int(batch["umask"].sum()),
                        "difficulty": float(scores["score"][0]), "modality_rank": float(scores["rank_modal"][0]),
                        "context_rank": float(scores["rank_context"][0])})
    if len(entries) != 108 or [row["id"] for row in entries] != [item["dialogue_id"] for item in items]:
        raise ValueError("Difficulty requires all Canonical Train dialogues in order")
    path = difficulty_path(args.root, args.arm, args.seed)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {**_difficulty_identity(args), "model": "m3net", "dataset": DATASET,
                     "seed": args.seed, "role": "train", "feature_manifest_sha256": sha256(args.manifest),
                     "m3net_checkpoint_path": str(checkpoint.resolve()), "m3net_checkpoint_sha256": receipt["checkpoint_sha256"],
                     "m3net_validation_selection_sha256": sha256(checkpoint.parent / "selection.json"),
                     "dialogue_batch_size": 1, "test_labels_read": False, "dialogues": entries})
    print(str(path), len(entries), sha256(path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "difficulty"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--host-gpu", type=int, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--runtime", type=Path, default=v2.FEATURES)
    parser.add_argument("--manifest", type=Path, default=v2.MANIFEST)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.dataset = DATASET
    args.aligned = args.aligned or args.root / "aligned"
    if args.stage == "smoke" and args.seed != SEEDS[0]:
        parser.error("Smoke uses the first fixed seed")
    if args.stage == "difficulty" and args.model != "m3net":
        parser.error("Difficulty uses the paired M³Net")
    if args.stage != "train" and args.resume:
        parser.error("Only training can resume")
    if sha256(args.manifest) != read_json(v2.PROTOCOL)["feature_manifest_sha256"]:
        raise ValueError("Accepted V2 text/audio manifest changed")
    config = configuration_with_provenance(args.arm, args.model, args.seed, args.aligned)
    location, gpu = v2.device(args.host_gpu, args.gpu_uuid)
    v2.seed_everything(args.seed)
    adapter = adapter_for(args.model)
    model = adapter.build_model(DATASET, config).to(location)

    def load(runtime, manifest, dataset, role):
        if dataset != DATASET or role not in ("train", "validation"):
            raise ValueError("Training and difficulty cannot access Test inputs")
        return data.prepare(role, args.arm, observation=OBSERVATION, aligned=args.aligned,
                            runtime=runtime, manifest=manifest)

    if args.stage == "difficulty":
        _generate_difficulty(args, adapter, model, config, location, load)
        return
    args.smoke_receipt = smoke_receipt(args.root, args.arm, args.model)
    if args.stage == "smoke":
        args.output = args.smoke_receipt.parent
        v2.smoke(args, adapter, model, config, location, gpu, prepare=load, code_hashes=source_hashes)
        return
    args.output = run_dir(args.root, args.arm, args.model, args.seed)
    proof = read_json(args.smoke_receipt)
    smoke_config = configuration_with_provenance(args.arm, args.model, SEEDS[0], args.aligned)
    if (any(proof.get(key) != value for key, value in smoke_config.items())
            or proof.get("code_sha256") != source_hashes() or proof.get("role_access") != ["train", "validation"]
            or proof.get("test_labels_read") is not False):
        raise ValueError("Smoke must cover this exact code, arm and feature alignment")
    args.difficulty = None
    if args.model == "cmerc":
        args.difficulty = difficulty_path(args.root, args.arm, args.seed)
        _verify_difficulty(args)
    v2.train_full(args, adapter, model, config, location, gpu, prepare=load, code_hashes=source_hashes)


if __name__ == "__main__":
    main()
