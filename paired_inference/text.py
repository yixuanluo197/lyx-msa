"""Replay the frozen COSMIC extractor on one signed Validation dialogue."""

import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
STAGE_MANIFEST = ROOT / "unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json"
STAGE_MANIFEST_SHA256 = "0dfb4b8c3335cb8616a7be0445755691961b88f710a7ef63cf06e7092addba41"
KEYS = ("dialogue_id", "utterance_id", "source_utterance_index")


def read_json(path):
    return json.loads(path.read_bytes())


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Frozen SHA-256 mismatch at {path.name}")


def resolve_path(value):
    return Path(value).expanduser().resolve()


def validate_request(request):
    dataset, dialogue = request["dataset"], request["dialogue_id"]
    if request.get("split") != "validation":
        raise ValueError("The paired text smoke only admits Canonical Validation inputs")
    if not (dataset == "IEMOCAP" and isinstance(dialogue, str) or dataset == "MELD" and type(dialogue) is int):
        raise ValueError("Unexpected canonical dataset or dialogue ID type")
    if type(request["target_source_utterance_index"]) is not int or request["target_source_utterance_index"] < 0:
        raise ValueError("The smoke requires one nonnegative target source utterance index")
    mode = request["perturbation"]
    if mode == "drop_last_whitespace_token":
        if "replacement_text" in request:
            raise ValueError("Automatic deletion does not accept a separate replacement")
    elif mode == "explicit_replacement":
        if not isinstance(request.get("replacement_text"), str):
            raise ValueError("The explicit replacement must contain raw text")
    else:
        raise ValueError("Unknown text perturbation")
    return dataset, dialogue


def edit_text(clean, request):
    if request["perturbation"] == "explicit_replacement":
        return request["replacement_text"]
    tokens = clean.split()
    # Preserve all text and spacing preceding the final token.
    return clean.rstrip()[:-len(tokens[-1])].rstrip() if len(tokens) >= 2 else clean + "."


def frozen_exporter(path):
    spec = importlib.util.spec_from_file_location("registered_cosmic_stage1_exporter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_worker(request_path, manifest_path, stage, output, gpu_uuid):
    import numpy as np

    request = read_json(request_path)
    dataset, dialogue = validate_request(request)
    verify(manifest_path, STAGE_MANIFEST_SHA256)
    expected = read_json(manifest_path)["datasets"][dataset]
    expected_export = expected["text_export"]
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.isascii() or not device.isdecimal() or device == "4":
        raise ValueError("Use one healthy physical biggpu device, with GPU 4 excluded")
    snapshot = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip().split(",")
    if (len(snapshot) != 2 or snapshot[0].strip() != gpu_uuid or int(snapshot[1].strip()) < 8000
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
        raise ValueError("The selected original V100 UUID or free-memory preflight failed")

    prep = stage / "prepared" / dataset
    assets = stage / "inputs/cosmic"
    checkpoint = stage / "runs" / dataset / "checkpoints/checkpoint_best.pt"
    canonical = stage / "inputs/canonical_split_manifest.json"
    exporter_file = stage / "code/export.py"
    verify(exporter_file, expected_export["exporter_sha256"])
    exporter = frozen_exporter(exporter_file)
    for file, digest in expected_export["tokenizer_and_upstream_extraction_sha256"].items():
        verify(assets / file, digest)
    for file, digest in expected_export["input_sha256"].items():
        if file.startswith("data-bin/") or file == "valid.inference.jsonl":
            verify(prep / file, digest)
    verify(prep / "PREPARATION_RECEIPT.json", expected["preparation_receipt_sha256"])
    verify(canonical, exporter.CANONICAL_SHA256)
    verify(checkpoint, expected["checkpoints"]["best"]["sha256"])

    split = read_json(canonical)["datasets"][dataset]["splits"]["validation"]
    dialogues = exporter.verified_dialogues(dataset, "validation", split,
                                            exporter.prepared_rows(prep / "valid.inference.jsonl"))
    rows, = [items for items in dialogues if items[0]["dialogue_id"] == dialogue]
    target, = [i for i, row in enumerate(rows)
               if row["source_utterance_index"] == request["target_source_utterance_index"]]
    edited = [dict(row) for row in rows]
    edited[target]["text"] = edit_text(rows[target]["text"], request)
    if exporter.process_text(dataset, rows[target]["text"]) == exporter.process_text(dataset, edited[target]["text"]):
        raise ValueError("The text edit disappeared in the frozen preprocessing")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import fairseq
    import torch

    runtime = (sys.version.split()[0], torch.__version__, np.__version__, fairseq.__version__)
    if runtime != exporter.RUNTIME or torch.cuda.device_count() != 1:
        raise ValueError("COSMIC replay requires the pinned Fairseq runtime and one visible GPU")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = exporter.load_model(checkpoint, prep / "data-bin", assets, "cuda")
    clean, truncated = exporter.extract(model, dataset, rows)
    clean_replay, _ = exporter.extract(model, dataset, rows)
    edited_full, edited_truncated = exporter.extract(model, dataset, edited)
    if not np.array_equal(clean["features"], clean_replay["features"]):
        raise ValueError("Frozen CUDA clean text replay is not bitwise stable")
    if any(not np.array_equal(clean[key], edited_full[key]) for key in KEYS + ("label_mask", "valid", "missing_reason")):
        raise ValueError("Text edit changed an utterance identity, label mask or validity")
    changed = clean["raw_text_sha256"] != edited_full["raw_text_sha256"]
    if np.flatnonzero(changed).tolist() != [target]:
        raise ValueError("Exactly the requested raw text row must differ")
    # RoBERTa rows are independent. A changed padding length can move non-target floating
    # point values slightly. Only the modified row is replaced in the paired feature tensor.
    intact = clean["features"][~changed]
    max_non_target_full_pass_delta = (float(np.max(np.abs(intact - edited_full["features"][~changed])))
                                      if intact.size else None)
    corrupted = clean["features"].copy()
    corrupted[target] = edited_full["features"][target]
    if np.array_equal(clean["features"][target], corrupted[target]):
        raise ValueError("The changed raw utterance did not change its frozen BOS representation")
    with output.open("xb") as stream:
        np.savez_compressed(stream, **{key: clean[key] for key in KEYS + ("utterance_index", "valid", "missing_reason")},
                            clean=clean["features"], corrupted=corrupted, changed=changed,
                            clean_text_sha256=clean["raw_text_sha256"],
                            corrupted_text_sha256=edited_full["raw_text_sha256"])
    summary = {
        "dataset": dataset, "split": "validation", "dialogue_id": dialogue, "shape": list(corrupted.shape),
        "dtype": str(corrupted.dtype), "target_source_utterance_index": request["target_source_utterance_index"],
        "perturbation": request["perturbation"], "clean_repeat_bitwise_equal": True,
        "non_target_rows_reused_bitwise": True, "max_non_target_full_edited_pass_delta": max_non_target_full_pass_delta,
        "max_target_change": float(np.max(np.abs(clean["features"][target] - corrupted[target]))),
        "truncated_utterances_clean": truncated, "truncated_utterances_edited": edited_truncated,
        "checkpoint_sha256": expected["checkpoints"]["best"]["sha256"],
        "tokenizer_and_extractor_sha256": expected_export["tokenizer_and_upstream_extraction_sha256"],
        "exporter_sha256": expected_export["exporter_sha256"], "cuda_device": torch.cuda.get_device_name(0),
        "physical_gpu_uuid": gpu_uuid, "physical_gpu_index": int(device), "runtime": list(runtime),
        "archive_sha256": file_sha256(output),
    }
    with output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def prove_archived_clean(output, archived, expected, request):
    import numpy as np

    verify(archived, expected)
    receipt = read_json(output.with_suffix(".json"))
    verify(output, receipt["archive_sha256"])
    with np.load(archived, allow_pickle=False) as archive, np.load(output, allow_pickle=False) as observed:
        indices = np.flatnonzero(archive["dialogue_id"] == request["dialogue_id"])
        if not len(indices) or any(not np.array_equal(archive[key][indices], observed[key]) for key in KEYS):
            raise ValueError("Re-extracted text rows do not align with the frozen Validation export")
        if not np.array_equal(archive["raw_text_sha256"][indices], observed["clean_text_sha256"]):
            raise ValueError("Clean texts came from a different source than the frozen Validation export")
        expected_features = archive["features"][indices]
        delta = float(np.max(np.abs(expected_features - observed["clean"])))
        return {"archive_sha256": expected, "clean_max_abs_delta": delta,
                "clean_bitwise_equal": np.array_equal(expected_features, observed["clean"])}


def run_remote(request_path, output, archived, *, host, remote_stage, remote_python, remote_pythonpath, gpu_index, gpu_uuid):
    """Return a signed archive and numerical replay evidence using the archived Fairseq environment."""
    request = read_json(request_path)
    dataset, _ = validate_request(request)
    if (not re.fullmatch(r"[A-Za-z0-9_.@-]+", host) or host.startswith("-")
            or type(gpu_index) is not int or gpu_index < 0 or gpu_index == 4
            or not re.fullmatch(r"GPU-[a-f0-9-]+", gpu_uuid)):
        raise ValueError("Invalid remote runtime or GPU identifier")
    verify(STAGE_MANIFEST, STAGE_MANIFEST_SHA256)
    expected_validation = read_json(STAGE_MANIFEST)["datasets"][dataset]["text_export"]["roles"]["validation"]["sha256"]
    verify(archived, expected_validation)
    if (output.suffix != ".npz" or output.exists() or output.with_suffix(".json").exists()
            or output.with_suffix(".replay.json").exists() or output.with_suffix(".worker.log").exists()):
        raise FileExistsError("Paired text replay requires a new local .npz output")
    output.parent.mkdir(parents=True, exist_ok=True)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host]
    remote = subprocess.check_output([*ssh, "mktemp -d"], text=True).strip()
    if not re.fullmatch(r"/tmp/[A-Za-z0-9_.-]+", remote):
        raise ValueError("The remote server did not allocate an isolated scratch directory")

    def send(source, name):
        with source.open("rb") as stream:
            subprocess.run([*ssh, f"cat > {shlex.quote(remote + '/' + name)}"], stdin=stream, check=True)

    command = "; ".join((
        "set -e", 'cd "$HOME"', f"export PYTHONPATH={shlex.quote(remote_pythonpath)}",
        f"export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu_index}",
        shlex.join([remote_python, "-B", remote + "/text.py", "worker", "--request", remote + "/request.json",
                    "--stage", remote_stage, "--manifest", remote + "/upstream.json",
                    "--output", remote + "/text.npz", "--gpu-uuid", gpu_uuid]),
    ))
    try:
        send(Path(__file__), "text.py")
        send(request_path, "request.json")
        send(STAGE_MANIFEST, "upstream.json")
        with output.with_suffix(".worker.log").open("xb") as log:
            subprocess.run([*ssh, command], stdout=log, stderr=subprocess.STDOUT, check=True)
        for source, destination in (("text.npz", output), ("text.json", output.with_suffix(".json"))):
            with destination.open("xb") as stream:
                subprocess.run([*ssh, f"cat {shlex.quote(remote + '/' + source)}"], stdout=stream, check=True)
        replay = prove_archived_clean(output, archived, expected_validation, request)
        with output.with_suffix(".replay.json").open("x", encoding="utf-8") as stream:
            json.dump(replay, stream, indent=2)
            stream.write("\n")
        return replay
    finally:
        subprocess.run([*ssh, f"rm -rf -- {shlex.quote(remote)}"], check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    caller = commands.add_parser("submit")
    for child in (worker, caller):
        child.add_argument("--request", required=True, type=resolve_path)
        child.add_argument("--output", required=True, type=resolve_path)
        child.add_argument("--gpu-uuid", required=True)
    worker.add_argument("--manifest", required=True, type=resolve_path)
    worker.add_argument("--stage", required=True, type=resolve_path)
    caller.add_argument("--archive", required=True, type=resolve_path)
    caller.add_argument("--host", required=True)
    caller.add_argument("--remote-stage", required=True)
    caller.add_argument("--remote-python", required=True)
    caller.add_argument("--remote-pythonpath", required=True)
    caller.add_argument("--gpu-index", required=True, type=int)
    args = parser.parse_args()
    if args.command == "worker":
        run_worker(args.request, args.manifest, args.stage, args.output, args.gpu_uuid)
    else:
        proof = run_remote(args.request, args.output, args.archive, host=args.host, remote_stage=args.remote_stage,
                           remote_python=args.remote_python, remote_pythonpath=args.remote_pythonpath,
                           gpu_index=args.gpu_index, gpu_uuid=args.gpu_uuid)
        print(json.dumps(proof), flush=True)


if __name__ == "__main__":
    main()
