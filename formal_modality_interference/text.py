"""Execute exhaustive Validation adjective masking with the frozen COSMIC worker."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import numpy as np

if __package__:
    from paired_inference.text import STAGE_MANIFEST, STAGE_MANIFEST_SHA256, file_sha256, verify
    from text_adjective_masking_pilot import fairseq_worker as worker
    from text_adjective_masking_pilot.masking import adjective_spans, replace_spans
else:
    from fairseq_worker import AlignedBPE, RawDoc, extract, find_mask, setup, sha_text
    import fairseq_worker as worker
    from masking import adjective_spans, replace_spans

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
LOCAL = ROOT / "local"
SOURCE_COMMIT = "21e3c0b64a64ab41855c3c74bc40b56a16e04b02"
PILOT_RECEIPT = "reports/text_adjective_masking_pilot/VALIDATION_SOURCE_AND_REPLAY.json"
PILOT_STAGE = REPO / "text_adjective_masking_pilot/local/degree_guarded"
TOLERANCE = 1e-4
CONDITIONS = ("mild", "strong")


def compact_digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def complete_versions(raw, doc, aligned, mask_token):
    """Enumerate every observable span and deduplicate model-visible token sequences."""
    spans = adjective_spans(doc, aligned.piece_count)
    variants = {}
    groups = [("mild", [span]) for span in spans]
    if spans:
        groups.append(("strong", spans))
    clean_ids = [aligned.dictionary.bos(), *aligned.ids, aligned.dictionary.eos()]
    for condition, selected in groups:
        raw_edit, _ = replace_spans(raw, selected, mask_token)
        coordinates = [(span.start, span.end) for span in selected]
        edited = aligned.edited(coordinates)
        if raw_edit == raw or edited == clean_ids:
            raise ValueError("A nominal mask left the transcript or model input unchanged")
        sequence = tuple(edited)
        if sequence not in variants:
            variants[sequence] = {
                "id": f"v{len(variants) + 1:02d}", "kinds": [],
                "masked": [asdict(span) for span in selected],
                "text": raw_edit, "text_sha256": worker.sha_text(raw_edit),
                "token_sha256": compact_digest(edited),
            }
        variant = variants[sequence]
        if condition not in variant["kinds"]:
            variant["kinds"].append(condition)
    return compact_digest(clean_ids), list(variants.values())


def plan_all(dataset, raw_dialogues, engine, bpe, dictionary, pos_rows, historical_rows, eligible):
    pos = {worker.key(row): row for row in pos_rows}
    historical = {worker.key(row): row for row in historical_rows}
    ordered = {worker.key(row): row for dialogue in raw_dialogues for row in dialogue}
    if not (len(pos) == len(pos_rows) and len(historical) == len(historical_rows)
            and set(pos) == set(historical) == set(ordered) and set(eligible) <= set(ordered)):
        raise ValueError("Plan inputs must cover the same signed Validation transcript")
    mask_token, mask_id = worker.find_mask(dictionary)
    plan = []
    extras = 0
    for key, row in ordered.items():
        if key not in eligible:
            continue
        text = row["text"]
        raw_digest = worker.sha_text(text)
        if (pos[key]["text_sha256"] != raw_digest or historical[key]["original_text_sha256"] != raw_digest
                or pos[key]["split"] != "validation" or pos[key]["dataset"] != dataset):
            raise ValueError("POS or BPE plan differs from the frozen Validation transcript")
        aligned = worker.AlignedBPE(dataset, text, engine.process_text, bpe, dictionary, mask_id)
        clean_tokens, variants = complete_versions(text, worker.RawDoc(text, pos[key]["tokens"]), aligned, mask_token)
        previous = {(kind, v["text_sha256"]) for v in historical[key]["versions"] for kind in v["kinds"]
                    if kind in CONDITIONS}
        current = {(kind, v["text_sha256"]) for v in variants for kind in v["kinds"]}
        if not previous <= current or sum(k == "strong" for k, _ in current) != int(bool(variants)):
            raise ValueError("Expanded planning did not reproduce the signed core Pilot edits")
        extras += len(current - previous)
        plan.append({**dict(zip(worker.KEYS, key, strict=True)), "original_text_sha256": raw_digest,
                     "clean_token_sha256": clean_tokens, "versions": variants})
    return {"dataset": dataset, "role": "validation", "mask_token": mask_token, "mask_id": mask_id,
            "rows": plan, "additional_to_signed_capped_plan": extras}


def on_remote(args):
    request = worker.read_json(args.request)
    if (request["dataset"], request["role"]) != (args.dataset, "validation"):
        raise ValueError("This worker admits only the requested Canonical Validation dataset")
    loaded = worker.setup(Path(args.stage), args.manifest, args.dataset)
    engine, bpe, dictionary, dialogues = loaded[:4]
    eligible = {tuple(key) for key in request["eligible_keys"]}
    plan = plan_all(args.dataset, dialogues, engine, bpe, dictionary, request["pos_rows"],
                    request["historical_rows"], eligible)
    worker.write_json(args.output.with_name("plan.json"), plan)
    selected = [row for row in plan["rows"] if row["versions"]]
    worker.extract(args.dataset, dialogues, *loaded[:3], *loaded[4:], selected, args.output, args.gpu_uuid)


def read_frozen_groups(dataset):
    from text_adjective_masking_pilot.assets import open_validation
    all_groups, original = open_validation()
    source = all_groups[dataset]
    references = {}
    for item in source["items"]:
        keys = zip([item["dialogue_id"]] * len(item["utterance_ids"]), item["utterance_ids"],
                   item["utterance_indices"], strict=True)
        for key, valid, features in zip(keys, item["valid"]["text"].numpy().tolist(),
                                        item["features"]["text"].numpy(), strict=True):
            if key in references:
                raise ValueError("Duplicate frozen graph identity")
            references[key] = (bool(valid), features)
    return source["canonical_rows"], references, original["datasets"][dataset]


def program_artifacts(dataset):
    signed = subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{PILOT_RECEIPT}"], cwd=REPO)
    metadata = json.loads(signed)["validation_runs"][dataset]
    pos = PILOT_STAGE / f"{dataset}_pos_request.json"
    historical = PILOT_STAGE / f"{dataset}_plan.json"
    verify(pos, metadata["pos_requests_sha256"])
    verify(historical, metadata["pos_plan_sha256"])
    verify(STAGE_MANIFEST, STAGE_MANIFEST_SHA256)
    return pos, historical


def run_worker(args, request_path, output):
    if (not re.fullmatch(r"[A-Za-z0-9_.@-]+", args.host) or args.host.startswith("-")
            or not args.gpu_uuid or args.gpu == 4 or args.gpu < 0):
        raise ValueError("Configure a healthy physical GPU and an explicit SSH host")
    control = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.host]
    remote = subprocess.check_output([*control, "umask 077 && mktemp -d"], text=True).strip()
    if not re.fullmatch(r"/tmp/[A-Za-z0-9_.-]+", remote):
        raise ValueError("Expected a private remote scratch path")
    source_paths = {
        "formal_text.py": Path(__file__),
        "fairseq_worker.py": REPO / "text_adjective_masking_pilot/fairseq_worker.py",
        "masking.py": REPO / "text_adjective_masking_pilot/masking.py",
        "text.py": REPO / "paired_inference/text.py",
        "upstream.json": STAGE_MANIFEST,
        "request.json": request_path,
    }
    command = ["env", f"PYTHONPATH={args.pythonpath}", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
               f"CUDA_VISIBLE_DEVICES={args.gpu}", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=1",
               "CUBLAS_WORKSPACE_CONFIG=:4096:8", args.python, "-B", f"{remote}/formal_text.py",
               "worker", "--dataset", args.dataset, "--stage", args.stage, "--manifest",
               f"{remote}/upstream.json", "--request", f"{remote}/request.json", "--output",
               f"{remote}/result.npz", "--gpu-uuid", args.gpu_uuid]
    try:
        for name, path in source_paths.items():
            with path.open("rb") as stream:
                subprocess.run([*control, "umask 077 && cat > " + shlex.quote(f"{remote}/{name}")],
                               stdin=stream, check=True)
        with (output / "worker.log").open("xb") as stream:
            subprocess.run([*control, "umask 077 && " + shlex.join(command)], stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        for name in ("plan.json", "result.json", "result.npz"):
            with (output / name).open("xb") as stream:
                subprocess.run([*control, "cat -- " + shlex.quote(f"{remote}/{name}")],
                               stdout=stream, check=True)
    finally:
        subprocess.run([*control, "rm -rf -- " + shlex.quote(remote)], check=False)
    return {name: file_sha256(path) for name, path in source_paths.items() if name != "request.json"}


def verified_outputs(dataset, rows, reference, stage, checkpoint):
    receipt = worker.read_json(stage / "result.json")
    plan = worker.read_json(stage / "plan.json")
    if ((receipt["dataset"], receipt["role"], receipt["checkpoint_sha256"], plan["dataset"], plan["role"])
            != (dataset, "validation", checkpoint, dataset, "validation")
            or not (receipt["clean_repeat_bitwise"] and receipt["edited_repeat_bitwise"])):
        raise ValueError("Remote receipt does not bind the frozen checkpoint and signed Validation-only extraction")
    verify(stage / "result.npz", receipt["archive_sha256"])
    with np.load(stage / "result.npz", allow_pickle=False) as archive:
        cols = (*worker.KEYS, "version_id", "text_sha256")
        identity = list(zip(*(archive[f"edited_{k}"].tolist() for k in cols), strict=True))
        clean_keys = list(zip(*(archive[f"clean_{k}"].tolist() for k in worker.KEYS), strict=True))
        clean = archive["clean_features"]
        edited = archive["edited_features"]
    if (len(set(identity)) != len(edited) or len(set(clean_keys)) != len(clean)
            or not set(clean_keys) <= reference.keys() or len(identity) != receipt["distinct_edits"]
            or len(clean_keys) != receipt["clean_rows"]):
        raise ValueError("Worker archive keys do not uniquely bind the verified tensors")
    for name, x in (("clean", clean), ("edited", edited)):
        if x.dtype != np.float32 or x.shape[1:] != (4, 1024) or not np.isfinite(x).all():
            raise ValueError(f"Unexpected {name} frozen COSMIC output layout")
    clean_rows = dict(zip(clean_keys, clean, strict=True))
    clean_ref = np.stack([reference[key][1] for key in clean_keys])
    replay_error = float(np.max(np.abs(clean.astype(np.float64) - clean_ref), initial=0.0))
    if replay_error > TOLERANCE:
        raise ValueError(f"Clean COSMIC Validation feature replay exceeds frozen tolerance: {replay_error:.9g}")
    versions = dict(zip(identity, range(len(identity)), strict=True))
    planned = {worker.key(r): r for r in plan["rows"]}
    records = []
    admitted_versions = set()
    for row in rows:
        key = worker.key(row)
        raw_digest = worker.sha_text(row["text"])
        eligible = row["label"] is not None and reference[key][0]
        if eligible != (key in planned):
            raise ValueError("Remote input selection does not bind the local signed Validation mask")
        planned_row = planned.get(key, {})
        plan_versions = planned_row.get("versions", ())
        if planned_row and raw_digest != planned_row["original_text_sha256"]:
            raise ValueError("Planned source transcript changed")
        for condition in CONDITIONS:
            good = 0
            for variant in plan_versions:
                if condition not in variant["kinds"]:
                    continue
                identity_key = (*key, variant["id"], variant["text_sha256"])
                pos = versions[identity_key]
                changed = not np.array_equal(edited[pos], clean_rows[key])
                records.append({
                    "key": list(key), "condition": condition, "valid": changed,
                    "reason": "" if changed else "unchanged_frozen_feature",
                    "clean_sha256": raw_digest, "edited_sha256": variant["text_sha256"],
                    "clean_input_sha256": planned_row["clean_token_sha256"],
                    "edited_input_sha256": variant["token_sha256"], "feature_keys": [list(key)] if changed else [],
                    "version_id": variant["id"], "start": pos if changed else None,
                    "stop": pos + 1 if changed else None,
                })
                if changed:
                    good += 1
                    admitted_versions.add(identity_key)
            if not any(condition in variant["kinds"] for variant in plan_versions):
                reason = ("unknown_label" if row["label"] is None else "frozen_text_missing" if not reference[key][0]
                          else "no_observable_adjective")
                records.append({
                    "key": list(key), "condition": condition, "valid": False, "reason": reason,
                    "clean_sha256": raw_digest, "edited_sha256": "", "start": None, "stop": None,
                    "feature_keys": [],
                })
    if admitted_versions != set(versions):
        raise ValueError("Extracted text inputs contain unexplained or unchanged variants")
    k = defaultdict(Counter)
    for r in records:
        k[r["condition"]][tuple(r["key"])] += int(r["valid"])
    coverage = {condition: dict(sorted(Counter(items.values()).items())) for condition, items in k.items()}
    return edited, records, {"clean_feature_max_abs_error": replay_error, "clean_feature_tolerance": TOLERANCE,
                              "clean_reference_rows": len(clean_keys), "k_histogram": coverage,
                              "model_visible_dedup_verified": True, "extracted_physical_edits": len(versions),
                              "clean_repeat_bitwise": True, "edited_repeat_bitwise": True,
                              "worker_receipt": receipt, "plan_sha256": file_sha256(stage / "plan.json"),
                              "capped_plan_additions": plan["additional_to_signed_capped_plan"]}


def run(args):
    rows, reference, original = read_frozen_groups(args.dataset)
    if set(reference) != {worker.key(r) for r in rows}:
        raise ValueError("Canonically aligned raw and frozen text rows differ")
    pos, historical = program_artifacts(args.dataset)
    stage = LOCAL / f"text_run_{args.dataset}"
    stage.mkdir(mode=0o700)
    request_path = stage / "request.json"
    worker.write_json(request_path, {
        "dataset": args.dataset, "role": "validation", "pos_rows": worker.read_json(pos)["rows"],
        "historical_rows": worker.read_json(historical)["rows"],
        "eligible_keys": [worker.key(r) for r in rows if r["label"] is not None and reference[worker.key(r)][0]],
    })
    tool_hashes = run_worker(args, request_path, stage)
    features, records, qc = verified_outputs(args.dataset, rows, reference, stage, original["cosmic_checkpoint_sha256"])
    summary = {
        "dataset": args.dataset, "role": "validation", "modality": "text", "records": records, "qc": qc,
        "source_commit": SOURCE_COMMIT, "test_inputs_opened": False, "human_review": "PENDING_HUMAN_REVIEW",
        "pos_request_sha256": file_sha256(pos), "pilot_plan_sha256": file_sha256(historical),
        "code_sha256": tool_hashes, "canonical_clean_sha256": original["cosmic_text_validation_sha256"],
        "gpu_uuid": args.gpu_uuid,
    }
    temp_array = stage / "publish.npy"
    with temp_array.open("xb") as stream:
        np.save(stream, features, allow_pickle=False)
    summary["feature_sha256"] = file_sha256(temp_array)
    temp_index = stage / "publish.json"
    worker.write_json(temp_index, summary)
    os.replace(temp_array, LOCAL / f"{args.dataset}_text.npy")
    os.replace(temp_index, LOCAL / f"{args.dataset}_text.json")
    print(json.dumps({k: v for k, v in qc.items() if k != "worker_receipt"}, indent=2))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    remote = commands.add_parser("worker")
    local = commands.add_parser("run")
    for command in (local, remote):
        command.add_argument("--dataset", choices=("IEMOCAP", "MELD"), required=True)
        command.add_argument("--stage", required=True)
        command.add_argument("--gpu-uuid", required=True)
    for field in ("manifest", "request", "output"):
        remote.add_argument(f"--{field}", type=Path, required=True)
    for field in ("python", "pythonpath", "host"):
        local.add_argument(f"--{field}", required=True)
    local.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    (on_remote if args.command == "worker" else run)(args)


if __name__ == "__main__":
    cli()
