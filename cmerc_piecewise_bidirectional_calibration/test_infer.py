"""Supplement missing independent Test pairs without opening emotion targets.

Only cached, signature-bound feature cases are used. No raw perturbation or
feature extraction is performed. A Validation freeze must precede every call.
"""

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .heldout import STATUS, validate_frozen_lock, sha256_file
from .protocol import PRIMARY, DATASETS, SEEDS

CLEAN_PROBABILITY_TOLERANCE = 1e-4
MODALITIES = ("text", "audio", "visual")


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def digest_array(value):
    x = np.ascontiguousarray(value)
    digest = hashlib.sha256(f"{x.shape}:{x.dtype.str}:".encode())
    digest.update(x.tobytes())
    return digest.hexdigest()


def key(value):
    return str(value[0]), str(value[1]), int(value[2])


def physical_identity(case):
    return str(case["mode"]), str(case["condition"]), int(case["index"]), str(case["edited_sha256"])


def _numpy(value):
    if hasattr(value, "detach"):
        if value.device.type != "cpu":
            raise ValueError("Canonical stored items must remain on CPU")
        return value.detach().numpy()
    return np.asarray(value)


def item_index(items):
    positions, orders = {}, {}
    for index, item in enumerate(items):
        if item["split"] != "test" or "labels" in item or _numpy(item["label_mask"]).any():
            raise ValueError("Test inference requires label-absent items with disabled supervision")
        order = [key((item["dialogue_id"], utterance, position)) for utterance, position in
                 zip(item["utterance_ids"], item["utterance_indices"], strict=True)]
        if not order:
            raise ValueError("Empty Test dialogue")
        for local, identity in enumerate(order):
            if identity in positions:
                raise ValueError("Repeated canonical Test key")
            positions[identity] = index, local
        orders[index] = order
    return positions, orders


def prepare_items(dataset, context):
    """Use the frozen V0 matched-availability loader's label-free Test path."""
    from audio_visual_reconstruction import downstream_data as data

    group = context["group"]
    _, manifest = data.read_manifest(Path(group["aligned"]))
    binding = context.get("test_binding") or data.lock_test_features(manifest)
    items = data.prepare("test", group["arm"], dataset, aligned=Path(group["aligned"]), test_binding=binding)
    positions, orders = item_index(items)
    expected = tuple(key(k) for k in context["keys"])
    actual = tuple(k for index in range(len(items)) for k in orders[index])
    if len(expected) != len(set(expected)) or actual != expected:
        raise ValueError("Frozen Test batch traversal differs from the original Clean archive order")
    return items, positions, orders


def assemble_case(dataset, items, roster, case, feature_arrays, *, positions=None, orders=None):
    """Copy one modality, preserving masks and the declared contextual extent."""
    import torch

    if positions is None or orders is None:
        positions, orders = item_index(items)
    target = key(case["key"])
    if target not in positions or case["mode"] not in MODALITIES:
        raise ValueError("Missing target or unregistered independent modality")
    mode = case["mode"]
    dialogue, local = positions[target]
    item, order = items[dialogue], orders[dialogue]
    first, last = int(case["start"]), int(case["stop"])
    array = feature_arrays[mode]
    if not 0 <= first < last <= len(array):
        raise ValueError("Cached feature span is outside its signed lane")
    patch = np.asarray(array[first:last])
    rows = ([key(k) for k in case["position_keys"]] if "position_keys" in case else
            [key(roster[int(i)]) for i in case["positions"]])
    if len(rows) != len(patch) or len(rows) != len(set(rows)):
        raise ValueError("Cached feature span and unique context identities differ")
    original = _numpy(item["features"][mode])
    valid = _numpy(item["valid"][mode])
    if patch.dtype != np.float32 or patch.shape[1:] != original.shape[1:] or not np.isfinite(patch).all():
        raise ValueError("Cached intervention feature shape, dtype or finiteness differs")
    if valid.dtype != np.bool_ or not valid[local]:
        raise ValueError("Intervention cannot open a frozen unavailable target")
    values = original.copy()
    contextual = dataset == "MELD" and mode == "audio"
    if contextual:
        if set(rows) != set(order):
            raise ValueError("MELD audio must replay the complete original dialogue context")
        lookup = {identity: row for row, identity in enumerate(rows)}
        values[:] = patch[[lookup[identity] for identity in order]]
        values[~valid] = 0.
    else:
        if rows != [target]:
            raise ValueError("A local modality edit changed a non-target feature row")
        values[local] = patch[0]
    changed = np.any((values != original).reshape(len(order), -1), axis=1)
    if not changed[local] or (not contextual and (changed.sum() != 1)):
        raise ValueError("Cached intervention has no effective target change or invalid dependency extent")
    if np.any(values[~valid] != 0):
        raise ValueError("Intervention changed frozen missing placeholders")
    replacement = {**item, "features": {**item["features"], mode: torch.from_numpy(values)}}
    if any(replacement["features"][other] is not item["features"][other] for other in MODALITIES if other != mode):
        raise AssertionError("An independent intervention changed another modality")
    proof = {"modality": mode, "changed_feature_rows": np.flatnonzero(changed).tolist(),
             "complete_dialogue_audio": contextual, "clean_feature_sha256": digest_array(original),
             "edited_feature_sha256": digest_array(values), "frozen_masks_unchanged": True,
             "other_modalities_unchanged": True}
    return dialogue, local, replacement, proof


def _forward_batch(model, adapter, config, device, items, lo, replacement=None):
    """Evaluate the original full batch; return all dialogue outputs once."""
    import torch
    from hybrid_feature_reproduction import train

    hi = min(len(items), lo + config["batch_size"])
    batch_items = items[lo:hi].copy()
    if replacement is not None:
        index, item = replacement
        if not lo <= index < hi:
            raise ValueError("Replacement lies outside its original batch")
        batch_items[index-lo] = item
    batch, = train.official_batches(batch_items, range(len(batch_items)), config, device)
    if (batch["split"] != "test" or batch["label_mask"].any()
            or not torch.all(batch["labels"] == -1)):
        raise ValueError("Only shape-only sentinel targets may enter blind Test inference")
    with torch.inference_mode():
        output = adapter.forward_batch(model, batch)
        logits = output["logits"]
        if logits.shape != (*batch["umask"].shape, config["classes"]):
            raise ValueError("Frozen CMERC output shape changed")
        result = {}
        for offset in range(len(batch_items)):
            selected = logits[offset, batch["umask"][offset]]
            logs = torch.log_softmax(selected, dim=-1).cpu().numpy()
            if (not np.isfinite(logs).all() or not np.allclose(
                    np.exp(logs.astype(np.float64)).sum(axis=1), 1., rtol=0, atol=2e-6)):
                raise ValueError("Frozen CMERC produced invalid Test probabilities")
            result[lo+offset] = logs
    return result


def _clean_check(reference, replay):
    if reference.shape != replay.shape or not np.isfinite(reference).all() or not np.isfinite(replay).all():
        raise ValueError("Malformed original or replayed Clean probabilities")
    p, q = np.exp(reference.astype(np.float64)), np.exp(replay.astype(np.float64))
    error = float(np.max(np.abs(p-q), initial=0.))
    if error > CLEAN_PROBABILITY_TOLERANCE or not np.array_equal(reference.argmax(1), replay.argmax(1)):
        raise ValueError("Clean Test replay differs from frozen probabilities or original Top-1")
    return error, float(np.max(np.abs(reference.astype(float)-replay), initial=0.))


def _device_receipt(device):
    import torch

    device = torch.device(device)
    result = {"device": str(device), "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda}
    if device.type == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.startswith("GPU-") or "," in visible or device.index not in (None, 0):
            raise ValueError("Bind one physical local GPU by UUID before Test inference")
        rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total",
                                        "--format=csv,noheader,nounits"], text=True).splitlines()
        matched = [tuple(part.strip() for part in row.split(",")) for row in rows if visible in row]
        if len(matched) != 1:
            raise ValueError("Visible GPU UUID is not present in the current local resource query")
        host, uuid, used, total = matched[0]
        result.update(host_gpu=int(host), gpu_uuid=uuid, memory_used_before_mib=int(used),
                      memory_total_mib=int(total), name=torch.cuda.get_device_name(device))
    return device, result


def _source_model(context, seed, device):
    from paired_inference.pipeline import load_frozen

    return load_frozen(context["group"], "cmerc", seed, device)


def run_missing(dataset, seed, context, output_prefix, device, *, max_cases=None,
                parameters_path=None, freeze_lock_path=None):
    """Run a bounded smoke or the missing-case list; no E1/GT loader is called."""
    parameters_path = parameters_path or context.get("parameters_path")
    freeze_lock_path = freeze_lock_path or context.get("freeze_lock_path")
    if parameters_path is None or freeze_lock_path is None:
        raise ValueError("A verified pre-Test Validation freeze is required")
    _, freeze = validate_frozen_lock(parameters_path, freeze_lock_path)
    freeze_sha256 = sha256_file(freeze_lock_path)
    prefix = Path(output_prefix)
    output, receipt_path = prefix.with_suffix(".jsonl"), prefix.with_suffix(".json")
    if output.exists() or receipt_path.exists():
        raise FileExistsError("Preserve previous supplementary Test inference outputs")
    if (dataset not in DATASETS or int(seed) not in SEEDS
            or dataset != context["dataset"] or int(seed) != int(context["seed"])):
        raise ValueError("Blind context belongs to another dataset or frozen Seed")
    if max_cases is not None and (not isinstance(max_cases, int) or max_cases < 1):
        raise ValueError("Technical smoke size must be a positive integer")
    expected = [case for case in context["cases"] if physical_identity(case) not in context.get("existing", {})]
    identities = [physical_identity(case) for case in expected]
    if len(identities) != len(set(identities)):
        raise ValueError("Repeated missing physical case")
    selected = expected if max_cases is None else expected[:max_cases]
    if not selected:
        raise ValueError("No missing independent Test cases were supplied")
    if any(case["mode"] not in PRIMARY or case["condition"] not in PRIMARY[case["mode"]] for case in selected):
        raise ValueError("Only the frozen independent primary conditions may be inferred")
    import torch

    device, runtime = _device_receipt(device)
    started = time.monotonic()
    items, positions, orders = prepare_items(dataset, context)
    roster = tuple(key(k) for k in context["keys"])
    reference = np.asarray(context["clean_log_probabilities"])
    if reference.shape != (len(roster), {"IEMOCAP":6, "MELD":7}[dataset]):
        raise ValueError("Original Clean Test probability archive has invalid dimensions")
    by_key = {identity: row for row, identity in enumerate(roster)}
    baseline = {(di, mode):digest_array(_numpy(item["features"][mode]))
                for di, item in enumerate(items) for mode in MODALITIES}
    model, adapter, config, _, source = _source_model(context, seed, device)
    model.eval().requires_grad_(False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    clean_cache, records, times, maximum_p_error, maximum_log_error = {}, [], [], 0., 0.
    contextual_audio_cases, maximum_changed_feature_rows = 0, 0
    # Verify the complete canonical Clean traversal, including fallback-only
    # dialogues, before any missing corrupted pair is evaluated.
    for lo in range(0, len(items), config["batch_size"]):
        clean_cache[lo] = _forward_batch(model, adapter, config, device, items, lo)
        for index, replay in clean_cache[lo].items():
            ref = reference[[by_key[k] for k in orders[index]]]
            p_error, log_error = _clean_check(ref, replay)
            maximum_p_error, maximum_log_error = max(maximum_p_error,p_error), max(maximum_log_error,log_error)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    temporary = prefix.with_suffix(".writing")
    with temporary.open("x", encoding="utf-8") as stream:
        for case in selected:
            target = key(case["key"])
            di, local, replacement, proof = assemble_case(dataset, items, roster, case, context["feature_arrays"],
                                                         positions=positions, orders=orders)
            contextual_audio_cases += int(proof["complete_dialogue_audio"])
            maximum_changed_feature_rows = max(maximum_changed_feature_rows, len(proof["changed_feature_rows"]))
            lo = di // config["batch_size"] * config["batch_size"]
            before = time.monotonic()
            replay = _forward_batch(model, adapter, config, device, items, lo, (di,replacement))[di]
            times.append(time.monotonic()-before)
            clean = reference[by_key[target]].astype(np.float64)
            changed = replay[local].astype(np.float64)
            identity = physical_identity(case)
            record = {"dataset":dataset,"split":"test","model":"cmerc","seed":int(seed),
                      "mode":identity[0],"condition":identity[1],"index":identity[2],"key":list(target),
                      "edited_sha256":identity[3],"source_sha256":case["source_sha256"],
                      "pair_id":digest_json([dataset,int(seed),identity]),
                      "clean_log_probabilities":clean.tolist(),"corrupted_log_probabilities":changed.tolist(),
                      "checkpoint_sha256":source["checkpoint_sha256"],"feature_patch_sha256":proof["edited_feature_sha256"],
                      "status":STATUS}
            stream.write(json.dumps(record, separators=(",",":"),allow_nan=False)+"\n")
            stream.flush()
            records.append(record)
    for (di, mode), digest in baseline.items():
        if digest_array(_numpy(items[di]["features"][mode])) != digest:
            raise ValueError("Blind inference mutated an original frozen input")
    if (sha256_file(freeze_lock_path) != freeze_sha256
            or sha256_file(parameters_path) != freeze["parameters_sha256"]):
        raise ValueError("Calibration freeze changed while blind predictions were running")
    temporary.replace(output)
    elapsed = time.monotonic()-started
    receipt = {"dataset":dataset,"seed":int(seed),"split":"test","model":"cmerc","status":STATUS,
               "scope":"technical_smoke" if max_cases is not None else "missing_physical_pairs",
               "phase":"smoke" if max_cases is not None else "full_missing",
               "prediction_sha256":sha256_file(output),"records":len(records),"total_missing_expected":len(expected),
               "records_sha256":sha256_file(output),"records_path":str(output.resolve()),"record_count":len(records),
               "records_canonical_sha256":digest_json(records),
               "complete_missing_set":len(records)==len(expected),"case_identities_sha256":digest_json([physical_identity(c) for c in selected]),
               "parameters_sha256":freeze["parameters_sha256"],"freeze_sealed_at_utc":freeze["sealed_at_utc"],
               "freeze_lock_sha256":freeze_sha256,"labels_accessed":False,
               "checkpoint_sha256":source["checkpoint_sha256"],"runtime":runtime,
               "clean_original_top1_exact":True,"clean_probability_max_abs_error":maximum_p_error,
               "clean_log_probability_max_abs_error":maximum_log_error,"clean_batches_replayed":len(clean_cache),
               "complete_canonical_clean_replay":True,"clean_rows_replayed":len(roster),
               "all_original_input_fingerprints_unchanged":True,"no_new_perturbations_or_features":True,
               "independent_modality_and_frozen_mask_checks":True,
               "complete_dialogue_audio_cases":contextual_audio_cases,"maximum_changed_feature_rows":maximum_changed_feature_rows,
               "supervision_accessed":False,"e1_used":False,"elapsed_seconds":elapsed,
               "q_seconds_mean":float(np.mean(times)),"q_seconds_max":float(np.max(times)),
               "q_cases_per_second":len(times)/sum(times),
               "peak_gpu_allocated_mib":float(torch.cuda.max_memory_allocated(device)/2**20) if device.type=="cuda" else 0.,
               "peak_gpu_reserved_mib":float(torch.cuda.max_memory_reserved(device)/2**20) if device.type=="cuda" else 0.}
    receipt_path.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records, receipt
