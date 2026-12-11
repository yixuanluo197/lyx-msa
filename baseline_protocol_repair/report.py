"""Validate private Phase 2 receipts and publish aggregate Validation results.

This module imports no ML framework, loads no checkpoint tensors, and never
opens prediction/feature archives. Checkpoint bytes are only SHA-256 hashed.
"""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from .protocol import SEED, STATUS, choose_meld, configuration, jobs
from .provenance import sha256, verify_source

METRICS = ("weighted_f1", "macro_f1", "accuracy", "ece", "nll")
COUNTS = {"IEMOCAP": {"train": (5163, 5112), "validation": (647, 646)},
          "MELD": {"train": (9989, 9989), "validation": (1109, 1109)}}
REPORTS = ("PILOT_RESULTS.csv", "PER_SEED_VALIDATION.csv", "LOSS_GRADIENT_DIAGNOSTIC.csv",
           "LOSS_COMPARISON.md", "FINAL_REPORT.md", "IMPLEMENTATION_CHANGES.md",
           "SOURCE_HASH_MANIFEST.json")


def _load(path):
    return json.loads(Path(path).read_text())


def _lines(path):
    with Path(path).open() as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Empty JSONL row: {path}:{index}")
            yield json.loads(line)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, name, *, minimum=None, maximum=None):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"Nonfinite/non-numeric {name}")
    _require(minimum is None or value >= minimum, f"Negative/out-of-range {name}")
    _require(maximum is None or value <= maximum, f"Out-of-range {name}")
    return value


def _count(value, name):
    _number(value, name, minimum=0)
    _require(isinstance(value, int) and not isinstance(value, bool), f"Noninteger {name}")
    return value


def _hash_file(path, expected):
    _require(isinstance(expected, str) and len(expected) == 64, f"Invalid digest: {path}")
    _require(sha256(path) == expected, f"Changed receipt/artifact: {path}")


def _binding(record, expected):
    _require(all(record.get(k) == v for k, v in expected.items()), "Source/input/config lineage changed")
    _require(record.get("test_labels_read") is False, "Missing Train/Validation-only receipt")


def public_input_manifest(value):
    """Accept only the explicit aggregate loader schema, never sample records."""
    _require(set(value) == {"train", "validation"}, "Unexpected dataset roles")
    scalar_keys = {"dataset", "role", "group", "runtime_av_arm", "visual", "phase1_evidence_sha256",
                   "rows", "dialogues", "known_supervised_rows", "unknown_context_rows",
                   "unknown_supervised_rows", "published_order_preserved", "timestamps_resorted",
                   "all_real_context_positions_retained", "official_and_rebuilt_validity_preserved",
                   "official_feature_values_decoded", "official_feature_values_as_inputs",
                   "test_archives_opened", "feature_files_modified"}
    for role, receipt in value.items():
        _require(set(receipt) == scalar_keys | {"metadata", "sources", "supervised_label_counts"},
                 "Unrecognized input fields could contain private sample data")
        _require(all(not isinstance(receipt[k], (list, dict)) for k in scalar_keys), "Nonaggregate input value")
        ds = receipt["dataset"]
        _require(ds in COUNTS and receipt["role"] == role, "Dataset/role mismatch")
        total, known = COUNTS[ds][role]
        _require((receipt["rows"], receipt["known_supervised_rows"], receipt["unknown_context_rows"],
                  receipt["unknown_supervised_rows"]) == (total, known, total-known, 0), "Canonical count/mask changed")
        for flag in ("published_order_preserved", "all_real_context_positions_retained",
                     "official_and_rebuilt_validity_preserved"):
            _require(receipt[flag] is True, f"Missing preserved protocol: {flag}")
        for flag in ("timestamps_resorted", "official_feature_values_decoded", "official_feature_values_as_inputs",
                     "test_archives_opened", "feature_files_modified"):
            _require(receipt[flag] is False, f"Disallowed input behavior: {flag}")
        _require(receipt["visual"] == "V0" and receipt["group"] ==
                 ("D" if ds == "IEMOCAP" else "MinMax_B_Visual_V0"), "Wrong feature baseline")
        labels = receipt["supervised_label_counts"]
        _require(isinstance(labels, list) and len(labels) == (6 if ds == "IEMOCAP" else 7), "Not aggregate class counts")
        _require(sum(_count(n, "class support") for n in labels) == known, "Class count denominator mismatch")
        meta = receipt["metadata"]
        _require(set(meta) == {"path", "sha256", "decoded_members"} and
                 all(isinstance(x, str) for x in meta["decoded_members"]) and
                 len(meta["decoded_members"]) < 50, "Nonaggregate metadata")
        _require(set(receipt["sources"]) == {"text", "audio", "visual"}, "Missing reconstructed modalities")
        for source in receipt["sources"].values():
            _require(set(source) == {"path", "sha256", "effective_values_sha256", "shape", "valid_rows"},
                     "Nonaggregate feature source")
            _require(isinstance(source["shape"], list) and len(source["shape"]) <= 4
                     and all(isinstance(n, int) for n in source["shape"]) and source["shape"][0] == total,
                     "Invalid aggregate feature shape")
            _number(source["valid_rows"], "valid rows", minimum=0, maximum=total)
    return value


def _replay_certificate(receipt, expected=None, actual=None):
    _require(receipt.get("validation_replay_verified") is True, "Missing Validation replay verification")
    check = receipt["validation_replay"]
    approximate = {"ece", "nll", "classification_batch_mean"}
    _require(check["absolute_tolerance"] == 1e-6 and check["relative_tolerance"] == 0,
             "Validation replay tolerance changed")
    deltas = check["metric_absolute_deltas"]
    _require(set(deltas) == approximate and
             all(isinstance(d, (int, float)) and math.isfinite(d) and 0 <= d <= 1e-6 for d in deltas.values())
             and check["max_absolute_metric_delta"] == max(deltas.values()), "Invalid Validation replay deltas")
    actual = receipt["selected_validation"] if actual is None and "selected_validation" in receipt else actual
    if actual is not None:
        _require(check["exact_fields"] == sorted(set(actual)-approximate), "Replay exact-field scope changed")
    if expected is not None:
        _require(expected.keys() == actual.keys(), "Replay schema changed")
        for name in actual:
            if name in approximate:
                _require(abs(expected[name]-actual[name]) == deltas[name], "Replay delta does not match epoch metrics")
            else:
                _require(expected[name] == actual[name], f"Selected checkpoint exact metric changed: {name}")


def _validation(metrics, dataset):
    for name in METRICS:
        _number(metrics[name], name, minimum=0, maximum=None if name == "nll" else 1)
    total, known = COUNTS[dataset]["validation"]
    _require((metrics["known"], metrics["canonical_rows"], metrics["unknown_context_rows"]) ==
             (known, total, total-known), "Validation denominator/context changed")
    confusion = metrics["confusion"]
    classes = 6 if dataset == "IEMOCAP" else 7
    _require(len(confusion) == classes and all(len(row) == classes for row in confusion), "Confusion dimensions changed")
    _require(sum(_count(x, "confusion support") for row in confusion for x in row) == known,
             "Confusion denominator changed")


def aggregate_diagnostics(path, dataset, objective, model, epochs):
    """Aggregate one job by epoch/component; require every optimizer update."""
    groups, seen = defaultdict(list), set()
    components = {"classification", "loss"} if model == "m3net" else {
        "classification", "loss", "rank", "modal_contrast", "context_contrast"}
    for record in _lines(path):
        _require(all(record.get(k) == v for k, v in {
            "dataset": dataset, "objective": objective, "model": model, "seed": SEED,
            "status": STATUS, "phase": "train"}.items()), "Diagnostic job/scope mismatch")
        epoch, batch, component = record["epoch"], record["batch"], record["component"]
        _require(epoch in range(1, len(epochs)+1) and component in components and
                 isinstance(batch, int) and batch > 0, "Diagnostic epoch/component/batch invalid")
        key = (epoch, batch, component)
        _require(key not in seen, "Duplicate diagnostic row")
        seen.add(key)
        _require(record["loss_finite"] is True and record["gradient_finite"] is True,
                 "Nonfinite training loss or gradient")
        _require(record["gradient_domain"] == "all_trainable_model_parameters", "Partial gradient diagnostic")
        for name in ("raw_loss", "scale", "scaled_loss", "raw_gradient_l2", "scaled_gradient_l2"):
            _number(record[name], name, minimum=0 if "gradient" in name else None)
        _require(math.isclose(record["raw_loss"]*record["scale"], record["scaled_loss"], rel_tol=1e-9, abs_tol=1e-12)
                 and math.isclose(abs(record["scale"])*record["raw_gradient_l2"], record["scaled_gradient_l2"],
                                  rel_tol=1e-9, abs_tol=1e-12), "Incorrect scaled loss/gradient")
        for name in ("eligible_samples", "positive_support", "negative_support", "real_utterances",
                     "supervised_utterances", "canonical_unknown_real_utterances", "trainable_parameter_tensors",
                     "gradient_parameter_tensors", "unused_parameter_tensors", "gradient_parameter_values"):
            _count(record[name], name)
        _require(record["positive_support"] + record["negative_support"] == record["eligible_samples"],
                 "Incorrect positive/negative supports")
        _require(record["supervised_utterances"] + record["canonical_unknown_real_utterances"] ==
                 record["real_utterances"], "Unknown context support mismatch")
        _require(record["gradient_parameter_tensors"]+record["unused_parameter_tensors"] ==
                 record["trainable_parameter_tensors"], "Gradient parameter inventory mismatch")
        views = record["view_support"]
        if component in {"classification", "loss"}:
            _require(not views and record["eligible_samples"] == record["supervised_utterances"],
                     "Unknown context entered classification/total-loss eligibility")
        else:
            wanted = {"text", "audio", "visual", "intra", "inter"} if component == "rank" else (
                {"text", "audio", "visual"} if component == "modal_contrast" else {"intra", "inter"})
            _require(set(views) == wanted and sum(v["eligible"] for v in views.values()) == record["eligible_samples"],
                     "Auxiliary view scope/eligibility changed")
        cfg = configuration(dataset, model, objective)
        scale = {"rank": cfg["rank_weight"], "modal_contrast": cfg["mscl_weight"],
                 "context_contrast": cfg["cscl_weight"]}.get(component, 1)
        _require(record["scale"] == scale, "Auxiliary loss weight changed")
        for view in views.values():
            _require(view["canonical_unknown_eligible"] == 0, "Unknown canonical label entered an auxiliary objective")
            _require(view["positive"]+view["negative"] == view["eligible"], "Incorrect view supports")
        groups[epoch, component].append(record)
    rows = []
    for epoch in range(1, len(epochs)+1):
        batch_sets = []
        for component in sorted(components):
            records = groups[epoch, component]
            _require(len(records) == epochs[epoch-1]["optimizer_updates"], "Missing optimizer/component diagnostics")
            batch_sets.append({r["batch"] for r in records})
            row = {"dataset": dataset, "objective": objective, "model": model, "seed": SEED,
                   "epoch": epoch, "component": component, "batches": len(records), "status": STATUS,
                   "gradient_domain": "all_trainable_model_parameters", "canonical_unknown_eligible": 0}
            for name in ("scale", "raw_loss", "scaled_loss", "raw_gradient_l2", "scaled_gradient_l2"):
                values = [r[name] for r in records]
                row.update({f"{name}_mean": statistics.fmean(values), f"{name}_min": min(values), f"{name}_max": max(values)})
            for name in ("eligible_samples", "positive_support", "negative_support", "real_utterances",
                         "supervised_utterances", "canonical_unknown_real_utterances"):
                row[f"{name}_sum"] = sum(r[name] for r in records)
            for name in ("support_definition", "eligibility_unit"):
                values = {r[name] for r in records}
                _require(len(values) == 1, "Diagnostic support semantics changed")
                row[name] = next(iter(values))
            for name in ("trainable_parameter_tensors", "gradient_parameter_tensors",
                         "unused_parameter_tensors", "gradient_parameter_values"):
                values = [r[name] for r in records]
                row[f"{name}_min"], row[f"{name}_max"] = min(values), max(values)
            row["zero_raw_gradient_batches"] = sum(r["raw_gradient_l2"] == 0 for r in records)
            views = defaultdict(lambda: defaultdict(int))
            for r in records:
                for view, counts in r["view_support"].items():
                    for name, n in counts.items():
                        views[view][name] += _count(n, f"{view}.{name}")
            row["view_support_sums_json"] = json.dumps(views, sort_keys=True, separators=(",", ":"))
            rows.append(row)
        _require(all(values == batch_sets[0] for values in batch_sets), "Component batch sets differ")
    return rows


def historical_validation(phase1_root):
    """Read the already aggregated Phase 1 audit, never historical Test files."""
    if phase1_root is None:
        return {}, None
    path = Path(phase1_root)/"TRAINING_EVIDENCE.json"
    evidence = _load(path)
    _require(evidence.get("test_labels_read") is False, "Historical audit not Train/Validation only")
    result = {}
    for row in evidence["runs"]:
        if row["seed"] == SEED:
            key = row["dataset"], row["model"]
            _require(key not in result, "Ambiguous historical baseline")
            value = row["configuration"]["validation_selected_wf1"]
            _number(value, "historical percentage WF1", minimum=0, maximum=100)
            result[key] = value
    _require(set(result) == {(d, m) for d in COUNTS for m in ("m3net", "cmerc")}, "Missing historical Validation reference")
    return result, {"path": str(path), "sha256": sha256(path)}


def verify_invocations(private, lock, required):
    """Bind every completed receipt to its actual frozen runtime import closure."""
    private = Path(private)
    successful, hashes, external, project = set(), {}, {}, {}
    for path in sorted((private/"invocations").glob("*.json")):
        if path.stem.endswith("_imports"):
            continue
        invocation = _load(path)
        if invocation.get("success") is not True:
            continue
        key = tuple(invocation.get(k) for k in ("phase", "dataset", "objective", "model"))
        if key not in required:
            continue
        result, binding = required[key]
        _binding(invocation, binding)
        _require(invocation["result_sha256"] == _digest(result), "Invocation result digest changed")
        imports_path = path.with_name(path.stem+"_imports.json")
        catalog = _load(imports_path)
        modules = catalog["project_modules"]
        _require(modules and catalog["project_module_count"] == len(modules)
                 and catalog["test_data_accessed"] is False, "Incomplete runtime module catalog")
        for module_name, record in modules.items():
            _require(lock["files_sha256"].get(record["path"]) == record["sha256"],
                     "Runtime imported source outside the execution lock")
            _require(module_name not in project or project[module_name] == record,
                     "Runtime project module changed across jobs")
            project[module_name] = {"path": record["path"], "sha256": record["sha256"]}
        for record in catalog["external_modules"].values():
            filename, digest = record["path"], record["sha256"]
            _require(filename not in external or external[filename] == digest, "Runtime dependency changed across jobs")
            external[filename] = digest
        for item in (path, imports_path):
            hashes[str(item.relative_to(private))] = sha256(item)
        successful.add(key)
    _require(successful == set(required), "Missing successful source-bound runtime invocation")
    # Hash each actual external module once; no framework/data binaries copied.
    for filename, digest in external.items():
        _hash_file(filename, digest)
    return {"receipts_sha256": hashes, "verified_invocations": len(successful),
            "external_module_paths_verified": len(external),
            "external_module_files_sha256": dict(sorted(external.items())),
            "project_modules": dict(sorted(project.items())),
            "external_hash_authority": "actual runtime file bytes; framework version and critical extension metadata remain in ENVIRONMENT_MANIFEST.json"}


def collect(private, snapshot, *, phase1_root=None, verify_checkpoints=True):
    """Fail closed on incomplete jobs, altered receipts or ineligible labels."""
    private, snapshot = Path(private), Path(snapshot)
    lock = verify_source(snapshot)
    source_sha = sha256(snapshot/"SOURCE_LOCK.json")
    historical, history_source = historical_validation(phase1_root)
    results, diagnostics, sources, inputs = [], [], {}, {}
    selected, runtime_required, dataset_inputs = {}, {}, {}
    for dataset, objective, model in jobs():
        case = private/"cases"/dataset/objective
        run = case/"runs"/model
        manifest_path = case/"INPUT_MANIFEST.json"
        manifest = public_input_manifest(_load(manifest_path))
        _require(all(r["dataset"] == dataset for r in manifest.values()), "Input dataset mismatch")
        _require(dataset not in dataset_inputs or dataset_inputs[dataset] == manifest,
                 "Models/losses do not share identical reconstructed input cohorts")
        dataset_inputs[dataset] = manifest
        inputs[f"{dataset}/{objective}"] = manifest
        config = configuration(dataset, model, objective)
        expected = {"source_lock_sha256": source_sha, "source_commit": lock["git_commit"],
                    "input_sha256": _digest(manifest), "config_sha256": _digest(config), "test_labels_read": False}
        selection_path = run/"selection.json"
        receipt = _load(selection_path)
        _binding(receipt, expected)
        _require(all(receipt.get(k) == v for k, v in {
            "dataset": dataset, "objective": objective, "model": model, "seed": SEED,
            "status": STATUS, "criterion": "validation_weighted_f1"}.items()), "Selection protocol mismatch")
        effective_path = run/"effective.json"
        _hash_file(effective_path, receipt["effective_config_sha256"])
        effective = _load(effective_path)
        _binding(effective, expected)
        _require(effective["config"] == config and effective["difficulty"] == receipt["difficulty"]
                 and effective["started_from_baseline_weights"] is False,
                 "Actual training configuration or initialization changed")
        smoke_path = case/"smoke"/model/"smoke_receipt.json"
        _hash_file(smoke_path, effective["smoke_receipt_sha256"])
        smoke = _load(smoke_path)
        _binding(smoke, expected)
        _require(smoke["config"] == config and smoke["status"] == STATUS and smoke["phase"] == "smoke"
                 and smoke.get("restored_epoch") == 1 and smoke.get("optimizer_steps") == 2
                 and all(smoke.get(k) is True for k in ("finite_backward", "restored_adam", "restored_rng", "restored_model_exactly",
                                                       "validation_replay_verified")), "Invalid real smoke acceptance")
        _replay_certificate(smoke, actual=smoke["validation"])
        _validation(smoke["validation"], dataset)
        runtime_required["smoke", dataset, objective, model] = smoke, expected
        runtime_required["train", dataset, objective, model] = receipt, expected
        for filename, digest_key in (("epochs.jsonl", "epochs_sha256"), ("gradient_diagnostics.jsonl", "diagnostics_sha256")):
            _hash_file(run/filename, receipt[digest_key])
        epochs = list(_lines(run/"epochs.jsonl"))
        _require(receipt["epochs_completed"] == config["epochs"] and
                 [r["epoch"] for r in epochs] == list(range(1, config["epochs"]+1)), "Incomplete epoch history")
        for row in epochs:
            _validation(row["validation"], dataset)
            _require(row["train_supervised"] <= row["train_utterances"], "Invalid supervision denominator")
            _require(row["optimizer_updates"] > 0, "No optimizer updates")
            for name, value in row["train"].items():
                _number(value, f"train {name}")
        best = max(range(len(epochs)), key=lambda i: epochs[i]["validation"]["weighted_f1"])
        _require(receipt["selected_epoch"] == best+1
                 and receipt["selected_validation_weighted_f1"] == epochs[best]["validation"]["weighted_f1"],
                 "Selected checkpoint metric/earliest-argmax mismatch")
        _validation(receipt["selected_validation"], dataset)
        _replay_certificate(receipt, epochs[best]["validation"])
        _require(receipt["optimizer_updates"] == sum(r["optimizer_updates"] for r in epochs), "Update count changed")
        if verify_checkpoints:
            _hash_file(run/"checkpoint_best.pt", receipt["checkpoint_sha256"])
            _hash_file(run/"checkpoint_last.pt", receipt["last_checkpoint_sha256"])
            _hash_file(smoke_path.parent/"checkpoint_last.pt", smoke["checkpoint_sha256"])
        diag = aggregate_diagnostics(run/"gradient_diagnostics.jsonl", dataset, objective, model, epochs)
        diagnostics.extend(diag)
        for epoch in epochs:
            counts = next(r for r in diag if r["epoch"] == epoch["epoch"] and r["component"] == "classification")
            _require(counts["supervised_utterances_sum"] == epoch["train_supervised"]
                     and counts["real_utterances_sum"] <= epoch["train_utterances"],
                     "Epoch supervision does not match batch diagnostics")
        metric = receipt["selected_validation"]
        row = {"dataset": dataset, "objective": objective, "model": model, "seed": SEED,
               "status": STATUS, "split": "validation", "selected_epoch": best+1,
               "epochs_completed": len(epochs), "optimizer_updates": receipt["optimizer_updates"],
               "canonical_rows": metric["canonical_rows"], "known_rows": metric["known"],
               "unknown_context_rows": metric["unknown_context_rows"],
               **{name: metric[name] for name in METRICS},
               "historical_validation_weighted_f1_percent": historical.get((dataset, model), ""),
               "delta_historical_weighted_f1_pp": (metric["weighted_f1"]*100-historical[dataset, model])
               if (dataset, model) in historical else "",
               "source_commit": lock["git_commit"], "source_lock_sha256": source_sha,
               "input_sha256": expected["input_sha256"], "config_sha256": expected["config_sha256"],
               "selection_sha256": sha256(selection_path), "checkpoint_sha256": receipt["checkpoint_sha256"],
               "elapsed_seconds": receipt["elapsed_seconds"], "test_labels_read": False}
        results.append(row)
        selected[dataset, objective, model] = receipt
        for path in (selection_path, effective_path, run/"epochs.jsonl", run/"gradient_diagnostics.jsonl",
                     smoke_path, manifest_path):
            sources[str(path.relative_to(private))] = sha256(path)
    # Verify the exact frozen teacher separately for every dataset/loss pair.
    difficulty_aggregates = {}
    for dataset, objective, model in jobs():
        if model != "cmerc":
            _require(selected[dataset, objective, model]["difficulty"] is None, "M3Net unexpectedly uses teacher difficulty")
            continue
        case = private/"cases"/dataset/objective
        difficulty_path = case/"difficulty.json"
        difficulty = _load(difficulty_path)
        teacher = selected[dataset, objective, "m3net"]
        child = selected[dataset, objective, "cmerc"]
        difficulty_binding = {k: child[k] for k in ("source_lock_sha256", "source_commit", "input_sha256")}
        difficulty_binding["config_sha256"] = _digest(configuration(dataset, "m3net", objective))
        difficulty_binding["test_labels_read"] = False
        _binding(difficulty, difficulty_binding)
        runtime_required["difficulty", dataset, objective, "m3net"] = difficulty, difficulty_binding
        total, known = COUNTS[dataset]["train"]
        _require(difficulty["role"] == "train" and difficulty["dataset"] == dataset
                 and difficulty["objective"] == objective and difficulty["seed"] == SEED
                 and difficulty["model"] == "m3net" and difficulty["status"] == STATUS
                 and difficulty["unknown_supervised_rows"] == 0 and difficulty["context_rows"] == total
                 and difficulty["known_supervised_rows"] == known
                 and difficulty["m3net_checkpoint_sha256"] == teacher["checkpoint_sha256"]
                 and difficulty["m3net_selection_sha256"] == sources[f"cases/{dataset}/{objective}/runs/m3net/selection.json"],
                 "Train-only difficulty lineage/mask changed")
        lineage = {"sha256": sha256(difficulty_path), "teacher_checkpoint_sha256": teacher["checkpoint_sha256"]}
        _require(child["difficulty"] == lineage and _load(case/"runs"/"cmerc"/"effective.json")["difficulty"] == lineage,
                 "CMERC did not use its matched frozen M3Net teacher")
        # Explicit aggregate allowlist: dialogue rows and raw identifiers stay private.
        difficulty_aggregates[f"{dataset}/{objective}"] = {
            k: difficulty[k] for k in ("known_supervised_rows", "context_rows", "unknown_supervised_rows",
                                       "m3net_checkpoint_sha256", "m3net_selection_sha256", "test_labels_read")}
        sources[str(difficulty_path.relative_to(private))] = lineage["sha256"]
    for row in results:
        if row["dataset"] == "MELD":
            legacy = next(r for r in results if r["dataset"] == "MELD" and r["model"] == row["model"] and r["objective"] == "legacy")
            row["delta_new_legacy_weighted_f1_pp"] = 100*(row["weighted_f1"]-legacy["weighted_f1"])
        else:
            row["delta_new_legacy_weighted_f1_pp"] = ""
    runtime = verify_invocations(private, lock, runtime_required)
    sources.update(runtime["receipts_sha256"])
    return {"results": results, "diagnostics": diagnostics, "selection": choose_meld(results),
            "runtime_verification": {k: v for k, v in runtime.items() if k != "receipts_sha256"},
            "source_lock": lock, "source_lock_sha256": source_sha, "private_receipts_sha256": sources,
            "input_manifests": inputs, "difficulty_aggregates": difficulty_aggregates,
            "historical_reference": history_source, "checkpoint_bytes_verified": verify_checkpoints}


def _csv(path, rows):
    fields = list(rows[0])
    _require(all(set(row) == set(fields) for row in rows), "Inconsistent public CSV schema")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _table(rows):
    text = ["| Dataset | Model | Loss | Epoch | W-F1 % | Macro-F1 % | Acc % | ECE % | NLL | Δ历史 W-F1 pp | Δ新 Legacy pp |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        change = lambda k: f"{r[k]:+.4f}" if r[k] != "" else "NA"
        text.append(f"| {r['dataset']} | {r['model']} | {r['objective']} | {r['selected_epoch']} | "
                    + " | ".join(f"{r[k]*100:.4f}" for k in ("weighted_f1", "macro_f1", "accuracy", "ece"))
                    + f" | {r['nll']:.6f} | {change('delta_historical_weighted_f1_pp')} | {change('delta_new_legacy_weighted_f1_pp')} |")
    return "\n".join(text)


def publish(private, snapshot, output, *, phase1_root=None, verify_checkpoints=True):
    """Write only explicit aggregate outputs after every required job validates."""
    audit = collect(private, snapshot, phase1_root=phase1_root, verify_checkpoints=verify_checkpoints)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _require(not any((output/name).exists() for name in REPORTS), "Preserve already published Phase 2 results")
    rows, diagnostics, choice = audit["results"], audit["diagnostics"], audit["selection"]
    _csv(output/"PILOT_RESULTS.csv", rows)
    per_seed = [{**{k: r[k] for k in ("dataset", "objective", "model", "seed", "status", "split", "selected_epoch",
                                       "canonical_rows", "known_rows", "unknown_context_rows", *METRICS)},
                 "replicates": 1, "standard_deviation": "NOT_ESTIMABLE_SINGLE_SEED"} for r in rows]
    _csv(output/"PER_SEED_VALIDATION.csv", per_seed)
    _csv(output/"LOSS_GRADIENT_DIAGNOSTIC.csv", diagnostics)
    table = _table(rows)
    selection = (f"MELD 下一阶段共同候选为 **{choice['objective']}**；预先规定的两模型 Validation Weighted-F1 等权均值分别为 "
                 + "、".join(f"{name}={value*100:.4f}%" for name, value in choice["means"].items())
                 + "。仅该均值用于选择；Macro-F1、Accuracy、ECE、NLL 不参与选模。精确并列时依次优先 CE、Focal、Legacy。")
    (output/"LOSS_COMPARISON.md").write_text(
        f"# MELD 分类损失 Validation Pilot\n\n{STATUS}\n\n{selection}\n\n{table}\n\n"
        "Legacy 保留历史非目标类别调制公式；CE 使用标准目标类别交叉熵；Focal 使用 target-only "
        "−(1−p_y)^2.5 log(p_y)。两模型使用相同数据、Seed、分类目标配置，各 CMERC 使用本条件新 M³Net 的冻结 Train-only Difficulty。\n\n"
        "Δ新 Legacy 为同模型、本轮单 Seed 的配对差；Δ历史只作为已记录 Validation 的描述性参考，"
        "环境恢复和监督修复等变化使其不能作为单因素因果结论。单 Seed 不可估计跨 Seed 方差或稳定性。\n")
    zero = sum(r["zero_raw_gradient_batches"] for r in diagnostics)
    (output/"FINAL_REPORT.md").write_text(
        f"# Phase 2：协议修复与单 Seed Validation Pilot\n\n{STATUS}\n\n"
        f"8/8 个预设任务完成；IEMOCAP 每任务 80 轮、MELD 每任务 40 轮，Seed={SEED}。"
        "发布前核验完整 epoch、真实 Smoke、选模最早 argmax、实际配置、源码锁、输入签名、Teacher lineage 及日志哈希。"
        f"Checkpoint 字节签名核验：{audit['checkpoint_bytes_verified']}。未加载其张量。\n\n"
        f"训练源码 Commit：`{audit['source_lock']['git_commit']}`；SOURCE_LOCK SHA-256：`{audit['source_lock_sha256']}`。\n\n"
        "## 监督修复与固定输入\n\n"
        "IEMOCAP Train 保留 5163 个上下文位置，仅 5112 个已知标签参与监督；Validation 保留 647 个位置，646 个标签评价。"
        "51 条 Train 未知标签不再映射成类别 0；分类、CC、MSCL、CSCL、Train-only Difficulty 均使用 Canonical known-label mask。"
        "全部辅助视图诊断 unknown eligible=0；Difficulty unknown supervised=0。MELD Train/Validation 为 9989/1109。"
        "输入限定 IEMOCAP D 全重建，MELD MinMax B + COSMIC 文本 + DenseFace V0；未使用官方特征值。\n\n"
        f"## Validation 结果\n\n{table}\n\n{selection}\n\n"
        "## 训练健康性与下一阶段\n\n"
        "全部分类和辅助目标 raw/scaled loss、对全部可训练参数的 raw/scaled 梯度范数均有限；"
        f"共 {len(diagnostics)} 个 epoch/component 聚合记录，其中零 raw-gradient 批次数合计 {zero}"
        "（跨 component 计数，并非唯一 batch 数）。零梯度本身可能来自无有效对比对或 hinge 未激活，"
        "须结合支持数判读，不将其自动解释为损失失效。完整均值/范围及正负支持见诊断 CSV。\n\n"
        "工程上具备下一阶段 Validation 学习率搜索的前提：完整训练、可复现选模、未知标签排除和对应 Teacher 冻结均通过。"
        "本阶段没有搜索学习率；共同损失候选仅由本轮单 Seed 选出，不能据此断言跨 Seed 最优。"
        "CC/MSCL/CSCL 权重保持原值，当前结果不足以授权改权重。BN、未打包 BiGRU、Padding、发布顺序和 Dropout 保持原协议。\n\n"
        "## 解释范围\n\n"
        "本报告仅基于 Train/Validation 汇总及既有 Phase 1 Validation 元数据。没有 Test 前向、Test 标签读取或 Test 选模。"
        "历史五 Seed Clean Test 未被重算或用于本阶段判断。所有历史特征、权重、结果保持原位。"
        "单 Seed 无均值±标准差或统计显著性声明；下一阶段需先固定候选协议，再独立比较学习率。"
        "本阶段结束，不自动启动下一阶段。\n")
    (output/"IMPLEMENTATION_CHANGES.md").write_text(
        "# 实现与验证范围\n\n"
        "新增 `baseline_protocol_repair/` 隔离入口和数据加载器；原模型主体源码及特征档案不覆盖。"
        "数据加载对 Phase 1 签名逐项核验，明确只允许 Train/Validation 角色；未知标签仅影响监督资格，上下文位置不删除。\n\n"
        "分类损失对 M³Net 与 CMERC 同时支持 Legacy、CE、标准 target-only Focal；IEMOCAP 保留原类别权重。"
        "CMERC CC、MSCL、CSCL 和 Difficulty 使用同一 Canonical mask。诊断用 autograd.grad 在实际 backward 前测量所有可训练参数，"
        "不改变参数梯度、优化器更新或 teacher。没有增加 Scheduler，也没有改 BN/GRU/Padding。\n\n"
        "Smoke 验证真实 Train/Validation、有限反向、Adam/RNG 恢复和 Validation 判定精确重放（ECE/NLL/批均分类损失仅容许绝对误差 1e-6）。"
        "最终选模仅 Validation Weighted-F1，精确并列选最早 epoch；结果汇总器再次校验全部 receipt、epoch 与来源哈希。"
        "源码只复制小型代码和必要元数据到不可覆盖的新快照，不复制媒体、特征、模型权重或框架二进制。\n\n"
        "`runner.py` 执行训练、`launch.py` 编排资源、`objectives.py` 实现已知标签目标、`data.py` 核验特征、"
        "`provenance.py` 冻结源码、`report.py` 汇总聚合结果。各单元测试仅使用合成数据。"
        "实际源码内容和依赖闭包由 SOURCE_HASH_MANIFEST 的 execution_source_files_sha256 绑定；"
        "最终结果汇总代码以 publication_code_sha256 单独绑定。快照也封存了当时尚未提交、未被训练入口导入的汇总脚本版本；"
        "其字节和 Git 未提交内容保留于 SOURCE_LOCK / SOURCE_GIT_CONTEXT，不冒充完整提交后的汇总器。\n")
    public_hashes = {}
    for path in sorted(output.iterdir()):
        _require(path.is_file() and not path.is_symlink() and path.suffix in {".md", ".csv", ".json"},
                 "Unexpected public output; only aggregate text reports allowed")
        if path.name != "SOURCE_HASH_MANIFEST.json":
            public_hashes[path.name] = sha256(path)
    manifest = {"status": STATUS, "seed": SEED, "test_labels_read": False,
                "checkpoint_tensors_deserialized": 0,
                "checkpoint_bytes_verified": audit["checkpoint_bytes_verified"],
                "execution_source_commit": audit["source_lock"]["git_commit"],
                "source_lock_sha256": audit["source_lock_sha256"],
                "execution_source_files_sha256": audit["source_lock"]["files_sha256"],
                "publication_code_sha256": {Path(__file__).name: sha256(__file__),
                    "test_report.py": sha256(Path(__file__).with_name("test_report.py"))},
                "private_receipts_sha256": audit["private_receipts_sha256"],
                "runtime_verification": audit["runtime_verification"],
                "input_manifests": audit["input_manifests"],
                "difficulty_aggregates": audit["difficulty_aggregates"],
                "historical_validation_reference": audit["historical_reference"],
                "meld_selection": choice, "public_files_sha256": public_hashes}
    (output/"SOURCE_HASH_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase1-root")
    args = parser.parse_args()
    audit = publish(args.private, args.snapshot, args.output, phase1_root=args.phase1_root)
    print(json.dumps({"jobs": len(audit["results"]), "meld_selection": audit["selection"],
                      "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
