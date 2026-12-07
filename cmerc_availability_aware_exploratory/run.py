"""Execute predeclared, unreviewed E2 fits on authenticated Validation inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numpy as np
import scipy

from .analysis import evaluate, summarize_models, summarize_comparisons, coefficient_summary
from .data import load_inputs, load_comparator
from .fit import prepare_folds, nested_oof, NotEstimable
from .protocol import BASE, STATUS, FORMAL, PENALTIES, MODALITIES, FEATURES, specs, bias_name
from .report import publish


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def input_digest(job):
    digest = hashlib.sha256()
    for name in ("c0", "r0", "features", "observed"):
        array = np.ascontiguousarray(job[name])
        digest.update(name.encode()); digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    digest.update(json.dumps(job["keys"], separators=(",", ":")).encode())
    return digest.hexdigest()


def fit_job(job, private, code_signature):
    """All model patterns share the same feature-independent full-Dialogue plan."""
    private = Path(private)
    stem = f"{job['dataset']}_{job['seed']}"
    receipt_path = private / f"{stem}_folds.json"
    array_path = private / f"{stem}_oof.npz"
    digest = input_digest(job)
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text())
        if (saved["input_sha256"] != digest or saved["code_signature"] != code_signature
                or sha(array_path.read_bytes()) != saved["oof_sha256"]):
            raise ValueError("Existing exploratory job cannot be resumed with changed inputs or code")
        with np.load(array_path, allow_pickle=False) as archive:
            predictions = {name: archive[name] for name in archive.files}
        predictions.update(dict.fromkeys(saved["errors"]))
        return predictions, saved
    c0, r0, groups = (job[name] for name in ("c0", "r0", "groups"))
    matrix, observed = job["features"], job["observed"]
    predictions, folds, errors, elapsed = {}, {}, {}, {}
    start = time.monotonic()
    plan = prepare_folds(c0, r0, groups)
    routes = {mode: observed[:, m*5:(m+1)*5].any(axis=1) for m, mode in enumerate(MODALITIES)}
    routes["Any"] = observed.any(axis=1)
    configurations = [(bias_name(mode), (), (0.,), route) for mode, route in routes.items()]
    configurations += [(name, spec["columns"], PENALTIES[job["dataset"]], observed[:, spec["columns"]].any(axis=1))
                       for name, spec in specs().items()]
    for name, columns, penalties, route in configurations:
        before = time.monotonic()
        try:
            prediction, parameters = nested_oof(c0, r0, matrix[:, columns], observed[:, columns], groups,
                                              penalties, plan=plan, route=route)
            if not np.array_equal(prediction[~route], c0[~route]):
                raise ValueError("OOF fallback changed original Clean confidence")
            predictions[name], folds[name] = prediction, parameters
        except NotEstimable as exc:
            predictions[name] = None
            errors[name] = {"reason": str(exc), "execution_status": "NOT_ESTIMABLE", "status": STATUS}
        elapsed[name] = time.monotonic()-before
        print(f"{stem} {name}: {'OK' if predictions[name] is not None else 'NOT_ESTIMABLE'} ({elapsed[name]:.2f}s)", flush=True)
    np.savez_compressed(array_path, **{name: values for name, values in predictions.items() if values is not None})
    receipt = {"dataset": job["dataset"], "seed": job["seed"], "status": STATUS,
               "human_review_status": FORMAL, "input_sha256": digest,
               "code_signature": code_signature, "oof_sha256": sha(array_path.read_bytes()),
               "fold_plan": plan.receipt(), "folds": folds, "errors": errors,
               "method_elapsed_seconds": elapsed, "elapsed_seconds": time.monotonic()-start,
               "e1_available_during_fit": False, "target": "clean_top1_correct"}
    dump(receipt_path, receipt)
    return predictions, receipt


def freeze(repo, private, jobs, workers):
    package = repo / "cmerc_availability_aware_exploratory"
    # Hash inherited metric/loader/normalization implementations as well as new code.
    paths = list(package.glob("*.py"))+[package/"PROTOCOL.json"]
    for directory in ("cmerc_availability_aware_indicator_screening", "cmerc_behavior_indicator_screening",
                      "cmerc_behavioral_reliability_calibration", "formal_modality_interference"):
        paths.extend((repo/directory).glob("*.py"))
    hashes = {str(path.relative_to(repo)): sha(path.read_bytes()) for path in sorted(paths)}
    signature = sha(json.dumps(hashes, sort_keys=True).encode())
    snapshot = private / "execution_source"
    lock = {"base_commit": BASE, "status": STATUS, "code_sha256": hashes, "code_signature": signature,
            "job_input_sha256": {f"{job['dataset']}_{job['seed']}": input_digest(job) for job in jobs},
            "protocol_sha256": sha((package/"PROTOCOL.json").read_bytes()), "workers": workers,
            "host": platform.node(), "device": "CPU", "gpu_used": False,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    path = private / "EXECUTION_LOCK.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != lock:
            raise ValueError("Exploratory execution lock differs; do not contaminate an existing run")
    else:
        for relative in hashes:
            target = snapshot/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo/relative, target)
        dump(path, lock)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("reports/cmerc_availability_aware_exploratory"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Refuse to overwrite existing exploratory reports")
    if args.workers < 1:
        parser.error("workers must be positive")
    repo = Path(__file__).resolve().parents[1]
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() != BASE:
        parser.error("Execute the experiment on the declared base plus the recorded new-code diff")
    args.private.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    jobs, sources, availability = load_inputs(args.source_root, repo, args.private)
    lock = freeze(repo, args.private, jobs, args.workers)
    print(f"Authenticated {len(jobs)} dataset/seed inputs; begin CPU-only nested LODO fits", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(fit_job, job, args.private, lock["code_signature"]): (job["dataset"],job["seed"]) for job in jobs}
        for task in as_completed(tasks):
            key = tasks[task]
            results[key] = task.result()
            print(f"COMPLETE {key}: {len(results[key][1]['folds'])} fitted models", flush=True)
    # No E1 bytes have been opened until all E2 selection, fitting and OOF prediction finish.
    comparator, comparator_source = load_comparator(args.source_root, repo, sources, jobs)
    per_seed, stratified, comparisons, coefficient_fits, fold_audit, designs = [], [], [], [], [], {}
    for job in jobs:
        key = job["dataset"],job["seed"]
        predictions, receipt = results[key]
        rows, patterns, pairs = evaluate(job, predictions, receipt["errors"], comparator[key[0]][key[1]])
        per_seed.extend(rows); stratified.extend(patterns); comparisons.extend(pairs)
        designs.setdefault(key[0], receipt["fold_plan"])
        if designs[key[0]] != receipt["fold_plan"]:
            raise ValueError("Dialogue fold design differs across seeds")
        for model, folds in receipt["folds"].items():
            columns = specs()[model]["columns"] if model in specs() else ()
            coefficient_fits.append((*key, model, columns, folds))
            fold_audit.append({"dataset": key[0], "seed": key[1], "model": model, "status": STATUS,
                               "n_outer_folds": len(folds), "n_coefficients": len(columns),
                               "input_sha256": receipt["input_sha256"], "e1_available_during_fit": False,
                               "fold_parameters_sha256": sha(json.dumps(folds, sort_keys=True, allow_nan=False).encode())})
    summary = summarize_models(per_seed)
    tables = {"PER_SEED_METRICS.csv": per_seed, "MODEL_COMPARISON.csv": summary,
              "FEATURE_ABLATIONS.csv": [row for row in summary if row["model"] in specs()],
              "COEFFICIENT_STABILITY.csv": coefficient_summary(coefficient_fits),
              "MODALITY_AVAILABILITY.csv": availability,
              "AVAILABILITY_STRATIFIED_METRICS.csv": stratified,
              "COMBINATION_COMPARISON.csv": summarize_comparisons(comparisons),
              "COMBINATION_PER_SEED.csv": comparisons, "FOLD_AUDIT.csv": fold_audit}
    proof = {"all_fits_finished_before_e1_opened": True,
             "completed_dataset_seed_jobs": len(results), "requested_e2_models_per_job": len(specs()),
             "completed_model_fits": sum(len(r[1]["folds"]) for r in results.values()),
             "not_estimable_models": sum(len(r[1]["errors"]) for r in results.values()),
             "exact_c0_fallback_assertions": "PASS", "shared_fold_plan_across_seeds": "PASS",
             "source_code_unchanged_during_execution": all(sha((repo/path).read_bytes()) == digest for path,digest in lock["code_sha256"].items()),
             "formal_protocol_unchanged": (repo/"formal_modality_interference/protocol.json").read_bytes() == subprocess.check_output(["git","show",f"{BASE}:formal_modality_interference/protocol.json"],cwd=repo)}
    if not proof["source_code_unchanged_during_execution"] or not proof["formal_protocol_unchanged"]:
        raise ValueError("Execution sources or formal protocol changed")
    manifest = {"base_commit": BASE, "status": STATUS, "human_review_status": FORMAL,
                "formal_approved_versions": 0, "visual_version": "V0", "split": "validation",
                "target": "clean_top1_correct", "source": sources, "e1_comparator": comparator_source,
                "execution_lock": lock, "execution_lock_sha256": sha((args.private/"EXECUTION_LOCK.json").read_bytes()),
                "model_definitions": {name:{**spec,"features":[FEATURES[i] for i in spec["columns"]]} for name,spec in specs().items()},
                "verification": proof, "elapsed_seconds": time.monotonic()-start,
                "private_output_sha256": {p.name:sha(p.read_bytes()) for p in sorted(args.private.glob("*_oof.npz"))},
                "private_fold_parameter_sha256": {p.name:sha(p.read_bytes()) for p in sorted(args.private.glob("*_folds.json"))},
                "test_data_accessed": False, "cmerc_forwards": 0, "feature_extractions": 0, "new_perturbations": 0}
    checkpoint = {"tables": tables, "manifest": manifest, "fold_designs": designs}
    dump(args.private/"AGGREGATE_CHECKPOINT.json", checkpoint)
    publish(args.output.resolve(), checkpoint, repo)
    print(f"DONE: {len(results)} jobs, {proof['completed_model_fits']} fits; {STATUS}", flush=True)


if __name__ == "__main__":
    main()
