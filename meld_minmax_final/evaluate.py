"""Seal and evaluate the three frozen MELD audio arms with held-out labels last."""

import argparse
import csv
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import torch

from audio_visual_reconstruction import downstream as av, downstream_data as data
from downstream_v2 import metrics
from downstream_v2.evaluate import load_selected
from downstream_v2.run import seed_everything
from extractor_reconstruction_v2.full_generation.store import CANONICAL_SHA, REPO, read_json, sha256
from hybrid_feature_reproduction import data as hybrid, evaluate as scoring, train
from iemocap_denseface_reproduction.evaluate import keys_sha256, write_exclusive
from meld_audio_official_recovery.minimal import SELECTOR_SHA
from meld_scaler_ablation import downstream as baseline

REVISION = "d38b868d3ac9d16fc3c52089da3bfe3f187d49e3"
DATASET = "MELD"
OUT = Path(__file__).resolve().parent
STAGE = REPO / "features_reconstructed_v2/meld_minmax_final_20261205"
PRIOR = REPO / "features_reconstructed_v2/meld_scaler_ablation_20261204"
RELEASE = REPO / "meld_scaler_ablation"
VALIDATION = RELEASE / "evidence/downstream_validation_receipt.json"
AUDIO_MANIFEST = OUT / "MELD_MINMAX_TEST_FEATURE_MANIFEST.json"
V2 = REPO / "extractor_reconstruction_v2/full_generation/V2_FEATURE_MANIFEST.json"
V2_DATA = REPO / "features_reconstructed_v2/full_generation"
ARTIFACTS = ("dialogue_id", "utterance_id", "source_utterance_index")
PREDICTION_FIELDS = (*ARTIFACTS, "audio_valid", "visual_valid", "log_probabilities",
                     *(f"logp_{name}" for name in metrics.VIEWS))
LOCK = "TEST_INPUTS_LOCK.json"
MODELS_LOCK = "VERIFIED_VALIDATION_MODELS.json"
LABELS = "FINAL_TEST_LABELS.json"
PREDICTIONS_LOCK = "UNLABELED_PREDICTIONS_LOCK.json"


def now():
    return datetime.now(timezone.utc).isoformat()


def specs():
    return product(baseline.GROUPS, av.MODELS, av.SEEDS)


def key(group, model, seed):
    return f"{group}/{model}/{seed}"


def seal_read(file):
    digest = sha256(file)
    if file.with_suffix(".sha256").read_text().strip() != digest:
        raise ValueError(f"Seal digest changed: {file}")
    return read_json(file), digest


def approved_models():
    signed = read_json(VALIDATION)
    decision = read_json(RELEASE / "evidence/decision_receipt.json")
    expected = {key(*spec) for spec in specs()}
    if (decision["chosen"] != "minmax_b" or decision["canonical_sha256"] != CANONICAL_SHA
            or signed["test_opened"] is not False or signed["canonical_sha256"] != CANONICAL_SHA
            or decision["published_sha256"]["evidence/downstream_validation_receipt.json"] != sha256(VALIDATION)
            or set(signed["models"]) != expected or tuple(signed["seeds"]) != av.SEEDS):
        raise ValueError("The published Validation freeze differs from the enrolled Test round")
    with (RELEASE / "MELD_SCALER_DOWNSTREAM_VALIDATION.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["aggregate"] == "per_seed" and row["cohort"] == "all_known"]
    if signed["csv_sha256"] != sha256(RELEASE / "MELD_SCALER_DOWNSTREAM_VALIDATION.csv"):
        raise ValueError("The published Validation CSV digest changed")
    if len(rows) != len(expected) or {key(r["group"], r["model"], r["seed"]) for r in rows} != expected:
        raise ValueError("The Validation CSV does not enumerate the 30 previously selected checkpoints")
    for row in rows:
        model = signed["models"][key(row["group"], row["model"], row["seed"])]
        for field in ("checkpoint_sha256", "validation_predictions_sha256"):
            if row[field] != model[field]:
                raise ValueError(f"The Validation CSV disagrees with the signed {field}")
    return signed


def verify_models(stage):
    signed = approved_models()
    groups = baseline.controls(PRIOR, read_json(baseline.BASE))
    _, _, _, validation_match = baseline.fixed_inputs(groups)
    if any(signed[name] != value for name, value in validation_match.items()):
        raise ValueError("The matched Train/Validation data drifted since d38b868")
    results = {}
    for group, model, seed in specs():
        args = groups[group]
        arm = baseline.GROUPS[group]
        actual = av.checkpoint_record(args, arm, DATASET, model, seed)
        expected = signed["models"][key(group, model, seed)]
        if any(expected[name] != value for name, value in actual.items()):
            raise ValueError(f"Published checkpoint, configuration or Train Difficulty changed: {group}/{model}/{seed}")
        candidate = av.run_dir(args, "pretest", arm, DATASET, model, seed)
        if sha256(candidate / "validation_metrics.json") != expected["validation_receipt_sha256"]:
            raise ValueError(f"Validation receipt differs: {candidate}")
        if model == "cmerc":
            teacher = signed["models"][key(group, "m3net", seed)]["checkpoint_sha256"]
            if actual["difficulty"]["teacher_sha256"] != teacher:
                raise ValueError(f"Train Difficulty has the wrong teacher: {group}/{model}/{seed}")
        results[key(group, model, seed)] = expected
    digest = scoring.write_seal(stage / MODELS_LOCK, {
        "base_commit": REVISION, "canonical_sha256": CANONICAL_SHA, "validation_receipt_sha256": sha256(VALIDATION),
        "checkpoints": results, "groups": {k: {"root": str(x.root), "aligned": str(x.aligned),
                                              "manifest": data.file_record(x.aligned / data.MANIFEST)}
                                           for k, x in groups.items()},
        "test_labels_read": False, "locked_at_utc": now(),
    })
    print(f"Verified 30 originally selected checkpoints and 15 same-Seed Train Difficulty lineages: {digest}", flush=True)


def group_paths(record, group):
    entry = record["groups"][group]
    data.matches(entry["manifest"])
    return argparse.Namespace(root=Path(entry["root"]), aligned=Path(entry["aligned"]))


def frozen_v2(modality):
    manifest = read_json(V2)
    entry = manifest["shards"][f"{DATASET}/{modality}/test"]
    path, receipt = V2_DATA / entry["path"], V2_DATA / entry["receipt"]
    digest = sha256(path)
    if (manifest["canonical_sha256"] != CANONICAL_SHA or manifest["test_labels_accessed"] is not False
            or sha256(receipt) != entry["receipt_sha256"] or digest != entry["sha256"]
            or read_json(receipt)["test_labels_accessed"] is not False):
        raise ValueError(f"Frozen V2 MELD Test provenance changed: {modality}")
    return {"path": str(path), "sha256": digest}


def test_items(record, group, binding):
    paths = group_paths(record, group)
    return data.prepare("test", baseline.GROUPS[group], DATASET, aligned=paths.aligned, test_binding=binding)


def cohorts(items):
    keys = scoring.ordered_keys(items)
    if (len(items) != 280 or len(keys) != 2610 or len(set(keys)) != 2610
            or any("labels" in row or row["label_mask"].any() for row in items)):
        raise ValueError("Expected all Canonical MELD Test rows and an unopened supervision mask")
    canonical = hybrid.canonical_specs()[DATASET]["splits"]["test"]["dialogue_ids"]
    if len(canonical) != len(items) or set(canonical) != {row["dialogue_id"] for row in items}:
        raise ValueError("Canonical MELD Test membership changed")
    availability = {m: torch.cat([row["valid"][m] for row in items]).numpy() for m in data.MODALITIES}
    return keys, availability


def exact_shared_inputs(reference, compared):
    for a, b in zip(reference, compared, strict=True):
        for name in ("dialogue_id", "utterance_ids"):
            if a[name] != b[name]:
                raise ValueError("MELD Test dialogue or utterance order differs across groups")
        for name in ("utterance_indices", "canonical_utterance_indices", "utterance_time_seconds", "speakers", "label_mask"):
            if not np.array_equal(a[name], b[name], equal_nan=True):
                raise ValueError(f"MELD Test {name} differs across groups")
        for name in ("text", "visual"):
            if not torch.equal(a["features"][name], b["features"][name]):
                raise ValueError(f"Aligned Test {name} tensor differs across groups")
        for name in ("text", "audio", "visual"):
            if not torch.equal(a["valid"][name], b["valid"][name]):
                raise ValueError(f"Aligned Test modality validity differs across groups: {name}")


def verify_audio_manifest(source):
    latest = read_json(AUDIO_MANIFEST)
    registered = read_json(RELEASE / "MELD_MINMAX_AUDIO_FEATURE_MANIFEST.json")
    fixed = {"l2_and_standard_scaler": SELECTOR_SHA, "minmax_scaler": registered["scaler"]["sha256"],
             "minmax_encoder": registered["bi_gru_weights"]["sha256"]}
    if (latest["schema"] != "lyx_meld_test_audio_1" or latest["canonical_sha256"] != CANONICAL_SHA
            or latest["test_labels_read"] is not False or latest["test_used_for_fitting"] is not False
            or latest["fit_scope"] != "train" or latest["clip"] is not False
            or latest["dialogues"] != 280 or latest["utterances"] != 2610):
        raise ValueError("The audio manifest fails the frozen reconstruction and Test label isolation contract")
    for name, expected in fixed.items():
        artifact = latest["assets"][name]
        if artifact["sha256"] != expected or sha256(REPO / artifact["path"]) != expected:
            raise ValueError(f"Frozen audio asset changed: {name}")
    for group in ("standard_a", "minmax_b"):
        record = latest["outputs"][group]
        if (record["sha256"] != source[group]["sha256"] or (REPO / record["path"]).resolve() != Path(source[group]["path"])
                or record["shape"] != [2610, 300] or record["label_mask_populated"] is not False
                or record["repeated_inference_bitwise_equal"] is not True):
            raise ValueError(f"Test audio differs from its independently verified manifest: {group}")


def lock_inputs(stage):
    prior, model_sha = seal_read(stage / MODELS_LOCK)
    if prior["checkpoints"] != approved_models()["models"] or prior["test_labels_read"] is not False:
        raise ValueError("Unapproved model seal")
    if (stage / LABELS).exists():
        raise FileExistsError("A private Test label record already exists")
    source = {"official_cache": frozen_v2("audio"), "standard_a": data.file_record(stage / "audio/standard_a.npz"),
              "minmax_b": data.file_record(stage / "audio/minmax_b.npz")}
    verify_audio_manifest(source)
    visual = frozen_v2("visual")
    alignment = hybrid.read_alignment(hybrid.ALIGNED)
    released_test = alignment["datasets"][DATASET]["roles"]["test"]
    released_path = hybrid.ALIGNED / released_test["path"]
    if sha256(released_path) != released_test["sha256"]:
        raise ValueError("The label-redacted release Test audio/text/speaker archive changed")
    reference, keys, availability = None, None, None
    bindings = {}
    for group in baseline.GROUPS:
        paths = group_paths(prior, group)
        _, manifest = data.read_manifest(paths.aligned)
        if data.reference_folder(manifest) != hybrid.ALIGNED or manifest["purpose"] != "bridge":
            raise ValueError("Unexpected source alignment for the validation-trained model")
        sources = {"MELD/audio": source[group], "MELD/visual": visual}
        _, _, coverage = data._merge(DATASET, "test", manifest, sources)
        binding = {"sources": sources, "coverage": {DATASET: coverage}}
        bindings[group] = binding
        items = test_items(prior, group, binding)
        group_keys, group_availability = cohorts(items)
        if reference is None:
            reference, keys, availability = items, group_keys, group_availability
        else:
            exact_shared_inputs(reference, items)
    receipt = {"base_commit": REVISION, "canonical_sha256": CANONICAL_SHA, "locked_at_utc": now(),
               "models_lock_sha256": model_sha, "no_test_labels_opened": True,
               "audio_manifest": data.file_record(AUDIO_MANIFEST), "v2_manifest": data.file_record(V2),
               "test_inference_source": data.file_record(__file__),
               "redacted_test_release": data.file_record(released_path), "bindings": bindings,
               "keys_sha256": keys_sha256(keys), "dialogs": len(reference), "rows": len(keys),
               "common": {name: {"count": int(arr.sum()), "keys_sha256": keys_sha256(
                   [k for k, keep in zip(keys, arr, strict=True) if keep])}
                          for name, arr in availability.items()}}
    digest = scoring.write_seal(stage / LOCK, receipt)
    print(f"Locked 30 checkpoints and shared Test inputs, without Test labels: {digest}", receipt["common"], flush=True)


def read_lock(stage):
    record, digest = seal_read(stage / LOCK)
    models, model_sha = seal_read(stage / MODELS_LOCK)
    if (record["base_commit"] != REVISION or record["canonical_sha256"] != CANONICAL_SHA
            or record["models_lock_sha256"] != model_sha or record["no_test_labels_opened"] is not True):
        raise ValueError("The Test input lock is not bound to its frozen model roster")
    for name in ("audio_manifest", "v2_manifest", "redacted_test_release", "test_inference_source"):
        data.matches(record[name])
    return record, digest, models


def validate_logs(values, label):
    if (values.shape != (2610, 7) or values.dtype != np.float32 or not np.isfinite(values).all()
            or np.any(values > 0) or not np.allclose(np.exp(values.astype(np.float64)).sum(axis=1), 1,
                                                   rtol=0, atol=2e-6)):
        raise ValueError(f"Test inference anomaly: invalid log probabilities in {label}")


def prediction_path(stage, spec):
    return stage / "predictions" / key(*spec) / "test_predictions.npz"


def frozen_configuration(arm, model, seed, checkpoint):
    # Use the same arm registration as the historical AV trainer and evaluator.
    # The original hybrid entry supports only its A/B arms outside this scope.
    with av.inherited_trainer(DATASET):
        config = av.configuration(arm, model, seed, DATASET)
    stored = read_json(checkpoint.parent / "effective.json")
    if any(stored[name] != value for name, value in config.items()):
        raise ValueError(f"Historical configuration differs from the frozen checkpoint: {checkpoint}")
    return config


def predict(stage, gpu, uuid, part, parts):
    if (stage / LABELS).exists():
        raise FileExistsError("Predictions must be generated while Test labels remain sealed")
    lock, digest, models = read_lock(stage)
    device, gpu_info = train.device(gpu, uuid)
    selected_specs = list(specs())[part::parts]
    for group, model, seed in selected_specs:
        registered = models["checkpoints"][key(group, model, seed)]
        args, arm = group_paths(models, group), baseline.GROUPS[group]
        checkpoint, receipt = av.selected(args, arm, DATASET, model, seed)
        if (str(checkpoint) != registered["checkpoint"] or sha256(checkpoint) != registered["checkpoint_sha256"]
                or sha256(checkpoint.parent / "effective.json") != registered["effective_config_sha256"]
                or receipt["difficulty"] != registered["difficulty"] or receipt["test_labels_read"]):
            raise ValueError(f"Test inference checkpoint, config or Difficulty changed: {group}/{model}/{seed}")
        items = test_items(models, group, lock["bindings"][group])
        keys, availability = cohorts(items)
        if keys_sha256(keys) != lock["keys_sha256"] or any(
                keys_sha256([k for k, keep in zip(keys, arr, strict=True) if keep]) != lock["common"][name]["keys_sha256"]
                for name, arr in availability.items()):
            raise ValueError("Test identity or shared modality masks differ from the frozen seal")
        seed_everything(seed)
        config = frozen_configuration(arm, model, seed, checkpoint)
        adapter = av.adapter_for(arm, model)
        network = load_selected(adapter.build_model(DATASET, config).to(device), checkpoint, receipt)
        logs, removed = scoring.probabilities(items, adapter, network, config, device, keys)
        validate_logs(logs, "full")
        for name, full_mask in availability.items():
            removed[name][~full_mask] = logs[~full_mask]
        for name, values in removed.items():
            validate_logs(values, name)
        output = prediction_path(stage, (group, model, seed))
        output.parent.mkdir(parents=True, exist_ok=False)
        with output.open("xb") as stream:
            np.savez_compressed(stream, **dict(zip(ARTIFACTS, map(np.array, zip(*keys)), strict=True)),
                                audio_valid=availability["audio"], visual_valid=availability["visual"],
                                log_probabilities=logs, **{f"logp_{name}": pred for name, pred in removed.items()})
        write_exclusive(output.with_suffix(".json"), {
            "group": group, "model": model, "seed": seed, "role": "test", "gpu": gpu_info, "lock_sha256": digest,
            "keys_sha256": lock["keys_sha256"], "predictions_sha256": sha256(output), "test_labels_read": False,
            "checkpoint_sha256": registered["checkpoint_sha256"], "selected_epoch": receipt["selected_epoch"],
        })
        print(f"Verified unlabeled Test inference {group}/{model}/{seed}", flush=True)
        del network, items, logs, removed
        torch.cuda.empty_cache()


def certified_predictions(stage, lock, digest, models):
    roster = {}
    for spec in specs():
        group, model, seed = spec
        output = prediction_path(stage, spec)
        record = read_json(output.with_suffix(".json"))
        selected = models["checkpoints"][key(*spec)]
        if ((record["group"], record["model"], record["seed"], record["role"]) != (*spec, "test")
                or record["lock_sha256"] != digest or record["keys_sha256"] != lock["keys_sha256"]
                or record["checkpoint_sha256"] != selected["checkpoint_sha256"]
                or record["predictions_sha256"] != sha256(output) or record["test_labels_read"] is not False):
            raise ValueError(f"Unapproved label-blind prediction: {output}")
        with np.load(output, allow_pickle=False) as stream:
            if set(stream.files) != set(PREDICTION_FIELDS):
                raise ValueError(f"Unexpected prediction fields: {output}")
            keys = list(zip(*(stream[field].tolist() for field in ARTIFACTS), strict=True))
            if keys_sha256(keys) != lock["keys_sha256"]:
                raise ValueError(f"Predicted utterances differ from the sealed roster: {output}")
            for name in data.MODALITIES:
                valid = stream[f"{name}_valid"]
                if (valid.shape != (2610,) or valid.dtype != np.bool_
                        or keys_sha256([k for k, keep in zip(keys, valid, strict=True) if keep]) != lock["common"][name]["keys_sha256"]):
                    raise ValueError(f"Prediction mask changed: {output}/{name}")
            for name in ("log_probabilities", *(f"logp_{view}" for view in metrics.VIEWS)):
                validate_logs(stream[name], name)
        roster[key(*spec)] = {**record, "receipt_sha256": sha256(output.with_suffix(".json"))}
    return roster


def score(stage):
    if (stage / LABELS).exists():
        raise FileExistsError("The previous Test read remains sealed")
    lock, digest, models = read_lock(stage)
    for binding in lock["bindings"].values():
        for record in binding["sources"].values():
            data.matches(record)
    roster = certified_predictions(stage, lock, digest, models)
    for group, model, seed in specs():
        selected = models["checkpoints"][key(group, model, seed)]
        path = Path(selected["checkpoint"])
        if (sha256(path) != selected["checkpoint_sha256"]
                or sha256(path.parent / "effective.json") != selected["effective_config_sha256"]):
            raise ValueError(f"Checkpoint or configuration drifted before Test label access: {path}")
        if model == "cmerc":
            group_root = group_paths(models, group).root
            difficulty = train.difficulty_path(group_root, baseline.GROUPS[group], seed, DATASET)
            if sha256(difficulty) != selected["difficulty"]["sha256"]:
                raise ValueError(f"Frozen CMERC Train Difficulty drifted before Test label access: {difficulty}")
    pseal = scoring.write_seal(stage / PREDICTIONS_LOCK, {
        "lock_sha256": digest, "records": roster, "test_labels_read": False, "locked_at_utc": now(),
    })
    print("All 30 label-blind Test probability archives have passed verification. Opening labels for metrics only.",
          flush=True)
    target = hybrid.test_targets(DATASET, REPO / "data", verify_lock=lambda: read_lock(stage)[1] == digest)
    source_keys = [scoring.source_key(*k) for k in target.pop("utterance_keys")]
    if keys_sha256(source_keys) != lock["keys_sha256"]:
        raise ValueError("Test targets do not align with the locked utterances")
    raw, cache = scoring.verify_targets(DATASET, "test", source_keys, target["masked"], target["cache"])
    target_sha = scoring.write_seal(stage / LABELS, {**target, "keys_sha256": lock["keys_sha256"],
                                                       "lock_sha256": digest, "prediction_lock_sha256": pseal},
                                    private=True)
    known = raw >= 0
    for spec in specs():
        group, model, seed = spec
        path = prediction_path(stage, spec)
        if sha256(path) != roster[key(*spec)]["predictions_sha256"]:
            raise ValueError(f"Frozen predictions changed after label read: {path}")
        with np.load(path, allow_pickle=False) as stream:
            cols = {name: stream[name] for name in stream.files if name not in ARTIFACTS}
        logs = cols["log_probabilities"]
        probs = np.exp(logs.astype(np.float64))
        observed = {"all_known": known, "common_audio_known": known & cols["audio_valid"],
                    "common_visual_known": known & cols["visual_valid"]}
        values = {cohort: metrics.evaluate(raw, probs, dataset=DATASET, label_mask=mask, log_probabilities=logs,
                                            removed_log_probabilities={v: cols[f"logp_{v}"] for v in metrics.VIEWS})
                  for cohort, mask in observed.items()}
        output = stage / "evaluation" / key(*spec) / "test_metrics.json"
        output.parent.mkdir(parents=True, exist_ok=False)
        write_exclusive(output, {**roster[key(*spec)], **values, "dataset": DATASET, "dialogues": lock["dialogs"],
                                 "rows": lock["rows"], "canonical_sha256": CANONICAL_SHA,
                                 "target_sha256": target_sha, "prediction_lock_sha256": pseal,
                                 "test_labels_read": True, "labels_used_for": "final_metrics_only",
                                 **{name: keys_sha256([k for k, ok in zip(source_keys, mask, strict=True) if ok])
                                    for name, mask in zip(("known_keys_sha256", "common_audio_keys_sha256",
                                                            "common_visual_keys_sha256"), observed.values(), strict=True)}})
        print(f"Scored {group}/{model}/{seed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("models", "lock", "predict", "score"))
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--uuid")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    stage = args.stage.resolve()
    stage.mkdir(parents=True, exist_ok=True)
    if args.command == "models":
        verify_models(stage)
    elif args.command == "lock":
        lock_inputs(stage)
    elif args.command == "predict":
        if not (args.gpu is not None and args.uuid and 0 <= args.part < args.parts):
            parser.error("Prediction requires an explicitly assigned GPU and a valid roster part")
        predict(stage, args.gpu, args.uuid, args.part, args.parts)
    else:
        score(stage)


if __name__ == "__main__":
    main()
