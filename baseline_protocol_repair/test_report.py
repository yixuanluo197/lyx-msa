"""Synthetic CPU-only checks for aggregate publication and provenance gates."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from . import report
from .protocol import SEED, STATUS, configuration, jobs


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False)+"\n" for row in rows))


def validation(dataset, score=.6):
    total, known = report.COUNTS[dataset]["validation"]
    classes = 6 if dataset == "IEMOCAP" else 7
    confusion = [[0]*classes for _ in range(classes)]
    confusion[0][0] = known
    return {"weighted_f1": score, "macro_f1": .5, "accuracy": .7, "ece": .1, "nll": .8,
            "known": known, "confusion": confusion, "classification_batch_mean": .9,
            "batches": 2, "canonical_rows": total, "unknown_context_rows": total-known}


def replay(metrics):
    approximate = {"ece", "nll", "classification_batch_mean"}
    return {"absolute_tolerance": 1e-6, "relative_tolerance": 0,
            "metric_absolute_deltas": dict.fromkeys(sorted(approximate), 0),
            "max_absolute_metric_delta": 0, "exact_fields": sorted(set(metrics)-approximate)}


def input_manifest(dataset):
    result = {}
    for role, (total, known) in report.COUNTS[dataset].items():
        result[role] = {
            "dataset": dataset, "role": role, "group": "D" if dataset == "IEMOCAP" else "MinMax_B_Visual_V0",
            "runtime_av_arm": "D", "visual": "V0", "phase1_evidence_sha256": "a"*64,
            "metadata": {"path": f"synthetic/{dataset}/{role}.npz", "sha256": "a"*64,
                         "decoded_members": ["schema_name"]},
            "sources": {name: {"path": f"synthetic/{role}/{name}.npz", "sha256": "b"*64,
                               "effective_values_sha256": "c"*64, "shape": [total, 3], "valid_rows": total}
                        for name in ("text", "audio", "visual")},
            "rows": total, "dialogues": 2, "known_supervised_rows": known,
            "unknown_context_rows": total-known, "unknown_supervised_rows": 0,
            "supervised_label_counts": [known]+[0]*(5 if dataset == "IEMOCAP" else 6),
            "published_order_preserved": True, "timestamps_resorted": False,
            "all_real_context_positions_retained": True, "official_and_rebuilt_validity_preserved": True,
            "official_feature_values_decoded": False, "official_feature_values_as_inputs": False,
            "test_archives_opened": False, "feature_files_modified": False}
    return result


def diagnostic(dataset, objective, model, epoch, component, batch=1):
    cfg = configuration(dataset, model, objective)
    total, known = report.COUNTS[dataset]["train"]
    names = {"rank": ("text", "audio", "visual", "intra", "inter"),
             "modal_contrast": ("text", "audio", "visual"),
             "context_contrast": ("intra", "inter")}.get(component, ())
    view = {"eligible": known, "positive": known-1, "negative": 1, "active_cc_hinge": known-1,
            "positive_pairs_ordered": 2, "canonical_unknown_eligible": 0}
    eligible = known*(len(names) or 1)
    scale = {"rank": cfg["rank_weight"], "modal_contrast": cfg["mscl_weight"],
             "context_contrast": cfg["cscl_weight"]}.get(component, 1)
    return {"dataset": dataset, "objective": objective, "model": model, "seed": SEED,
            "status": STATUS, "phase": "train", "epoch": epoch, "batch": batch,
            "component": component, "raw_loss": 2., "scale": scale, "scaled_loss": 2*scale,
            "raw_gradient_l2": 3., "scaled_gradient_l2": 3*scale,
            "gradient_domain": "all_trainable_model_parameters", "gradient_finite": True,
            "loss_finite": True, "trainable_parameter_tensors": 5, "gradient_parameter_tensors": 4,
            "unused_parameter_tensors": 1, "gradient_parameter_values": 10,
            "real_utterances": total, "supervised_utterances": known,
            "canonical_unknown_real_utterances": total-known, "eligible_samples": eligible,
            "positive_support": eligible-1, "negative_support": 1,
            "support_definition": "synthetic aggregate supports", "eligibility_unit": "utterance_view" if names else "utterance",
            "view_support": {name: dict(view) for name in names}}


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.private, self.snapshot, self.output = [self.root/name for name in ("private", "snapshot", "output")]
        self.snapshot.mkdir()
        source = self.snapshot/"synthetic.py"
        source.write_text("# synthetic source only\n")
        self.module = {"path": "synthetic.py", "sha256": report.sha256(source)}
        dump(self.snapshot/"SOURCE_LOCK.json", {"snapshot": str(self.snapshot), "git_commit": "d"*40,
                                               "files_sha256": {"synthetic.py": self.module["sha256"]}})
        self.source_sha = report.sha256(self.snapshot/"SOURCE_LOCK.json")
        self.external_path = self.root/"synthetic_external.py"
        self.external_path.write_text("# synthetic external dependency source\n")
        self.external = {"path": str(self.external_path), "sha256": report.sha256(self.external_path)}

    def invocation(self, phase, dataset, objective, model, receipt, bind):
        path = self.private/"invocations"/f"{phase}_{dataset}_{objective}_{model}.json"
        dump(path, {**bind, "phase": phase, "dataset": dataset, "objective": objective,
                    "model": model, "success": True, "result_sha256": report._digest(receipt)})
        dump(path.with_name(path.stem+"_imports.json"), {"project_modules": {"synthetic": self.module},
             "external_modules": {"external": self.external, "external_alias": self.external},
             "project_module_count": 1, "test_data_accessed": False})

    def fixture(self):
        for dataset, objective, model in jobs():
            cfg = configuration(dataset, model, objective)
            case = self.private/"cases"/dataset/objective
            manifest = input_manifest(dataset)
            dump(case/"INPUT_MANIFEST.json", manifest)
            bind = {"source_commit": "d"*40, "source_lock_sha256": self.source_sha,
                    "input_sha256": report._digest(manifest), "config_sha256": report._digest(cfg),
                    "test_labels_read": False}
            run = case/"runs"/model
            run.mkdir(parents=True)
            # Tiny synthetic bytes, never tensors or real model weights.
            for filename in ("checkpoint_best.pt", "checkpoint_last.pt"):
                (run/filename).write_bytes(b"synthetic aggregate test artifact")
            checkpoint_sha = report.sha256(run/"checkpoint_best.pt")
            smoke_path = case/"smoke"/model/"smoke_receipt.json"
            smoke_path.parent.mkdir(parents=True)
            (smoke_path.parent/"checkpoint_last.pt").write_bytes(b"synthetic smoke")
            metrics = validation(dataset, {"legacy": .6, "ce": .65, "focal": .62}.get(objective, .7))
            smoke = {**bind, "config": cfg, "status": STATUS, "phase": "smoke", "finite_backward": True,
                     "restored_adam": True, "restored_rng": True, "restored_model_exactly": True,
                     "restored_epoch": 1, "optimizer_steps": 2, "validation_replay_verified": True,
                     "validation_replay": replay(metrics), "validation": metrics,
                     "checkpoint_sha256": report.sha256(smoke_path.parent/"checkpoint_last.pt")}
            dump(smoke_path, smoke)
            self.invocation("smoke", dataset, objective, model, smoke, bind)
            lineage = None
            if model == "cmerc":
                teacher_path = case/"runs"/"m3net"/"selection.json"
                teacher = report._load(teacher_path)
                total, known = report.COUNTS[dataset]["train"]
                difficulty_bind = {**bind, "config_sha256": report._digest(configuration(dataset, "m3net", objective))}
                difficulty = {**difficulty_bind, "dataset": dataset, "objective": objective, "seed": SEED,
                              "model": "m3net", "role": "train", "status": STATUS,
                              "m3net_checkpoint_sha256": teacher["checkpoint_sha256"],
                              "m3net_selection_sha256": report.sha256(teacher_path),
                              "known_supervised_rows": known, "context_rows": total, "unknown_supervised_rows": 0,
                              "dialogues": [{"id": "PRIVATE_ID_DO_NOT_UPLOAD", "difficulty": 0.2}]}
                dump(case/"difficulty.json", difficulty)
                self.invocation("difficulty", dataset, objective, "m3net", difficulty, difficulty_bind)
                lineage = {"sha256": report.sha256(case/"difficulty.json"),
                           "teacher_checkpoint_sha256": teacher["checkpoint_sha256"]}
            effective = {**bind, "config": cfg, "difficulty": lineage,
                         "smoke_receipt_sha256": report.sha256(smoke_path), "started_from_baseline_weights": False}
            dump(run/"effective.json", effective)
            total, known = report.COUNTS[dataset]["train"]
            epochs = [{"epoch": epoch, "train": {"classification": 1., "loss": 1.},
                       "validation": metrics, "train_supervised": known, "train_utterances": total,
                       "optimizer_updates": 1} for epoch in range(1, cfg["epochs"]+1)]
            jsonl(run/"epochs.jsonl", epochs)
            components = ["classification", "loss"] + (["rank", "modal_contrast", "context_contrast"] if model == "cmerc" else [])
            diag = [diagnostic(dataset, objective, model, epoch, component)
                    for epoch in range(1, cfg["epochs"]+1) for component in components]
            jsonl(run/"gradient_diagnostics.jsonl", diag)
            receipt = {**bind, "dataset": dataset, "objective": objective, "model": model, "seed": SEED,
                       "status": STATUS, "criterion": "validation_weighted_f1", "selected_epoch": 1,
                       "selected_validation_weighted_f1": metrics["weighted_f1"], "selected_validation": metrics,
                       "epochs_completed": cfg["epochs"], "optimizer_updates": cfg["epochs"],
                       "checkpoint_sha256": checkpoint_sha, "last_checkpoint_sha256": checkpoint_sha,
                       "effective_config_sha256": report.sha256(run/"effective.json"),
                       "epochs_sha256": report.sha256(run/"epochs.jsonl"),
                       "diagnostics_sha256": report.sha256(run/"gradient_diagnostics.jsonl"),
                       "difficulty": lineage, "elapsed_seconds": 10., "validation_replay_verified": True,
                       "validation_replay": replay(metrics)}
            dump(run/"selection.json", receipt)
            self.invocation("train", dataset, objective, model, receipt, bind)

    def test_complete_publish_has_8_jobs_and_aggregate_only_outputs(self):
        self.fixture()
        audit = report.publish(self.private, self.snapshot, self.output)
        self.assertEqual(len(audit["results"]), 8)
        self.assertEqual(audit["runtime_verification"]["verified_invocations"], 20)
        self.assertEqual(audit["runtime_verification"]["external_module_paths_verified"], 1)
        self.assertEqual(audit["selection"]["objective"], "ce")
        self.assertEqual(len(audit["diagnostics"]), 1400)
        manifest = report._load(self.output/"SOURCE_HASH_MANIFEST.json")
        self.assertNotIn("PRIVATE_ID_DO_NOT_UPLOAD", json.dumps(manifest))
        self.assertEqual(manifest["runtime_verification"]["external_module_files_sha256"],
                         {str(self.external_path): self.external["sha256"]})
        self.assertEqual(manifest["runtime_verification"]["project_modules"], {"synthetic": self.module})
        self.assertEqual(set(manifest["public_files_sha256"]), set(report.REPORTS)-{"SOURCE_HASH_MANIFEST.json"})
        for name, digest in manifest["public_files_sha256"].items():
            self.assertEqual(report.sha256(self.output/name), digest)
        with (self.output/"PER_SEED_VALIDATION.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["standard_deviation"] == "NOT_ESTIMABLE_SINGLE_SEED" for r in rows))
        with self.assertRaisesRegex(ValueError, "Preserve"):
            report.publish(self.private, self.snapshot, self.output)

    def test_receipt_hash_tampering_is_rejected(self):
        self.fixture()
        path = self.private/"cases/IEMOCAP/weighted_nll/runs/m3net/epochs.jsonl"
        path.write_text(path.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "Changed"):
            report.collect(self.private, self.snapshot)

    def test_missing_job_is_rejected_before_publication(self):
        self.fixture()
        (self.private/"cases/MELD/focal/runs/cmerc/selection.json").unlink()
        with self.assertRaises(FileNotFoundError):
            report.publish(self.private, self.snapshot, self.output)
        self.assertFalse(self.output.exists())

    def test_checkpoint_hash_is_verified_without_tensor_loading(self):
        self.fixture()
        (self.private/"cases/IEMOCAP/weighted_nll/runs/m3net/checkpoint_best.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed"):
            report.collect(self.private, self.snapshot)

    def test_public_input_manifest_rejects_samples_and_unreviewed_baseline(self):
        for change in ({"labels": [0, 1]}, {"visual": "V3"}, {"unknown_supervised_rows": 1}):
            value = input_manifest("IEMOCAP")
            value["train"].update(change)
            with self.assertRaises(ValueError):
                report.public_input_manifest(value)

    def test_diagnostic_means_supports_and_all_parameter_domain(self):
        rows = [diagnostic("IEMOCAP", "weighted_nll", "m3net", 1, c, b)
                for b in (1, 2) for c in ("classification", "loss")]
        for row in rows[2:]:
            row.update(raw_loss=4., scaled_loss=4., raw_gradient_l2=5., scaled_gradient_l2=5.)
        path = self.root/"diag.jsonl"
        jsonl(path, rows)
        aggregate = report.aggregate_diagnostics(path, "IEMOCAP", "weighted_nll", "m3net", [{"optimizer_updates": 2}])
        for row in aggregate:
            self.assertEqual(row["raw_loss_mean"], 3)
            self.assertEqual(row["raw_gradient_l2_mean"], 4)
            self.assertEqual(row["raw_gradient_l2_min"], 3)
            self.assertEqual(row["raw_gradient_l2_max"], 5)
            self.assertEqual(row["eligible_samples_sum"], 10224)
            self.assertEqual(row["canonical_unknown_real_utterances_sum"], 102)

    def test_unknown_auxiliary_support_duplicate_and_nonfinite_are_rejected(self):
        records = [diagnostic("IEMOCAP", "weighted_nll", "cmerc", 1, c) for c in
                   ("classification", "loss", "rank", "modal_contrast", "context_contrast")]
        for mutate in (lambda x: x[2]["view_support"]["text"].update(canonical_unknown_eligible=1),
                       lambda x: x.append(copy.deepcopy(x[0])),
                       lambda x: x[0].update(gradient_finite=False),
                       lambda x: x[0].update(eligible_samples=5163),
                       lambda x: x[2].update(scale=.02)):
            rows = copy.deepcopy(records)
            mutate(rows)
            path = self.root/"diag.jsonl"
            jsonl(path, rows)
            with self.assertRaises(ValueError):
                report.aggregate_diagnostics(path, "IEMOCAP", "weighted_nll", "cmerc", [{"optimizer_updates": 1}])

    def test_meld_choice_ignores_auxiliary_metrics(self):
        rows = [{"dataset": d, "objective": o, "model": m, "weighted_f1": {"legacy": .5, "ce": .6, "focal": .55}.get(o, .7),
                 "ece": 0 if o == "legacy" else 1} for d, o, m in jobs()]
        self.assertEqual(report.choose_meld(rows)["objective"], "ce")
        rows[-1]["weighted_f1"] = .7
        self.assertEqual(report.choose_meld(rows)["objective"], "focal")

    def test_replay_certificate_allows_only_fixed_tolerance(self):
        first = validation("MELD")
        second = copy.deepcopy(first)
        second["nll"] += 1e-8
        receipt = {"selected_validation": second, "validation_replay_verified": True,
                   "validation_replay": replay(first)}
        delta = abs(first["nll"]-second["nll"])
        receipt["validation_replay"]["metric_absolute_deltas"]["nll"] = delta
        receipt["validation_replay"]["max_absolute_metric_delta"] = delta
        report._replay_certificate(receipt, first)
        receipt["selected_validation"]["weighted_f1"] += 1e-8
        with self.assertRaisesRegex(ValueError, "exact"):
            report._replay_certificate(receipt, first)

    def test_runtime_catalog_cannot_import_outside_frozen_lock(self):
        self.fixture()
        path = next((self.private/"invocations").glob("*_imports.json"))
        value = report._load(path)
        value["project_modules"]["synthetic"]["path"] = "../mutable.py"
        dump(path, value)
        with self.assertRaisesRegex(ValueError, "outside"):
            report.collect(self.private, self.snapshot)

    def test_external_runtime_bytes_are_rehashed_before_publication(self):
        self.fixture()
        self.external_path.write_text("# changed after execution\n")
        with self.assertRaisesRegex(ValueError, "Changed"):
            report.publish(self.private, self.snapshot, self.output)
        self.assertFalse(self.output.exists())

    def test_missing_successful_invocation_is_rejected(self):
        self.fixture()
        path = next(p for p in (self.private/"invocations").glob("*.json") if not p.stem.endswith("_imports"))
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing successful"):
            report.collect(self.private, self.snapshot)

    def test_historical_reference_only_reads_phase1_validation_metadata(self):
        folder = self.root/"phase1"
        dump(folder/"TRAINING_EVIDENCE.json", {"test_labels_read": False, "runs": [
            {"dataset": d, "model": m, "seed": SEED, "configuration": {"validation_selected_wf1": 65.}}
            for d in report.COUNTS for m in ("m3net", "cmerc")]})
        values, source = report.historical_validation(folder)
        self.assertEqual(len(values), 4)
        self.assertEqual(source["sha256"], report.sha256(folder/"TRAINING_EVIDENCE.json"))


if __name__ == "__main__":
    unittest.main()
