"""Synthetic Validation signature/reuse checks; no Test assets are opened."""

import io
import json

import numpy as np
import pytest

from cmerc_piecewise_bidirectional_calibration import data


def synthetic_job():
    keys = tuple((str(i // 2), str(i), i) for i in range(8))
    x = np.zeros((8, 15)); mask = np.ones(x.shape, dtype=bool)
    x[-1], mask[-1] = np.nan, False
    return {"dataset": "MELD", "seed": 20261203, "keys": keys,
            "groups": np.asarray([key[0] for key in keys]), "c0": np.repeat(.6, 8),
            "r0": np.tile([0, 1], 4), "features": x, "observed": mask}


def base_manifest(job):
    raw_codes = {path: (path + "\n").encode() for path in data.CRITICAL_CODE}
    manifest = {"base_commit": data.PREVIOUS_BASE, "status": data.STATUS,
                "split": "validation", "visual_version": "V0", "target": "clean_top1_correct",
                "human_review_status": "PENDING_HUMAN_REVIEW", "formal_approved_versions": 0,
                "test_data_accessed": False,
                "model_definitions": {model: {"columns": list(columns)}
                                      for model, columns in data.MODELS.items() if columns},
                "execution_lock": {"code_sha256": {p: data.sha(raw) for p, raw in raw_codes.items()},
                                   "code_signature": "signature",
                                   "job_input_sha256": {f"MELD_{job['seed']}": data.input_digest(job)}},
                "source": {"signed_behavior_source": {"receipt": "signed"}, "coverage": {"MELD": 8},
                           "old_private_outputs_sha256": {"old.npz": "digest"}}}
    return manifest, raw_codes


def install_git(monkeypatch, manifest, raw_codes):
    def read(_repo, path):
        if path == f"{data.REPORT}/DATA_SOURCE_MANIFEST.json":
            return json.dumps(manifest).encode()
        if path == f"{data.REPORT}/SHA256_MANIFEST.json":
            return json.dumps({"files": {f"{data.REPORT}/DATA_SOURCE_MANIFEST.json":
                                         data.sha(json.dumps(manifest).encode())}}).encode()
        return raw_codes[path]
    monkeypatch.setattr(data, "_git", read)


@pytest.fixture
def historical(tmp_path, monkeypatch):
    job = synthetic_job(); manifest, raw_codes = base_manifest(job)
    directory = tmp_path / "formal_modality_interference/local/cmerc_availability_aware_exploratory"
    directory.mkdir(parents=True)
    stem = f"MELD_{job['seed']}"
    plan = data.prepare_folds(job["c0"], job["r0"], job["groups"]).receipt()
    names = [*data.MODELS, *[f"unused_{i}" for i in range(28)]]
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{name: job["c0"].copy() for name in names})
    raw = buffer.getvalue()
    folds = {model: [{**f, "coefficients": [0.] * len(data.MODELS.get(model, ()))}
                     for f in plan["folds"]] for model in names}
    ledger = {"dataset": job["dataset"], "seed": job["seed"], "status": data.STATUS,
              "human_review_status": "PENDING_HUMAN_REVIEW", "target": "clean_top1_correct",
              "e1_available_during_fit": False, "input_sha256": data.input_digest(job),
              "code_signature": "signature", "oof_sha256": data.sha(raw), "errors": {},
              "fold_plan": plan, "folds": folds}
    npz = directory / (stem + "_oof.npz"); npz.write_bytes(raw)
    record = directory / (stem + "_folds.json"); record.write_text(json.dumps(ledger))
    manifest["private_output_sha256"] = {npz.name: data.sha(npz.read_bytes())}
    manifest["private_fold_parameter_sha256"] = {record.name: data.sha(record.read_bytes())}
    install_git(monkeypatch, manifest, raw_codes)
    return job, manifest, raw_codes, npz, record


def test_reuse_only_the_exact_three_existing_models(historical, tmp_path):
    job, _, _, _, _ = historical
    predictions, source, folds = data.load_old_logit(tmp_path, tmp_path, [job])
    key = job["dataset"], job["seed"]
    assert set(predictions[key]) == set(data.MODELS)
    assert "D_pred+mu" not in predictions[key]
    assert not source["D_plus_mu_reused"] and source["n_authenticated_model_vectors"] == 31
    assert source["n_reused_model_vectors"] == 3
    assert set(folds[key]) == set(data.MODELS)
    for model in data.MODELS:
        assert np.array_equal(predictions[key][model], job["c0"])


@pytest.mark.parametrize("which", ["oof", "folds"])
def test_source_mutation_is_rejected(historical, tmp_path, which):
    job, _, _, npz, record = historical
    target = npz if which == "oof" else record
    target.write_bytes(target.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        data.load_old_logit(tmp_path, tmp_path, [job])


def test_changed_clean_target_cannot_reuse_previous_oof(historical, tmp_path):
    job, _, _, _, _ = historical
    changed = {**job, "r0": 1 - job["r0"]}
    with pytest.raises(ValueError, match="Clean targets"):
        data.load_old_logit(tmp_path, tmp_path, [changed])


def test_e1_cannot_enter_job_binding(historical):
    job, manifest, _, _, _ = historical
    with pytest.raises(ValueError, match="E1 must not enter"):
        data._bind_jobs([{**job, "e1": np.repeat(.5, len(job["c0"]))}], manifest)


def test_same_count_but_permuted_dialogue_groups_are_rejected(historical):
    job, manifest, _, _, _ = historical
    changed = {**job, "groups": np.roll(job["groups"], 2)}
    with pytest.raises(ValueError, match="Dialogue groups do not align"):
        data._bind_jobs([changed], manifest)


@pytest.mark.parametrize("field,value", [("visual_version", "V3"),
                                          ("target", "corrupted_top1_correct"),
                                          ("split", "train"), ("formal_approved_versions", 1)])
def test_scope_cannot_be_promoted_or_changed(historical, tmp_path, field, value):
    _, manifest, _, _, _ = historical
    manifest[field] = value
    with pytest.raises(ValueError, match="frozen V0 Clean Validation"):
        data._previous_manifest(tmp_path)


def test_exact_columns_are_part_of_reuse_contract(historical, tmp_path):
    _, manifest, _, _, _ = historical
    manifest["model_definitions"]["D_pred_only"]["columns"] = [0, 5, 10]
    with pytest.raises(ValueError, match="feature columns differ"):
        data._previous_manifest(tmp_path)


def test_fitting_implementation_must_match_execution_lock(historical, tmp_path):
    _, _, raw_codes, _, _ = historical
    raw_codes[data.CRITICAL_CODE[0]] = b"a different fitter"
    with pytest.raises(ValueError, match="fitting implementation"):
        data._previous_manifest(tmp_path)


def test_authenticated_bad_fallback_is_rejected(historical, tmp_path):
    job, manifest, _, npz, record = historical
    with np.load(npz, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["D_pred_only"][-1] = .7
    np.savez_compressed(npz, **arrays)
    ledger = json.loads(record.read_text()); ledger["oof_sha256"] = data.sha(npz.read_bytes())
    record.write_text(json.dumps(ledger))
    manifest["private_output_sha256"][npz.name] = data.sha(npz.read_bytes())
    manifest["private_fold_parameter_sha256"][record.name] = data.sha(record.read_bytes())
    with pytest.raises(ValueError, match="exact C0 fallback"):
        data.load_old_logit(tmp_path, tmp_path, [job])


def test_authenticated_changed_fold_design_is_rejected(historical, tmp_path):
    job, manifest, _, _, record = historical
    ledger = json.loads(record.read_text())
    ledger["folds"]["mu_only"][0]["inner_held_dialogues_sha256"] = ["changed"] * 3
    record.write_text(json.dumps(ledger))
    manifest["private_fold_parameter_sha256"][record.name] = data.sha(record.read_bytes())
    with pytest.raises(ValueError, match="shared plan"):
        data.load_old_logit(tmp_path, tmp_path, [job])


def test_adapter_keeps_validation_structure_for_independent_e1_comparator(historical, tmp_path, monkeypatch):
    job, manifest, _, _, _ = historical
    source = {**manifest["source"], "target": "original_clean_top1_correct",
              "e1_opened_during_behavior_loading": False}
    availability = [{"dataset": "MELD", "status": data.STATUS}]
    monkeypatch.setattr(data, "load_inputs", lambda *args: ([job], source, availability))
    jobs, result, observed = data.load_validation(tmp_path, tmp_path, tmp_path / "new_private")
    assert jobs == [job] and observed == availability
    assert result["signed_behavior_source"] == source["signed_behavior_source"]
    assert not result["test_assets_opened"]
    assert result["new_D_plus_mu_logit_requires_new_fit"]


def test_adapter_rejects_different_source_lineage(historical, tmp_path, monkeypatch):
    job, manifest, _, _, _ = historical
    source = {**manifest["source"], "coverage": {"MELD": 7}}
    monkeypatch.setattr(data, "load_inputs", lambda *args: ([job], source, []))
    with pytest.raises(ValueError, match="Fresh Validation provenance"):
        data.load_validation(tmp_path, tmp_path, tmp_path / "new_private")
