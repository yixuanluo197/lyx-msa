"""CPU checks for execution gates and exact known-label/restore semantics."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baseline_protocol_repair import runner
from baseline_protocol_repair.protocol import SEED, configuration, jobs


def batch(labels=(0, -1, 1), split="train"):
    labels = torch.tensor([labels])
    return {"split": split, "labels": labels, "umask": torch.ones_like(labels, dtype=torch.bool),
            "label_mask": labels >= 0}


def test_canonical_unknown_context_is_retained_but_never_supervised():
    value = batch()
    assert runner.assert_batch(value) == 2
    assert value["labels"].numel() == 3
    value["label_mask"][0, 1] = True
    with pytest.raises(ValueError, match="knownness"):
        runner.assert_batch(value)
    with pytest.raises(ValueError, match="Test"):
        runner.assert_batch(batch(split="test"))


def test_rng_restore_replays_python_numpy_and_torch(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    random.seed(12); np.random.seed(23); torch.manual_seed(34)
    state = runner.rng_state()
    expected = runner.rng_probe()
    runner.rng_probe()
    runner.restore_rng(state)
    assert runner.rng_probe() == expected


def test_all_unknown_batch_skips_forward_and_adam_weight_decay(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.3)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    adapter = SimpleNamespace(forward_batch=lambda *_: pytest.fail("Unknown batch was forwarded"))
    result = runner.step(adapter, model, None, batch((-1, -1)), optimizer,
                         configuration("IEMOCAP", "m3net", "weighted_nll"),
                         tmp_path/"diagnostics.jsonl", "train", 1, 1)
    assert result is None and not optimizer.state
    assert not (tmp_path/"diagnostics.jsonl").exists()
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())


def test_stress_batches_keep_fixed_partition_and_measure_both_loads():
    items = [{"utterance_ids": range(n)} for n in [5, 5, 8, 1, 2, 2]]
    assert runner.stress_groups(items, {"batch_size": 2}) == ([0, 1], [2, 3])


def test_actual_backward_requires_finite_nonzero_gradient():
    model = torch.nn.Linear(2, 1, bias=False)
    with pytest.raises(ValueError, match="missing"):
        runner.finite_gradients(model)
    model(torch.ones(1, 2)).sum().backward()
    assert runner.finite_gradients(model) == pytest.approx(2**.5)
    model.weight.grad.fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        runner.finite_gradients(model)
    model.weight.grad.zero_()
    with pytest.raises(ValueError, match="zero"):
        runner.finite_gradients(model)


def test_validation_uses_known_rows_and_fraction_metric_units(monkeypatch):
    value = batch((0, -1, 1), "validation")
    scores = torch.tensor([[[3., 0., 0., 0., 0., 0.],
                            [0., 0., 0., 0., 8., 0.],
                            [0., 3., 0., 0., 0., 0.]]])
    adapter = SimpleNamespace(forward_batch=lambda *_: {"logits": scores})
    monkeypatch.setattr(runner, "official_batches", lambda *_: iter([value]))
    result = runner.validate(adapter, torch.nn.Linear(1, 1), [],
                             configuration("IEMOCAP", "m3net", "weighted_nll"), "cpu")
    assert result["known"] == 2 and result["canonical_rows"] == 3
    assert result["unknown_context_rows"] == 1
    assert result["weighted_f1"] == result["accuracy"] == 1
    assert result["macro_f1"] == pytest.approx(1/3)
    assert result["ece"] == pytest.approx(1-torch.softmax(scores[0, 0], -1)[0].item())
    assert result["nll"] == pytest.approx(-torch.log_softmax(scores[0, 0], -1)[0].item())
    assert sum(map(sum, result["confusion"])) == 2


def smoke_record(case, model, binding):
    folder = case/"smoke"/model; folder.mkdir(parents=True)
    (folder/"checkpoint_last.pt").write_bytes(b"synthetic checkpoint")
    record = {**binding, "finite_backward": True, "restored_adam": True,
              "restored_rng": True, "restored_model_exactly": True, "validation_replay_verified": True,
              "checkpoint_sha256": runner.sha256(folder/"checkpoint_last.pt")}
    runner.dump(folder/"smoke_receipt.json", record)


def test_all_eight_smokes_must_match_source_inputs_and_each_effective_config(tmp_path):
    binding = {"source_lock_sha256": "source", "source_commit": "commit", "test_labels_read": False}
    for dataset, objective, model in jobs():
        case = runner.case_path(tmp_path, dataset, objective); case.mkdir(parents=True, exist_ok=True)
        inputs = {"dataset": dataset, "train": "receipt", "validation": "receipt"}
        runner.dump(case/"INPUT_MANIFEST.json", inputs)
        expected = {**binding, "input_sha256": runner.digest(inputs),
                    "config_sha256": runner.digest(configuration(dataset, model, objective))}
        smoke_record(case, model, expected)
    runner.require_all_smokes(tmp_path, binding)
    with pytest.raises(ValueError, match="source/input/config-bound"):
        runner.require_all_smokes(tmp_path, {**binding, "source_lock_sha256": "changed"})
    target = runner.case_path(tmp_path, "MELD", "focal")/"smoke"/"cmerc"/"checkpoint_last.pt"
    target.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="source/input/config-bound"):
        runner.require_all_smokes(tmp_path, binding)


def test_difficulty_teacher_is_corresponding_new_m3net_not_cross_loss(tmp_path):
    config = configuration("MELD", "cmerc", "ce")
    binding = {"source_lock_sha256": "source", "input_sha256": "inputs"}
    path = tmp_path/"runs"/"m3net"; path.mkdir(parents=True)
    (path/"checkpoint_best.pt").write_bytes(b"teacher")
    record = {"dataset": "MELD", "objective": "ce", "seed": SEED, "model": "m3net",
              **binding, "checkpoint_sha256": runner.sha256(path/"checkpoint_best.pt")}
    runner.dump(path/"selection.json", record)
    assert runner.selected_m3(tmp_path, config, binding)[1] == record
    record["objective"] = "legacy"; runner.dump(path/"selection.json", record)
    with pytest.raises(ValueError, match="corresponding newly selected"):
        runner.selected_m3(tmp_path, config, binding)


def test_case_rejects_unplanned_objective_and_official_paths(tmp_path):
    with pytest.raises(ValueError, match="eight predeclared"):
        runner.case_path(tmp_path, "IEMOCAP", "ce")
    with pytest.raises(ValueError, match="eight predeclared"):
        runner.case_path(tmp_path, "Test", "legacy")


def replay_fixture():
    return {"weighted_f1": .6, "accuracy": .7, "macro_f1": .5,
            "ece": .05, "nll": 1.2, "classification_batch_mean": 3.1,
            "known": 2, "confusion": [[1, 0], [0, 1]], "batches": 1,
            "canonical_rows": 3, "unknown_context_rows": 1}


def test_validation_replay_allows_only_bounded_continuous_metric_rounding():
    first = replay_fixture()
    second = {**first, "ece": first["ece"]+4.6327e-10,
              "nll": first["nll"]+2.2144e-9,
              "classification_batch_mean": first["classification_batch_mean"]+5.96046e-8}
    proof = runner.validation_replay(first, second)
    assert proof["absolute_tolerance"] == 1e-6 and proof["relative_tolerance"] == 0
    assert proof["max_absolute_metric_delta"] == pytest.approx(5.96046e-8)
    assert set(proof["metric_absolute_deltas"]) == {"ece", "nll", "classification_batch_mean"}
    assert "weighted_f1" in proof["exact_fields"] and "confusion" in proof["exact_fields"]


@pytest.mark.parametrize("name", ["ece", "nll", "classification_batch_mean"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e8])
def test_validation_replay_rejects_nonfinite_or_large_continuous_change(name, value):
    first = replay_fixture()
    with pytest.raises(ValueError, match="numerical tolerance"):
        runner.validation_replay(first, {**first, name: value})
    with pytest.raises(ValueError, match="numerical tolerance"):
        runner.validation_replay(first, {**first, name: first[name]+1.01e-6})


@pytest.mark.parametrize("name,value", [("weighted_f1", .60000000001), ("accuracy", .70000000001),
                                        ("macro_f1", .50000000001), ("known", 3),
                                        ("confusion", [[0, 1], [0, 1]]), ("batches", 2),
                                        ("canonical_rows", 4), ("unknown_context_rows", 2)])
def test_validation_replay_keeps_decisions_counts_and_classification_metrics_exact(name, value):
    first = replay_fixture()
    with pytest.raises(ValueError, match="exact field"):
        runner.validation_replay(first, {**first, name: value})


def test_validation_replay_rejects_changed_schema():
    first = replay_fixture()
    with pytest.raises(ValueError, match="schema"):
        runner.validation_replay(first, {**first, "extra": 1})
    with pytest.raises(ValueError, match="schema"):
        runner.validation_replay({}, {})
