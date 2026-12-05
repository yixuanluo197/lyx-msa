"""Protect the diagnostic selection boundary and shared historical rosters."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cmerc_test_selection_diagnostic.scripts import evaluate_epoch, train_cmerc_test_selected as diagnostic
from extractor_reconstruction_v2.full_generation.store import read_json


def scores(*values):
    return [{"epoch": i, "test": {"weighted_f1": value, "ece": 0.3 / i}}
            for i, value in enumerate(values, 1)]


def test_full_precision_and_earliest_exact_tie():
    assert evaluate_epoch.select_best(scores(64.251, 64.253, 64.253))["epoch"] == 2
    assert evaluate_epoch.select_best(scores(60, 60, 60))["epoch"] == 1


@pytest.mark.parametrize("values", [(), (float("nan"),), (101,)])
def test_reject_invalid_score_history(values):
    with pytest.raises(ValueError):
        evaluate_epoch.select_best(scores(*values))


def test_gradient_step_rejects_test_before_optimizer_update(monkeypatch):
    teacher = SimpleNamespace(load_state_dict=lambda *args, **kw: None)
    model = SimpleNamespace(train=lambda: None, state_dict=dict)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(diagnostic.historical, "official_batches", lambda *args: [{"split": "test"}])
    with pytest.raises(ValueError, match="Only Canonical Train"):
        diagnostic.train_epoch(model, teacher, None, None, (), (), {}, None)


def test_test_scoring_keeps_unknown_row_and_disables_gradient(monkeypatch):
    labels = np.array([0, -1, 1], dtype=np.int64)
    batch = {"split": "test", "labels": torch.as_tensor(labels[np.newaxis]),
             "label_mask": torch.tensor([[True, False, True]]), "umask": torch.tensor([[True, True, True]]),
             "dialogue_ids": [1], "utterance_ids": [[0, 1, 2]], "utterance_indices": [[0, 1, 2]]}
    keys = [(1, i, i) for i in range(3)]
    logits = torch.tensor([[[6., 0, 0, 0, 0, 0], [0, 0, 6, 0, 0, 0], [0, 6, 0, 0, 0, 0]]], requires_grad=True)
    net = torch.nn.Module()
    net.train()
    monkeypatch.setattr(evaluate_epoch.train, "official_batches", lambda *args: [batch])

    def forward(model, _):
        assert not model.training
        assert not torch.is_grad_enabled()
        return {"logits": logits}

    summary, logs = evaluate_epoch.evaluate_epoch(SimpleNamespace(forward_batch=forward), net,
                                                    {"dataset": "IEMOCAP", "classes": 6}, "cpu",
                                                    ([], keys, labels))
    assert summary["rows"] == 2
    assert summary["weighted_f1"] == 100
    assert logs.shape == (3, 6)
    assert logits.grad is None


def test_manifest_enrolls_both_complete_rosters_with_old_teacher():
    source = read_json(diagnostic.ASSETS)
    assert source["audit_model_forwards"] == source["audit_training_runs"] == 0
    assert set(source["datasets"]) == {"iemocap_d", "meld_minmax_b"}
    for group, expected in zip(source["datasets"].values(), ((80, 1622), (40, 2610)), strict=True):
        assert (group["epochs"], group["test_known_utterances"]) == expected
        assert set(group["seeds"]) == set(map(str, range(20261203, 20261208)))
        for row in group["seeds"].values():
            assert row["m3net"]["checkpoint_sha256"] == row["cmerc"]["difficulty"]["teacher_sha256"]
            assert row["difficulty"]["sha256"] == row["cmerc"]["difficulty"]["sha256"]
            assert not Path(row["m3net"]["checkpoint"]).is_relative_to(diagnostic.LOCAL)
            assert row["cmerc"]["epoch_archive"]["mode"] == "retrain_cmerc"
