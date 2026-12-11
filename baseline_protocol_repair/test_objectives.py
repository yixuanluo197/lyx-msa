"""Synthetic regression checks for eligibility, objective parity, and diagnostics."""

import copy
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from downstream_v2 import cmerc_adapter
from downstream_v2.objectives import classification_loss as released_classification
from baseline_protocol_repair.objectives import (classification_loss, training_terms, gradient_diagnostics,
                                                difficulty_batch, known_label_mask)


class TinyModel(nn.Module):
    def __init__(self, dataset="IEMOCAP", auxiliary=True):
        super().__init__()
        self.dataset = dataset
        count = 6 if dataset == "IEMOCAP" else 7
        self.hidden = nn.Linear(count, count, bias=False).double()
        self.head = nn.Linear(count, count, bias=False).double()
        with torch.no_grad():
            self.hidden.weight.copy_(torch.eye(count, dtype=torch.float64))
            self.head.weight.copy_(torch.eye(count, dtype=torch.float64))
        self.unused = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
        if auxiliary:
            self.v2_coefficients = {"rank": .005, "modal": .05, "context": .05}

    def forward(self, values):
        hidden = self.hidden(values)
        return {"hidden": hidden, "logits": self.head(hidden).reshape(2, 3, -1)}


def fixture(dataset="IEMOCAP", auxiliary=True, unknown=False):
    torch.manual_seed(20261203)
    model = TinyModel(dataset, auxiliary)
    classes = 6 if dataset == "IEMOCAP" else 7
    values = 2 * torch.eye(classes, dtype=torch.float64)[:6] + torch.randn(6, classes, dtype=torch.float64) * .03
    labels = torch.arange(6).reshape(2, 3)
    if unknown:
        labels = labels.clone(); labels[0, 2] = -1
    real = torch.ones((2, 3), dtype=torch.bool)
    valid = {name: real.clone() for name in cmerc_adapter.MODALITIES}
    valid["audio"][0, 1] = False
    valid["visual"][1, 1] = False
    batch = {"labels": labels, "label_mask": real.clone(), "umask": real,
             "modality_valid": valid, "qmask": F.one_hot(torch.tensor([[0, 1], [1, 0], [0, 1]]), 2).double()}
    output = model(values)
    views = {}
    for name in cmerc_adapter.VIEW_NAMES:
        view = output["logits"].detach().clone()
        flat = view.reshape(6, classes)
        for i in range(6):
            flat[i, i] += -3 if i % 2 == 0 else 3
        views[name] = view.requires_grad_(True)
    return model, batch, output, views


@pytest.mark.parametrize("dataset", ["IEMOCAP", "MELD"])
def test_legacy_classification_matches_released_function_exactly(dataset):
    torch.manual_seed(71)
    classes = 6 if dataset == "IEMOCAP" else 7
    logits = torch.randn(2, 4, classes, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[0, 1, 2, 3], [4, 5, 1, 2]])
    mask = torch.tensor([[True, True, False, True], [True, False, True, True]])
    actual = classification_loss(logits, labels, mask, dataset, "legacy")
    expected = released_classification(logits, labels, mask, dataset)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual, logits, retain_graph=True)[0]
    b = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("objective", ["legacy", "ce", "focal"])
def test_unknown_rows_are_excluded_even_if_incorrectly_marked_true(objective):
    torch.manual_seed(8)
    logits = torch.randn(2, 3, 7, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[0, -1, 2], [3, 4, -1]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    value = classification_loss(logits, labels, mask, "MELD", objective)
    correct = labels >= 0
    reference = classification_loss(logits, labels, correct, "MELD", objective)
    torch.testing.assert_close(value, reference, rtol=0, atol=0)
    gradient = torch.autograd.grad(value, logits)[0]
    assert torch.equal(gradient[~correct], torch.zeros_like(gradient[~correct]))


def test_ce_and_target_focal_use_only_true_class_with_mean_reduction():
    logits = torch.tensor([[[.2, -.7, .6, .8, -.4, -.9, .3],
                            [.1, .4, .7, -.2, -.5, .9, -.3]]], dtype=torch.float64)
    labels = torch.tensor([[0, 5]]);mask = torch.ones_like(labels, dtype=torch.bool)
    ce = classification_loss(logits, labels, mask, "MELD", "ce")
    torch.testing.assert_close(ce, F.cross_entropy(logits.reshape(-1, 7), labels.reshape(-1)), rtol=0, atol=0)
    p = logits.softmax(-1)
    expected = torch.stack([-((1-p[0, i, int(label)])**2.5)*p[0, i, int(label)].log()
                            for i, label in enumerate(labels[0])]).mean()
    torch.testing.assert_close(classification_loss(logits, labels, mask, "MELD", "focal"), expected)


def test_focal_corrects_the_high_confidence_target_gradient_direction():
    logits = torch.tensor([[[10., 0., 0., 0., 0., 0., 0.]]], dtype=torch.float64, requires_grad=True)
    labels = torch.zeros((1, 1), dtype=torch.long);mask = torch.ones_like(labels, dtype=torch.bool)
    legacy = classification_loss(logits, labels, mask, "MELD", "legacy")
    standard = classification_loss(logits, labels, mask, "MELD", "focal")
    legacy_grad = torch.autograd.grad(legacy, logits, retain_graph=True)[0][0, 0, 0]
    standard_grad = torch.autograd.grad(standard, logits)[0][0, 0, 0]
    assert legacy_grad > 0 and standard_grad < 0
    assert legacy > 8 and standard < 1e-10


@pytest.mark.parametrize("objective", ["ce", "focal"])
def test_standard_losses_are_finite_at_extreme_logits(objective):
    logits = torch.tensor([[[1000., -1000., 0., 0., 0., 0., 0.],
                            [1000., -1000., 0., 0., 0., 0., 0.]]], requires_grad=True)
    labels = torch.tensor([[0, 1]]);mask = torch.ones_like(labels, dtype=torch.bool)
    value = classification_loss(logits, labels, mask, "MELD", objective)
    gradient = torch.autograd.grad(value, logits)[0]
    assert torch.isfinite(value) and torch.isfinite(gradient).all()


def test_iemocap_keeps_author_weights_and_rejects_meld_loss_variants():
    logits = torch.zeros(1, 2, 6, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[0, 5]]);mask = torch.ones_like(labels, dtype=torch.bool)
    a = classification_loss(logits, labels, mask, "IEMOCAP", "weighted_nll")
    b = released_classification(logits, labels, mask, "IEMOCAP")
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    for objective in ("ce", "focal"):
        with pytest.raises(ValueError, match="fixed author"):
            classification_loss(logits, labels, mask, "IEMOCAP", objective)


def test_invalid_supervision_or_protocol_does_not_silently_change():
    logits = torch.zeros(1, 1, 7);labels = torch.tensor([[7]]);mask = torch.ones_like(labels, dtype=torch.bool)
    with pytest.raises(ValueError, match="outside"):
        classification_loss(logits, labels, mask, "MELD")
    with pytest.raises(ValueError, match="gamma"):
        classification_loss(logits, labels * 0, mask, "MELD", "focal", gamma=2)
    with pytest.raises(ValueError, match="legacy, ce, or focal"):
        classification_loss(logits, labels * 0, mask, "MELD", "unknown")
    with pytest.raises(ValueError, match="Boolean"):
        known_label_mask(labels, mask.float())


@pytest.mark.parametrize("dataset", ["IEMOCAP", "MELD"])
def test_full_legacy_cmerc_terms_and_gradients_match_original(dataset):
    model, batch, output, views = fixture(dataset)
    actual, supports = training_terms(model, batch, output, "legacy", views=views)
    expected = cmerc_adapter.training_loss(model, batch, output, views=views)
    assert set(actual) == set(expected)
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    parameters = tuple(model.parameters())
    ga = torch.autograd.grad(actual["loss"], parameters, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(expected["loss"], parameters, retain_graph=True, allow_unused=True)
    for a, b in zip(ga, gb):
        assert (a is None) == (b is None)
        if a is not None:torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert all(r["canonical_unknown_eligible"] == 0 for r in supports["views"].values())


def test_canonical_unknown_exclusion_applies_to_every_cmerc_view_and_hidden_context():
    model, batch, output, views = fixture(unknown=True)
    terms, supports = training_terms(model, batch, output, views=views)
    assert output["hidden"].shape[0] == 6 and int(batch["umask"].sum()) == 6
    assert supports["real_utterances"] == 6 and supports["supervised_utterances"] == 5
    assert supports["canonical_unknown_real_utterances"] == 1
    assert supports["views"]["text"]["eligible"] == 5
    assert supports["views"]["audio"]["eligible"] == 4
    assert supports["views"]["visual"]["eligible"] == 4
    assert all(v["canonical_unknown_eligible"] == 0 for v in supports["views"].values())
    explicit = {**batch, "label_mask": batch["label_mask"] & (batch["labels"] >= 0)}
    reference = cmerc_adapter.training_loss(model, explicit, output, views=views)
    for name in terms:torch.testing.assert_close(terms[name], reference[name], rtol=0, atol=0)


def test_auxiliary_teacher_is_required_and_never_receives_gradients():
    model, batch, output, views = fixture()
    with pytest.raises(ValueError, match="frozen epoch-start"):
        training_terms(model, batch, output)
    terms, _ = training_terms(model, batch, output, views=views)
    terms["loss"].backward()
    assert all(view.grad is None for view in views.values())


def test_m3net_has_only_the_selected_main_loss():
    model, batch, output, views = fixture("MELD", auxiliary=False)
    terms, supports = training_terms(model, batch, output, "ce")
    assert set(terms) == {"classification", "loss"} and supports["views"] == {}
    with pytest.raises(ValueError, match="M3Net classification"):
        training_terms(model, batch, output, "ce", views=views)


def test_diagnostics_measure_all_parameters_without_rng_mode_or_grad_mutation():
    model, batch, output, views = fixture()
    terms, supports = training_terms(model, batch, output, views=views)
    for parameter in model.parameters():parameter.grad = torch.ones_like(parameter)
    before = [parameter.grad.clone() for parameter in model.parameters()]
    rng = torch.get_rng_state().clone();mode = model.training
    rows = gradient_diagnostics(terms, model, supports)
    assert torch.equal(rng, torch.get_rng_state()) and model.training == mode
    for parameter, previous in zip(model.parameters(), before):assert torch.equal(parameter.grad, previous)
    assert len(rows) == 5
    by_name = {row["component"]: row for row in rows}
    for row in rows:
        assert row["gradient_domain"] == "all_trainable_model_parameters"
        assert row["gradient_finite"] and row["loss_finite"]
        assert row["raw_gradient_l2"] > 0
        assert row["unused_parameter_tensors"] >= 1
        assert row["scaled_gradient_l2"] == pytest.approx(row["scale"] * row["raw_gradient_l2"])
    assert by_name["rank"]["eligibility_unit"] == "utterance_view"
    assert by_name["rank"]["eligible_samples"] == 28
    assert by_name["classification"]["eligible_samples"] == 6
    # With old .grad cleared, ordinary backward has exactly the measured total norm.
    for parameter in model.parameters():parameter.grad = None
    terms["loss"].backward()
    expected = math.sqrt(sum(float(p.grad.square().sum()) for p in model.parameters() if p.grad is not None))
    assert by_name["loss"]["raw_gradient_l2"] == pytest.approx(expected, rel=2e-7)


def test_empty_known_supervision_is_zero_and_degenerate_scl_stays_finite():
    model, batch, output, views = fixture()
    batch["labels"] = torch.full_like(batch["labels"], -1)
    terms, supports = training_terms(model, batch, output, views=views)
    assert supports["supervised_utterances"] == 0
    assert all(float(value) == 0 for value in terms.values())
    rows = gradient_diagnostics(terms, model, supports)
    assert all(row["raw_gradient_l2"] == 0 and row["gradient_finite"] for row in rows)
    assert all(row["eligible_samples"] == 0 for row in rows)


def test_zero_cc_at_exact_equality_still_records_released_active_subgradient():
    model, batch, output, _ = fixture()
    views = {name: output["logits"].detach().clone() for name in cmerc_adapter.VIEW_NAMES}
    terms, supports = training_terms(model, batch, output, views=views)
    assert float(terms["rank"]) == 0
    row = next(row for row in gradient_diagnostics(terms, model, supports) if row["component"] == "rank")
    assert row["eligible_samples"] == 28 and row["positive_support"] == 28
    assert row["negative_support"] == 0 and row["raw_gradient_l2"] > 0


def test_difficulty_uses_the_identical_known_mask_without_deleting_context():
    model, batch, output, _ = fixture(unknown=True)
    class Inspector:
        @staticmethod
        def difficulty_batch(model_arg, masked_batch, output_arg):
            assert model_arg is model and output_arg is output
            assert masked_batch["labels"].shape == batch["labels"].shape
            assert int(masked_batch["umask"].sum()) == 6
            assert int(masked_batch["label_mask"].sum()) == 5
            assert not masked_batch["label_mask"][0, 2]
            return {"score": torch.ones(2)}
    before = copy.deepcopy(batch)
    result = difficulty_batch(model, batch, output, Inspector())
    assert result["score"].shape == (2,)
    assert torch.equal(batch["label_mask"], before["label_mask"])
