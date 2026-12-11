"""Phase 2 classification protocols and unchanged CMERC auxiliary objectives.

Only Canonical known labels participate in supervision. Unknown real rows stay in
the model's forward/context tensors; this module never removes their positions.
Gradient diagnostics use the existing graph without an optimizer update or a
second stochastic forward.
"""

import math

import torch
from torch.nn import functional as F

from downstream_v2 import cmerc_adapter
from downstream_v2.objectives import IEM_CLASS_PRIORS


CLASS_COUNTS = {"IEMOCAP": 6, "MELD": 7}
MELD_OBJECTIVES = ("legacy", "ce", "focal")
FOCAL_GAMMA = 2.5


def known_label_mask(labels, label_mask, real=None):
    """Intersect the explicit mask with Canonical knownness and real positions."""
    if labels.ndim != 2 or label_mask.shape != labels.shape or label_mask.dtype != torch.bool:
        raise ValueError("Expected [B,T] Canonical labels and an explicit Boolean label mask")
    if labels.dtype != torch.long:
        raise ValueError("Canonical labels must have torch.long dtype")
    if real is not None:
        if real.shape != labels.shape or real.dtype != torch.bool:
            raise ValueError("Expected a Boolean [B,T] real-utterance mask")
        label_mask = label_mask & real
    return label_mask & (labels >= 0)


def classification_loss(logits, labels, label_mask, dataset, objective="legacy", gamma=FOCAL_GAMMA):
    """Preserve IEM weighted NLL; compare three identically reduced MELD losses."""
    if dataset not in CLASS_COUNTS:
        raise ValueError("Unknown Canonical dataset")
    if logits.ndim != 3 or logits.shape[:2] != labels.shape or logits.shape[-1] != CLASS_COUNTS[dataset]:
        raise ValueError("Classification logits must have the dataset's [B,T,C] shape")
    active = known_label_mask(labels, label_mask)
    if torch.any(labels[active] >= CLASS_COUNTS[dataset]):
        raise ValueError("Supervised Canonical label outside the fixed class roster")
    if not math.isfinite(float(gamma)) or float(gamma) != FOCAL_GAMMA:
        raise ValueError("Phase 2 fixes target-only focal gamma at 2.5")
    if dataset == "IEMOCAP":
        if objective not in ("legacy", "weighted_nll"):
            raise ValueError("IEMOCAP retains the fixed author-weighted NLL protocol")
    elif objective not in MELD_OBJECTIVES:
        raise ValueError("MELD objective must be legacy, ce, or focal")
    scores, target = logits[active], labels[active]
    if not len(target):
        return scores.sum()
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite supervised classification logits")
    logp = F.log_softmax(scores, dim=-1)
    if dataset == "IEMOCAP":
        weights = logits.new_tensor(IEM_CLASS_PRIORS).reciprocal()
        return F.nll_loss(logp, target, weight=weights)
    if objective == "legacy":
        target_hot = F.one_hot(target, num_classes=CLASS_COUNTS[dataset]).to(logp.dtype)
        return -((1 - target_hot * logp).pow(FOCAL_GAMMA) * logp).mean()
    if objective == "ce":
        return F.nll_loss(logp, target)
    logp_true = logp.gather(1, target[:, None]).squeeze(1)
    return -((1 - logp_true.exp()).clamp_min(0).pow(FOCAL_GAMMA) * logp_true).mean()


def _base_support(batch, logits, active):
    real = batch["umask"].bool()
    correct = logits.detach().argmax(-1) == batch["labels"]
    positive = int((correct & active).sum().item())
    supervised = int(active.sum().item())
    return {
        "real_utterances": int(real.sum().item()),
        "supervised_utterances": supervised,
        "canonical_unknown_real_utterances": int((real & (batch["labels"] < 0)).sum().item()),
        "known_real_utterances_excluded_by_mask": int((real & (batch["labels"] >= 0) & ~active).sum().item()),
        "clean_correct_support": positive,
        "clean_incorrect_support": supervised - positive,
        "classification_class_support": torch.bincount(
            batch["labels"][active], minlength=logits.shape[-1]
        ).detach().cpu().tolist(),
    }


def training_terms(model, batch, output, objective="legacy", *, teacher=None, adapter=None, views=None):
    """Return loss tensors and aggregate support counts, preserving all views.

    A model carrying ``v2_coefficients`` is CMERC and requires its epoch-start
    teacher or explicitly supplied detached-view fixtures. M3Net has no such
    coefficients and receives only the selected classification objective.
    """
    logits = output["logits"]
    real = batch["umask"].bool()
    active = known_label_mask(batch["labels"], batch["label_mask"], real)
    eligible_batch = {**batch, "label_mask": active}
    classification = classification_loss(logits, batch["labels"], active, model.dataset, objective)
    supports = {
        **_base_support(batch, logits, active),
        "classification_objective": "weighted_nll" if model.dataset == "IEMOCAP" else objective,
        "weights": {"classification": 1.0, "loss": 1.0},
        "views": {},
    }
    if not hasattr(model, "v2_coefficients"):
        if teacher is not None or views is not None:
            raise ValueError("M3Net classification does not consume CMERC auxiliary views")
        return {"classification": classification, "loss": classification}, supports
    if views is None:
        if teacher is None or adapter is None:
            raise ValueError("CMERC requires its frozen epoch-start teacher and forward adapter")
        views = adapter.paper_views(teacher, eligible_batch)
    if set(views) != set(cmerc_adapter.VIEW_NAMES):
        raise ValueError("CMERC must use all three modality and two context views")
    if any(view.shape != logits.shape for view in views.values()):
        raise ValueError("A comparison view changed the padded output shape")
    hidden = output["hidden"]
    if hidden.ndim != 2 or hidden.shape[0] != int(real.sum().item()):
        raise ValueError("CMERC hidden rows must retain every real utterance, including unknown context")
    cases = cmerc_adapter._differences(eligible_batch, logits, views)
    rank = sum(gap.sum() for gap, _, _ in cases)
    contrasts = [cmerc_adapter._contrastive(hidden[allowed[real]], target[allowed])
                 for _, target, allowed in cases]
    modal, context = sum(contrasts[:3]), sum(contrasts[3:])
    coefficients = model.v2_coefficients
    weights = {
        "classification": 1.0,
        "rank": float(coefficients["rank"]),
        "modal_contrast": float(coefficients["modal"]),
        "context_contrast": float(coefficients["context"]),
        "loss": 1.0,
    }
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Auxiliary coefficients must remain finite nonnegative protocol values")
    total = classification + weights["rank"] * rank + weights["modal_contrast"] * modal + weights["context_contrast"] * context
    terms = {"classification": classification, "rank": rank, "modal_contrast": modal,
             "context_contrast": context, "loss": total}
    supports["weights"] = weights
    # Statistics are detached and never introduce another stochastic forward.
    with torch.no_grad():
        base = cmerc_adapter.true_class_log_probability(logits.detach(), batch["labels"], active)
        for name, (_, target, allowed) in zip(cmerc_adapter.VIEW_NAMES, cases):
            changed = cmerc_adapter.true_class_log_probability(views[name].detach(), batch["labels"], allowed)
            n = int(allowed.sum().item())
            positive = int(target[allowed].sum().item())
            negative = n - positive
            supports["views"][name] = {
                "eligible": n,
                "positive": positive,
                "negative": negative,
                "active_cc_hinge": int((allowed & (changed >= base)).sum().item()),
                "positive_pairs_ordered": positive * (positive - 1) + negative * (negative - 1),
                "canonical_unknown_eligible": int((allowed & (batch["labels"] < 0)).sum().item()),
            }
    return terms, supports


@torch.no_grad()
def difficulty_batch(model, batch, output, adapter):
    """Apply the same known-label eligibility to the unchanged Train score."""
    active = known_label_mask(batch["labels"], batch["label_mask"], batch["umask"].bool())
    if torch.any(batch["labels"][active] >= CLASS_COUNTS[model.dataset]):
        raise ValueError("Difficulty has a supervised label outside the class roster")
    return adapter.difficulty_batch(model, {**batch, "label_mask": active}, output)


def _gradient_norm(value, parameters):
    if not parameters or not value.requires_grad:
        return 0.0, 0, 0, True
    gradients = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
    existing = [gradient for gradient in gradients if gradient is not None]
    if not existing:
        return 0.0, 0, 0, True
    finite = all(bool(torch.isfinite(gradient).all().item()) for gradient in existing)
    # Individual reductions stay on the original device. The scalar reduction is
    # in float64 to avoid overflow when adding squared per-parameter norms.
    squared = torch.stack([gradient.detach().float().norm().double().square() for gradient in existing]).sum()
    norm = float(squared.sqrt().item())
    return norm, len(existing), sum(gradient.numel() for gradient in existing), finite and math.isfinite(norm)


def gradient_diagnostics(terms, model, supports):
    """Measure every raw/scaled loss on ALL trainable parameters before backward.

    ``autograd.grad(..., retain_graph=True)`` does not populate, clear, or change
    ``parameter.grad``. The caller still performs the one actual total-loss
    backward/update. No model mode, random generator or objective is changed.
    """
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    selections = {"rank": tuple(cmerc_adapter.VIEW_NAMES),
                  "modal_contrast": tuple(cmerc_adapter.MODALITIES),
                  "context_contrast": ("intra", "inter")}
    rows = []
    for name, value in terms.items():
        if value.ndim != 0:
            raise ValueError("A training objective must be a scalar")
        raw = float(value.detach().item())
        weight = supports["weights"][name]
        norm, present, numel, finite = _gradient_norm(value, parameters)
        selected = {key: supports["views"][key] for key in selections.get(name, ())}
        if selected:
            n = sum(record["eligible"] for record in selected.values())
            if name == "rank":
                positive = sum(record["active_cc_hinge"] for record in selected.values())
                definition = "active CC hinge changed>=base (including exact equality)"
            else:
                positive = sum(record["positive"] for record in selected.values())
                definition = "released binary supervised-contrastive label"
            negative, unit = n - positive, "utterance_view"
        else:
            n = supports["supervised_utterances"]
            positive = supports["clean_correct_support"]
            negative = supports["clean_incorrect_support"]
            definition, unit = "Clean Top-1 correctness", "utterance"
        rows.append({
            "component": name, "raw_loss": raw, "scale": weight, "scaled_loss": raw * weight,
            "raw_gradient_l2": norm, "scaled_gradient_l2": abs(weight) * norm,
            "gradient_domain": "all_trainable_model_parameters", "gradient_finite": finite,
            "loss_finite": math.isfinite(raw), "trainable_parameter_tensors": len(parameters),
            "gradient_parameter_tensors": present, "unused_parameter_tensors": len(parameters) - present,
            "gradient_parameter_values": numel,
            "real_utterances": supports["real_utterances"],
            "supervised_utterances": supports["supervised_utterances"],
            "canonical_unknown_real_utterances": supports["canonical_unknown_real_utterances"],
            "eligible_samples": n, "positive_support": positive, "negative_support": negative,
            "support_definition": definition, "eligibility_unit": unit, "view_support": selected,
        })
    return rows
