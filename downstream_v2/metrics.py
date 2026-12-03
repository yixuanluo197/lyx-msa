"""Metrics for frozen downstream predictions, without reading any data source."""

import numpy as np

from evaluation_metrics import calibration_metrics, confidence_enhancement_level
from scripts.evaluate_checkpoint import classification_metrics, dataset_config


CLASSES = {name: dataset_config(name).class_names for name in ("IEMOCAP", "MELD")}
VIEWS = ("text", "audio", "visual", "intra_context", "inter_context")


def _matrix(values, shape, label_mask, description):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != shape:
        raise ValueError(f"{description} must have shape {shape}")
    return values[label_mask]


def _check_probabilities(values, description):
    if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)
            or not np.allclose(values.sum(axis=1), 1, atol=2e-6, rtol=0)):
        raise ValueError(f"{description} must contain finite normalized probabilities")


def _pair(probabilities, log_probabilities, shape, mask, description):
    if probabilities is None and log_probabilities is None:
        raise ValueError(f"Missing {description}")
    log_prob = None
    if log_probabilities is not None:
        log_prob = _matrix(log_probabilities, shape, mask, description)
        if not np.isfinite(log_prob).all() or np.any(log_prob > 0):
            raise ValueError(f"{description} must contain finite normalized log probabilities")
    p = (np.exp(log_prob) if probabilities is None else
         _matrix(probabilities, shape, mask, description))
    _check_probabilities(p, description)
    if log_prob is None:
        with np.errstate(divide="ignore"):
            log_prob = np.log(p)
    elif not np.allclose(np.exp(log_prob), p, atol=2e-6, rtol=0):
        raise ValueError(f"{description} probabilities and log probabilities disagree")
    return p, log_prob


def _cel(labels, p, log_p, probabilities, log_probabilities, shape, mask):
    if probabilities is None and log_probabilities is None:
        return None, None
    for views in (probabilities, log_probabilities):
        if views is not None and set(views) != set(VIEWS):
            raise ValueError("CEL requires text, audio, visual, intra and inter removal views")
    removed, removed_log = {}, {}
    for view in VIEWS:
        removed[view], removed_log[view] = _pair(
            None if probabilities is None else probabilities[view],
            None if log_probabilities is None else log_probabilities[view],
            shape, mask, f"{view} removal",
        )
    paper = confidence_enhancement_level(labels, p, removed)
    paper["scale"] = "sum of positive true-class probability differences"
    index = np.arange(labels.size), labels
    compatible = None
    if np.isfinite(log_p[index]).all() and all(
            np.isfinite(values[index]).all() for values in removed_log.values()):
        compatible = confidence_enhancement_level(labels, log_p, removed_log)
    return paper, compatible


def evaluate(
    labels, probabilities, *, dataset, label_mask=None, removed_probabilities=None,
    log_probabilities=None, removed_log_probabilities=None, n_bins=15,
):
    """Evaluate known targets and optional five original CMERC views.

    Input arrays follow the same flat utterance order. Explicit label masks are
    independent of modality validity and take precedence over the -1 sentinel.
    Classification, confidence calibration and success-ranking metrics are
    percentages. Brier and log loss are unscaled. `cel` uses the predictive
    probabilities of paper Eqs. (2–4, 10), while `cel_reference_logp` reproduces
    released code's log-probability scale. Neither CEL is a post-hoc adjustment.
    AUC fields are None when prediction correctness has no variation.
    """
    if dataset not in CLASSES:
        raise ValueError(f"Unregistered dataset {dataset!r}")
    names = CLASSES[dataset]
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        raise ValueError("Labels must be a flat integer array")
    mask = labels >= 0 if label_mask is None else np.asarray(label_mask)
    if mask.dtype != np.bool_ or mask.shape != labels.shape or not mask.any():
        raise ValueError("A flat Boolean label mask with a supervised row is required")
    y = labels[mask]
    if np.any(y < 0) or np.any(y >= len(names)):
        raise ValueError("A supervised label is outside the Canonical class indices")
    shape = (labels.size, len(names))
    p, log_p = _pair(probabilities, log_probabilities, shape, mask, "Full prediction")
    pred = p.argmax(axis=1)
    result = classification_metrics(y, pred, names)
    result["labeled_rows"] = result.pop("num_samples")
    result["classwise"] = result.pop("per_class")
    result["excluded_rows"] = int((~mask).sum())
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("The number of confidence bins must be a positive integer")

    confidence = p.max(axis=1)
    correct = (pred == y).astype(np.float64)
    cal = calibration_metrics(y, p, n_bins=n_bins)
    for key in ("auroc", "auprc"):
        value = cal.pop(key + "_success")
        cal[key + "_correctness"] = value if np.isfinite(value) else None
    true_log = log_p[np.arange(y.size), y]
    nll_finite = np.isfinite(true_log).all()
    squared_correctness = (confidence - correct) ** 2
    cal.update(
        rmse_correctness=float(100 * np.sqrt(squared_correctness.mean())),
        nll=float(-true_log.mean()) if nll_finite else None,
        nll_infinite=not nll_finite,
        brier_multiclass=float(np.square(p - np.eye(len(names))[y]).sum(axis=1).mean()),
        brier_correctness=float(squared_correctness.mean()),
    )
    cal["cel"], cal["cel_reference_logp"] = _cel(
        y, p, log_p, removed_probabilities, removed_log_probabilities, shape, mask
    )
    return {"classification": result, "calibration": cal}
