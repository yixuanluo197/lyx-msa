"""Single-predictor Logistic reliability mapping and matching E0/E1 metrics."""
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


class SingleClassFold(ValueError):
    """A dialogue-held-out fold has no positive or no negative examples."""


def inputs(confidence, correct):
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct)
    if (confidence.ndim != 1 or correct.shape != confidence.shape or not confidence.size
            or not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1))
            or not np.isin(correct, (0, 1)).all()):
        raise ValueError("One binary outcome and one finite probability are required per scoring row")
    return confidence, correct.astype(np.int8, copy=False)


def map_confidence(confidence, a, b):
    """Apply the original Clean Validation fit to reliability only."""
    c = np.asarray(confidence, dtype=np.float64)
    if (not np.isfinite(c).all() or np.any((c < 0) | (c > 1))
            or not np.isfinite(a) or not np.isfinite(b)):
        raise ValueError("Confidence and frozen coefficients must be finite")
    return expit(a + b * c)


def fit_logistic(confidence, correct, config):
    c, r = inputs(confidence, correct)
    if np.unique(r).size != 2:
        raise SingleClassFold("Validation fit needs both correct and incorrect rows")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(**config).fit(c[:, None], r)
    if (model.classes_.tolist() != [0, 1] or model.coef_.shape != (1, 1) or model.intercept_.shape != (1,)
            or not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all()):
        raise ValueError("Invalid Logistic calibration result")
    a, b = float(model.intercept_[0]), float(model.coef_[0, 0])
    if not np.allclose(map_confidence(c, a, b), model.predict_proba(c[:, None])[:, 1], rtol=0, atol=1e-14):
        raise ValueError("Portable JSON Logistic coefficients do not replay the sklearn fit")
    return a, b, int(model.n_iter_[0])


def grouped_oof(confidence, correct, dialogues, config):
    c, r = inputs(confidence, correct)
    dialogues = np.asarray(dialogues)
    if dialogues.shape != c.shape or np.unique(dialogues).size < 2:
        raise ValueError("Leave-one-dialogue-out needs at least two signed dialogues")
    scored = np.full(c.shape, np.nan, dtype=np.float64)
    details = []
    for dialogue in dict.fromkeys(dialogues.tolist()):
        held = dialogues == dialogue
        fitting = ~held
        entry = {"dialogue_id": dialogue, "training_rows": int(fitting.sum()), "holdout_rows": int(held.sum()),
                 "training_correct": int(r[fitting].sum())}
        try:
            a, b, n_iter = fit_logistic(c[fitting], r[fitting], config)
        except SingleClassFold:
            details.append({**entry, "status": "missing_correctness_class"})
        else:
            scored[held] = map_confidence(c[held], a, b)
            details.append({**entry, "status": "success", "a": a, "b": b, "n_iter": n_iter})
    return scored, details


def score_correctness(probability, correct, *, n_bins=15, epsilon=1e-15):
    q, r = inputs(probability, correct)
    if n_bins != 15 or not 0 < epsilon < 0.5:
        raise ValueError("This experiment uses fixed 15-bin calibration and finite NLL endpoint clipping")
    edges = np.linspace(0., 1., n_bins + 1)
    index = np.searchsorted(edges[1:], q, side="left")
    bins, weights, gaps = [], [], []
    for i in range(n_bins):
        keep = index == i
        if keep.any():
            count = int(keep.sum())
            confidence, accuracy = float(q[keep].mean()), float(r[keep].mean())
            bins.append({"index": i, "count": count, "accuracy": accuracy, "confidence": confidence})
            weights.append(count / len(r))
            gaps.append(abs(confidence - accuracy))
    d = np.asarray(gaps)
    clipped = np.clip(q, epsilon, 1 - epsilon)
    nll = -float(np.where(r == 1, np.log(clipped), np.log1p(-clipped)).mean())
    ranked = np.unique(r).size == 2
    return {"ece": float(d @ weights), "mce": float(d.max()), "rmsce": float(np.sqrt(d**2 @ weights)),
            "binary_brier": float(np.square(q - r).mean()), "binary_nll": nll,
            "auroc": float(roc_auc_score(r, q)) if ranked else None,
            "auprc": float(average_precision_score(r, q)) if ranked else None,
            "mean_confidence": float(q.mean()), "accuracy": float(r.mean()), "bins": bins}
