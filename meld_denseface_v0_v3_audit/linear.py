"""Fixed visual-only linear diagnostics, with explicit paired fit cohorts."""

from hashlib import sha256
import json

import numpy as np

CLASS_ORDER = tuple(range(7))
METHOD = "StandardScaler on paired Train only; float32 / sqrt(width); RidgeClassifier(alpha=1, solver=lsqr)"


def _digest(value):
    array = np.ascontiguousarray(value)
    return sha256(array.dtype.str.encode() + str(array.shape).encode() + array.tobytes()).hexdigest()


def diagnose(train_features, validation_features, train_labels, validation_labels,
             train_mask, validation_mask, *, comparison, class_order=CLASS_ORDER, transfer=False):
    """Fit each representation on identical rows; return aggregates, never weights.

    Optional cross-representation evaluation reuses the *training source's*
    scaler and fitted classifier unchanged. It is a drop-in linear proxy, not a
    CMERC run or evidence of a downstream performance improvement.
    """
    from sklearn.linear_model import RidgeClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.preprocessing import StandardScaler

    if set(train_features) != set(validation_features) or not train_features:
        raise ValueError("Require the same nonempty representation names in both roles")
    labels = [np.asarray(train_labels), np.asarray(validation_labels)]
    masks = [np.asarray(train_mask), np.asarray(validation_mask)]
    for y, mask in zip(labels, masks):
        if y.ndim != 1 or y.dtype.kind not in "iu" or mask.dtype != np.bool_ or mask.shape != y.shape:
            raise ValueError("Require aligned integer labels and explicit Boolean cohorts")
        if not np.isin(y[mask], class_order).all():
            raise ValueError("Unexpected emotion label in the paired cohort")
    width = None
    for name in train_features:
        for matrix, y in zip((train_features[name], validation_features[name]), labels):
            matrix = np.asarray(matrix)
            if matrix.ndim != 2 or len(matrix) != len(y) or not np.isfinite(matrix).all():
                raise ValueError("Expected finite Canonical-aligned feature matrices")
            width = matrix.shape[1] if width is None else width
            if width < 1 or matrix.shape[1] != width:
                raise ValueError("Paired feature widths differ")
    train_y, val_y = (y[mask] for y, mask in zip(labels, masks))
    classes = tuple(map(int, class_order))
    counts = lambda values: {str(c): int(np.sum(values == c)) for c in classes}
    shared = {"record_type": "linear_probe", "comparison": comparison, "split": "validation",
              "train_n": len(train_y), "validation_n": len(val_y), "feature_width": width,
              "train_class_counts": counts(train_y), "validation_class_counts": counts(val_y),
              "train_cohort_mask_sha256": _digest(masks[0]), "validation_cohort_mask_sha256": _digest(masks[1]),
              "class_order": list(classes), "estimator": METHOD, "alpha": 1., "hyperparameter_search": False,
              "validation_used_for_scaler_or_fit": False, "cmerc_training_or_forward": False,
              "human_review_status": "PENDING_HUMAN_REVIEW"}
    if not len(train_y) or not len(val_y) or set(train_y.tolist()) != set(classes):
        return [{**shared, "train_source": name, "evaluation_source": destination, "scaler_source": name,
                 "status": "not_estimable_empty_cohort_or_missing_train_class",
                 "accuracy": None, "weighted_f1": None, "macro_f1": None}
                for name in train_features for destination in (list(train_features) if transfer else [name])]
    rows = []
    for source, matrix in train_features.items():
        scaler = StandardScaler().fit(np.asarray(matrix)[masks[0]])
        train_x = scaler.transform(np.asarray(matrix)[masks[0]]).astype(np.float32) / np.sqrt(width)
        classifier = RidgeClassifier(alpha=1, solver="lsqr").fit(train_x, train_y)
        destinations = list(train_features) if transfer else [source]
        for destination in destinations:
            val_x = scaler.transform(np.asarray(validation_features[destination])[masks[1]]).astype(np.float32) / np.sqrt(width)
            prediction = classifier.predict(val_x)
            rows.append({**shared, "train_source": source, "evaluation_source": destination,
                         "scaler_source": source, "scaler_mean_sha256": _digest(scaler.mean_),
                         "scaler_scale_sha256": _digest(scaler.scale_), "scaler_fit_n": int(scaler.n_samples_seen_),
                         "status": "completed", "evaluation_mode": "self_representation" if source == destination else "unchanged_linear_transfer",
                         "accuracy": float(accuracy_score(val_y, prediction)),
                         "weighted_f1": float(f1_score(val_y, prediction, labels=classes, average="weighted", zero_division=0)),
                         "macro_f1": float(f1_score(val_y, prediction, labels=classes, average="macro", zero_division=0)),
                         "macro_f1_label_policy": "Fixed class order; sklearn zero_division=0; class support is separately reported",
                         "per_class_f1": f1_score(val_y, prediction, labels=classes, average=None, zero_division=0).tolist(),
                         "confusion_matrix": confusion_matrix(val_y, prediction, labels=classes).tolist(),
                         "interpretation": "Same-cohort descriptive visual diagnostic. Transfer rows do not retrain or run CMERC; no matched-face human truth is implied."})
    # Catch accidental model/NumPy object leakage into the aggregate schema.
    json.dumps(rows, allow_nan=False)
    return rows


def linear_diagnostics(features, valid, labels, label_valid=None):
    """Return the predeclared pair and three-way diagnostics, never mix cohorts."""
    if set(features) != {"train", "validation"} or set(valid) != set(features) or set(labels) != set(features):
        raise ValueError("Only explicit Train/Validation inputs are allowed")
    if label_valid is None:
        label_valid = {split: np.ones(len(labels[split]), dtype=bool) for split in features}
    comparisons = (("A_v0_v3", ("v0", "v3"), True),
                   ("B_official_v3", ("official", "v3"), False),
                   ("C_all_three", ("v0", "v3", "official"), False))
    output = []
    for comparison, names, transfer in comparisons:
        masks = {split: np.logical_and.reduce([np.asarray(valid[split][name], dtype=bool) for name in names])
                 & label_valid[split] for split in features}
        output.extend(diagnose({name: features["train"][name] for name in names},
                               {name: features["validation"][name] for name in names},
                               labels["train"], labels["validation"], masks["train"], masks["validation"],
                               comparison=comparison, transfer=transfer))
    return output
