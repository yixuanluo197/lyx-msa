"""Predeclared exploratory models; no outer-label feature selection."""

BASE = "f5c43c0dec428ad0933916678515298f044b542b"
STATUS = "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM"
FORMAL = "PENDING_HUMAN_REVIEW"
SEEDS = tuple(range(20261203, 20261208))
DATASETS = ("IEMOCAP", "MELD")
MODALITIES = ("Text", "Audio", "Visual")
INDICATORS = ("JS", "D_pred", "mu", "delta_signed", "delta_absolute")
FEATURES = tuple(f"{mode}_{metric}" for mode in MODALITIES for metric in INDICATORS)
METRICS = ("brier", "nll", "ece15", "auroc", "auprc")
PENALTIES = {"IEMOCAP": (.03, .1, .3), "MELD": (.003, .01, .03)}


def specs():
    models = {}
    for m, mode in enumerate(MODALITIES):
        for j, name in enumerate(INDICATORS[:4]):
            models[f"{mode}_{name}"] = {"family": "single", "columns": (5*m+j,), "sensitivity": False}
    for j, name in enumerate(INDICATORS[:4]):
        models[f"{name}_only"] = {"family": "indicator_group", "columns": tuple(5*m+j for m in range(3)), "sensitivity": False}
    for m, mode in enumerate(MODALITIES):
        models[f"{mode}_only"] = {"family": "modality_group", "columns": tuple(5*m+j for j in range(4)), "sensitivity": False}
    for name, columns in (("JS+D_pred", (0,1)), ("JS+mu", (0,2)), ("D_pred+delta_signed", (1,3))):
        models[name] = {"family": "combination", "columns": tuple(5*m+j for m in range(3) for j in columns), "sensitivity": False}
    models["Full_E2"] = {"family": "full", "columns": tuple(5*m+j for m in range(3) for j in range(4)), "sensitivity": False}
    for m, mode in enumerate(MODALITIES):
        models[f"{mode}_delta_absolute"] = {"family": "absolute_sensitivity", "columns": (5*m+4,), "sensitivity": True}
    models["delta_absolute_only"] = {"family": "absolute_sensitivity", "columns": (4,9,14), "sensitivity": True}
    return models


def route_name(columns):
    modes = {column // 5 for column in columns}
    return MODALITIES[next(iter(modes))] if len(modes) == 1 else "Any"


def bias_name(route):
    return "Bias_only" if route == "Any" else f"Bias_only_{route}"


COMPARISONS = {
    "JS+D_pred": ("JS_only", "D_pred_only"),
    "JS+mu": ("JS_only", "mu_only"),
    "D_pred+delta_signed": ("D_pred_only", "delta_signed_only"),
    "Full_E2": ("JS_only", "D_pred_only", "mu_only", "delta_signed_only", "JS+D_pred", "JS+mu", "D_pred+delta_signed"),
    "delta_absolute_only": ("delta_signed_only",),
    **{f"{mode}_delta_absolute": (f"{mode}_delta_signed",) for mode in MODALITIES},
}
