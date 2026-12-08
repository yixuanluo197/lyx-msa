"""Predeclared formula, selection rule and stage boundaries."""

BASE = "1675716fcf93bf3af62c999cd821ae7a0499e082"
STATUS = "EXPLORATORY_UNREVIEWED_NOT_FOR_FINAL_CLAIM"
FORMAL = "PENDING_HUMAN_REVIEW"
SEEDS = tuple(range(20261203, 20261208))
DATASETS = ("IEMOCAP", "MELD")
FEATURES = ("JS_T", "D_T", "mu_T", "delta_T", "abs_delta_T",
            "JS_A", "D_A", "mu_A", "delta_A", "abs_delta_A",
            "JS_V", "D_V", "mu_V", "delta_V", "abs_delta_V")
COLUMNS = {"D_only": (1, 6, 11), "mu_only": (2, 7, 12), "D_mu": (1, 2, 6, 7, 11, 12)}
PENALTIES = {"IEMOCAP": (.03, .1, .3), "MELD": (.003, .01, .03)}
METRICS = ("brier", "nll", "ece15", "auroc", "auprc")
BRIER_NEAR = 1e-4
PRIMARY = {"text": ("mild",), "audio": ("pitch_p1", "pitch_m1", "timbre_mild"),
           "visual": ("occlusion_20", "blur_sigma2")}


def choose(rows):
    """Choose per dataset using Validation only; retain prespecified fallback."""
    candidates = [r for r in rows if r["model"] in {f"Piecewise_{m}" for m in COLUMNS}
                  and r["scope"] == "full_validation" and r["descriptive_gain"]]
    if not candidates:
        return "D_mu", {"reason": "no_method_passed; prespecified_exploratory_fallback",
                         "validated_incremental_method": False, "brier_near_threshold": BRIER_NEAR}
    minimum = min(r["brier_mean"] for r in candidates)
    near = [r for r in candidates if r["brier_mean"] <= minimum + BRIER_NEAR]
    best = min(near, key=lambda r: (len(COLUMNS[r["model"].removeprefix("Piecewise_")]),
                                   r["brier_mean"], r["model"]))
    return best["model"].removeprefix("Piecewise_"), {
        "reason": "passed_validation_gain; lower_Brier_then_near_simpler",
        "validated_incremental_method": True, "brier_near_threshold": BRIER_NEAR,
        "qualified_methods": [r["model"] for r in candidates]}
