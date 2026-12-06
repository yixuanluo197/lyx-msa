"""Frozen CMERC Validation screening scope."""

MODEL = "CMERC"
SUPERVISION = "E2_V1_ORIGINAL_LABEL_SUPERVISION"
HUMAN_REVIEW = "PENDING_HUMAN_REVIEW"
SEEDS = tuple(range(20261203, 20261208))
DATASETS = ("IEMOCAP", "MELD")
BASE = "05c1789d9e1eeebc23869d55a62f90c2765d35fb"
FAMILIES = {
    "Text": ("mild", "strong"),
    "Pitch": ("pitch_p1", "pitch_m1", "pitch_p2", "pitch_m2"),
    "Timbre": ("timbre_mild", "timbre_strong"),
    "Occlusion": ("occlusion_20", "occlusion_10", "occlusion_30"),
    "Blur": ("blur_sigma2", "blur_sigma1", "blur_sigma3"),
}
PRIMARY = ("mild", "pitch_p1", "pitch_m1", "timbre_mild", "occlusion_20", "blur_sigma2")
AUXILIARY = tuple(c for values in FAMILIES.values() for c in values if c not in PRIMARY)
JOINT = ("TA", "TV", "AV", "TAV")
METHODS = ("raw", "confidence", "confidence_js", "confidence_d", "confidence_js_d")
METRICS = ("brier", "nll", "ece", "auroc", "auprc", "aurc")
