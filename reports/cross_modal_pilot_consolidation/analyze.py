"""Aggregate existing signed Validation predictions without model or feature execution."""

import csv
import hashlib
import io
import itertools
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = tuple(range(20261203, 20261208))
DATASETS = ("IEMOCAP", "MELD")
MODELS = ("m3net", "cmerc")
TEXT = "text_adjective_masking_pilot"
AUDIO = "audio_pilot"
VISUAL = "visual_pilot"
DIAG = "meld_audio_feature_diagnosis"
E1_PATH = "confidence_calibration/clean_e1/E1_PARAMETERS.json"
SPLIT_PATH = "canonical_split/canonical_split_manifest.json"
SOURCE = {
    "text": ("text-adjective-masking-pilot", "bca7e762b87dbbf1a9bf69ce7ecb486945ea1494"),
    "audio": ("audio-pilot", "7c178d65f4bc5b7e4372b7d1139cb34133ac4153"),
    "visual": ("visual-pilot-meld-audio-diagnostic", "b61e06a4e4ba0b67f3d875d5dadb627e2498dfc9"),
    "e1": ("clean-e1-confidence-calibration", "9eec3c17906459dc623189dde2042afef4fba46e"),
}
ARCHIVES = {
    "text": (f"{TEXT}/local/degree_guarded/PREDICTION_RESPONSES.jsonl", TEXT,
             "VALIDATION_SOURCE_AND_REPLAY.json", "private_complete_predictions_sha256"),
    "audio": (f"{AUDIO}/local/seeded_wave/PREDICTION_RESPONSES.jsonl", AUDIO,
              "AUDIO_PAIRED_INFERENCE_AUDIT.json", "private_response_sha256"),
    "visual": (f"{VISUAL}/local/PREDICTION_RESPONSES.jsonl", VISUAL,
               "VISUAL_PAIRED_INFERENCE_AUDIT.json", "private_predictions_sha256"),
}
CONDITIONS = {
    "text": {
        "mild": ("adjective_masking", "one visible ADJ per version"),
        "strong": ("adjective_masking", "all visible ADJs together"),
    },
    "audio": {
        **{f"pitch_{direction}{level}": ("pitch", f"{sign}{level} semitones")
           for direction, sign in (("m", "-"), ("p", "+")) for level in (1, 2, 3)},
        "timbre_mild": ("timbre", "1.05 formant ratio"),
        "timbre_strong": ("timbre", "1.12 formant ratio"),
    },
    "visual": {
        **{f"occlusion_{level}": ("face_occlusion", f"{level}% lower-face mean fill")
           for level in (10, 20, 30)},
        **{f"blur_sigma{level}": ("face_blur", f"Gaussian sigma {level}")
           for level in (1, 2, 3)},
    },
}
METRICS = (
    "flip_rate", "confidence_change", "original_class_probability_drop", "js_divergence",
    "entropy_change", "margin_change", "accuracy_change", "e1_confidence_change", "mu", "delta",
    "clean_accuracy", "corrupted_accuracy",
)
RISK = {
    "negative_clean_confidence": ("clean_confidence", -1),
    "flip_rate": ("flip_rate", 1), "mu": ("mu", 1), "delta": ("delta", 1),
    "js_divergence": ("js_divergence", 1),
    "original_class_probability_drop": ("original_class_probability_drop", 1),
    "entropy_change": ("entropy_change", 1), "negative_margin_change": ("margin_change", -1),
}
PENDING = "PENDING_HUMAN_REVIEW"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Sources:
    def __init__(self):
        self.public = {}
        self.private = {}

    def git(self, name, path):
        commit = SOURCE[name][1]
        content = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)
        self.public[(name, path)] = digest(content)
        return content

    def json(self, name, path):
        return json.loads(self.git(name, path))

    def table(self, name, folder, filename):
        content = self.git(name, f"reports/{folder}/{filename}")
        return list(csv.DictReader(io.StringIO(content.decode())))

    def archive(self, name, path, expected):
        content = (ROOT / path).read_bytes()
        actual = digest(content)
        require(actual == expected, f"Archive SHA-256 mismatch for {name}")
        self.private[name] = {"relative_path": path, "sha256": actual}
        return (json.loads(line) for line in content.splitlines())

    def manifest(self, outputs, checks):
        return {
            "split": "validation", "test_inputs_opened": False, "human_review": PENDING,
            "physical_predictions": "private; only aggregates exported",
            "sources": {
                name: {"branch": f"codex/{branch}", "commit": commit,
                       "files": {path: sha for (key, path), sha in self.public.items() if key == name}}
                for name, (branch, commit) in SOURCE.items()
            },
            "private_archive_receipts": self.private,
            "checks": checks,
            "analysis_policy": {
                "seeds": list(SEEDS), "clean_cross_archive_probability_atol": 1e-6,
                "confidence_bin_width_for_diagnostic": [0.1, 0.05],
                "cross_modal_minimum_utterances_for_numeric_output": 5,
                "flip_confidence_change_tolerance": 1e-8, "high_confidence_edited_threshold": 0.8,
            },
            "output_sha256": {path.name: digest(path.read_bytes()) for path in outputs},
        }


def response(p, q, label, a, b):
    """Use natural logarithms and the original Clean class on both sides."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    clean = np.sort(p)
    edit = np.sort(q)
    i, j = int(p.argmax()), int(q.argmax())
    c0, c1 = float(clean[-1]), float(edit[-1])
    flip = i != j
    p_norm, q_norm = p / p.sum(), q / q.sum()
    mid = (p_norm + q_norm) / 2

    def kl(x, y):
        valid = x > 0
        return np.dot(x[valid], np.log(x[valid] / y[valid]))

    def e1(c):
        return 1 / (1 + np.exp(-(a + b * c)))

    js = max(0., float((kl(p_norm, mid) + kl(q_norm, mid)) / 2))
    entropy_change = float(kl(p_norm, np.ones_like(p_norm)) - kl(q_norm, np.ones_like(q_norm)))
    change = c1 - c0
    high_up_flip = flip and change > 1e-8 and c1 >= 0.8
    return {
        "clean_confidence": c0, "edited_confidence": c1, "flip_rate": float(flip),
        "confidence_change": change, "original_class_probability_drop": float(p[i] - q[i]),
        "js_divergence": js, "entropy_change": entropy_change,
        "margin_change": float((edit[-1] - edit[-2]) - (clean[-1] - clean[-2])),
        "clean_accuracy": float(i == label), "corrupted_accuracy": float(j == label),
        "accuracy_change": float(int(j == label) - int(i == label)),
        "clean_e1": e1(c0), "edited_e1": e1(c1), "e1_confidence_change": e1(c1) - e1(c0),
        "flip_up": float(flip and change > 1e-8), "flip_down": float(flip and change < -1e-8),
        "flip_tie": float(flip and abs(change) <= 1e-8),
        "flip_up_edited_conf_ge_0p8": float(high_up_flip),
        "flip_up_edited_conf_ge_0p8_and_wrong": float(high_up_flip and j != label),
        "nonflip_js_gt_1e_minus_8": float(not flip and js > 1e-8),
        "nonflip_js_ge_0p001": float(not flip and js >= 0.001),
        "nonflip_js_ge_0p01": float(not flip and js >= 0.01),
        "nonflip_js_ge_0p001_stable_confidence": float(not flip and js >= 0.001 and abs(change) <= 0.01),
        "mu": float(flip * c1), "delta": abs(change),
    }


def summarize_versions(rows):
    metrics = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    metrics["delta"] = abs(metrics["confidence_change"])
    metrics["k"] = len(rows)
    return metrics


def identity(r):
    return (str(r["dialogue_id"]), str(r["utterance_id"]), int(r["source_utterance_index"]))


def load(sources):
    e1_bytes = sources.git("e1", E1_PATH)
    e1_hash = digest(e1_bytes)
    sources.git("e1", "confidence_calibration/clean_e1/protocol.json")
    e1 = json.loads(e1_bytes)
    split_bytes = sources.git("visual", SPLIT_PATH)
    require(digest(split_bytes) == e1["canonical_split_sha256"], "Canonical split SHA-256 mismatch")
    canonical = {d: x["splits"]["validation"] for d, x in json.loads(split_bytes)["datasets"].items()}
    require(e1["fit_split"] == "validation" and e1["original_checkpoints_only"], "Wrong E1 protocol")
    require(set(e1["calibrators"]) == {f"{d}/{m}/{s}" for d, m, s in
                                     itertools.product(DATASETS, MODELS, SEEDS)}, "Wrong E1 roster")

    values = defaultdict(lambda: defaultdict(dict))
    clean = {}
    seen = {}
    audio_rows = {}
    clean_max_delta = 0.
    e1_max_delta = 0.
    archive_counts = {}
    for modality, (path, folder, receipt, hash_key) in ARCHIVES.items():
        audit = sources.json(modality, f"reports/{folder}/{receipt}")
        require(not audit["test_inputs_opened"], "Unexpected source split")
        require(audit.get("clean_e1_sha256", audit.get("e1_parameters_sha256")) == e1_hash,
                "Source E1 SHA-256 mismatch")
        checks = ("FINAL_REPORT.md",)
        more = {
            "text": ("PILOT_BEHAVIOR_REPORT.md", "VALIDATION_ADJECTIVE_COVERAGE.csv",
                     "PILOT_PAIRED_CONTRASTS.csv", "PILOT_VERSION_COVERAGE.csv",
                     "PILOT_CORRECTNESS_CONCORDANCE.csv", "PILOT_BEHAVIOR_SUMMARY.csv"),
            "audio": ("AUDIO_PAIRED_RESPONSE.md", "AUDIO_QC.md", "AUDIO_MATCHED_CONTRASTS.csv",
                      "AUDIO_RESPONSE_SUMMARY.csv"),
            "visual": ("VISUAL_PAIRED_RESPONSE.md", "VISUAL_QC.md", "VISUAL_MATCHED_CONTRASTS.csv",
                       "VISUAL_RESPONSE_SUMMARY.csv"),
        }
        for name in checks + more[modality]:
            sources.git(modality, f"reports/{folder}/{name}")
        sources.git(modality, f"{folder}/protocol.json")
        archive_counts[modality] = 0
        for row in sources.archive(modality, path, audit[hash_key]):
            require(row["split"] == "validation", "Non-Validation row")
            cond = row["condition"]
            if cond not in CONDITIONS[modality]:
                require((modality == "audio" and cond.startswith("noise_")) or
                        (modality == "text" and cond.startswith("random_")), "Unexpected condition")
                continue
            d, m, s = row["dataset"], row["model"], row["seed"]
            key = identity(row)
            require(row["valid"] and key[0] in set(map(str, canonical[d]["dialogue_ids"])),
                    "Invalid row or non-Canonical dialogue")
            cal = e1["calibrators"][f"{d}/{m}/{s}"]
            require(row["checkpoint_sha256"] == cal["checkpoint_sha256"], "Wrong frozen Checkpoint")
            src = row.get("validation_predictions_sha256", row.get("prediction_archive_sha256"))
            require(src == cal["validation_predictions_sha256"], "Wrong Clean prediction archive")
            p, q = map(np.asarray, (row["clean_probs"], row["corrupted_probs"]))
            nc = 6 if d == "IEMOCAP" else 7
            label = row["label"]
            require(0 <= label < nc, "Unknown label in eligible Pilot cohort")
            for x in (p, q):
                require(x.shape == (nc,) and np.isfinite(x).all() and min(x) >= 0 and
                        abs(x.sum() - 1) < 1e-6, "Invalid Softmax")
            identity_key = (d, *key[:2])
            require(seen.setdefault(identity_key, (key[2], label)) == (key[2], label),
                    "Source utterance index or label differs across archives")
            clean_key = d, m, s, key
            ref = clean.setdefault(clean_key, p)
            difference = float(np.max(np.abs(ref - p)))
            clean_max_delta = max(clean_max_delta, difference)
            require(difference <= 1e-6 and ref.argmax() == p.argmax(), "Clean mismatch across archives")

            x = response(p, q, label, cal["a"], cal["b"])
            errors = [abs(x[field] - row[field]) for field in
                      ("js_divergence", "confidence_change", "entropy_change", "margin_change",
                       "original_class_probability_drop")]
            require(max(errors) <= 1e-9, "Archived metric does not reproduce")
            for archive_field, field in (("clean_e1", "clean_e1"), ("corrupted_e1", "edited_e1")):
                error = abs(row[archive_field] - x[field])
                e1_max_delta = max(e1_max_delta, error)
                require(error <= 1e-9, "Frozen E1 does not reproduce")

            edit = row["edited_pixels_sha256"] if modality == "visual" else row["corrupted_sha256"]
            versions = values[d, m, s, modality, cond][key]
            require(edit not in versions, "Duplicate physical edit within a condition")
            versions[edit] = x
            if d == "MELD" and modality == "audio":
                audio_rows[m, s, cond, row["case_id"]] = (cond, key, p, q, label)
            archive_counts[modality] += 1

    require(archive_counts == {"text": 2330, "audio": 6590, "visual": 6000},
            "Unexpected core record count")
    verify_meld_replay(sources, audio_rows)
    per_utterance = {cell: {key: summarize_versions(list(versions.values())) for key, versions in rows.items()}
                     for cell, rows in values.items()}
    expected = set((d, m, s, mod, cond) for d, m, s in itertools.product(DATASETS, MODELS, SEEDS)
                   for mod, cases in CONDITIONS.items() for cond in cases)
    require(set(values) == expected, "Incomplete dataset × model × Seed × condition roster")
    for d, mod in itertools.product(DATASETS, CONDITIONS):
        for cond in CONDITIONS[mod]:
            base = values[d, MODELS[0], SEEDS[0], mod, cond]
            target = {key: set(versions) for key, versions in base.items()}
            for m, s in itertools.product(MODELS, SEEDS):
                other = values[d, m, s, mod, cond]
                require({key: set(versions) for key, versions in other.items()} == target,
                        "Model/Seed physical edit roster drift")
    verification = verify_tables(sources, per_utterance)
    return values, per_utterance, canonical, {
        "core_condition_records": archive_counts, "source_table_max_abs_drift": verification,
        "clean_probability_max_abs_drift_on_repeated_or_matched_rows": clean_max_delta,
        "e1_max_abs_drift": e1_max_delta, "meld_audio_replay_pairs_cross_checked": len(audio_rows),
        "public_seed_metric_values_verified": 2640,
        "e1_parameters_sha256": e1_hash,
    }


def verify_meld_replay(sources, archived):
    folder = f"reports/{DIAG}"
    for name in ("FINAL_DECISION.md", "MELD_LAYER_TRACE.md", "MELD_DOWNSTREAM_RESPONSE.md",
                 "LAYER_CHANGE_SUMMARY.csv", "RESPONSE_PER_SEED.csv", "RESPONSE_FIVE_SEEDS.csv"):
        sources.git("visual", f"{folder}/{name}")
    receipt = sources.json("visual", f"{folder}/SHA256_MANIFEST.json")
    require(receipt["role"] == "validation" and not receipt["test_inputs_opened"] and
            receipt["noise_pairs"] == 0, "Wrong MELD replay scope")
    verified = set()
    max_delta = 0.
    for item in receipt["private_stage"]["downstream_replay"]:
        seed = item["seed"]
        for row in sources.archive(f"meld_audio_diagnosis_{seed}",
                                   f"{DIAG}/local/{seed}_replayed_predictions.jsonl",
                                   item["artifact_sha256"]):
            key = (row["model"], seed, row["condition"], row["case_id"])
            cond, utterance, p, q, label = archived[key]
            require(row["role"] == "validation" and row["seed"] == seed and
                    (row["condition"], identity(row), row["label"]) == (cond, utterance, label) and
                    key not in verified, "MELD audio replay identity mismatch")
            for ref, field in ((p, "clean_probs"), (q, "corrupted_probs")):
                replay = np.asarray(row[field])
                max_delta = max(max_delta, float(np.max(np.abs(ref - replay))))
                require(ref.argmax() == replay.argmax(), "MELD replay Top-1 differs")
            verified.add(key)
    require(verified == set(archived) and max_delta <= 1e-6, "MELD replay failed full parity")
    sources.replay_probability_max_delta = max_delta


def verify_tables(sources, per_utterance):
    max_difference = 0.
    compared = 0
    fields = METRICS[:8]
    for modality, folder, name in (
        ("text", TEXT, "PILOT_BEHAVIOR_PER_SEED.csv"),
        ("audio", AUDIO, "AUDIO_RESPONSE_PER_SEED.csv"),
        ("visual", VISUAL, "VISUAL_RESPONSE_PER_SEED.csv"),
    ):
        for r in sources.table(modality, folder, name):
            if r["condition"] not in CONDITIONS[modality]:
                continue
            if r.get("clean_status", "all") != "all" or r.get("cohort", "all_valid") != "all_valid":
                continue
            cell = (r["dataset"], r["model"], int(r["seed"]), modality, r["condition"])
            rows = list(per_utterance[cell].values())
            require(len(rows) == int(r["utterances"]), "Source report cohort size drift")
            if modality == "text":
                metric = {"correctness_change": "accuracy_change"}.get(r["metric"], r["metric"])
                pairs = [(metric, r["mean"])] if metric in (*fields, "mu", "delta") else []
            else:
                pairs = [(metric, r[metric]) for metric in fields]
            for field, old in pairs:
                diff = abs(float(np.mean([x[field] for x in rows])) - float(old))
                max_difference = max(diff, max_difference)
                compared += 1
    require(compared == 2640 and max_difference < 1e-9, "Published Seed metric parity failed")
    return max_difference


def csv_output(name, rows):
    path = HERE / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def cell_name(d, m, mod, cond):
    family, parameter = CONDITIONS[mod][cond]
    return {"dataset": d, "model": m, "modality": mod, "family": family, "condition": cond,
            "parameter": parameter, "human_review": PENDING}


def stats(series):
    return float(np.mean(series)), float(np.std(series, ddof=1)) if len(series) > 1 else ""


def summary(per_utterance, canonical):
    overall, per_seed = [], []
    for d, m, mod in itertools.product(DATASETS, MODELS, CONDITIONS):
        for cond in CONDITIONS[mod]:
            name = cell_name(d, m, mod, cond)
            summaries = []
            for s in SEEDS:
                rows = per_utterance[d, m, s, mod, cond]
                n, k = len(rows), sum(x["k"] for x in rows.values())
                head = {
                    **name, "canonical_validation_utterances": canonical[d]["utterance_count"],
                    "utterances": n, "dialogues": len({key[0] for key in rows}),
                    "fraction_all_canonical_validation_utterances": n / canonical[d]["utterance_count"],
                    "fraction_50_sample_pilot_roster": n / 50, "physical_versions": k,
                    "k_mean": k / n, "k2_or_more_utterances": sum(x["k"] >= 2 for x in rows.values()),
                    "k_max": max(x["k"] for x in rows.values()),
                }
                result = {f: float(np.mean([x[f] for x in rows.values()])) for f in METRICS}
                summaries.append(result)
                per_seed.append({**head, "seed": s, **result})
            combined = {}
            for f in METRICS:
                combined[f"{f}_mean"], combined[f"{f}_seed_sd"] = stats([x[f] for x in summaries])
            overall.append({**head, "seed_count": len(SEEDS), **combined})
    return overall, per_seed


def unique_events(values):
    """Deduplicate aliased Mild/Strong input hashes only for event-level phenomena."""
    events = {}
    for (d, m, s, mod, _), utts in values.items():
        for key, versions in utts.items():
            for sha, x in versions.items():
                identity_key = (d, m, s, mod, key, sha)
                first = events.setdefault(identity_key, x)
                require(first == x, "Aliased physical edit has inconsistent prediction")
    return events


def phenomena(values):
    groups = defaultdict(list)
    for (d, m, s, mod, _, _), x in unique_events(values).items():
        groups[d, m, s, mod].append(x)
    fields = ("flip_up", "flip_down", "flip_tie", "flip_up_edited_conf_ge_0p8",
              "flip_up_edited_conf_ge_0p8_and_wrong", "nonflip_js_gt_1e_minus_8", "nonflip_js_ge_0p001", "nonflip_js_ge_0p01",
              "nonflip_js_ge_0p001_stable_confidence")
    return [{"dataset": d, "model": m, "seed": s, "modality": mod, "events": len(rows),
             "nonflip_events": sum(not x["flip_rate"] for x in rows),
             **{field: int(sum(x[field] for x in rows)) for field in fields}}
            for (d, m, s, mod), rows in sorted(groups.items())]


def concordance(scores, erroneous, confidences, weights, bins):
    """Within-bin P(risk(error) > risk(correct)), half credit for equal scores."""
    strata = np.minimum((np.asarray(confidences) * bins).astype(int), bins - 1)
    scores, erroneous, weights = map(np.asarray, (scores, erroneous, weights))
    numerator, mass, n_pairs, n_strata = 0., 0., 0, 0
    for b in range(bins):
        bad = (strata == b) & erroneous
        good = (strata == b) & ~erroneous
        if bad.any() and good.any():
            diff = scores[bad, None] - scores[None, good]
            pair_weight = weights[bad, None] * weights[None, good]
            numerator += float(np.sum((1. * (diff > 0) + 0.5 * (diff == 0)) * pair_weight))
            mass += float(pair_weight.sum())
            n_pairs += diff.size
            n_strata += 1
    return numerator / mass if mass else "", n_pairs, n_strata


def diagnostics(values, per_utterance):
    correct, correlate = [], []
    for (d, m, s, mod, cond), row_map in sorted(per_utterance.items()):
        name = cell_name(d, m, mod, cond)
        rows = list(row_map.values())
        columns = {metric: np.array([direction * x[field] for x in rows])
                   for metric, (field, direction) in RISK.items()}
        for p, q in itertools.combinations(columns, 2):
            a, b = columns[p], columns[q]
            rho = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]) if np.ptp(a) and np.ptp(b) else ""
            correlate.append({**name, "seed": s, "utterances": len(rows),
                              "risk_metric_left": p, "risk_metric_right": q, "spearman_rho": rho})
        for target in ("clean_accuracy", "corrupted_accuracy"):
            if target == "clean_accuracy":
                probe = rows
                weights = np.ones(len(probe))
            else:
                utterances = values[d, m, s, mod, cond]
                probe = [x for versions in utterances.values() for x in versions.values()]
                weights = np.array([1 / len(v) for v in utterances.values() for _ in v])
            conf = [x["clean_confidence"] for x in probe]
            bad = np.array([not x[target] for x in probe])
            risk = dict(RISK)
            if target == "corrupted_accuracy":
                risk["negative_corrupted_confidence"] = ("edited_confidence", -1)
            for metric, (field, direction) in risk.items():
                score = np.array([direction * x[field] for x in probe])
                averages = [float(np.average(score[i], weights=weights[i])) if i.any() else ""
                            for i in [bad, ~bad]]
                for bins in (10, 20):
                    index, pairs, strata = concordance(score, bad, conf, weights, bins)
                    correct.append({
                        **name, "seed": s, "target": target, "bin_width": 1 / bins, "metric": metric,
                        "utterances": len(rows), "observations": len(probe),
                        "error_weight": float(weights[bad].sum()), "valid_comparison_pairs": pairs,
                        "nonempty_mixed_bins": strata, "error_concordance": index,
                        "mean_score_error": averages[0], "mean_score_correct": averages[1],
                    })
    return correct, correlate


def matched(per_utterance, values):
    """Report explicit ID intersections for core families and paired strength changes."""
    cross = (("text", "mild"), ("audio", "pitch_p1"), ("audio", "timbre_strong"),
             ("visual", "occlusion_20"), ("visual", "blur_sigma2"))
    comparisons = [(a, b, ()) for a, b in itertools.combinations(cross, 2) if a[0] != b[0]]
    triad = (cross[0], cross[1], cross[3])
    comparisons += [(a, b, triad) for a, b in itertools.combinations(triad, 2)]
    strengths = (("text", "mild", "strong"), ("audio", "pitch_p1", "pitch_p3"),
                 ("audio", "pitch_m1", "pitch_m3"), ("audio", "timbre_mild", "timbre_strong"),
                 ("visual", "occlusion_10", "occlusion_30"), ("visual", "blur_sigma1", "blur_sigma2"),
                 ("visual", "blur_sigma2", "blur_sigma3"))
    comparisons += [((mod, a), (mod, b), ()) for mod, a, b in strengths]
    output = []
    for d, m in itertools.product(DATASETS, MODELS):
        for a, b, extra in comparisons:
            per_seed = []
            for s in SEEDS:
                left = per_utterance[d, m, s, *a]
                right = per_utterance[d, m, s, *b]
                eligible = set(left) & set(right)
                if extra:
                    eligible.intersection_update(*(per_utterance[d, m, s, *x] for x in extra))
                same_text = a[0] == b[0] == "text"
                if same_text:
                    orig_left, orig_right = values[d, m, s, *a], values[d, m, s, *b]
                    eligible = {key for key in eligible if set(orig_left[key]) != set(orig_right[key])}
                n = len(eligible)
                n_dialogues = len({key[0] for key in eligible})
                per_seed.append(({f: float(np.mean([right[key][f] - left[key][f]
                                                    for key in sorted(eligible)]))
                                  for f in METRICS[:8]} if n >= 5 else {}))
            coverage = ("triad_intersection" if extra else "distinct_text_inputs" if same_text else
                        "within_modality_strength" if a[0] == b[0] else "pair_intersection")
            row = {
                "dataset": d, "model": m, "left_modality": a[0], "left_condition": a[1],
                "right_modality": b[0], "right_condition": b[1], "scope": coverage,
                "signed_difference": "right minus left", "utterances_per_seed": n,
                "dialogues_per_seed": n_dialogues, "quantitative_status": "descriptive" if n >= 5
                else "insufficient_overlap", "paired_seeds": len(SEEDS), "human_review": PENDING,
            }
            for f in METRICS[:8]:
                avg, sd = stats([x[f] for x in per_seed]) if n >= 5 else ("", "")
                row[f"{f}_difference_mean"], row[f"{f}_difference_seed_sd"] = avg, sd
            row["js_difference_positive_seeds"] = sum(x["js_divergence"] > 0 for x in per_seed) if n >= 5 else ""
            output.append(row)
    return output


def figure(rows):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "lyx_cross_modal",
                         "font.family": "DejaVu Sans"})
    cases = [(mod, cond) for mod in CONDITIONS for cond in CONDITIONS[mod]]
    labels = ["ADJ Mild", "ADJ Strong", "Pitch −1 st", "Pitch −2 st", "Pitch −3 st",
              "Pitch +1 st", "Pitch +2 st", "Pitch +3 st", "Timbre 1.05×", "Timbre 1.12×",
              "Occlusion 10%", "Occlusion 20%", "Occlusion 30%", "Blur σ=1", "Blur σ=2", "Blur σ=3"]
    by_key = {(r["dataset"], r["model"], r["modality"], r["condition"]): r for r in rows}
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 8.1), sharey=True)
    fig.subplots_adjust(left=.15, right=.96, top=.81, bottom=.17, wspace=.22)
    colors = {"m3net": "#0072B2", "cmerc": "#D55E00"}
    for ax, (d, metric) in zip(axes, itertools.product(DATASETS, ("flip_rate", "js_divergence"))):
        for idx, (mod, cond) in enumerate(cases):
            if mod in ("text", "visual"):
                ax.axhspan(idx - .5, idx + .5, color="#F1F5FA", zorder=0)
            for m, dy, marker in (("m3net", -.14, "o"), ("cmerc", .14, "^")):
                r = by_key[d, m, mod, cond]
                scale = 100 if metric == "flip_rate" else 1
                value = scale * r[f"{metric}_mean"]
                sd = scale * r[f"{metric}_seed_sd"]
                lower = max(0, value - sd) if metric == "flip_rate" else max(5e-7, value - sd)
                ax.errorbar(value, idx + dy, xerr=[[value - lower], [sd]], fmt=marker,
                            color=colors[m], markersize=3.5, linewidth=.8, capsize=1.5)
        ax.set_title(f"{d}  |  " + ("Top-1 flip" if metric == "flip_rate" else "Softmax JS"), fontsize=11)
        if metric == "js_divergence":
            ax.set_xscale("log")
            ax.set_xlim(1e-6, .05)
            ax.set_xlabel("JS (nats, log scale)")
        else:
            ax.set_xlim(-.7, 30)
            ax.set_xticks([0, 10, 20, 30])
            ax.set_xlabel("Flip rate (%)")
        for boundary in (1.5, 9.5):
            ax.axhline(boundary, lw=.65, color="#A5AFBB")
        ax.grid(axis="x", alpha=.24)
        ax.set_ylim(len(cases) - .5, -.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(cases)), labels, fontsize=9)
    fig.suptitle("Validation prediction responses across three LYX Pilots", y=.951, fontsize=18, x=.50)
    fig.text(.5, .902, "Condition-specific cohorts · five-Seed mean and sample SD",
             fontsize=10.5, ha="center", color="#34465B")
    fig.legend(handles=[Line2D([0], [0], marker="o", lw=0, color=colors["m3net"], label="M³Net"),
                        Line2D([0], [0], marker="^", lw=0, color=colors["cmerc"], label="CMERC")],
               loc="upper center", bbox_to_anchor=(.5, .881), ncol=2, frameon=False)
    fig.text(.15, .100, "Equal utterance weights within each condition. Cohorts and physical scales differ by modality.",
             fontsize=9, color="#34465B")
    fig.text(.15, .068, "Negative lower flip bounds are truncated at 0. Human review pending.",
             fontsize=9, color="#34465B")
    path = HERE / "CROSS_MODAL_RESPONSE.svg"
    stream = io.StringIO()
    fig.savefig(stream, format="svg", metadata={"Date": None, "Creator": "LYX Validation analysis"})
    path.write_text("\n".join(line.rstrip() for line in stream.getvalue().splitlines()) + "\n",
                    encoding="utf-8")
    plt.close(fig)
    return path


def main():
    sources = Sources()
    values, per_utterance, canonical, checks = load(sources)
    checks["meld_audio_replay_probability_max_abs_drift"] = sources.replay_probability_max_delta
    overall, per_seed = summary(per_utterance, canonical)
    correct, correlate = diagnostics(values, per_utterance)
    outputs = [
        csv_output("CROSS_MODAL_SUMMARY.csv", overall),
        csv_output("CROSS_MODAL_PER_SEED.csv", per_seed),
        csv_output("CROSS_MODAL_MATCHED.csv", matched(per_utterance, values)),
        csv_output("RESPONSE_PATTERNS_PER_SEED.csv", phenomena(values)),
        csv_output("BEHAVIOR_CONCORDANCE_PER_SEED.csv", correct),
        csv_output("BEHAVIOR_CORRELATIONS_PER_SEED.csv", correlate),
        figure(overall),
    ]
    manifest = sources.manifest(outputs, checks)
    (HERE / "DATA_SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
