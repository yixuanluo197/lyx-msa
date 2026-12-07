"""Paired OOF summaries; Seeds sharing Dialogues are not independent units."""

from collections import defaultdict

import numpy as np

from cmerc_behavior_indicator_screening.cv import weighted_metrics
from .protocol import STATUS, METRICS, FEATURES, COMPARISONS, specs, route_name, bias_name


def score(y, p):
    values = weighted_metrics(y, p, np.ones(len(y)))
    return {name: values["ece" if name == "ece15" else name] for name in METRICS}


def evaluate(job, predictions, records, comparator):
    """Compare each model with a Bias fit on precisely the same routed rows."""
    dataset, seed, y, c0 = (job[k] for k in ("dataset", "seed", "r0", "c0"))
    matrix, observed = job["features"], job["observed"]
    routes = {mode: observed[:, m*5:(m+1)*5].any(axis=1) for m, mode in enumerate(("Text", "Audio", "Visual"))}
    routes["Any"] = observed.any(axis=1)
    predicted = {"E0": c0, "E1_existing_OOF": comparator, **predictions}
    result, stratified, comparisons = [], [], []
    pattern = np.array(["".join(letter for letter, mode in zip("TAV", ("Text", "Audio", "Visual")) if routes[mode][i]) or "NONE" for i in range(len(y))])
    model_specs = specs()
    for model, p in predicted.items():
        specification = model_specs.get(model)
        route = route_name(specification["columns"]) if specification else (
            "Any" if model in {"E0", "E1_existing_OOF", "Bias_only"} else model.removeprefix("Bias_only_"))
        active = routes[route]
        bias = bias_name(route)
        has_control = predictions.get(bias) is not None
        valid = p is not None and (has_control or model in {"E0", "E1_existing_OOF"})
        family = specification["family"] if specification else "baseline"
        for scope, take in (("full_validation", np.ones(len(y), dtype=bool)), ("active_subset", active)):
            tag = {"dataset": dataset, "seed": seed, "model": model, "family": family,
                   "route": route, "scope": scope, "n_evaluable": int(take.sum()),
                   "n_active": int(active.sum()), "n_fallback": int((~active).sum()),
                   "matched_bias": bias, "status": STATUS,
                   "execution_status": "OK" if valid else "NOT_ESTIMABLE"}
            if valid and take.any():
                own = score(y[take], p[take])
                control = score(y[take], predictions[bias][take]) if has_control else dict.fromkeys(METRICS)
                tag.update(own)
                tag.update({f"delta_{m}_vs_matched_bias": own[m]-control[m] if own[m] is not None and control[m] is not None else None for m in METRICS})
                tag.update(bias_brier=control["brier"], bias_nll=control["nll"])
                if specification and not np.array_equal(p[~active], c0[~active]):
                    raise ValueError("Model altered an unavailable row rather than falling back to original C0")
            else:
                tag.update(dict.fromkeys(METRICS))
                tag["execution_status"] = "EMPTY_SUBSET" if not take.any() else "NOT_ESTIMABLE"
                tag["reason"] = "No evaluable active rows" if not take.any() else records.get(model, {}).get("reason", records.get(bias, {}).get("reason", "missing fit"))
            result.append(tag)
        if specification and valid:
            for value in ("NONE", "T", "A", "V", "TA", "TV", "AV", "TAV"):
                take = pattern == value
                if not take.any():
                    continue
                own = score(y[take], p[take]); control = score(y[take], predictions[bias][take])
                stratified.append({"dataset": dataset, "seed": seed, "model": model, "pattern": value,
                                   "n_evaluable": int(take.sum()), "matched_bias": bias, "status": STATUS,
                                   **own, "delta_brier": own["brier"]-control["brier"], "delta_nll": own["nll"]-control["nll"]})
    for model, controls in COMPARISONS.items():
        for control in controls:
            a, b = predicted.get(model), predicted.get(control)
            common = routes[route_name(model_specs[model]["columns"])] & routes[route_name(model_specs[control]["columns"]) ]
            tag = {"dataset": dataset, "seed": seed, "model": model, "comparator": control,
                   "scope": "same_active_keys", "n_evaluable": int(common.sum()), "status": STATUS}
            if a is None or b is None:
                tag.update(execution_status="NOT_ESTIMABLE")
            else:
                first, second = score(y[common], a[common]), score(y[common], b[common])
                tag.update(execution_status="OK", **{f"delta_{m}": first[m]-second[m] if first[m] is not None and second[m] is not None else None for m in METRICS})
            comparisons.append(tag)
    return result, stratified, comparisons


def summarize_models(per_seed):
    groups = defaultdict(list)
    for row in per_seed:
        groups[row["dataset"], row["model"], row["scope"]].append(row)
    result = []
    for (dataset, model, scope), rows in sorted(groups.items()):
        success = [r for r in rows if r["execution_status"] == "OK"]
        first = rows[0]
        out = {key: first[key] for key in ("family", "route", "matched_bias", "n_evaluable", "n_active", "n_fallback")}
        out.update(dataset=dataset, model=model, scope=scope, status=STATUS,
                   n_seeds_ok=len(success), execution_status="OK" if len(success) == 5 else "NOT_ESTIMABLE")
        fields = [*METRICS, *[f"delta_{m}_vs_matched_bias" for m in METRICS]]
        for field in fields:
            values = [r[field] for r in success if r.get(field) is not None]
            out[field+"_mean"] = float(np.mean(values)) if values else None
            out[field+"_std"] = float(np.std(values, ddof=1)) if len(values)>1 else None
        for metric in ("brier", "nll"):
            values = [r.get(f"delta_{metric}_vs_matched_bias") for r in success]
            out[metric+"_improved_seeds"] = sum(v is not None and v < 0 for v in values)
        out["descriptive_gain"] = (model in specs() and len(success)==5 and all(out[f"delta_{metric}_vs_matched_bias_mean"] is not None and out[f"delta_{metric}_vs_matched_bias_mean"] < 0 and out[metric+"_improved_seeds"] >= 4 for metric in ("brier", "nll")))
        result.append(out)
    return result


def summarize_comparisons(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["model"], row["comparator"]].append(row)
    result = []
    for (dataset, model, comparator), group in sorted(groups.items()):
        valid = [r for r in group if r["execution_status"] == "OK"]
        row = {"dataset": dataset, "model": model, "comparator": comparator, "status": STATUS, "n_seeds_ok": len(valid)}
        for metric in METRICS:
            values = [r["delta_"+metric] for r in valid if r.get("delta_"+metric) is not None]
            row[f"delta_{metric}_mean"] = float(np.mean(values)) if values else None
            row[f"delta_{metric}_std"] = float(np.std(values, ddof=1)) if len(values)>1 else None
            row[f"{metric}_improved_seeds"] = sum(v < 0 for v in values)
        row["descriptive_gain"] = len(valid)==5 and all(row[f"delta_{m}_mean"] < 0 and row[f"{m}_improved_seeds"] >= 4 for m in ("brier", "nll"))
        result.append(row)
    return result


def coefficient_summary(fits):
    groups = defaultdict(list)
    for dataset, seed, model, columns, folds in fits:
        names = ("intercept", *[FEATURES[index] for index in columns])
        for fold in folds:
            coefficients = [fold["intercept"], *fold["coefficients"]]
            for name, value in zip(names, coefficients, strict=True):
                groups[dataset, model, name, seed].append(float(value))
    result, across = [], defaultdict(list)
    for (dataset, model, name, seed), values in sorted(groups.items()):
        x = np.asarray(values)
        row = {"record_type": "within_seed_folds", "dataset": dataset, "model": model, "feature": name,
               "seed": seed, "n_folds": len(x), "mean": float(x.mean()),
               "std": float(x.std(ddof=1)) if len(x)>1 else None,
               "positive_fraction": float(np.mean(x>1e-8)), "negative_fraction": float(np.mean(x < -1e-8)),
               "near_zero_fraction": float(np.mean(np.abs(x)<=1e-8)), "status": STATUS}
        result.append(row); across[dataset, model, name].append(row)
    for (dataset, model, name), rows in sorted(across.items()):
        means = np.array([r["mean"] for r in rows])
        result.append({"record_type": "across_seed_fold_means", "dataset": dataset, "model": model,
                       "feature": name, "seed": "ALL", "n_seeds": len(rows),
                       "mean": float(means.mean()), "std": float(means.std(ddof=1)) if len(means)>1 else None,
                       "positive_seeds": int((means>1e-8).sum()), "negative_seeds": int((means < -1e-8).sum()),
                       "positive_fraction": float(np.mean([r["positive_fraction"] for r in rows])),
                       "negative_fraction": float(np.mean([r["negative_fraction"] for r in rows])), "status": STATUS})
    return result
