"""Prediction-blind validation check and same-cohort MELD visual diagnostics."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from audio_visual_reconstruction.meld_visual import (
    CLASSES, HISTORICAL, REPO, digest, evidence_context, file_hash, read_json,
    run_policies, select_rows, write_json,
)

ALIGNED = REPO / "features_reconstructed_v2/hybrid_text_20261204/aligned/MELD"
RECHECK_SEED = "LYX-MELD-additional-prediction-blind-20261204"


def accepted_keys(output, policy):
    raw = output / "raw" / "validation"
    receipt = read_json(raw / "receipt.json")
    values = {}
    for entry in receipt["chunks"]:
        path = raw / entry["file"]
        proof = read_json(path)
        crop = raw / policy / path.with_suffix(".npz").name
        if file_hash(path) != entry["sha256"] or file_hash(crop) != proof["members"][policy]["sha256"]:
            raise ValueError("MELD candidate coverage evidence changed")
        with np.load(crop, allow_pickle=False) as package:
            keys = zip(package["dialogue_id"].tolist(), package["utterance_id"].tolist())
            for key, valid in zip(keys, package["reasons"] == ""):
                if key in values:
                    raise ValueError("Duplicate candidate coverage identity")
                values[key] = bool(valid)
    return values


def validation_coverage(output):
    candidates = {policy: accepted_keys(output, policy) for policy in ("v2", "role_margin_005", "finite_sync_010")}
    rows = {(r["dialogue_id"], r["utterance_id"]): r for r in select_rows("validation")}
    historical = HISTORICAL / "MELD/visual/validation.npz"
    official = ALIGNED / "validation.npz"
    with np.load(historical, allow_pickle=False) as shard:
        missing = dict(zip(zip(shard["dialogue_id"].tolist(), shard["utterance_id"].tolist()),
                           shard["missing_reason"].tolist()))
    with np.load(official, allow_pickle=False) as shard:
        nonzero = dict(zip(zip(shard["dialogue_id"].tolist(), shard["utterance_id"].tolist()),
                           shard["visual_valid"].tolist()))
    if any(set(observed) != set(rows) for observed in [missing, nonzero, *candidates.values()]):
        raise ValueError("MELD validation coverage inputs differ")
    roles = {key: Counter() for key in (*CLASSES, "other_or_missing_role_template")}
    official_by_reason = {}
    for key, row in rows.items():
        accepted = candidates["v2"][key]
        if accepted == bool(missing[key]):
            raise ValueError(f"Raw incumbent and signed validity differ for {key}")
        role = row["speaker"] if row["speaker"] in CLASSES else "other_or_missing_role_template"
        roles[role].update({"total": 1, "official_nonzero": int(nonzero[key]), **{
            candidate: int(decisions[key]) for candidate, decisions in candidates.items()
        }})
        reason = missing[key] or "VALID"
        official_by_reason.setdefault(reason, Counter()).update({"total": 1, "official_nonzero": int(nonzero[key])})
    receipt = {"split": "validation", "test_accessed": False, "by_role": roles,
               "official_nonzero_by_frozen_v2_reason": official_by_reason,
               "official_aligned_sha256": file_hash(official), "historical_visual_sha256": file_hash(historical),
               "raw_receipt_sha256": file_hash(output / "raw/validation/receipt.json")}
    write_json(output / "validation_coverage.json", receipt)


def prepare_confirmation(output):
    import cv2

    baseline, candidate = (accepted_keys(output, policy) for policy in ("v2", "finite_sync_010"))
    if baseline.keys() != candidate.keys():
        raise ValueError("Matcher candidates have different validation identities")
    rows = {(r["dialogue_id"], r["utterance_id"]): r for r in select_rows("validation")}
    already_used = {r["dialogue_id"] for r in read_json(output / "blind" / "roster.json").values()
                    if r["split"] == "validation"}
    # Historical points define separate evidence and are excluded from this fresh check.
    for filename in ("speaker/blind_reference_annotations.json", "formal/speaker/reference_roster.json"):
        records = read_json(REPO / "extractor_reconstruction_v2" / filename)
        already_used.update(r["dialogue_id"] for r in records.values()
                            if r.get("dataset", "MELD") == "MELD" and r["split"] == "validation")
    directory = output / "blind_confirmation"
    directory.mkdir(exist_ok=False)
    matcher, _, _, _ = evidence_context()
    roster = {}
    coverage_strata = {}
    for speaker in CLASSES:
        queue = {}
        for stratum, count in (("gain", 2), ("unchanged_accepted", 1)):
            group = []
            for key, row in rows.items():
                if row["speaker"] != speaker or not candidate[key]:
                    continue
                if (stratum == "gain") != (not baseline[key]):
                    continue
                group.append(key)
            group.sort(key=lambda key: digest([RECHECK_SEED, speaker, stratum, *key]))
            selected = 0
            for key in group:
                if key[0] in already_used:
                    continue
                queue[key] = stratum
                already_used.add(key[0])
                selected += 1
                if selected == count:
                    break
        ordered = sorted(queue, key=lambda key: digest([RECHECK_SEED, "blind-order", *key]))
        if not ordered:
            raise ValueError(f"Missing confirmation roster for {speaker}")
        width, height = 256, 144
        sheet = np.zeros((len(ordered) * (height + 22), width * 3, 3), np.uint8)
        for i, key in enumerate(ordered, 1):
            row = rows[key]
            frames = matcher.video_frames(row)
            if not len(frames):
                raise ValueError("Confirmation sample could not be decoded")
            anchor = list(dict.fromkeys(round((len(frames) - 1) * pct) for pct in (.2, .5, .8)))
            case = f"{speaker}_{i}"
            roster[case] = {"dialogue_id": key[0], "utterance_id": key[1], "speaker": speaker,
                            "video_sha256": row["video_sha256"], "anchors": anchor}
            coverage_strata[case] = queue[key]
            for j, index in enumerate(anchor):
                x, y = j * width, (i - 1) * (height + 22)
                sheet[y + 22:y + 22 + height, x:x + width] = cv2.resize(frames[index], (width, height))
                cv2.putText(sheet, f"{case} {j + 1}", (x + 3, y + 17),
                            cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
        if not cv2.imwrite(str(directory / f"{speaker}.png"), sheet):
            raise OSError(f"Could not render confirmation case {speaker}")
    write_json(directory / "roster.json", roster)
    write_json(directory / "strata_do_not_open_before_review.json", coverage_strata)


def evaluate_confirmation(output, annotations_path):
    directory = output / "blind_confirmation"
    roster = read_json(directory / "roster.json")
    annotations = read_json(annotations_path)
    strata = read_json(directory / "strata_do_not_open_before_review.json")
    if set(roster) != set(annotations) or set(roster) != set(strata):
        raise ValueError("The annotation list must bind the exact confirmation sample")
    initial = read_json(output / "blind" / "final_selection.json")
    matcher, templates, thresholds, _ = evidence_context()
    rows = {(r["dialogue_id"], r["utterance_id"]): r for r in select_rows("validation")}
    summary = {stratum: Counter() for stratum in set(strata.values())}
    cases = {}
    for case, reference in roster.items():
        row = rows[reference["dialogue_id"], reference["utterance_id"]]
        marks = annotations[case]
        if (len(marks) != len(reference["anchors"]) or row["video_sha256"] != reference["video_sha256"]
                or row["speaker"] != reference["speaker"]):
            raise ValueError("Blind-score confirmation key drift")
        outcomes, _ = run_policies(row, matcher, templates, thresholds, ("v2", "finite_sync_010"))
        boxes = {face.frame: face.box for face in outcomes["finite_sync_010"][0]}
        hits = []
        for index, mark in zip(reference["anchors"], marks):
            if index not in boxes or mark == "uncertain":
                continue
            if isinstance(mark, list):
                x, y, w, h = boxes[index]
                valid = (x <= mark[0] * matcher.video["width"] <= x + w
                         and y <= mark[1] * matcher.video["height"] <= y + h)
            else:
                if mark != "absent":
                    raise ValueError("Bad prediction-blind annotation")
                valid = False
            hits.append(bool(valid))
        summary[strata[case]].update({"clips": 1, "scorable": bool(hits), "wrong": any(not hit for hit in hits),
                                     "correct": bool(hits) and all(hits), "anchors": len(hits), "correct_anchors": sum(hits)})
        cases[case] = {"stratum": strata[case], "anchor_hits": hits, "base_accepted": bool(outcomes["v2"][0]),
                       "candidate_accepted": bool(boxes)}
    receipt = {"scope": "Canonical Validation only", "reviewer": "Assistant visual inspection of prediction-free still sheets",
               "roster_sha256": file_hash(directory / "roster.json"),
               "annotations_sha256": file_hash(annotations_path),
               "summary": summary, "cases": cases}
    report = directory / "result.json"
    write_json(report, receipt)
    gain = summary["gain"]
    approved = gain["scorable"] >= 6 and gain["wrong"] == 0 and summary["unchanged_accepted"]["wrong"] == 0
    initial.update({"pre_confirmation_choice": initial["chosen_matcher"],
                    "confirmation_sha256": file_hash(report),
                    "confirmation_rule": "Require at least six scored added clips and zero observed incorrect accepted clips",
                    "confirmation_passed": approved})
    if not approved:
        initial["chosen_matcher"] = "v2"
    write_json(output / "blind" / "confirmed_selection.json", initial)
    print(f"{summary}; choice {initial['chosen_matcher']}", flush=True)


def features_by_key(path, keys, canonical):
    with np.load(path, allow_pickle=False) as archive:
        indices = {(d, u): i for i, (d, u) in enumerate(zip(archive["dialogue_id"].tolist(),
                                                          archive["utterance_id"].tolist()))}
        if len(indices) != len(keys) or len(indices) != len(archive["dialogue_id"]) or set(indices) != set(keys):
            raise ValueError(f"Visual feature cohort differs in {path}")
        order = [indices[key] for key in keys]
        if archive["utterance_index"][order].tolist() != [canonical[key][0] for key in keys]:
            raise ValueError(f"Canonical utterance sequence differs in {path}")
        if "source_utterance_index" in archive and archive["source_utterance_index"][order].tolist() != [
            canonical[key][1] for key in keys
        ]:
            raise ValueError(f"Source utterance sequence differs in {path}")
        return archive["features"][order], archive["valid"][order]


def read_comparison_inputs(output, role):
    canonical = {(row["dialogue_id"], row["utterance_id"]): (row["utterance_index"], row["source_utterance_index"])
                 for row in select_rows(role)}
    aligned = ALIGNED / f"{role}.npz"
    with np.load(aligned, allow_pickle=False) as archive:
        keys = list(zip(archive["dialogue_id"].tolist(), archive["utterance_id"].tolist()))
        official_indices = list(zip(archive["canonical_utterance_index"].tolist(),
                                    archive["source_utterance_index"].tolist()))
        if len(set(keys)) != len(keys) or set(keys) != set(canonical) or official_indices != [
            canonical[key] for key in keys
        ]:
            raise ValueError(f"Official MELD package does not match the signed {role} utterance index")
        datasets = {"official": (archive["visual"], archive["visual_valid"])}
        text, audio = archive["lyx_text"].mean(axis=1), archive["audio"]
        targets = archive["cache_labels"].copy()
    paths = {"official": aligned, "historical_v2": HISTORICAL / "MELD/visual" / f"{role}.npz",
             "rebuilt": output / f"{role}.npz"}
    for method in ("historical_v2", "rebuilt"):
        datasets[method] = features_by_key(paths[method], keys, canonical)
    cohort = np.logical_and.reduce([valid for _, valid in datasets.values()])
    if any(x.shape != (len(cohort), 342) or not np.isfinite(x).all() for x, _ in datasets.values()):
        raise ValueError("Common-cohort MELD visual inputs are malformed")
    return datasets, cohort, text, audio, targets, {name: file_hash(path) for name, path in paths.items()}


def cosine_rows(a, b):
    numerator = np.einsum("ij,ij->i", a, b)
    return numerator / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)).clip(min=1e-12)


def historical_parity(output, role):
    old, new = HISTORICAL / "MELD/visual" / f"{role}.npz", output / f"{role}.npz"
    canonical = select_rows(role)
    with np.load(old, allow_pickle=False) as former, np.load(new, allow_pickle=False) as replay:
        compared_fields = ("dialogue_id", "utterance_id", "utterance_index", "input_sha256",
                           "valid", "missing_reason", "label_mask")
        if any(not np.array_equal(former[name], replay[name]) for name in compared_fields):
            raise ValueError("A keyed MELD replay field differs from the signed historical recipe")
        if replay["source_utterance_index"].tolist() != [row["source_utterance_index"] for row in canonical]:
            raise ValueError("MELD source utterance order drifted from the Canonical raw job")
        mask = replay["valid"]
        published, rebuilt = former["features"], replay["features"]
        if (mask.dtype != np.bool_ or mask.shape != (len(canonical),)
                or published.shape != rebuilt.shape or rebuilt.shape != (len(canonical), 342)
                or rebuilt.dtype != np.float32 or not np.isfinite(rebuilt).all() or np.any(rebuilt[~mask] != 0)):
            raise ValueError("MELD replay shape, dtype, missing rows or finite values violate the interface")
        published = published[mask].astype(np.float64)
        rebuilt = rebuilt[mask].astype(np.float64)
        difference = np.abs(published - rebuilt)
        maximum = float(difference.max())
        if maximum > 1e-5:
            raise ValueError(f"MELD output exceeds the 1e-5 frozen replay tolerance: {maximum}")
        receipt = {"split": role, "test_accessed": False, "compared_fields_equal_in_order": compared_fields,
                   "source_index_equal_to_signed_raw_job": True, "total": len(canonical), "dimension": 342,
                   "dtype": "float32", "valid": int(mask.sum()), "finite": True,
                   "invalid_rows_zero_with_mask": True, "tolerance": 1e-5, "max_abs": maximum,
                   "mae": float(difference.mean()), "rmse": float(np.sqrt(np.square(difference).mean())),
                   "min_cosine": float(cosine_rows(published, rebuilt).min()),
                   "old_sha256": file_hash(old), "new_sha256": file_hash(new)}
    write_json(output / f"{role}_historical_parity.json", receipt)


def compare_features(output):
    from sklearn.linear_model import RidgeClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler

    train, val = (read_comparison_inputs(output, role) for role in ("train", "validation"))
    receipt = {"cohorts": {}, "probe": {}, "class_order": ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"],
               "alignment": "Role, dialogue ID, utterance ID and both indices checked against the signed MELD identity index",
               "fit": "Train only on valid intersection for all three visual representations", "test_accessed": False,
               "estimator": "Ridge alpha=1 solver=lsqr after train-only StandardScaler per modality and sqrt(width) normalization"}
    for role, (features, cohort, _, _, targets, sources) in zip(("train", "validation"), (train, val)):
        official = features["official"][0][cohort].astype(np.float64)
        role_data = {"count": len(cohort), "common_count": int(cohort.sum()), "sources_sha256": sources, "methods": {}}
        for method, (x, valid) in features.items():
            subset = x[cohort].astype(np.float64)
            result = {"valid": int(valid.sum()), "raw_value_mean": float(subset.mean()),
                      "raw_value_std": float(subset.std()), "median_l2": float(np.median(np.linalg.norm(subset, axis=-1)))}
            if method != "official":
                result["official_pair_cosine_median"] = float(np.median(cosine_rows(subset, official)))
                def center_rows(z):
                    return z - z.mean(axis=-1, keepdims=True)
                result["official_pair_pearson_median"] = float(np.median(cosine_rows(center_rows(subset), center_rows(official))))
                historical = features["historical_v2"][0][cohort].astype(np.float64)
                result["historical_pair_cosine_median"] = float(np.median(cosine_rows(subset, historical)))
            role_data["methods"][method] = result
        receipt["cohorts"][role] = role_data

    def score(predicted):
        return {"accuracy": float(accuracy_score(val[4][val[1]], predicted)),
                **{key + "_f1": float(f1_score(val[4][val[1]], predicted, average=key, zero_division=0))
                   for key in ("weighted", "macro")},
                "per_class_f1": f1_score(val[4][val[1]], predicted, labels=np.arange(7),
                                        average=None, zero_division=0).tolist()}

    def fit_block(fit, test):
        scaler = StandardScaler().fit(fit[train[1]])
        return [scaler.transform(v[c]).astype(np.float32) / np.sqrt(v.shape[1])
                for v, c in ((fit, train[1]), (test, val[1]))]

    fixed = [fit_block(train[i], val[i]) for i in (2, 3)]
    class_targets = train[4][train[1]]
    base = RidgeClassifier(alpha=1, solver="lsqr").fit(np.concatenate([b[0] for b in fixed], axis=1), class_targets)
    receipt["probe"]["LYX_text_plus_official_audio"] = score(base.predict(np.concatenate([b[1] for b in fixed], axis=1)))
    for name in ("official", "historical_v2", "rebuilt"):
        fit, valid = fit_block(train[0][name][0], val[0][name][0])
        single = RidgeClassifier(alpha=1, solver="lsqr").fit(fit, class_targets)
        train_combo, val_combo = (np.concatenate([b[i] for b in [*fixed, [fit, valid]]], axis=1) for i in (0,1))
        full = RidgeClassifier(alpha=1, solver="lsqr").fit(train_combo, class_targets)
        receipt["probe"][name] = {"visual": score(single.predict(valid)), "multimodal": score(full.predict(val_combo))}
    write_json(output / "same_cohort_comparison.json", receipt)
    print(receipt["probe"], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("confirm-roster", "confirm-score", "compare", "coverage", "historical-parity"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--split", choices=("train", "validation"))
    args = parser.parse_args()
    if args.stage == "confirm-roster":
        prepare_confirmation(args.output)
    elif args.stage == "confirm-score":
        evaluate_confirmation(args.output, args.annotations)
    elif args.stage == "coverage":
        validation_coverage(args.output)
    elif args.stage == "historical-parity":
        if args.split is None:
            parser.error("historical-parity requires --split train or validation")
        historical_parity(args.output, args.split)
    else:
        compare_features(args.output)


if __name__ == "__main__":
    main()
