"""Materialize compatible screen or paired confirmation jobs from sealed inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METRICS = ("macro_f1", "weighted_f1", "accuracy")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024), b""):
            sha.update(block)
    return sha.hexdigest()


def score(row):
    return row["macro_f1"], row["weighted_f1"]


def checked_run(root, name, expected_cohort, verify_weights=False):
    directory = root/"runs"/name
    if (root/"logs"/(name+".exit")).read_text().strip() != "0":
        raise ValueError(f"Nonzero exit for {name}")
    result = read(directory/"training_receipt.json")
    cfg = result["effective"]
    if (cfg["name"] != name or cfg["test_used"] or cfg["cohort_sha256"] != expected_cohort
            or digest(root/"configs"/(name+".json")) != cfg["config_sha256"]):
        raise ValueError(f"Unexpected mode, input or config for {name}")
    paths = ("effective.json", "epochs.jsonl")
    if verify_weights:
        paths = (*paths, "checkpoint_best.pt", "checkpoint_last.pt", "selected_weights.npz")
    if any(digest(directory/key) != result["sha256"][key] for key in paths):
        raise ValueError(f"File SHA-256 mismatch for {name}")
    history = [json.loads(line) for line in (directory/"epochs.jsonl").read_text().splitlines()]
    chosen = max(history, key=lambda record:score(record["validation_matched"]))
    end = history[-1]["epoch"]
    if (end != result["completed_epochs"] or chosen != result["best"] or len(history) != end
            or not (end == cfg["epochs"] or (end >= cfg["min_epochs"] and end-chosen["epoch"] >= cfg["patience"]))):
        raise ValueError(f"Invalid completion or selected epoch for {name}")
    return result


def build(root, stage):
    plan = read(HERE/"protocol.json")
    cohort = digest(root/"cohort.json")
    screen_seed = plan["screen"]["seed"]
    if stage == "screen":
        inputs = {"stage": stage, "cohort_sha256": cohort}
        views, seeds, selected = plan["views"], [screen_seed], {}
    else:
        inputs = {"stage": stage, "cohort_sha256": cohort}
        totals = {}
        for view in ("B", "C"):
            results = [checked_run(root, f"screen_{view}{width}_{screen_seed}", cohort)["best"]["validation_matched"]
                       for width in plan["widths"]]
            totals[view] = {metric: mean(result[metric] for result in results) for metric in METRICS}
        winner = max(totals, key=lambda view:score(totals[view]))
        views, seeds = ["A", winner], plan["confirmation"]["seeds"]
        selected = {"face_view":winner,"screen_means":totals}
    jobs = [{"name":f"{stage}_{view}{width}_{seed}", "view":view, "width":width, "seed":seed, **inputs}
            for seed in seeds for view in views for width in plan["widths"]]
    config_dir = root/"configs"
    config_dir.mkdir(exist_ok=True)
    for job in jobs:
        with (config_dir/(job["name"]+".json")).open("x",encoding="utf-8") as handle:
            json.dump(job,handle,indent=2)
            handle.write("\n")
    decision = {**inputs, **selected, "jobs":[job["name"] for job in jobs]}
    with (root/(stage+"_plan.json")).open("x",encoding="utf-8") as handle:
        json.dump(decision,handle,indent=2)
        handle.write("\n")
    print(json.dumps(decision,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("screen","confirmation"))
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    build(args.root,args.stage)
