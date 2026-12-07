"""Authenticate existing Validation POS/BPE assets and publish aggregate coverage."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

from text_adjective_masking_pilot.assets import CANONICAL_SHA, COSMIC_SHA, RAW_PATH, RAW_SHA
from text_adjective_masking_pilot.fairseq_worker import AlignedBPE
from .audit import CLASS_NAMES, observe, tables

BASE = "05c1789d9e1eeebc23869d55a62f90c2765d35fb"
BPE_UTILS_SHA = "5e7cb7d50a4df2d670f13f63932f60cba6d55fb13fb7b16a57d24372f1878179"
HISTORY = "reports/text_adjective_masking_pilot"
KEY_FIELDS = ("dialogue_id", "utterance_id", "source_utterance_index")


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def keyed(rows, *, dataset=False):
    result = {}
    for row in rows:
        key = ((row["dataset"],) if dataset else ()) + tuple(row[name] for name in KEY_FIELDS)
        if key in result:
            raise ValueError("Duplicate Validation source key")
        result[key] = row
    return result


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DictionaryIndex:
    """Read only the existing Fairseq vocabulary; do not initialize a model/task."""
    def __init__(self, path):
        self.mapping = {symbol: i for i, symbol in enumerate(("<s>", "<pad>", "</s>", "<unk>"))}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                symbol, _ = line.rstrip().rsplit(" ", 1)
                if symbol not in self.mapping:
                    self.mapping[symbol] = len(self.mapping)
        self.mapping.setdefault("<mask>", len(self.mapping))

    def index(self, symbol):
        # Unknown byte-BPE vocabulary entries cannot silently become <unk>.
        return self.mapping[symbol]


def historical_coverage(dataset, emotion, rows):
    def total(field):
        return sum(r["historical"][field] for r in rows)
    counts = Counter(min(r["technical"]["ADJ"], 5) for r in rows)
    out = {
        "utterances": len(rows), "dialogues": len({r["key"][0] for r in rows}),
        "pos_adjective_occurrences": total("adjective_occurrences"),
        "with_pos_adjective": sum(r["raw"]["ADJ"] > 0 for r in rows),
        "no_pos_adjective": sum(r["raw"]["ADJ"] == 0 for r in rows),
        "eligible_adjective_occurrences": total("eligible_adjective_occurrences"),
        "with_eligible_adjective": sum(r["technical"]["ADJ"] > 0 for r in rows),
        **{field: total(field) for field in ("unobservable_adjectives", "protected_adjectives",
            "protected_negation_tagged_adjectives", "protected_degree_or_adverbial_tagged_adjectives", "nonalphabetic_adjectives")},
        "empty_transcripts": total("empty_text"),
        "truncated_transcripts": sum(r["source_bpe_tokens"] > 510 for r in rows),
        "unaligned_transcripts": 0,
        "unknown_label_rows": sum(r["emotion"] == "unknown" for r in rows),
        "with_multiple_distinct_spelling": sum(r["historical"]["distinct_eligible_adjective_spellings"] > 1 for r in rows),
        **{f"mild_k{k}": counts[k] for k in range(6)},
        "with_strong": sum(r["technical"]["ADJ"] > 0 for r in rows),
        "mild_equals_strong": sum(r["technical"]["ADJ"] == 1 for r in rows),
    }
    return out


def reconcile(observations, plan_by_dataset, history_csv, diversity_csv):
    """Recompute historical counts without generating even one masking variant."""
    plan_checks = 0
    for obs in observations:
        row = plan_by_dataset[obs["dataset"]][obs["key"]]
        if row["source_bpe_tokens"] != obs["source_bpe_tokens"]:
            raise ValueError("Source byte-BPE length differs from the frozen plan")
        for name, value in obs["historical"].items():
            if row["counts"][name] != value:
                raise ValueError(f"Frozen per-utterance ADJ count differs: {obs['dataset']}/{name}")
            plan_checks += 1
    checked_rows, checked_cells = 0, 0
    for row in history_csv:
        dataset, emotion = row["dataset"], row["emotion"]
        block = [o for o in observations if o["dataset"] == dataset and (emotion == "all" or o["emotion"] == emotion)]
        current = historical_coverage(dataset, emotion, block)
        for name, value in current.items():
            if value != int(row[name]):
                raise ValueError(f"Historical aggregate ADJ count differs: {dataset}/{emotion}/{name}")
            checked_cells += 1
        checked_rows += 1
    expected_rows = {(d, e) for d, names in CLASS_NAMES.items() for e in ("all", *names)} | {("IEMOCAP", "unknown")}
    if {(r["dataset"], r["emotion"]) for r in history_csv} != expected_rows or len(history_csv) != len(expected_rows):
        raise ValueError("Historical per-emotion coverage table is incomplete")
    measures = ("adjective_occurrences", "distinct_adjective_spellings", "distinct_adjective_lemmas", "distinct_eligible_adjective_spellings")
    calculated = {}
    for dataset, emotion in expected_rows:
        block = [o for o in observations if o["dataset"] == dataset and (emotion == "all" or o["emotion"] == emotion)]
        for field in measures:
            for count, n in Counter(o["historical"][field] for o in block).items():
                calculated[dataset, emotion, field, count] = n
    old = {(r["dataset"], r["emotion"], r["measure"], int(r["adjectives"])): int(r["utterances"]) for r in diversity_csv}
    if len(old) != len(diversity_csv) or calculated != old:
        raise ValueError("Historical ADJ diversity histograms differ")
    return {"status": "PASS", "coverage_rows_checked": checked_rows, "coverage_numeric_cells_checked": checked_cells,
            "per_utterance_count_cells_checked": plan_checks, "diversity_histogram_rows_checked": len(old),
            "selected_targets": "Historical pilot selection counts are not recomputed or changed; selection is outside POS coverage",
            "mask_versions_generated": 0,
            "datasets": {dataset: historical_coverage(dataset, "all", [o for o in observations if o["dataset"] == dataset]) for dataset in CLASS_NAMES}}


def load_observations(repo, source_root, *, utils_path=None):
    consumed = {}
    def checked(path, expected=None):
        path = Path(path)
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Source SHA-256 mismatch: {path.name}")
        try:
            tag = str(path.relative_to(source_root))
        except ValueError:
            tag = str(path.relative_to(repo)) if path.is_relative_to(repo) else str(path)
        consumed[tag] = actual
        return path
    def public(name):
        raw = subprocess.check_output(["git", "show", f"{BASE}:{name}"], cwd=repo)
        return checked(repo / name, sha256(raw).hexdigest())
    inventory = json.loads(public(f"{HISTORY}/SHA256_MANIFEST.json").read_text())
    def historical_file(name):
        path = public(name)
        if digest(path) != inventory["files"][name]["sha256"]:
            raise ValueError("Historical publication inventory mismatch")
        return path
    for name in ("text_adjective_masking_pilot/masking.py", "text_adjective_masking_pilot/fairseq_worker.py",
                 "text_adjective_masking_pilot/assets.py"):
        historical_file(name)
    public("paired_inference/text.py")
    proof = json.loads(historical_file(f"{HISTORY}/VALIDATION_SOURCE_AND_REPLAY.json").read_text())
    if proof["test_inputs_opened"] or proof["pos"]["versions"]["spacy"] != "3.7.2" or proof["pos"]["versions"]["en_core_web_sm"] != "3.7.1":
        raise ValueError("Historical POS receipt is outside the frozen Validation runtime")
    stage = source_root / "text_adjective_masking_pilot/local"
    pos_receipt = json.loads(checked(stage / "pos_receipt.json").read_text())
    if pos_receipt != proof["pos"]:
        raise ValueError("Private POS receipt differs from the published frozen POS receipt")
    inputs = read_jsonl(checked(stage / "pos_inputs.jsonl", pos_receipt["input_sha256"]))
    tagging = read_jsonl(checked(stage / "pos_tokens.jsonl", pos_receipt["output_sha256"]))
    if len(inputs) != pos_receipt["rows"] or any(r["split"] != "validation" for r in [*inputs, *tagging]):
        raise ValueError("POS files must contain every Canonical Validation source only")
    inputs, tagging = keyed(inputs, dataset=True), keyed(tagging, dataset=True)
    if set(inputs) != set(tagging):
        raise ValueError("POS and original input identities differ")
    canonical = json.loads(checked(public("canonical_split/canonical_split_manifest.json"), CANONICAL_SHA).read_text())
    cosmic = json.loads(checked(public("unified_raw_feature_reconstruction/cosmic_stage1/COSMIC_CHECKPOINT_SHA256.json"), COSMIC_SHA).read_text())
    original = []
    # The signed roster contains only Train/Validation; never open a Test roster.
    for row in read_jsonl(checked(source_root / RAW_PATH, RAW_SHA)):
        if row["split"] not in ("train", "validation"):
            raise ValueError("Unexpected split in the original Train/Validation-only roster")
        if row["split"] == "validation":
            original.append(row)
    original = keyed(original, dataset=True)
    if set(original) != set(inputs):
        raise ValueError("POS coverage differs from the complete signed original Validation roster")
    raw_sources = {}
    for row in original.values():
        for kind in ("text", "label"):
            path, wanted = row[f"{kind}_source"], row[f"{kind}_source_sha256"]
            if path in raw_sources and raw_sources[path] != wanted:
                raise ValueError("Conflicting original Validation source signatures")
            raw_sources[path] = wanted
    for path, wanted in raw_sources.items():
        checked(Path(path), wanted)
    assets = source_root / "features_reconstructed/assets/text/cosmic"
    tokenizer = cosmic["datasets"]["IEMOCAP"]["text_export"]["tokenizer_and_upstream_extraction_sha256"]
    for dataset in CLASS_NAMES:
        other = cosmic["datasets"][dataset]["text_export"]["tokenizer_and_upstream_extraction_sha256"]
        if any(other[name] != tokenizer[name] for name in ("encoder.json", "vocab.bpe", "dict.txt")):
            raise ValueError("The two frozen datasets no longer use the same byte-BPE vocabulary")
    for name in ("encoder.json", "vocab.bpe", "dict.txt"):
        checked(assets / name, tokenizer[name])
    utils_path = utils_path or source_root / "features_reconstructed/assets/text/runtime/python/fairseq/data/encoders/gpt2_bpe_utils.py"
    bpe = import_file(checked(utils_path, BPE_UTILS_SHA), "registered_gpt2_byte_bpe_only")
    encoder = bpe.get_encoder(str(assets / "encoder.json"), str(assets / "vocab.bpe"))
    dictionary = DictionaryIndex(assets / "dict.txt")
    exporter = import_file(public("unified_raw_feature_reconstruction/cosmic_stage1/export.py"), "registered_cosmic_text_normalization_only")
    if digest(repo / "unified_raw_feature_reconstruction/cosmic_stage1/export.py") != cosmic["datasets"]["IEMOCAP"]["text_export"]["exporter_sha256"]:
        raise ValueError("Original source normalization exporter differs")
    plans, rosters = {}, {}
    for dataset in CLASS_NAMES:
        rows = [r for (d, *_), r in original.items() if d == dataset]
        split = canonical["datasets"][dataset]["splits"]["validation"]
        if (len(rows) != split["utterance_count"] or {r["dialogue_id"] for r in rows} != set(split["dialogue_ids"])):
            raise ValueError("Original Validation Dialogue roster differs from Canonical")
        raw_plan = json.loads(checked(stage / "degree_guarded" / f"{dataset}_plan.json",
                                      proof["validation_runs"][dataset]["pos_plan_sha256"]).read_text())
        if (raw_plan["dataset"], raw_plan["role"]) != (dataset, "validation"):
            raise ValueError("Wrong historical BPE plan dataset or split")
        plans[dataset] = keyed(raw_plan["rows"])
        if set(plans[dataset]) != {key[1:] for key in original if key[0] == dataset}:
            raise ValueError("Historical BPE plan must cover every source utterance")
        rosters[dataset] = {"utterances": len(rows), "dialogues": len(split["dialogue_ids"]),
                            "known_label_utterances": sum(r["label"] is not None for r in rows),
                            "unknown_label_utterances": sum(r["label"] is None for r in rows)}
    observations = []
    for key, row in inputs.items():
        dataset = key[0]
        source = original[key]
        raw, token_row = row["text"], tagging[key]
        text_sha = sha256(raw.encode("utf-8")).hexdigest()
        if raw != source["text"] or text_sha != token_row["text_sha256"] or text_sha != plans[dataset][key[1:]]["original_text_sha256"]:
            raise ValueError("Signed original text, frozen POS or BPE source differs")
        aligned = AlignedBPE(dataset, raw, exporter.process_text, encoder, dictionary, dictionary.index("<mask>"))
        observations.append(observe(dataset, key[1:], raw, source["label"], token_row["tokens"], aligned))
    with historical_file(f"{HISTORY}/VALIDATION_ADJECTIVE_COVERAGE.csv").open() as stream:
        coverage = list(csv.DictReader(stream))
    with historical_file(f"{HISTORY}/ADJECTIVE_DIVERSITY_HISTOGRAM.csv").open() as stream:
        diversity = list(csv.DictReader(stream))
    reconciliation = reconcile(observations, plans, coverage, diversity)
    return observations, {
        "base_commit": BASE, "split": "validation", "test_accessed": False,
        "source_sha256": consumed, "canonical_rosters": rosters, "frozen_pos_runtime": pos_receipt["versions"],
        "frozen_pos_model_files_sha256": pos_receipt["model_files_sha256"],
        "tokenizer_sha256": pos_receipt["tokenizer_sha256"], "historical_adj_reconciliation": reconciliation,
        "current_audit_runtime": {"python": platform.python_version(), "host": platform.node(), "regex": version("regex")},
        "spacy_inference_calls": 0, "cmerc_inference_calls": 0, "feature_extraction_calls": 0,
        "new_perturbations_generated": 0, "human_review_status": "PENDING_HUMAN_REVIEW",
        "technical_definition": "Original masking.spans: protect negation/degree/all advmod; alphabetic complete spaCy surface token; original AlignedBPE observable source span; entire source <=510 BPE pieces",
        "token_denominator": "All tokens with is_punct=False AND is_space=False; POS rows include original raw counts separately",
        "eligibility_rejections": "Mutually exclusive priority: negation, degree/advmod, nonalphabetic, BPE unobservable",
        "combination_definition": "Deduplicated utterance unions, all 31 nonempty subsets of ADJ/VERB/NOUN/ADV/INTJ within each reported cohort; added coverage is a set difference from eligible ADJ",
        "historical_plan_use": "Read existing degree_guarded counts and BPE lengths only; no plan/edited input is created",
        "formal_interference_validity": "NOT_ASSESSED; technical eligibility does not establish emotion-label preservation",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Existing original CMERC asset repository")
    parser.add_argument("--bpe-utils", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/text_pos_coverage_audit"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use an empty output directory to preserve earlier reports")
    repo = Path(__file__).resolve().parents[1]
    observations, manifest = load_observations(repo, args.source_root.resolve(), utils_path=args.bpe_utils)
    from .report import publish
    publish(args.output, tables(observations), manifest)
    print("Verified all 1756 Validation sources and exact historical ADJ counts; aggregate POS audit published.")


if __name__ == "__main__":
    main()
