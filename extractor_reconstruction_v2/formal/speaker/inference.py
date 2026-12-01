"""Bind the MELD matcher to role-filtered inputs after the global V2 freeze check."""

from collections import Counter
from pathlib import Path

from extractor_reconstruction.feature_store import read_rows
from extractor_reconstruction_v2.formal.speaker.matcher import MeldSpeakerMatcher, load_json, require_digest
from extractor_reconstruction_v2.formal.verify_freeze import REPO, check


ROLES = ("train", "validation", "test")
FORBIDDEN_FIELDS = {"label", "label_source", "label_source_sha256", "source_emotion", "emotion"}
INPUT_FIELDS = ("dataset", "split", "dialogue_id", "utterance_id", "utterance_index", "speaker",
                "video_path", "video_sha256", "media_start_seconds", "media_end_seconds")


def require_label_free(row, role):
    if row.get("dataset") != "MELD" or row.get("split") != role or FORBIDDEN_FIELDS.intersection(row):
        raise ValueError(f"Expected a label-free Canonical MELD {role} row")


def verified_rows(input_manifest, canonical, role):
    rows = read_rows(input_manifest, "MELD", role)
    dialogue_ids = list(dict.fromkeys(row["dialogue_id"] for row in rows))
    if dialogue_ids != canonical["dialogue_ids"] or len(rows) != canonical["utterance_count"]:
        raise ValueError(f"{role} dialogues or utterance count differ from Canonical Split")
    positions = Counter()
    dialogue_ranks = {dialogue: i for i, dialogue in enumerate(dialogue_ids)}
    previous_rank = -1
    for row in rows:
        if role == "test":
            require_label_free(row, role)
        dialogue = row["dialogue_id"]
        if row["utterance_index"] != positions[dialogue] or dialogue_ranks[dialogue] < previous_rank:
            raise ValueError(f"Canonical {role} utterance order differs from the source manifest")
        positions[dialogue] += 1
        previous_rank = dialogue_ranks[dialogue]
    return [{field: row[field] for field in INPUT_FIELDS} for row in rows]


class FrozenInferenceMatcher:
    """Output frozen crops only for label-free rows bound by the verified manifest."""

    def __init__(self, matcher, rows, role):
        self._matcher = matcher
        self._role = role
        self._matcher.rows = {(row["split"], row["dialogue_id"], row["utterance_id"]): row for row in rows}

    def selected_faces(self, row):
        require_label_free(row, self._role)
        key = (row["split"], row["dialogue_id"], row["utterance_id"])
        expected = self._matcher.rows.get(key)
        if expected is None or any(row[field] != expected[field] for field in INPUT_FIELDS):
            raise ValueError(f"Input metadata differs from the frozen MELD {self._role} row: {key}")
        return self._matcher.selected_faces(expected)


def open_frozen_matcher(*, freeze_manifest, freeze_sha256, input_manifest, templates, sface, detector, config, role):
    """Accept an externally pinned freeze receipt and bind one Canonical MELD split."""
    if role not in ROLES:
        raise ValueError(f"Unknown Canonical role: {role}")
    require_digest(freeze_manifest, freeze_sha256)
    manifest = load_json(freeze_manifest)
    check(manifest, require_ready=True)
    require_digest(input_manifest, manifest["raw_input_manifest_sha256"])
    lane = manifest["lanes"]["MELD/visual"]
    registered = {(REPO / manifest["assets"][name]["path"]).resolve() for name in lane["verified_assets"]}
    if not {Path(path).resolve() for path in (templates, sface, detector, config)} <= registered:
        raise ValueError("One or more matcher assets were not verified in the frozen MELD/visual lane")
    canonical = load_json(REPO / "canonical_split/canonical_split_manifest.json")
    rows = verified_rows(input_manifest, canonical["datasets"]["MELD"]["splits"][role], role)
    matcher = MeldSpeakerMatcher(templates, sface, detector_path=detector, config_path=config)
    return FrozenInferenceMatcher(matcher, rows, role)
