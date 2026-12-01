"""Regression checks for the label and metadata boundary of frozen MELD crops."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from extractor_reconstruction_v2.formal.speaker import inference


class FrozenInferenceTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(dataset="MELD", split="test", dialogue_id=3, utterance_id=4, utterance_index=0,
                        speaker="Joey", video_path=None, video_sha256=None, media_start_seconds=0,
                        media_end_seconds=1.5)
        self.canonical = dict(dialogue_ids=[3], utterance_count=1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.manifest = Path(self.tmp.name) / "synthetic_rows.jsonl"

    def run_projection(self, row):
        self.manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return inference.verified_rows(self.manifest, self.canonical, row["split"])

    def test_train_labels_stay_out_of_projection(self):
        result = self.run_projection({**self.row, "split": "train", "label": 0, "emotion": "fake"})
        self.assertEqual(result, [{**self.row, "split": "train"}])

    def test_test_label_rejected_even_before_projection(self):
        for field in inference.FORBIDDEN_FIELDS:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_projection({**self.row, field: 0})

    def test_verified_row_must_match_canonical_metadata(self):
        self.assertEqual(self.run_projection(self.row), [self.row])
        for patch_fields in ({"dialogue_id": 100}, {"utterance_index": 2}):
            with self.subTest(patch_fields=patch_fields), self.assertRaises(ValueError):
                self.run_projection({**self.row, **patch_fields})
        backend = Mock()
        bound = inference.FrozenInferenceMatcher(backend, [self.row], "test")
        for patch_fields in ({"speaker": "wrong"}, {"utterance_index": 1}, {"label": 0}, {"split": "train"}):
            with self.subTest(patch_fields=patch_fields), self.assertRaises(ValueError):
                bound.selected_faces({**self.row, **patch_fields})
        backend.selected_faces.assert_not_called()
        bound.selected_faces(self.row)
        backend.selected_faces.assert_called_once_with(self.row)

    def test_incomplete_freeze_cannot_open_media_manifest(self):
        kwargs = dict(freeze_manifest=Path("fake/receipt"), freeze_sha256="fake_digest",
                      input_manifest=Path("fake/input"), templates="templates", sface="sface",
                      detector="detector", config="config", role="test")
        with patch.object(inference, "require_digest") as digest, patch.object(inference, "load_json", return_value={}), \
                patch.object(inference, "check", side_effect=ValueError("unfrozen")) as freeze, \
                patch.object(inference, "read_rows") as read:
            with self.assertRaisesRegex(ValueError, "unfrozen"):
                inference.open_frozen_matcher(**kwargs)
            digest.assert_called_once_with(kwargs["freeze_manifest"], kwargs["freeze_sha256"])
            freeze.assert_called_once_with({}, require_ready=True)
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
