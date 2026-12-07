import unittest

from meld_visual_coverage_expansion.baseline_audit import availability, distinct_valid_edits, keyed_npz


class BaselineAuditTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "key": [1039, 0, 0],
            "condition": "mild",
            "valid": True,
            "clean_sha256": "a" * 64,
            "edited_sha256": "b" * 64,
        }
        self.index = {"dataset": "MELD", "role": "validation", "modality": "text", "records": []}
        self.key = ("1039", "0", 0)
        self.roster = {self.key: {}}

    def test_counts_distinct_versions_ignores_failed_edits(self):
        self.index["records"] = [
            self.row, dict(self.row, edited_sha256="c" * 64),
            dict(self.row, valid=False), dict(self.row, condition="strong"),
        ]
        self.assertEqual(distinct_valid_edits(self.index, "text", self.roster)["mild"][self.key], 2)

    def test_repeated_or_identical_physical_edit_rejected(self):
        for records in ([self.row, self.row], [dict(self.row, edited_sha256=self.row["clean_sha256"])]):
            self.index["records"] = records
            with self.assertRaises(ValueError):
                distinct_valid_edits(self.index, "text", self.roster)

    def test_lane_is_validation_only(self):
        with self.assertRaisesRegex(ValueError, "Unexpected modal lane"):
            distinct_valid_edits(dict(self.index, role="train"), "text", self.roster)

    def test_sparse_availability_does_not_fill_missing_modality(self):
        self.assertEqual(availability({"text": {1, 2}, "audio": {1, 3}, "visual": {3, 4}}),
                         {"text": 2, "audio": 2, "visual": 2, "text+audio": 1, "text+visual": 0,
                          "audio+visual": 1, "text+audio+visual": 0, "union": 4})

    def test_identity_columns_cannot_silently_truncate(self):
        with self.assertRaises(ValueError):
            keyed_npz({"dialogue_id": [1, 2], "utterance_id": [0], "source_utterance_index": [0]},
                      "source_utterance_index", ())


if __name__ == "__main__":
    unittest.main()
