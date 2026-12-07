import unittest

from meld_visual_coverage_expansion.template_candidates import choose_review_cases, plan_rows


def row(role, dialogue, digest, split="train", utterance=0):
    return {"split": split, "speaker": role, "dialogue_id": dialogue, "utterance_id": utterance,
            "utterance_index": utterance, "video_path": "clip.mp4", "video_sha256": digest,
            "utterance_start_seconds": 100.0, "utterance_end_seconds": 102.0}


def observed(record, sync):
    return {"row": record, "status": "PENDING_HUMAN_REVIEW",
            "candidate": {"sync": sync, "track_frames": 10, "median_box_pixels": 100}}


class TemplateCandidateTests(unittest.TestCase):
    def test_train_media_only_with_single_person_role_and_two_dialogues(self):
        candidates = [row("Frank", 2, "1"), row("Frank", 3, "2"),
                      row("Frank", 4, "3", split="validation"), row("Carol", 5, "4"),
                      row("All", 5, "5"), row("All", 6, "6")]
        roster = dict(enumerate(candidates))
        plans, planned = plan_rows(roster, {"Frank": 10, "All": 2, "Carol": 1})
        self.assertCountEqual(planned, candidates[:2])
        self.assertEqual(plans["Frank"]["train_dialogues"], 2)
        self.assertEqual(plans["All"]["status"], "AMBIGUOUS_OR_GROUP_ROLE")
        self.assertEqual(plans["Carol"]["status"], "INSUFFICIENT_DISTINCT_TRAIN_DIALOGUES")

    def test_duplicate_train_sources_cannot_supply_two_identities(self):
        plans = {"Frank": {"status": "PENDING_HUMAN_REVIEW"}}
        cases = choose_review_cases([observed(row("Frank", 2, "same"), 0.6),
                                     observed(row("Frank", 3, "same"), 0.5),
                                     observed(row("Frank", 2, "new", utterance=1), 0.4)], plans)
        self.assertEqual(len(cases), 1)
        self.assertEqual(plans["Frank"]["status"], "INSUFFICIENT_DISTINCT_TECHNICAL_CANDIDATES")
        self.assertEqual(plans["Frank"]["human_confirmations"], 0)

    def test_distinct_dialogues_and_media_still_require_human_review(self):
        plans = {"Carol": {"status": "PENDING_HUMAN_REVIEW"}}
        cases = choose_review_cases([observed(row("Carol", 2, "first"), 0.5),
                                     observed(row("Carol", 3, "second"), 0.6)], plans)
        self.assertEqual(len(cases), 2)
        self.assertEqual(plans["Carol"]["status"], "PENDING_HUMAN_REVIEW")
        self.assertEqual(plans["Carol"]["human_confirmations"], 0)


if __name__ == "__main__":
    unittest.main()
