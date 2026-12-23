import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tennis_intelligence.annotated import infer, main

SERVE = "near_deuce_serve_-_-_B_-_in"
FAULT = "near_deuce_serve_-_-_W_-_unforced-err"
ACE = "near_deuce_serve_-_-_T_-_winner"
RETURN = "far_middle_return_bh_gs_CC_-_in"
STROKE = "near_ad_stroke_fh_gs_DL_-_winner"


def clip(start, *labels, **changes):
    data = dict(
        video=f"match_{start}_{start + 100}",
        fps=25,
        near_name="A",
        far_name="B",
        near_set=0,
        far_set=0,
        near_game=1,
        far_game=1,
        near_point=1,
        far_point=1,
        events=[dict(frame=i * 10 + 5, label=s) for i, s in enumerate(labels)],
    )
    return dict(data, **changes)


class AnnotatedTests(unittest.TestCase):
    def test_outcome_credits_last_hitter_or_opponent(self):
        for labels, winner in [
            ([ACE], "A"),
            ([SERVE, RETURN.replace("_in", "_winner")], "B"),
            ([SERVE, RETURN.replace("_in", "_forced-err")], "A"),
            ([SERVE, RETURN, STROKE], "A"),
            ([SERVE, RETURN, STROKE.replace("winner", "unforced-err")], "B"),
        ]:
            with self.subTest(labels=labels):
                (row,) = infer([clip(0, *labels)], "synthetic")
                self.assertEqual(row["point_winner"], winner)
                self.assertEqual(row["serve_number"], "unknown")
                self.assertEqual(row["review_status"], "inferred")

    def test_incomplete_or_unreliable_annotation(self):
        conflicting = clip(0, ACE)
        conflicting["events"][0]["outcome"] = "fault"
        for raw in [
            conflicting,
            clip(0),
            clip(0, STROKE),
            clip(0, SERVE, RETURN),
            clip(0, SERVE, STROKE),
            clip(0, FAULT, RETURN, STROKE),
            clip(0, SERVE, RETURN.replace("far", "near"), STROKE),
            clip(0, SERVE, RETURN.replace("_bh_", "_xx_"), STROKE),
            clip(0, ACE, far_name="-"),
            clip(0, ACE, far_name="A"),
        ]:
            with self.subTest(raw=raw):
                (row,) = infer([raw], "synthetic")
                self.assertIsNone(row["point_winner"])
                self.assertEqual(row["review_status"], "unresolved")

    def test_isolated_serve_error_never_awards_a_point(self):
        for outcome in ("fault", "forced-err", "unforced-err"):
            (row,) = infer([clip(0, FAULT.replace("unforced-err", outcome))], "val")
            self.assertEqual(row["evidence"], "serve_error")
            self.assertEqual(row["serve_number"], "unknown")
            self.assertIsNone(row["point_winner"])
            self.assertIsNone(row["conditional_winner"])

    def test_adjacent_clips_in_source_order_are_tentative_only(self):
        first, second = infer([clip(350, ACE), clip(0, FAULT)], "train")
        self.assertEqual([first["serve_number"], second["serve_number"]], ["1", "2"])
        self.assertIsNone(first["point_winner"])
        self.assertEqual(second["point_winner"], "A")
        self.assertEqual(first["linked_video"], second["video"])
        self.assertEqual(second["gap_frames"], 250)
        for row in (first, second):
            self.assertEqual(row["review_status"], "tentative_pair")
            self.assertIsNone(row.get("point_id"))

    def test_do_not_link_on_insufficient_or_ambiguous_evidence(self):
        fault = clip(0, FAULT)
        for data in [
            [fault, clip(351, ACE)],
            [fault, clip(99, ACE)],
            [fault, clip(120, ACE, video="other_120_220")],
            [fault, clip(120, ACE, near_point=2)],
            [fault, clip(120, ACE, fps=30)],
            [fault, clip(120, ACE, far_name="C")],
            [fault, clip(120, ACE, near_name="B", far_name="A")],
            [fault, clip(120, ACE.replace("near", "far"))],
            [fault, clip(120, ACE.replace("deuce", "ad"))],
            [dict(fault, near_game=None), clip(120, ACE, near_game=None)],
            [fault, clip(120), clip(240, ACE)],
            [fault, clip(120, FAULT), clip(240, ACE)],
            [clip(0, video="match_0_500"), clip(110), clip(220, FAULT), clip(340, ACE)],
        ]:
            with self.subTest(data=data):
                rows = infer(data, "val")
                self.assertTrue(all(r["serve_number"] == "unknown" for r in rows))
                self.assertTrue(all(r["linked_video"] is None for r in rows))

    def test_gap_validation(self):
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                infer([], "val", max_gap_seconds=bad)

    def test_score_change_is_a_check_and_cannot_create_a_winner(self):
        other = ACE.replace("deuce", "ad")
        first, second, third = infer(
            [clip(0, FAULT), clip(120, FAULT), clip(260, other, far_point=2)],
            "synthetic",
        )
        self.assertEqual(second["score_check"], "consistent")
        self.assertEqual(second["conditional_winner"], "B")
        self.assertIsNone(second["point_winner"])
        self.assertEqual(second["next_video"], third["video"])
        left, right = infer([clip(0, ACE), clip(120, other, far_point=2)], "synthetic")
        self.assertEqual(left["score_check"], "conflict")
        self.assertIsNone(left["point_winner"])
        first, second, _ = infer(
            [clip(0, FAULT), clip(120, FAULT), clip(260, other, near_point=2)],
            "synthetic",
        )
        for row in (first, second):
            self.assertEqual(row["review_status"], "score_conflict")
            self.assertEqual(row["serve_number"], "unknown")
            self.assertIsNone(row["conditional_winner"])
        for changes in (
            dict(far_point=3),
            dict(near_point=4),
            dict(near_game=2, far_point=2),
        ):
            left, right = infer(
                [clip(0, ACE), clip(120, other, **changes)], "synthetic"
            )
            self.assertFalse(left.get("score_check"))

    def test_annotated_split_conflict_rejected(self):
        with self.assertRaisesRegex(ValueError, "split"):
            infer([clip(0, FAULT, split="train"), clip(120, ACE, split="val")], "val")

    def test_cli_double_fault_is_conditional_and_excluded_from_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "synthetic.json"
            source.write_text(
                json.dumps(
                    [
                        clip(0, FAULT),
                        clip(120, FAULT),
                        clip(0, ACE, video="other_0_100"),
                    ]
                )
            )
            with redirect_stdout(io.StringIO()):
                main(
                    [
                        str(source),
                        "--split",
                        "synthetic",
                        "--match",
                        "match",
                        "--out",
                        tmp,
                    ]
                )
            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["clips"], 2)
            self.assertEqual(summary["inferred_winners"], 0)
            self.assertEqual(summary["tentative_pairs"], 1)
            self.assertEqual(summary["possible_double_faults"], 1)
            with (Path(tmp) / "annotated.csv").open() as output:
                first, second = csv.DictReader(output)
            self.assertEqual(first["conditional_winner"], "")
            self.assertEqual(second["conditional_winner"], "B")
            self.assertEqual(second["point_winner"], "")
            self.assertEqual(second["review_status"], "tentative_pair")
            self.assertEqual(second["linked_video"], first["video"])


if __name__ == "__main__":
    unittest.main()
