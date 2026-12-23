import csv
from itertools import product
from pathlib import Path
from random import Random
from unittest import TestCase

from tennis_intelligence.reconcile import rank
from tennis_intelligence.scoring import Score


class ReconcileTests(TestCase):
    def test_repeated_server_fixes_false_game_and_unobserved_fault(self):
        with (Path(__file__).parent / "fixtures/score_signals.csv").open() as f:
            rows = list(csv.DictReader(f))
        steps, summary = rank(rows, first_server="A")
        self.assertEqual(summary["changed_frames"], ["100", "2100"])
        self.assertEqual(summary["suggested_score"]["points"], "40-40")
        self.assertEqual(steps[0]["suggestion"], "fault")
        self.assertEqual(steps[1]["attempt"], 2)
        self.assertEqual(steps[4]["suggestion"], "B")
        self.assertEqual(rows[4]["p_A"], "0.54")
        self.assertTrue(summary["review_required"])
        self.assertGreater(summary["log_weight_gap"], 0)

    def test_tied_histories_survive_same_score(self):
        steps, summary = rank(
            [
                dict(frame=1, p_A=0.5, p_B=0.5),
                dict(frame=2, p_A=0.5, p_B=0.5),
                dict(frame=3, event="observe", points="15-15"),
            ],
            first_server="B",
        )
        self.assertTrue(summary["tied_best"])
        self.assertNotEqual(steps[0]["suggestion"], steps[0]["alternate"])
        self.assertEqual(summary["suggested_score"]["points"], "15-15")

    def test_confirmed_never_changes_and_illegal_anchor_fails(self):
        lock = dict(frame=1, confirmed="A", p_B=1)
        with self.assertRaisesRegex(ValueError, "No legal history"):
            rank(
                [lock, dict(frame=2, event="observe", court="deuce")], first_server="A"
            )
        events, _ = rank(
            [lock, dict(frame=2, event="observe", court="deuce", court_confidence=0.9)],
            first_server="A",
        )
        self.assertEqual(events[0]["suggestion"], "A")
        self.assertEqual(events[0]["review_status"], "confirmed")

    def test_soft_evidence_can_lose(self):
        rows = [
            dict(frame=1, p_A=0.93, p_fault=0.07),
            dict(frame=2, event="observe", court="deuce", court_confidence=0.8),
        ]
        self.assertEqual(rank(rows, first_server="A")[0][0]["suggestion"], "A")
        rows[1]["court_confidence"] = 0.999
        self.assertEqual(rank(rows, first_server="A")[0][0]["suggestion"], "fault")

    def test_let_double_fault_and_replay(self):
        seq = [
            dict(frame=i, confirmed=k)
            for i, k in enumerate(["fault", "let", "replay", "fault", "fault"])
        ]
        rows, state = rank(seq, first_server="B")
        self.assertEqual([r["attempt"] for r in rows], [1, 2, 2, 1, 2])
        self.assertEqual(rows[-1]["reason"], "double_fault")
        self.assertEqual(state["suggested_score"]["points"], "15-0")
        self.assertEqual(state["next_attempt"], 1)

    def test_no_ad_second_serve_stays_on_chosen_half(self):
        with self.assertRaisesRegex(ValueError, "No legal history"):
            rank(
                [
                    dict(frame=1, court="ad", confirmed="fault"),
                    dict(frame=2, court="deuce", p_A=1),
                ],
                first_server="A",
                points="40-40",
                no_ad=True,
            )

    def test_tiebreak_and_end_of_match(self):
        steps, state = rank(
            [
                dict(frame=0, p_A=1),
                dict(frame=1, server="B", p_fault=1),
                dict(frame=2, server="B", p_fault=1),
            ],
            first_server="A",
            best_of=1,
            games="6-6",
            points="6-6",
        )
        self.assertEqual(state["suggested_score"]["winner"], "A")
        self.assertIsNone(state["next_attempt"])

    def test_bad_input_rejected(self):
        for rows in (
            [],
            [dict(frame=1)],
            [dict(frame=1, p_A=0.9, p_B=0.8)],
            [dict(frame=1, p_A=float("nan"))],
            [dict(frame=1, p_A=1, court="left")],
            [dict(frame=1, event="gap")],
            [dict(frame=1, p_A=1), dict(frame=1, p_B=1)],
            [dict(frame=1, event="observe"), dict(frame=2, p_B=1)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                rank(rows, first_server="A")

    def test_against_exhaustive_search(self):
        # Compare two-best dynamic programming with enumeration for short games.
        rng = Random(17)
        for _ in range(12):
            q = [rng.uniform(0.1, 0.9) for _ in range(6)]
            rows = [
                dict(frame=i, p_A=p, p_B=1 - p, server="A") for i, p in enumerate(q)
            ]
            rows.append(dict(frame=6, event="observe", server="A"))
            steps, _ = rank(rows, first_server="A")
            candidates = []
            for path in product("AB", repeat=len(q)):
                game = Score()
                weight = 1.0
                for p, w in zip(q, path):
                    game.award(w)
                    weight *= p if w == "A" else (1 - p)
                if game.server == "A":
                    candidates.append((weight, path))
            candidates.sort(reverse=True)
            for key, j in [("suggestion", 0), ("alternate", 1)]:
                self.assertEqual(tuple(r[key] for r in steps[:-1]), candidates[j][1])
