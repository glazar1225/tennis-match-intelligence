import unittest

from tennis_intelligence.scoring import Score


def play(score, winners):
    for player in winners:
        score.award(player)


class ScoringTests(unittest.TestCase):
    def test_server_and_receiver_can_win_games(self):
        score = Score(first_server="B")
        for expected in ["15-0", "30-0", "40-0"]:
            score.award("A")
            self.assertEqual(score.snapshot()["points"], expected)
            self.assertEqual(score.server, "B")
        score.award("A")
        self.assertEqual(score.snapshot()["points"], "0-0")
        self.assertEqual(score.snapshot()["games"], "1-0")
        self.assertEqual(score.server, "A")
        play(score, "AAAA")
        self.assertEqual(score.server, "B")

    def test_advantage_can_switch_after_repeated_deuce(self):
        score = Score()
        play(score, "AB" * 10)
        self.assertEqual(score.snapshot()["points"], "40-40")
        score.award("A")
        self.assertEqual(score.snapshot()["points"], "AD-40")
        play(score, "BB")
        self.assertEqual(score.snapshot()["points"], "40-AD")
        score.award("B")
        self.assertEqual(score.snapshot()["games"], "0-1")

    def test_deciding_point_at_deuce_in_no_ad_game(self):
        score = Score(no_ad=True)
        play(score, "AAABBBA")
        self.assertEqual(score.snapshot()["games"], "1-0")

    def test_six_five_is_live_then_seven_five_completes_set(self):
        score = Score(games="5-5")
        play(score, "BBBB")
        self.assertEqual(score.snapshot()["games"], "5-6")
        play(score, "BBBB")
        self.assertEqual(score.snapshot()["games"], "0-0")
        self.assertEqual(score.snapshot()["sets"], "0-1")
        self.assertEqual(score.snapshot()["completed_sets"], "5-7")
        self.assertEqual(score.server, "A")

    def test_tiebreak_service_and_extended_tiebreak_in_no_ad_match(self):
        score = Score(no_ad=True, games="6-5")
        play(score, "BBBB")
        self.assertTrue(score.tiebreak)
        for server, winner in zip("ABBAABBAABBA", "AB" * 6):
            self.assertEqual(score.server, server)
            score.award(winner)
        play(score, "ABAB")
        self.assertEqual(score.snapshot()["points"], "8-8")
        score.award("B")
        self.assertEqual(score.snapshot()["points"], "8-9")
        score.award("B")
        self.assertEqual(score.snapshot()["completed_sets"], "6-7")
        self.assertFalse(score.tiebreak)
        self.assertEqual(score.server, "B")
        play(score, "BBBB")
        self.assertEqual(score.server, "A")

    def test_service_order_continues_across_odd_length_set_and_tiebreak(self):
        score = Score(completed_sets=("6-3",), games="6-6", points="5-6")
        self.assertEqual(score.server, "B")
        score.award("B")
        self.assertEqual(score.snapshot()["completed_sets"], "6-3 6-7")
        self.assertEqual(score.server, "A")
        self.assertIsNone(score.winner)

    def test_match_completion_is_terminal(self):
        for best_of, needed in [(1, 1), (3, 2), (5, 3)]:
            with self.subTest(best_of=best_of):
                score = Score(best_of=best_of)
                play(score, "B" * (24 * needed - 1))
                self.assertIsNone(score.winner)
                score.award("B")
                result = score.snapshot()
                self.assertEqual(result["winner"], "B")
                self.assertEqual(result["sets"], f"0-{needed}")
                self.assertEqual(result["completed_sets"].split(), ["0-6"] * needed)
                self.assertIsNone(score.server)
                with self.assertRaises(ValueError):
                    score.award("A")
                self.assertEqual(result, score.snapshot())

    def test_resume_advantage_and_score_validation(self):
        score = Score(completed_sets="6-3", games="1-1", points="40-AD")
        self.assertEqual(score.server, "B")
        before = score.snapshot()
        with self.assertRaises(ValueError):
            score.award("near")
        self.assertEqual(before, score.snapshot())
        score.award("B")
        self.assertEqual(score.snapshot()["games"], "1-2")
        for kwargs in (
            {"first_server": "near"},
            {"best_of": 2},
            {"best_of": True},
            {"no_ad": "no"},
            {"points": "15-AD"},
            {"points": "AD-40", "no_ad": True},
            {"points": "0-45"},
            {"games": "6-4"},
            {"games": "6-6", "points": "9-7"},
            {"games": "6-6", "points": "AD-40"},
            {"completed_sets": ["6-5"]},
            {"completed_sets": ["6-2", "7-6"]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Score(**kwargs)
