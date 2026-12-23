import csv
import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tennis_intelligence.match import main, prepare, read_rows
from tennis_intelligence.points import REVIEW_FIELDS, opponent, reconstruct
from tennis_intelligence.scoring import Score

FIXTURE = Path(__file__).parent / "fixtures" / "points.csv"


def play(*steps, **options):
    rows = []
    for i, step in enumerate(steps):
        player, event, outcome, kind, status = (step.split() + [""] * 4)[:5]
        rows.append(
            dict(
                frame=i,
                video="synthetic",
                player=player,
                event=event,
                outcome=outcome,
                shot_type=kind,
                review_status=status or "confirmed",
            )
        )
    return reconstruct(rows, first_server="A", **options)


class PointTests(unittest.TestCase):
    def test_serve_statistics_only_count_completed_reviewed_attempts(self):
        _, _, state = reconstruct(read_rows(FIXTURE, REVIEW_FIELDS), first_server="A")
        self.assertEqual(
            state["service_stats"]["A"],
            dict(
                first_attempts=5,
                first_in=3,
                second_in=1,
                second_attempts=2,
                aces=1,
                double_faults=1,
                first_serve_pct=60,
            ),
        )
        self.assertIsNone(state["service_stats"]["B"]["first_serve_pct"])
        _, _, state = play(
            "A serve let", "A serve fault", "A serve in", "- replay", "A serve ace"
        )
        self.assertEqual(state["service_stats"]["A"]["first_serve_pct"], 100)
        self.assertEqual(state["service_stats"]["A"]["second_attempts"], 0)
        _, _, state = play("A serve fault", initial_attempt=2)
        self.assertIsNone(state["service_stats"]["A"]["first_serve_pct"])
        self.assertEqual(state["service_stats"]["A"]["double_faults"], 1)

    def test_same_winners_give_same_score_despite_different_serve_histories(self):
        def add(rows, player, event, outcome):
            rows.append(
                dict(
                    video="synthetic",
                    frame=len(rows),
                    player=player,
                    event=event,
                    outcome=outcome,
                    review_status="confirmed",
                )
            )

        rng = random.Random(19)
        for k in range(120):
            options = dict(
                first_server="AB"[k % 2],
                no_ad=bool((k // 2) % 2),
                best_of=(1, 3, 5)[k % 3],
            )
            direct = Score(**options)
            simple, extended, winners = [], [], []
            while not direct.winner:
                server = direct.server
                receiver = opponent(server)
                winner = rng.choice("AB")
                winners.append(winner)
                add(simple, server, "serve", "ace" if server == winner else "in")
                if receiver == winner:
                    add(simple, receiver, "shot", "winner")

                if rng.random() < 0.25:
                    add(extended, server, "serve", "in")
                    add(extended, "", "replay", "")
                add(extended, server, "serve", "fault")
                if rng.random() < 0.5:
                    add(extended, server, "serve", "let")
                if winner == receiver and rng.random() < 0.5:
                    add(extended, server, "serve", "fault")
                else:
                    add(extended, server, "serve", "in")
                    add(extended, receiver, "shot", "in")
                    add(
                        extended,
                        server,
                        "shot",
                        "winner" if winner == server else "net",
                    )
                direct.award(winner)

            for rows in (simple, extended):
                _, points, summary = reconstruct(rows, **options)
                self.assertEqual([p["point_winner"] for p in points], winners)
                self.assertEqual(summary["score"], direct.snapshot())
                self.assertEqual(summary["next_action"], "match_complete")

    def test_fault_service_lets_and_game(self):
        rows = read_rows(FIXTURE, REVIEW_FIELDS)
        events, points, summary = reconstruct(rows, first_server="A")
        self.assertEqual([e["serve_number"] for e in events[:5]], [1, 2, 2, 2, 2])
        self.assertEqual([e["point_id"] for e in events[:5]], [1] * 5)
        self.assertEqual(
            [e["role"] for e in events[:5]], ["serve"] * 3 + ["return", "stroke"]
        )
        self.assertEqual(
            [p["point_winner"] for p in points], ["A", "B", "A", "A", "A", ""]
        )
        self.assertEqual(
            [p["service_court"] for p in points[:3]], ["deuce", "ad", "deuce"]
        )
        self.assertEqual(points[1]["reason"], "double_fault")
        self.assertEqual(points[1]["points_after"], "15-15")
        self.assertEqual(points[-1]["status"], "incomplete")
        self.assertEqual(summary["completed_points"], 5)
        self.assertEqual(summary["score"]["games"], "1-0")
        self.assertEqual(summary["score"]["server"], "B")
        self.assertEqual(summary["first_unresolved_frame"], 1750)

    def test_fault_and_incomplete_rally_dont_award(self):
        for steps, action in [
            (["A serve fault"], "awaiting_serve_2"),
            (["A serve in"], "awaiting_result"),
            (["A serve in", "B shot in"], "awaiting_result"),
            (["A serve let"], "awaiting_serve_1"),
        ]:
            with self.subTest(steps=steps):
                _, (point,), state = play(*steps)
                self.assertEqual(point["point_winner"], "")
                self.assertEqual(state["next_action"], action)
                self.assertEqual(state["score"]["points"], "0-0")

    def test_let_replays_same_attempt_and_whole_replay_resets_to_first(self):
        events, (point,), _ = play(
            "A serve let",
            "A serve fault",
            "A serve let",
            "A serve in",
            "B shot in",
            "- replay",
            "A serve ace",
        )
        self.assertEqual([e["serve_number"] for e in events], [1, 1, 2, 2, 2, 2, 1])
        self.assertEqual(point["points_after"], "15-0")
        self.assertEqual(point["serve_number"], 1)

    def test_winner_from_hitter_error_and_early_return(self):
        for shot, winner in [
            ("B shot winner", "B"),
            ("B shot net", "A"),
            ("B shot out", "A"),
            ("B shot error", "A"),
            ("B shot forced-err", "A"),
            ("B shot unforced-err", "A"),
            ("B shot volleyed_serve volley", "A"),
            ("A award", "A"),
        ]:
            with self.subTest(shot=shot):
                _, (point,), _ = play("A serve in", shot)
                self.assertEqual(point["point_winner"], winner)
        _, (point,), _ = play("A serve in", "B shot in", "A shot net volley")
        self.assertEqual(point["point_winner"], "B")

    def test_invalid_sequences_fail_before_export(self):
        for steps in [
            ("B serve ace",),
            ("A shot winner",),
            ("A serve in", "A shot winner"),
            ("A serve fault", "B shot winner"),
            ("A serve in", "A serve fault"),
            ("A serve fault", "B serve ace"),
            ("A serve net",),
            ("A serve in", "B shot in volley"),
            ("A serve in", "B shot fault"),
            ("A serve in", "B shot in", "A shot volleyed_serve"),
            ("A serve in", "B shot volleyed_serve groundstroke"),
            ("A serve fault", "A award"),
            ("A serve ace", "- replay"),
        ]:
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "Frame"):
                play(*steps)

    def test_explicit_prior_fault_and_game_reset(self):
        events, points, state = play(
            "A serve let",
            "A serve fault",
            "B serve ace",
            initial_attempt=2,
            points="30-40",
        )
        self.assertEqual([e["serve_number"] for e in events], [2, 2, 1])
        self.assertEqual(points[0]["reason"], "double_fault")
        self.assertEqual(state["score"]["games"], "0-1")
        self.assertEqual(state["score"]["points"], "0-15")

    def test_ignored_toss_does_not_consume_second_serve(self):
        events, (point,), _ = play("A serve fault", "A ignore", "A serve winner")
        self.assertEqual(events[1]["status"], "ignored")
        self.assertEqual(point["serve_number"], 2)

    def test_do_not_skip_an_ambiguous_contact_or_camera_cut(self):
        for uncertain in [
            "B shot winner unknown unverified",
            "B shot unknown",
            "- gap",
        ]:
            with self.subTest(uncertain=uncertain):
                events, (point,), state = play("A serve in", uncertain, "A serve ace")
                self.assertEqual(events[1]["status"], "needs_review")
                self.assertEqual(events[2]["status"], "blocked")
                self.assertEqual(point["point_winner"], "")
                self.assertEqual(state["completed_points"], 0)
        _, points, state = play("A serve ace serve unverified", "A serve ace")
        self.assertFalse(points)
        self.assertEqual(state["first_unresolved_frame"], 0)

    def test_decider_and_tiebreak(self):
        _, (point,), state = play("A serve ace", points="40-40", no_ad=True)
        self.assertEqual(point["service_court"], "receiver_choice")
        self.assertEqual(state["score"]["games"], "1-0")
        events, points, state = play(
            "A serve ace",
            "B serve fault",
            "B serve fault",
            games="6-6",
            points="6-6",
            best_of=1,
        )
        self.assertEqual([e["service_court"] for e in events], ["deuce", "ad", "ad"])
        self.assertEqual(points[-1]["completed_sets_after"], "7-6")
        self.assertEqual(state["score"]["winner"], "A")
        self.assertEqual(state["next_action"], "match_complete")
        with self.assertRaisesRegex(ValueError, "completed match"):
            play("A serve ace", "A serve ace", games="5-1", points="40-0", best_of=1)

    def test_duplicate_order_and_mixed_clips(self):
        rows = read_rows(FIXTURE, REVIEW_FIELDS)[:2]
        for changed in [dict(frame="10"), dict(frame="1"), dict(video="another")]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                reconstruct([rows[0], dict(rows[1], **changed)], first_server="A")

    def test_attempt_hint_cannot_score(self):
        shots = [
            dict(
                video="clip",
                frame=i,
                seconds=i,
                end="far",
                suggested_type="serve",
                attempt_hint=i,
                suggested_side="unknown",
                review_status="confirmed",
            )
            for i in (1, 2)
        ]
        review = list(prepare(shots, "B"))
        self.assertEqual(review[0]["player"], "A")
        self.assertEqual(review[1]["review_status"], "unverified")
        self.assertEqual(review[1]["attempt_hint"], 2)
        self.assertFalse(reconstruct(review, first_server="A")[1])

    def test_cli_preserves_review_and_exports_score(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            out = Path(tmp)
            shots = out / "shots.csv"
            shots.write_text(
                "video,frame,seconds,end,suggested_type,suggested_side\nclip,3,0.1,near,serve,unknown\n"
            )
            args = ["prepare", str(shots), "--near-player", "A", "--out", str(out)]
            main(args)
            review = out / "review.csv"
            review.write_text(
                review.read_text().replace("serve,,unverified", "serve,ace,confirmed")
            )
            with self.assertRaises(SystemExit):
                main(args)
            main(["score", str(review), "--first-server", "A", "--out", str(out)])
            self.assertEqual(
                json.loads((out / "summary.json").read_text())["score"]["points"],
                "15-0",
            )
            with (out / "points.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["reason"], "ace")
            with self.assertRaises(SystemExit):
                main(
                    [
                        "score",
                        str(out / "events.csv"),
                        "--first-server",
                        "A",
                        "--out",
                        str(out),
                    ]
                )
