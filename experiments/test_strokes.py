import unittest
from strokes import sequences, side, suggest, suggest_attempts


class StrokeTests(unittest.TestCase):
    def test_mirrored_reach_and_handedness(self):
        self.assertEqual(side([0.4, 0.5], "near", "right")[0], "forehand")
        self.assertEqual(side([0.4, 0.5], "far", "right")[0], "backhand")
        self.assertEqual(side([0.4, 0.5], "far", "left")[0], "forehand")
        self.assertEqual(side([0.1, 0.2], "near", "right")[0], "unknown")
        self.assertEqual(side([0.3, 0.4], "near", None)[0], "unknown")

    def shot(self, y=725, bounce="", points=None, previous=None):
        info = dict(step=6, fps=60, height=1080)
        boxes = {i: dict(near=(300, 600, 500, 900)) for i in (54, 60, 66)}
        row = dict(
            frame="60",
            peak_frame="60",
            end="near",
            x="550",
            y=str(y),
            player_box="True",
            bounce_before=bounce,
        )
        return suggest(row, previous, info, boxes, points or {}, "right")

    def test_high_ball_needs_toss_and_break(self):
        cluster = {i: [(520, 500)] for i in range(26, 48)}
        self.assertEqual(self.shot(450)["suggested_type"], "unknown")
        serve = self.shot(450, points=cluster)
        self.assertEqual(serve["suggested_type"], "serve")
        self.assertEqual(serve["shot_status"], "unverified")
        reply = self.shot(450, points=cluster, previous=dict(end="far", frame="5"))
        self.assertEqual(reply["suggested_type"], "unknown")

    def test_type_and_side_are_separate(self):
        self.assertEqual(self.shot()["suggested_type"], "unknown")
        self.assertEqual(self.shot(bounce="yes")["suggested_type"], "groundstroke")
        volley = self.shot(bounce="no")
        self.assertEqual(volley["suggested_type"], "volley")
        self.assertEqual(volley["suggested_side"], "forehand")

    def test_repeat_serves_are_tentative_only(self):
        def serve(t, x=510, end="far"):
            return dict(
                suggested_type="serve",
                seconds=t,
                server_x=x,
                frame=t * 60,
                end=end,
                attempt_hint="unknown",
                shot_status="unverified",
            )

        rows = [serve(0), serve(8, 535)]
        suggest_attempts(rows, 1000)
        self.assertEqual([r["attempt_hint"] for r in rows], ["1", "2"])
        self.assertEqual(rows[1]["linked_frame"], 0)
        self.assertEqual(rows[1]["shot_status"], "unverified")
        for other in [
            [serve(20)],
            [serve(8, 670)],
            [serve(8, end="near")],
            [serve(7), serve(14)],
            [dict(suggested_type="groundstroke"), serve(9)],
        ]:
            shots = [serve(0)] + other
            suggest_attempts(shots, 1000)
            self.assertEqual(shots[0]["attempt_hint"], "unknown")

    def test_short_far_toss_needs_departure_and_a_break(self):
        info = dict(step=6, fps=60, height=1080)
        row = dict(
            frame="60", peak_frame="60", end="far", player_box="True", x="430", y="80"
        )
        boxes = {i: dict(far=(400, 110, 460, 210)) for i in (54, 60, 66)}
        balls = {j: [(430, 70)] for j in range(51, 59)}
        self.assertEqual(
            suggest(row, None, info, boxes, balls, None)["suggested_type"], "unknown"
        )
        balls.update({j: [(430, 180)] for j in range(70, 77)})
        result = suggest(row, None, info, boxes, balls, None)
        self.assertEqual(result["type_evidence"], "short_high_toss_departure")
        prev = dict(frame=5, end="near")
        self.assertNotEqual(
            suggest(row, prev, info, boxes, balls, None)["suggested_type"], "serve"
        )

    def test_sequences_keep_unverified_pairs_and_stop_at_missing_returns(self):
        def contact(t, end, kind="groundstroke", **extra):
            return dict(
                video="demo",
                frame=t * 60,
                seconds=t,
                end=end,
                suggested_type=kind,
                server_x=500,
                attempt_hint="",
                **extra,
            )

        rows = [
            contact(0, "near"),
            contact(1, "far", "serve"),
            contact(8, "far", "serve"),
            contact(9, "near", outcome_hint="net", winner_end_hint="far"),
            contact(14, "near", "serve"),
            contact(15, "near"),
            contact(16, "far"),
        ]
        suggest_attempts(rows, 1000)
        first, second = sequences(rows)
        self.assertEqual(first["start_frame"], 60)
        self.assertEqual(first["second_serve_frame"], 480)
        self.assertEqual(first["contacts"], 3)
        self.assertEqual(first["winner_end_hint"], "far")
        self.assertEqual(second["break_reason"], "repeated_end")
        self.assertEqual(second["contacts"], 1)
        self.assertEqual(second["winner_end_hint"], "")
