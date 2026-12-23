import unittest
import cv2
import numpy as np

import bounces
import court
import placement
import strokes

INFO = dict(width=1920, height=1080, frames=140, fps=60, step=6)
CORNERS = [[675, 170], [1200, 180], [1830, 902], [20, 866]]


class CourtTests(unittest.TestCase):
    def test_homography_round_trip_and_corner_order(self):
        m = court.from_corners(CORNERS)
        np.testing.assert_allclose(court.project(m, court.CORNERS), CORNERS, atol=0.001)
        points = [[4, -11], [-2, 8], [0, 0]]
        np.testing.assert_allclose(
            court.project(np.linalg.inv(m), court.project(m, points)), points, atol=1e-7
        )
        for bad in [CORNERS[::-1], [[1, 1]] * 4, CORNERS[:3], CORNERS + [CORNERS[0]]]:
            with self.assertRaises(ValueError):
                court.from_corners(bad)

    def test_detect_synthetic_perspective_and_reject_blank(self):
        frame = np.full((1080, 1920, 3), 80, np.uint8)
        self.assertIsNone(court.detect(frame)[0])
        m = court.from_corners(CORNERS)
        for a, b in court.project(m, court.LINES).astype(int):
            cv2.line(frame, a, b, (238, 238, 238), 5)
        cv2.rectangle(frame, (875, 790), (960, 916), (37, 36, 33), -1)
        cv2.line(frame, (1530, 95), (1910, 330), (233, 233, 233), 4)
        detected, support = court.detect(frame)
        self.assertIsNotNone(detected)
        self.assertGreater(support, 0.8)
        errors = np.linalg.norm(
            court.project(detected, court.CORNERS) - CORNERS, axis=1
        )
        self.assertLess(max(errors), 12)

    def test_location_and_service_boxes_are_mirrored(self):
        for end, sign in [("near", 1), ("far", -1)]:
            self.assertEqual(placement.serve_court((1 * sign, 12 * sign), end), "deuce")
            self.assertEqual(placement.serve_court((-2 * sign, 12 * sign), end), "ad")
            self.assertEqual(placement.serve_court((0.12, 12 * sign), end), "unknown")
            for side, x in [("deuce", -1 * sign), ("ad", 1 * sign)]:
                self.assertEqual(
                    placement.placement(x, -5 * sign, end, side, 0, 0.3)[:2],
                    ("in", "T"),
                )
                self.assertEqual(
                    placement.placement(3 * x, -5 * sign, end, side, 0, 0.3)[:2],
                    ("in", "wide"),
                )
                self.assertEqual(
                    placement.placement(-x, -5 * sign, end, side, 0, 0.3)[0], "out"
                )
                self.assertEqual(
                    placement.placement(x, -6.4 * sign, end, side, 0, 0.3)[0], "review"
                )
                self.assertEqual(
                    placement.placement(x, -7.5 * sign, end, side, 0, 0.3)[0], "out"
                )
                self.assertEqual(
                    placement.placement(x, -5 * sign, end, "unknown", 0, 0.3)[0],
                    "unknown",
                )

    def test_singles_alleys_and_ambiguous_positions(self):
        self.assertEqual(
            placement.placement(2, -10.5, "near", "", -2, 0.4),
            ("in", "crosscourt", "deep"),
        )
        self.assertEqual(
            placement.placement(2, -4, "near", "", 2, 0.4),
            ("in", "down_the_line", "short"),
        )
        self.assertEqual(placement.placement(4.9, -8, "near", "", 2, 0.4)[0], "out")
        self.assertEqual(placement.placement(4.1, -8, "near", "", 2, 0.4)[0], "review")
        self.assertEqual(placement.placement(3, 9, "near", "", 2, 0.4)[0], "unknown")

    def test_body_hint_requires_receiver_alignment(self):
        for receiver, expected in [
            (None, "middle"),
            ((-4, -12), "middle"),
            ((-3, -12), "body_proxy"),
        ]:
            self.assertEqual(
                placement.serve_target((1, 12), receiver, (-2, -6), "middle"), expected
            )

    def test_pre_serve_position_filters_previous_view(self):
        boxes = {k: dict(far=(740, 70, 800, 185)) for k in (36, 42)}
        boxes.update({k: dict(far=(1080, 77, 1140, 185)) for k in (48, 54)})
        row = dict(frame=60, suggested_type="serve", end="far", server_x="1110")
        stance = placement.ground_player(row, boxes, INFO, court.from_corners(CORNERS))
        self.assertEqual(placement.serve_court(stance, "far"), "ad")

    def test_repeat_and_change_never_propose_a_winner(self):
        def serve(t, side):
            return dict(
                suggested_type="serve",
                end="near",
                seconds=t,
                serve_court_hint=side,
                landing_hint="unknown",
            )

        rows = [serve(0, "deuce"), serve(10, "deuce"), serve(18, "ad")]
        placement.link_serves(rows)
        self.assertEqual([r["position_attempt"] for r in rows], ["1", "2", "unknown"])
        self.assertEqual(rows[-1]["serve_transition"], "possible_new_point")
        self.assertNotIn("point_winner", rows[-1])
        rows = [serve(i, "ad") for i in (0, 6, 12)]
        placement.link_serves(rows)
        self.assertTrue(all(r["position_attempt"] == "unknown" for r in rows))
        rows = [
            serve(0, "ad"),
            dict(role_hint="return", suggested_type="groundstroke"),
            serve(8, "ad"),
        ]
        placement.link_serves(rows)
        self.assertEqual(rows[-1]["position_attempt"], "unknown")
        rows[0]["landing_hint"] = "out"
        placement.link_serves(rows)
        self.assertEqual(rows[-1]["position_attempt"], "2")

    def test_compact_stroke_requires_stable_boxes_and_hand(self):
        boxes = {k: dict(near=(300, 600, 420, 940)) for k in (48, 54, 60, 66, 72)}
        row = dict(frame=60, end="near", peak_frame=60, x=325, y=800, player_box="True")
        self.assertEqual(
            strokes.suggest(row, None, INFO, boxes, {}, "right")["suggested_side"],
            "backhand",
        )
        self.assertEqual(
            strokes.suggest(row, None, INFO, boxes, {}, "left")["suggested_side"],
            "forehand",
        )
        self.assertEqual(
            strokes.suggest(row, None, INFO, boxes, {}, None)["suggested_side"],
            "unknown",
        )
        boxes[60]["near"] = (230, 600, 350, 940)
        self.assertEqual(
            strokes.suggest(row, None, INFO, boxes, {}, "right")["suggested_side"],
            "unknown",
        )


class BounceTests(unittest.TestCase):
    def track(self, down, after):
        return {
            i: [(800 + i, 500 + (i - 40) * (down if i < 40 else after))]
            for i in range(20, 65)
        }

    def test_visible_reversal_and_approaching_ball_without_reversal(self):
        for a, b, end in [(3, -5, "near"), (14, 2, "far")]:
            points = self.track(a, b)
            del points[40]
            hit = bounces.detect(dict(frame=2, end=end), dict(frame=80), points, INFO)
            self.assertLessEqual(abs(hit["frame"] - 40), 1)
            self.assertAlmostEqual(hit["y"], 500, delta=2)

    def test_reject_smooth_path_net_and_hit_beyond_next_shot(self):
        shot = dict(frame=1, end="near")
        self.assertIsNone(bounces.detect(shot, None, self.track(2, 2), INFO))
        self.assertIsNone(bounces.detect(shot, dict(frame=40), self.track(2, -5), INFO))
        self.assertIsNone(
            bounces.detect(
                dict(shot, outcome_evidence="ball_near_moving_net"),
                None,
                self.track(2, -5),
                INFO,
            )
        )
        self.assertIsNone(bounces.detect(shot, None, {}, INFO))
