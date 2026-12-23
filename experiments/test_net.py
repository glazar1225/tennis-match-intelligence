import unittest
from unittest.mock import patch

import numpy as np

from net import cord_profile, net_contact, suggest_net

INFO = dict(width=1920, height=1080, fps=60, frames=120)


class NetTests(unittest.TestCase):
    def setUp(self):
        self.profiles = np.full((70, 16), 340.0)
        self.profiles[25:35, 7] -= 16
        self.balls = {i: [(925, 312)] for i in range(20, 27)}

    def test_dark_cord_requires_white_band(self):
        frame = np.full((1080, 1920, 3), 128, dtype=np.uint8)
        frame[320, :] = 35
        self.assertTrue(np.isnan(cord_profile(frame)).all())
        frame[260, :] = 210
        self.assertTrue((cord_profile(frame) == 320).all())

    def test_local_net_motion_needs_ball_and_recovery(self):
        def detect(p, b):
            return net_contact(p, 0, b, INFO, "far")

        self.assertEqual(detect(self.profiles, self.balls), (25, 16))
        self.assertIsNone(detect(self.profiles, {}))
        self.assertIsNone(detect(self.profiles[:34], self.balls))
        self.assertIsNone(detect(self.profiles, {i: [(600, 312)] for i in self.balls}))
        self.profiles[25:35, :] = 324
        self.assertIsNone(detect(self.profiles, self.balls))

    def test_continuing_ball_and_stationary_net(self):
        for end, y in [("far", 425), ("near", 210)]:
            future = {i: [(925, y)] for i in range(28, 40)}
            self.assertIsNone(
                net_contact(self.profiles, 0, self.balls | future, INFO, end)
            )
        self.profiles[:] = 340
        self.assertIsNone(net_contact(self.profiles, 0, self.balls, INFO, "near"))

    @patch("net.cv2.VideoCapture")
    @patch("net.cord_profile", return_value=np.zeros(16))
    @patch("net.net_contact", return_value=(80, 15))
    def test_serve_and_rally_have_different_consequences(self, contact, profile, video):
        video.return_value.read.return_value = (True, None)
        serve = dict(suggested_type="serve", frame="0", end="near")
        shot = dict(suggested_type="groundstroke", frame="55", end="far")
        suggest_net("clip", [serve], INFO, {})
        self.assertEqual(serve["outcome_hint"], "fault")
        self.assertEqual(serve["winner_end_hint"], "")
        suggest_net("clip", [serve, shot], INFO, {})
        self.assertEqual(serve["outcome_hint"], "")
        self.assertEqual(shot["winner_end_hint"], "near")
        self.assertEqual(shot["outcome_hint"], "net")
        suggest_net("clip", [shot], INFO, {})
        self.assertEqual(shot["winner_end_hint"], "")
        shot["end"] = "near"
        suggest_net("clip", [serve, shot], INFO, {})
        self.assertEqual(shot["winner_end_hint"], "")
