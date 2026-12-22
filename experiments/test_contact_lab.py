import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contact_lab import Settings, detect, export, pairs, positions
from score import contact_metrics


def sample(frame, end="far", **changes):
    row = dict(
        frame=frame,
        end=end,
        window=0.18,
        distance=0.6,
        motion=5,
        continuity=0.5,
        departure=1,
        scaled_turn=1,
    )
    return {**row, **changes}


class ContactLabTests(unittest.TestCase):
    def test_travel_filters_stationary_ball_and_rewards_turn(self):
        rows = [
            sample(10, motion=12, travel_distance=0.5, angle=1),
            sample(60, motion=6, travel_distance=2, angle=1),
            sample(65, motion=9, travel_distance=2, angle=0),
            sample(100, "near", scaled_turn=0, repaired_turn=1),
        ]
        hits = detect(rows, Settings(cue="travel", min_motion=5), 60)
        self.assertEqual(pairs(hits), [(60, "far"), (100, "near")])

    def test_window_uses_absolute_frames_and_excludes_boundaries(self):
        events = [(899, "near"), (900, "far"), (1800, "near")]
        score, details = contact_metrics(events, events, 60, 15, start=15)
        self.assertEqual(score["matched"], 1)
        self.assertEqual(details[0][:2], (900, 900))

    def test_repair_is_local(self):
        balls = {
            0: [(10, 10)],
            1: [(400, 200)],
            2: [(14, 10)],
            4: [(18, 10)],
            12: [(28, 10)],
        }
        xy = positions(balls, 13, 60, 1000)
        np.testing.assert_allclose(xy[:5, 0], [10, 12, 14, 16, 18])
        self.assertTrue(np.isnan(xy[5:12]).all())
        self.assertEqual(balls[1][0], (400, 200))

    def test_far_needs_local_motion_and_track_support(self):
        rows = [
            sample(10, motion=3),
            sample(50, distance=2),
            sample(90, continuity=2),
            sample(130, scaled_turn=0),
        ]
        self.assertEqual(pairs(detect(rows, Settings(), 60)), [(130, "far")])

    def test_near_rejects_dribble_and_retains_peak(self):
        rows = [
            sample(10, "near", departure=0),
            sample(60, "near"),
            sample(62, "near", scaled_turn=2),
            sample(120, "near", scaled_turn=0.2),
        ]
        self.assertEqual(pairs(detect(rows, Settings(), 60)), [(62, "near")])

    def test_candidate_is_unverified(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            export([sample(30)], {"source": "sample.mp4", "fps": 60}, out)
            with (out / "contacts.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(float(row["seconds"]), 0.5)
            self.assertEqual(row["review_status"], "unverified")
