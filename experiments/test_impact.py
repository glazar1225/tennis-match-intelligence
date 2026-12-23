"""Deterministic tests with synthetic positions only."""

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from impact import (
    Flight,
    adjust_timing,
    describe,
    evaluate,
    fit_flight,
    flights,
    measurements,
    run,
    save_candidates,
    select,
    serve_gap,
    strength,
    travel,
)
from impact_stress import remove_points


def near(i=60, **updates):
    r = dict(
        frame=i,
        end="near",
        before=6,
        after=6,
        vy_in=1.6,
        vy_out=-1.9,
        separation=0.07,
        relative_y=0.4,
        motion=4.5,
        wide=2.4,
        departure=1.9,
    )
    return {**r, **updates}


def far(i=60, **updates):
    r = dict(
        frame=i,
        end="far",
        before=6,
        after=5,
        vy_in=-1.0,
        vy_out=0.7,
        speed_in=1.2,
        change=1.9,
        separation=0.08,
        relative_y=0.35,
        motion=9.0,
        distance=0.65,
        wide=3.2,
        approach=1.6,
        flight=3.4,
    )
    return {**r, **updates}


class ImpactTests(unittest.TestCase):
    def test_slow_low_reversal_and_fast_low_return(self):
        self.assertEqual(strength(near(relative_y=0.8, vy_out=-1.4)), 0)
        self.assertGreater(strength(near(relative_y=0.8, vy_out=-4.2)), 0)

    def test_lob_with_no_late_track_needs_lift_and_swing(self):
        lob = far(flight=0, vy_out=-5, change=4.5, wide=5)
        self.assertGreater(strength(lob), 0)
        self.assertEqual(strength({**lob, "wide": 1}), 0)
        self.assertEqual(strength({**lob, "vy_out": 1}), 0)

    def test_extended_toss_localizes_projected_serve(self):
        info = dict(width=1000, height=500, fps=60, step=6)
        boxes = {60: {"near": (450, 220, 550, 420)}}
        diff = np.full((500, 1000), 10, dtype=np.uint8)
        toss = Flight(np.array([460, 175]), np.array([0, 90]), 4, 0.12)
        outbound = Flight(np.array([530, 155]), np.array([600, -210]), 6, 0.09)
        hit = serve_gap(60, toss, outbound, boxes, info, diff)
        self.assertTrue(hit["extended"])
        self.assertEqual((hit["x"], hit["y"]), (460, 175))
        self.assertIsNone(serve_gap(60, outbound, toss, boxes, info, diff))

    def test_lag_only_applies_to_far_hits_at_the_calibrated_rate(self):
        peaks = [far(0), near(75), far(170)]
        hits = adjust_timing(peaks, 59.94)
        self.assertEqual([r["frame"] for r in hits], [0, 75, 169])
        self.assertEqual(hits[-1]["peak_frame"], 170)
        self.assertEqual(peaks[-1]["frame"], 170)
        self.assertEqual(adjust_timing(peaks, 30)[-1]["frame"], 170)
        self.assertEqual(adjust_timing(peaks, 60, False)[-1]["frame"], 170)

    def test_isolated_hits_remain_in_the_export(self):
        with tempfile.TemporaryDirectory() as d:
            records = [far(50), near(130, distance=0.4), far(400)]
            hits = [dict(r, x=19, y=30, score=4.0) for r in records]
            save_candidates(Path(d), hits, dict(source="clip.mp4", fps=60))
            with (Path(d) / "contacts.csv").open() as data:
                self.assertEqual(
                    [r["isolated"] for r in csv.DictReader(data)],
                    ["False", "False", "True"],
                )

    def test_stress_removal_preserves_sources_and_frame_numbers(self):
        balls = {i: [(i, 4)] for i in range(10)}
        reduced = remove_points(balls, [(0, "far"), (4, "near"), (5, "far")], 1)
        self.assertEqual(sorted(reduced), [2, 7, 8, 9])
        self.assertEqual(len(balls), 10)
        with self.assertRaises(ValueError):
            remove_points(balls, [], -1)

    def test_missing_impact_against_synthetic_frames(self):
        """The ball vanishes during a return. Only the swing changes the image."""
        info = dict(fps=60, width=320, height=180, frames=70, step=6)
        boxes = {i: {"near": (130, 90, 170, 170), "far": None} for i in range(0, 70, 6)}
        balls = {
            i: [(180, 128 - abs(i - 30) * 3)] for i in range(70) if not 29 <= i <= 31
        }

        def frames():
            for i in range(70):
                frame = np.zeros((180, 320, 3), dtype=np.uint8)
                if i >= 30:
                    frame[124:132, 174:186] = 255
                yield True, frame

        with patch("impact.cv2.VideoCapture") as capture:
            capture.return_value.read.side_effect = frames()
            measurements_found = measurements("example", info, boxes, balls)
            capture.return_value.release.assert_called_once()
        hits = select(measurements_found, info["fps"])
        self.assertEqual([(r["frame"], r["end"]) for r in hits], [(30, "near")])
        self.assertNotIn(30, balls)

    def test_estimate_gap_ignores_remote_spike_and_does_not_fill_track(self):
        for fps in (30, 60):
            balls = {
                i: [(500, 750 - abs(i - fps) * 600 / fps)]
                for i in range(2 * fps)
                if i != fps
            }
            if fps == 60:
                balls[fps - 4] = [(1700, 130)]
            before, after = flights(fps, balls, fps, 1920)
            for path in (before, after):
                np.testing.assert_allclose(path.point, [500, 750], atol=1e-6)
            self.assertAlmostEqual(before.velocity[1], 600)
            self.assertAlmostEqual(after.velocity[1], -600)
            self.assertNotIn(fps, balls)

    def test_no_projection_from_two_samples(self):
        self.assertIsNone(fit_flight(np.array([1, 2]), np.zeros((2, 2)), 5))

    def test_near_bounce_reversal_needs_visible_motion_and_departure(self):
        self.assertGreater(strength(near()), 0)
        for r in (
            near(wide=0.4),
            near(motion=0.6),
            near(departure=0.1),
            near(vy_out=3),
            near(after=0),
            near(before=0),
        ):
            self.assertEqual(strength(r), 0)

    def test_far_toss_gap_requires_overhead_launch(self):
        self.assertGreater(
            strength(far(before=0, relative_y=-0.23, change=4, vy_out=3)), 0
        )
        self.assertEqual(strength(far(before=0)), 0)
        self.assertEqual(strength(far(flight=0.3)), 0)
        self.assertEqual(strength(far(approach=0.2)), 0)
        self.assertGreater(strength(far(after=0)), 0)
        self.assertEqual(strength(far(after=0, wide=0.5)), 0)

    def test_near_serve_gap_requires_toss_and_displacement(self):
        toss = near(after=0, relative_y=-0.3, motion=7)
        self.assertGreater(strength(toss), 0)
        for update in (dict(relative_y=0.5), dict(departure=0.2), dict(vy_in=-1)):
            self.assertEqual(strength({**toss, **update}), 0)

    def test_broad_swing_can_support_weak_central_motion_or_short_approach(self):
        self.assertGreater(strength(near(motion=1, wide=7)), 0)
        self.assertEqual(strength(near(motion=1, wide=2)), 0)
        self.assertGreater(strength(far(approach=0.4, wide=6)), 0)
        self.assertEqual(strength(far(approach=0.4, wide=2)), 0)

    def test_far_path_disagreement_and_long_player_gap(self):
        info = dict(width=1000, height=500, fps=60, step=6)
        boxes = {60: {"far": (475, 25, 525, 125)}}
        diff = np.full((500, 1000), 10, dtype=np.uint8)
        incoming = Flight(np.array([450, 65]), np.array([30, 20]), 5, 0.02)
        outgoing = Flight(np.array([550, 65]), np.array([50, 20]), 5, 0.02)
        self.assertIsNone(describe(60, incoming, outgoing, boxes, info, diff))
        self.assertIsNone(describe(90, incoming, incoming, boxes, info, diff))
        self.assertIsNotNone(describe(63, incoming, incoming, boxes, info, diff))

    def test_no_future_evidence_stays_missing(self):
        r = near(x=10, y=30, height=100)
        travel(r, {81: [(900, 500)]}, 60)
        self.assertEqual(r["flight"], 0)
        self.assertEqual(r["departure"], 0)

    def test_peak_suppression_keeps_other_ends_and_separate_serves(self):
        predictions = select([near(140), far(104), near(58), near(60, motion=7)], 60)
        self.assertEqual([r["frame"] for r in predictions], [60, 104, 140])

    def test_empty_export_and_inferred_coordinates(self):
        info = dict(source="clip.mp4", fps=60)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            save_candidates(path, [], info)
            self.assertEqual(len((path / "contacts.csv").read_text().splitlines()), 1)
            save_candidates(path, [far(before=0, x=5, y=7, score=3)], info)
            with (path / "contacts.csv").open() as f:
                [row] = list(csv.DictReader(f))
            self.assertEqual(row["evidence"], "outgoing_only")
            self.assertEqual(row["review_status"], "unverified")
            self.assertEqual(float(row["seconds"]), 1)

    def test_reference_validation(self):
        info = dict(frames=100, duration=2, fps=50)
        for invalid in ([(2, "far")] * 2, [(100, "near")]):
            with self.assertRaises(ValueError):
                evaluate(Path("."), "bad", invalid, [], info)

    def test_reference_cannot_be_overwritten_by_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            labels = out / "contacts.csv"
            labels.write_text("frame,end\n7,near\n")
            with self.assertRaisesRegex(ValueError, "separate"):
                run(out / "sample.mp4", out / "players", out / "track", out, labels)
            self.assertEqual(labels.read_text(), "frame,end\n7,near\n")
