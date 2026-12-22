"""Synthetic tests for the TrackNet experiment. No model or input media needed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from compare import ball_metrics, flash, mask_audit
from score import contact_metrics
from tracknet import decode, exclusion_mask, stack_frames
from tracknet_weights import read_weights


class TrackNetTest(unittest.TestCase):
    def test_mask_applies_before_best_region_selection(self):
        image = np.zeros((40, 80), np.uint8)
        image[2:6, 65:69] = 245
        image[31:35, 65:69] = 160
        mask = exclusion_mask([[0.7, 0], [1, 0], [1, 0.5], [0.7, 0.5]], (80, 40))
        self.assertEqual(decode(image, 80, 40)[:2], (66.5, 3.5))
        self.assertEqual(decode(image, 80, 40, mask)[:2], (66.5, 32.5))
        image[31:35] = 0
        self.assertIsNone(decode(image, 80, 40, mask))

    def test_normalized_mask_and_geometry_audit(self):
        polygon = [[0.7, 0], [1, 0], [1, 0.55], [0.7, 0.2]]
        info = dict(height=1080, width=1920, exclude=polygon)
        old = {0: [(1800, 140)], 1: [(1700, 160)], 2: [(1700, 960)]}
        new = {0: [(800, 500)], 2: [(1700, 960)]}
        self.assertEqual(
            mask_audit(old, new, info),
            dict(
                original_in_mask=2,
                masked_in_mask=0,
                replacement_candidates=1,
                now_missing=1,
            ),
        )
        self.assertIsNone(exclusion_mask(None))

    def test_invalid_masks(self):
        for polygon in (
            [],
            [[0.5, 0.5]],
            [[0, 0], [1, 1], [1, 1]],
            [[0, 0], [1.2, 0], [1, 1]],
            [[0, 0], [1, 0], [1, 1], [0, 1]],
        ):
            with self.subTest(polygon=polygon), self.assertRaises(ValueError):
                exclusion_mask(polygon)

    def test_newest_frame_first_and_bgr_preserved(self):
        frames = [np.full((2, 3, 3), [i, 8, 9], np.uint8) for i in range(5)]
        stack = stack_frames(frames, 2)
        self.assertEqual(stack.shape, (2, 3, 9))
        self.assertEqual(stack[0, 0].tolist(), [4, 8, 9, 2, 8, 9, 0, 8, 9])

    def test_non_square_rescaling_and_intensity_mass(self):
        mask = np.zeros((12, 24), np.uint8)
        mask[2:4, 6:8] = 200
        mask[7:10, 15:18] = 10
        # The brighter 2x2 component has more intensity than the larger 3x3 one.
        self.assertEqual(decode(mask, 72, 24), (20.5, 5.5, 200, 4))

    def test_no_center_for_empty_or_noisy_frames(self):
        mask = np.zeros((64, 64), np.uint8)
        self.assertIsNone(decode(mask, 192, 192))
        mask[10, 3] = 255
        mask[29:, 12:16] = 240
        self.assertIsNone(decode(mask, 192, 192))

    def test_unknown_checkpoint_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "unverified.pt"
            path.write_bytes(b"untrusted")
            with self.assertRaisesRegex(ValueError, "pinned"):
                read_weights(path)

    def test_ball_matches_only_once_and_counts_abstentions(self):
        ref = [(10, 0, 0), (11, 100, 100), (12, 3, 2)]
        balls = {10: [(9, 12), (0, 14)], 11: [(116, 100)], 13: [(3, 2)]}
        score, rows = ball_metrics(ref, balls)
        self.assertEqual([score[k] for k in ("matched", "extra", "missed")], [1, 2, 2])
        self.assertEqual(rows[-1], (12, 0, "", False))
        self.assertEqual(score["precision"], 1 / 3)
        with self.assertRaises(ValueError):
            ball_metrics(ref + ref, balls)

    def test_same_end_and_reviewed_interval(self):
        ref = [(200, "far"), (400, "near"), (900, "far")]
        pred = [(200, "near"), (405, "near"), (899, "near"), (900, "far")]
        scores, details = contact_metrics(ref, pred, 59.94, 15)
        self.assertEqual(
            (scores["matched"], scores["extra"], scores["missed"]), (1, 2, 1)
        )
        self.assertEqual(details[0], (400, 405, "near", "match"))
        self.assertAlmostEqual(scores["f1"], 0.4)
        self.assertEqual(
            contact_metrics(ref, [(406, "near")], 59.94, 15)[0]["matched"], 0
        )

    def test_overlay_follows_event_without_anticipating(self):
        hits = [(9, "near")]
        self.assertEqual(flash(hits, 8, 60), "")
        self.assertEqual(flash(hits, 9, 60), "near")
        self.assertEqual(flash(hits, 30, 60), "")


if __name__ == "__main__":
    unittest.main()
