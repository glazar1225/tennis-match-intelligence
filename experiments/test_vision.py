"""Run with the isolated vision interpreter, without weights or private video."""

import unittest

import numpy as np

from ball import candidates
from review import contact_candidates, players, turn_strength
from score import coverage, match_contacts
from vision import detect


class VisionTest(unittest.TestCase):
    def test_native_box_and_duplicate_suppression(self):
        class MockNet:
            def setInput(self, blob):
                self.input = blob

            def forward(self):
                y = np.zeros((1, 8400, 85), dtype=np.float32)
                for i in (0, 1):
                    y[0, i, :6] = (10 - i, 12, np.log(8), np.log(10), 0.90, 0.80)
                return y

        net = MockNet()
        result = list(detect(net, np.zeros((720, 1280, 3), np.uint8), 0.3))
        self.assertEqual(result, [("person", 0.72, 96, 112, 224, 272)])
        self.assertEqual(net.input.shape, (1, 3, 640, 640))

    def test_stationary_yellow_is_not_motion(self):
        frame = np.zeros((50, 50, 3), np.uint8)
        frame[10:20, 10:20] = [0, 255, 255]
        prev, first = candidates(frame, None)
        self.assertFalse(first)
        self.assertFalse(candidates(frame, prev)[1])
        self.assertEqual(len(candidates(frame, np.zeros_like(prev))[1]), 1)

    def test_player_selection_and_point_coverage(self):
        boxes = [(410, 20, 440, 60), (150, 110, 220, 200)]
        zoom = [(180, 30, 200, 55)]
        self.assertEqual(
            players(boxes, zoom, 480, 270), {"near": boxes[1], "far": zoom[0]}
        )
        labels = [dict(frame=0, near_x="170", near_y="130", far_x="189", far_y="44")]
        counts = coverage(
            labels, {0: boxes}, {0: zoom}, dict(width=480, height=270, step=6, frames=1)
        )
        self.assertEqual(
            counts["far"], dict(markers=1, any_full_frame_box=0, selected_box=1)
        )

    def test_reversal_requires_motion_on_both_sides(self):
        points = {i: [(100, 160 - 10 * abs(i - 5))] for i in range(11)}
        self.assertEqual(turn_strength(5, 100, 160, 1, points), 10)
        self.assertLessEqual(turn_strength(5, 100, 160, -1, points), 0)
        self.assertEqual(turn_strength(5, 100, 160, 1, {4: points[4], 6: points[6]}), 0)
        selected = {i: {"near": (90, 115, 120, 200), "far": None} for i in range(11)}
        self.assertEqual(
            len(contact_candidates(points, selected, dict(step=1, fps=60))), 1
        )

    def test_matching_is_one_to_one_and_end_specific(self):
        reference = [(100, "near"), (200, "far"), (300, "near")]
        predictions = [(94, "near"), (101, "near"), (200, "near"), (307, "near")]
        self.assertEqual(
            match_contacts(reference, predictions, 60), [(100, 94, "near")]
        )
        self.assertEqual(match_contacts(reference, [], 60), [])


if __name__ == "__main__":
    unittest.main()
