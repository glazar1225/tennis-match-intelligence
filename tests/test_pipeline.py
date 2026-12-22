import csv
import json
import tempfile
import unittest
from pathlib import Path

from tennis_intelligence.pipeline import export, normalize, report


class PipelineTests(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).parent / "fixtures/synthetic.json"
        self.data = json.loads(fixture.read_text())
        self.clips, self.shots, self.results = normalize(self.data, "synthetic")

    def test_order_time_and_metadata(self):
        first = self.shots[0]
        self.assertEqual([s["frame"] for s in self.shots[:3]], [5, 30, 65])
        self.assertEqual(first["clip_seconds"], 0.2)
        self.assertEqual(first["start_frame"], 100)
        self.assertEqual(first["near_point"], 0)
        self.assertIsNone(first["side"])
        self.assertIsNone(first["far_game"])
        self.assertEqual(first["direction"], "body")
        self.assertEqual(self.shots[2]["approach"], "approach")

    def test_end_change(self):
        self.assertEqual([s["player"] for s in self.shots[4:7]], ["A", "B", "A"])
        self.assertEqual(self.shots[4]["end"], "far")

    def test_unknown(self):
        self.assertEqual(self.shots[9]["unknown_codes"], "side=xx")
        self.assertIn("_xx_", self.shots[9]["label"])

    def test_denominator_and_export(self):
        summary = report(self.clips, self.shots, self.results, "synthetic")
        for expected in ["1/2 eligible", "Excluded: 4", "unreturned serve: 1",
                         "practice_400_500  backhand", "serve error: 1"]:
            self.assertIn(expected, summary)
        with tempfile.TemporaryDirectory() as tmp:
            export(tmp, self.clips, self.shots, summary)
            for name, size in [("clips", 6), ("shots", 12)]:
                with (Path(tmp) / f"{name}.csv").open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), size)
                self.assertTrue(all(r["point_id"] == r["point_winner"] == "" for r in rows))

    def test_missing_and_conflicting(self):
        clip = self.data[0]
        clip["events"][0]["label"] = "near_ad_stroke_-_gs_DL_-_winner"
        self.assertIn("0/0", report(*normalize([clip], "val"), "val"))
        clip["events"][0]["outcome"] = "in"
        self.assertIn("conflicting", normalize([clip], "val")[2][0][1])

    def test_invalid_and_duplicates(self):
        clip = self.data[0]
        for bad in [{}, [clip, clip], [dict(clip, fps=0)], [dict(clip, video="bad")],
                    [dict(clip, events=clip["events"]*2)],
                    [dict(clip, events=[dict(clip["events"][0], frame=100)])],
                    [dict(clip, events=[{"frame": 1, "label": "short"}])]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize(bad, "val")

    def test_exact_filter(self):
        clips, _, _ = normalize(self.data + [dict(self.data[0], video="practice2_0_100")],
                                "val", "practice")
        self.assertEqual(len(clips), 6)
        with self.assertRaises(ValueError):
            normalize(self.data, "val", "pract")
