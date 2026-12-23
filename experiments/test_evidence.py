import csv
import tempfile
import unittest
from pathlib import Path

from evidence import build, moments


def event(frame, kind, hint="", result="", winner=""):
    return dict(
        video="local clip.mp4",
        frame=str(frame),
        seconds=str(frame / 60),
        suggested_type=kind,
        attempt_hint=hint,
        outcome_hint=result,
        linked_frame="60",
        winner_end_hint=winner,
        end="near",
    )


class EvidenceTests(unittest.TestCase):
    def test_pair_and_net_clips_include_serve(self):
        shots = [
            event(60, "serve", "1"),
            event(540, "serve", "2"),
            event(610, "groundstroke", result="net", winner="far"),
        ]
        pair, net = moments(shots)
        self.assertEqual(pair[:2], (1, 9))
        self.assertEqual(net[:2], (9, 610 / 60))
        self.assertIn("far", net[2])

    def test_relative_media_fragments_use_local_filenames_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            videos = Path(tmp)
            (videos / "local clip.mp4").touch()
            source = videos / "suggestions.csv"
            out = videos / "report" / "index.html"
            row = event(120, "serve", result="fault")
            for name in ("local clip.mp4", "../outside.mp4"):
                with source.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                    writer.writerow(dict(row, video=name))
                if name.startswith(".."):
                    with self.assertRaises(ValueError):
                        build([source], videos, out)
                else:
                    self.assertEqual(build([source], videos, out), 1)
                    self.assertIn("../local%20clip.mp4#t=0.750,4.000", out.read_text())
