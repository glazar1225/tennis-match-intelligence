import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import explorer
import placement


class ExplorerTests(unittest.TestCase):
    def test_synthetic_bounce_to_local_viewer(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            video = root / "sample #1.mp4"
            video.touch()
            contacts = root / "source.csv"
            source = (
                "video,frame,seconds,end,suggested_type,suggested_side,type_evidence,review_status\n"
                "sample #1.mp4,0,0,far,groundstroke,forehand,</script>,unverified\n"
            )
            contacts.write_text(source)
            corners = [[675, 170], [1200, 180], [1830, 902], [20, 866]]
            info = dict(fps=60, step=6, frames=100, width=1920, height=1080)
            balls = {
                i: [(840 + i, 550 + (i - 40) * (14 if i < 40 else 2))]
                for i in range(20, 65)
            }
            with patch("placement.clip_data", return_value=(info, {}, balls)):
                placement.run(video, None, None, contacts, root / "run", corners)
            result = explorer.build([root / "run"], root, root / "report")
            self.assertEqual(result, 1)
            self.assertEqual(contacts.read_text(), source)
            with (root / "report" / "placements.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["landing_hint"], "in")
            self.assertEqual(row["review_status"], "unverified")
            self.assertLessEqual(abs(int(row["bounce_frame"]) - 40), 1)
            html = (root / "report" / "index.html").read_text()
            self.assertIn("../sample%20%231.mp4", html)
            self.assertEqual(html.count("</script>"), 1)
            self.assertIn("Density", html)
            with self.assertRaises(ValueError):
                explorer.build([root / "run", root / "run"], root, root / "report")
            summary = root / "run" / "summary.json"
            summary.write_text(json.dumps(dict(video="../sample #1.mp4")))
            with self.assertRaises(ValueError):
                explorer.build([root / "run"], root, root / "report")

    def test_no_calibration_keeps_position_unresolved(self):
        row = dict(frame=5, end="near", suggested_type="groundstroke")
        bounce = dict(frame=40, x=100, y=100, error=1)
        placement.analyze(
            [row], dict(fps=60), {}, {}, [bounce], {5: (None, 0), 40: (None, 0)}
        )
        self.assertEqual(row["placement_reason"], "no_bounce_calibration")
        self.assertEqual(row["landing_hint"], "unknown")
        self.assertNotIn("landing_x_m", row)
