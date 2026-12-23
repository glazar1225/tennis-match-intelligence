"""Combine candidate tables and build a self-contained local viewer referencing the original clips."""

import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import quote


def build(runs, videos, out):
    shots, fields, names = [], [], set()
    for run in runs:
        summary = json.loads((run / "summary.json").read_text())
        name = summary["video"]
        if (
            not name
            or name != Path(name).name
            or name in names
            or not (videos / name).is_file()
        ):
            raise ValueError(f"Missing, invalid or repeated local video {name}")
        names.add(name)
        with (run / "shots.csv").open(newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            for field in reader.fieldnames or []:
                if field not in fields:
                    fields.append(field)
        if len(rows) != summary["contacts"] or any(r["video"] != name for r in rows):
            raise ValueError("Mismatched summary and shots")
        matrices = json.loads((run / "courts.json").read_text())
        for row in rows:
            key = row["bounce_frame"] or row["frame"]
            shots.append(
                dict(
                    row,
                    matrix=matrices[key],
                    width=summary["width"],
                    height=summary["height"],
                    fps=summary["fps"],
                    url=quote(os.path.relpath(videos / name, out)),
                )
            )
    if not shots:
        raise ValueError("No strokes to review")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "placements.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(shots)
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    data = json.dumps(shots, allow_nan=False).replace("<", "\\u003c")
    (out / "index.html").write_text(
        template.replace("/*SHOTS*/[]", data), encoding="utf8"
    )
    return len(shots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(build(args.runs, args.videos, args.out), "shots in", args.out / "index.html")
