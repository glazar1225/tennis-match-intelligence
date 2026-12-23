"""Build a local HTML index of tentative serve pairs and net calls. No video copies."""

import argparse
import csv
import math
import os
from html import escape
from pathlib import Path
from urllib.parse import quote


def moments(rows):
    """Show the lead-up to each decision. Times refer to the original clip."""
    times = {row["frame"]: float(row["seconds"]) for row in rows}
    if not all(math.isfinite(t) and t >= 0 for t in times.values()):
        raise ValueError("Expected finite clip-relative times")
    serve = 0
    for row in rows:
        now = times[row["frame"]]
        if row["suggested_type"] == "serve":
            serve = now
        if row["attempt_hint"] == "2":
            first = times[row["linked_frame"]]
            yield (
                first,
                now,
                "Possible first and second serve",
                f"Same end at {first:.2f} and {now:.2f} s. Check for a fault, a let, a missed return or an edit.",
            )
        if row["outcome_hint"] == "fault":
            yield (
                now,
                now,
                "Possible service fault",
                "Check the net and landing. Attempt number needs review.",
            )
        if row["outcome_hint"] == "net":
            end = row["winner_end_hint"]
            yield (
                serve,
                now,
                f"Possible point for the {end} player",
                f"The {row['end']} player may have hit the net. Verify the serve, rally and final bounce.",
            )


def build(reviews, videos, out):
    if out.suffix.lower() != ".html":
        raise ValueError("Choose an HTML file")
    cards = []
    for review in reviews:
        with review.open(newline="", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        name = rows[0]["video"]
        if Path(name).name != name or any(r["video"] != name for r in rows):
            raise ValueError("Use one local video filename per review")
        video = videos / name
        if not video.is_file():
            raise ValueError(f"Missing {video}")
        url = quote(os.path.relpath(video, out.parent))
        review_url = quote(os.path.relpath(review, out.parent))
        for first, last, title, description in moments(rows):
            begin, end = max(0, first - 1.25), last + 2.0
            cards.append(f"""
            <article>
              <p class="time">{escape(name)} · {last:.2f} s</p>
              <h2>{escape(title)}</h2>
              <video controls preload="metadata" playsinline src="{url}#t={begin:.3f},{end:.3f}"></video>
              <p>{escape(description)}</p>
              <a href="{review_url}">Review CSV</a> · <a href="{url}#t={begin:.3f}">Open clip</a>
            </article>""")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tennis · Review queue</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:4vw auto;padding:0 3vw;max-width:1120px;color:#153b36;background:#f2f5ee}
h1,h2{line-height:1.2;letter-spacing:-.03em}h1{font-size:2.2rem}h2{margin:.4em 0 .8em;font-size:1.35rem}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,410px),1fr));gap:1rem;margin:2em 0}
article{padding:1.3rem;border:1px solid #d0dcd3;border-radius:14px;background:white}
.time{font-size:.85rem;margin:0;color:#526861;font-variant-numeric:tabular-nums}
video{width:100%;display:block;aspect-ratio:16/9;background:#18332e;border-radius:6px}
a{color:#00675b;text-underline-offset:.2em}
</style>
<h1>Serve and point review</h1>
<p>Unverified suggestions only. Play each sequence and check the call before scoring.
Times start at the beginning of each local clip. Near and far refer to camera ends.</p>
<main>"""
        + ("".join(cards) or "<p>No serve pairs or net calls to review.</p>")
        + "</main></html>\n",
        encoding="utf8",
    )
    return len(cards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", nargs="+", type=Path)
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.reviews, args.videos, args.out), "suggestions in", args.out)
