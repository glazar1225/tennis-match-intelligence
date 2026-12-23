"""Development only. Deliberately remove TrackNet points around marked contacts."""

import argparse
import json
from pathlib import Path

from contact_lab import clip_data, pairs
from impact import measurements, select
from score import contact_list, contact_metrics


def remove_points(balls, reference, radius):
    """Make a new index. Neither the cached detections nor the labels change."""
    if radius < 0:
        raise ValueError("Use a nonnegative frame radius")
    hidden = {i + j for i, _ in reference for j in range(-radius, radius + 1)}
    return {i: points for i, points in balls.items() if i not in hidden}


def stress(video, players, track, reference, radius):
    info, boxes, balls = clip_data(video, players, track)
    labels = contact_list(reference)
    if not labels or any(not 0 <= i < info["frames"] for i, _ in labels):
        raise ValueError("Supply full-clip reference frames for this video")
    missing = remove_points(balls, labels, radius)
    report = dict(
        video=info["source"],
        radius_frames=radius,
        points_removed=len(balls) - len(missing),
        contacts_affected=sum(
            any(i + j in balls for j in range(-radius, radius + 1)) for i, _ in labels
        ),
    )
    for name, observations in (("observed", balls), ("artificial_gaps", missing)):
        rows = measurements(video, info, boxes, observations)
        hits = pairs(select(rows, info["fps"]))
        report[name], _ = contact_metrics(labels, hits, info["fps"], info["duration"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    for key in ("players", "track", "reference"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--radius",
        type=int,
        default=1,
        help="Frames to remove on EACH side of impact, also removing the center",
    )
    print(json.dumps(stress(**vars(parser.parse_args())), indent=2))
