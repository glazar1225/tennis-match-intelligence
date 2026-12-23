"""Compare two ball detectors with the same players, hit rules and manual labels."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np

from review import contact_candidates, load_balls, load_players, read_csv, write_hits
from score import contact_list, contact_metrics, write_comparison
from tracknet import exclusion_mask, file_hash


def ball_metrics(reference, balls, radius=15):
    """At most one match per visible ball. Count all extra candidates."""
    matched = proposed = 0
    details = []
    seen = set()
    for frame, x, y in reference:
        if frame in seen:
            raise ValueError("Expected one marked ball per frame")
        seen.add(frame)
        points = balls.get(frame, [])
        distance = min((math.hypot(u - x, v - y) for u, v in points), default=None)
        hit = distance is not None and distance <= radius
        matched += hit
        proposed += len(points)
        details.append(
            (
                frame,
                len(points),
                round(distance, 2) if distance is not None else "",
                hit,
            )
        )
    if not seen:
        raise ValueError("No ball positions in the reviewed interval")
    return dict(
        radius_px=radius,
        marked=len(seen),
        matched=matched,
        extra=proposed - matched,
        missed=len(seen) - matched,
        precision=matched / proposed if proposed else None,
        recall=matched / len(seen),
    ), details


def evaluate(labels, seconds, info, out, methods):
    fps = info["fps"]
    if not 0 < seconds <= info["duration"]:
        raise ValueError("Choose a scoring interval inside the clip")
    reference = contact_list(labels / "contacts.csv")
    marks = [
        (int(r["frame"]), float(r["x"]), float(r["y"]))
        for r in read_csv(labels / "ball.csv")
        if 0 <= int(r["frame"]) / fps < seconds
    ]
    result = {}
    with (out / "ball_comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "frame", "candidates", "nearest_px", "matched"])
        for name, (balls, hits) in methods.items():
            positions, rows = ball_metrics(marks, balls)
            writer.writerows((name, *row) for row in rows)
            contacts, events = contact_metrics(reference, hits, fps, seconds)
            write_comparison(out / f"{name}_comparison.csv", events)
            result[name] = dict(
                ball=positions, contacts=contacts, full_clip_candidates=len(hits)
            )
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return [(i, e) for i, e in reference if 0 <= i / fps < seconds]


def flash(events, frame, fps):
    return next((end for i, end in events if 0 <= frame - i < 0.32 * fps), "")


def render(video, out, info, methods, reference, seconds, exclude=None):
    """Draw each method on the exact same source frame, including missing detections."""
    cap = cv2.VideoCapture(str(video))
    fps = info["fps"]
    width = 800
    height = 2 * round(width * info["height"] / info["width"] / 2)
    size = (2 * width, height + 130)
    encoder = ffmpeg.write_frames(
        str(out / "comparison.mp4"),
        size,
        pix_fmt_in="bgr24",
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    mask = exclusion_mask(exclude, (width, height))
    titles = {
        "travel": "Previous  /  Travel",
        "impact": "New  /  Flight paths",
        "color": "Color + motion",
        "original": "TrackNet  /  Full frame",
        "tracknet": "TrackNet  /  Masked" if mask is not None else "TrackNet",
    }
    white = (251, 246, 240)
    encoder.send(None)
    try:
        for i in range(info["frames"]):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {i}")
            small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            canvas = np.full((size[1], size[0], 3), (33, 24, 15), np.uint8)

            def text(value, x, y, color=white, scale=0.65, thickness=1):
                cv2.putText(
                    canvas,
                    value,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    color,
                    thickness,
                    cv2.LINE_AA,
                )

            for col, (name, (balls, hits)) in enumerate(methods.items()):
                color = (56, 199, 255) if col == 0 else (188, 248, 69)
                offset = col * width
                canvas[0:4, offset : offset + width] = color
                text(titles[name], offset + 22, 41, color, 0.85, 2)
                active = flash(hits, i, fps)
                if active:
                    text("Predicted hit  /  " + active, offset + 520, 40, white, 0.7, 2)
                panel = canvas[60 : 60 + height, offset : offset + width]
                panel[:] = small
                if name == "tracknet" and mask is not None:
                    panel[mask] = 114
                for x, y in balls.get(i, []):
                    xy = (
                        round(x * width / info["width"]),
                        round(y * height / info["height"]),
                    )
                    cv2.circle(panel, xy, 11, (17, 17, 17), 4, cv2.LINE_AA)
                    cv2.circle(panel, xy, 11, color, 2, cv2.LINE_AA)
            canvas[:, width - 2 : width + 2] = (33, 24, 15)
            text(f"{i / fps:05.2f} s    /    Frame {i}", 22, height + 102)
            manual = flash(reference, i, fps)
            if seconds is None or i / fps >= seconds:
                text("Unscored segment", width + 20, height + 102)
            elif manual:
                text(
                    "Reference hit  /  " + manual,
                    width + 20,
                    height + 102,
                    white,
                    0.7,
                    2,
                )
            else:
                text("Reviewed segment", width + 20, height + 102)
            text("Rings mark ball candidates", width + 446, height + 102)
            encoder.send(canvas.tobytes())
    finally:
        encoder.close()
        cap.release()


def mask_audit(original, masked, info):
    """Measure geometric exclusion separately from ball accuracy."""
    mask = exclusion_mask(info["exclude"])

    def inside(balls):
        return {
            i
            for i, points in balls.items()
            for x, y in points
            if mask[
                int((y + 0.5) * mask.shape[0] / info["height"]),
                int((x + 0.5) * mask.shape[1] / info["width"]),
            ]
        }

    old = inside(original)
    new = inside(masked)
    return dict(
        original_in_mask=len(old),
        masked_in_mask=len(new),
        replacement_candidates=len((old & masked.keys()) - new),
        now_missing=len(old - masked.keys()),
    )


def compare(video, baseline, out, labels, seconds, no_video, original=None):
    if baseline.resolve() == out.resolve():
        raise ValueError("Keep the two runs in different directories")
    info, selected = load_players(video, baseline)
    run = json.loads((out / "tracknet.json").read_text())
    if run["source_sha256"] != file_hash(video) or any(
        info[k] != run[k] for k in ("source", "width", "height", "frames", "fps")
    ):
        raise ValueError("Mismatched clip or cached runs")
    first = ("color", baseline)
    if original is not None:
        old = json.loads((original / "tracknet.json").read_text())
        if (
            not run.get("exclude")
            or old.get("exclude")
            or any(
                run[k] != old[k]
                for k in ("source_sha256", "weights_sha256", "gap", "frames", "fps")
            )
        ):
            raise ValueError("Use unmasked and masked runs of the same clip and model")
        first = ("original", original)
    methods = {}
    for method, folder in [first, ("tracknet", out)]:
        balls = load_balls(folder / "candidates.csv")
        hits = contact_candidates(balls, selected, info)
        pairs = [(f, end) for f, end, *_ in hits]
        if method != "tracknet" and pairs != contact_list(folder / "contacts.csv"):
            raise ValueError(
                "The cached baseline does not reproduce with these players and hit rules"
            )
        methods[method] = (balls, pairs)
        if method == "tracknet":
            write_hits(out, info, hits)
    reference = evaluate(labels, seconds, info, out, methods) if labels else []
    if original is not None:
        audit = mask_audit(methods["original"][0], methods["tracknet"][0], run)
        (out / "mask_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(audit, flush=True)
    if not no_video:
        render(video, out, info, methods, reference, seconds, run.get("exclude"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("outputs/vision"))
    parser.add_argument(
        "--original",
        type=Path,
        help="Unmasked TrackNet run to show on the left in place of color",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/tracknet"))
    parser.add_argument(
        "--labels", type=Path, help="Folder containing contacts.csv and ball.csv"
    )
    parser.add_argument("--seconds", type=float, help="Reviewed prefix of the clip")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if (args.labels is None) != (args.seconds is None):
        parser.error("Use both --labels and --seconds, or neither for unscored footage")
    compare(**vars(args))
