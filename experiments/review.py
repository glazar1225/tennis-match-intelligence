"""Combine cached predictions, export candidate contacts and render a local review."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg as ffmpeg


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_people(path):
    people = defaultdict(list)
    for r in read_csv(path):
        if r["label"] == "person":
            box = tuple(int(r[key]) for key in ("x1", "y1", "x2", "y2"))
            people[int(r["frame"])].append(box)
    return people


def players(boxes, zoomed, width, height):
    # A simple per-frame choice for this elevated angle, with no identity tracking.
    near = [b for b in boxes if b[3] > 0.32 * height]
    far = [b for b in zoomed if b[3] < 0.30 * height]
    return {
        "near": max(near, key=lambda b: b[3] - b[1], default=None),
        "far": min(far, key=lambda b: abs((b[0] + b[2]) / 2 - width / 2), default=None),
    }


def nearby(x, y, box):
    if box is None:
        return False
    left, top, right, bottom = box
    h = bottom - top
    # Extend the box for the racket, but reject the shoes.
    return left - h < x < right + h and top - h < y < bottom - 0.22 * h


def turn_strength(frame, x, y, direction, balls):
    """Vertical reversal in image space. Gaps of up to five frames are allowed."""

    def speed(sign):
        # Require two other frames consistent with one short, straight path.
        # Otherwise a shoe and the ball can be mistaken for one fast object.
        points = [
            (gap, u - x, v - y)
            for gap in range(1, 6)
            for u, v in balls.get(frame + sign * gap, [])
        ]
        best = 0
        for gap, dx, dy in points:
            vx, vy = dx / gap, dy / gap
            if abs(vx) > 50 or abs(vy) > 80:
                continue
            for dt, a, b in points:
                if dt != gap and (a - vx * dt) ** 2 + (b - vy * dt) ** 2 <= 10**2:
                    best = max(best, -direction * vy)
        return best

    before, after = speed(-1), speed(1)
    return min(before, after)


def contact_candidates(balls, selected, info):
    # Approaching the near baseline usually increases image y. A return reverses it.
    step = info["step"]
    last = max(selected)
    peaks = []
    for frame, points in balls.items():
        index = min(round(frame / step) * step, last)
        for end, direction in [("near", 1), ("far", -1)]:
            box = selected[index][end]
            for x, y in points:
                if nearby(x, y, box):
                    strength = turn_strength(frame, x, y, direction, balls)
                    if strength >= 4:
                        peaks.append((strength, frame, end, x, y))
    # Suppress multiple peaks for the same stroke.
    hits = []
    for score, frame, end, x, y in sorted(peaks, reverse=True):
        if all(abs(frame - i) > 0.35 * info["fps"] for i, *_ in hits):
            hits.append((frame, end, x, y, round(score, 2)))
    return sorted(hits)


def render(video, out, info, selected, balls, hits):
    cap = cv2.VideoCapture(str(video))
    w, h = info["width"], info["height"]
    scale = 1280 / w
    size = (1280, 2 * round(h * scale / 2))
    encoder = ffmpeg.write_frames(
        str(out / "review.mp4"),
        size,
        pix_fmt_in="bgr24",
        fps=info["fps"] / info["step"],
        codec="libx264",
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    encoder.send(None)
    try:
        for i in range(info["frames"]):
            if not cap.grab():
                raise ValueError(f"Cannot read video frame {i}")
            if i not in selected:
                continue
            ok, raw = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode video frame {i}")
            img = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
            for end, color in [("near", (131, 244, 60)), ("far", (255, 208, 44))]:
                box = selected[i][end]
                if box:
                    left, top, right, bottom = [round(v * scale) for v in box]
                    cv2.rectangle(img, (left, top), (right, bottom), color, 2)
                    cv2.putText(
                        img,
                        end,
                        (left, max(top - 5, 16)),
                        0,
                        0.55,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
            for x, y in balls.get(i, []):
                cv2.circle(
                    img, (round(x * scale), round(y * scale)), 9, (0, 225, 255), 2
                )
            active = next(
                (end for f, end, *_ in hits if 0 <= i - f < info["fps"] * 0.25), ""
            )
            cv2.rectangle(img, (0, 0), (445, 63), (28, 24, 20), -1)
            cv2.putText(
                img,
                f"{i / info['fps']:05.2f}s   frame {i}   |   YOLOX-S",
                (14, 24),
                0,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                "Yellow = possible ball",
                (14, 50),
                0,
                0.52,
                (0, 225, 255),
                1,
                cv2.LINE_AA,
            )
            if active:
                cv2.putText(
                    img,
                    f"Hit? {active}",
                    (274, 50),
                    0,
                    0.6,
                    (255, 220, 180),
                    2,
                    cv2.LINE_AA,
                )
            encoder.send(img.tobytes())
    finally:
        encoder.close()
        cap.release()


def load_players(video, out):
    info = json.loads((out / "run.json").read_text())
    other = json.loads((out / "far/run.json").read_text())
    if video.name != info["source"] or any(
        info[k] != other[k]
        for k in ("source", "frames", "fps", "width", "height", "step")
    ):
        raise ValueError("Use the same source and step for both runs")
    people = load_people(out / "detections.csv")
    zoom = load_people(out / "far/detections.csv")
    selected = {
        i: players(people[i], zoom[i], info["width"], info["height"])
        for i in range(0, info["frames"], info["step"])
    }
    return info, selected


def load_balls(path):
    balls = defaultdict(list)
    for r in read_csv(path):
        balls[int(r["frame"])].append((float(r["x"]), float(r["y"])))
    return balls


def write_hits(out, info, hits):
    with (out / "contacts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "seconds", "end", "x", "y", "turn_px_per_frame"])
        for i, end, x, y, strength in hits:
            writer.writerow([i, round(i / info["fps"], 4), end, x, y, strength])


def review(video, out):
    info, selected = load_players(video, out)
    balls = load_balls(out / "candidates.csv")
    hits = contact_candidates(balls, selected, info)
    write_hits(out, info, hits)
    print(f"{len(hits)} tentative contacts", flush=True)
    render(video, out, info, selected, balls, hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/vision"))
    review(**vars(parser.parse_args()))
