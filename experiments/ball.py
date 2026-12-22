"""Exploratory moving yellow-green blob candidates for this 1080p camera."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def candidates(frame, previous):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (24, 40, 155), (49, 255, 255))
    value = hsv[:, :, 2]
    if previous is None:
        return value, []
    brighter = cv2.subtract(value, previous)
    blobs = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y, w, h = cv2.boundingRect(contour)
        if max(w, h) > 44 or min(w, h) < 2 or max(w, h) > 5 * min(w, h):
            continue
        roi = np.s_[y : y + h, x : x + w]
        moving = (brighter[roi] > 18) & (mask[roi] > 0)
        if moving.sum() >= 3:
            blobs.append((x + w / 2, y + h / 2, w, h, int(moving.sum())))
    return value, blobs


def run(video, out):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise ValueError(f"Cannot open {video}")
    out.mkdir(parents=True, exist_ok=True)
    frame_id = 0
    previous = None
    try:
        with (out / "candidates.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["frame", "seconds", "x", "y", "width", "height", "moving_pixels"]
            )
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                previous, blobs = candidates(frame, previous)
                for blob in blobs:
                    writer.writerow([frame_id, round(frame_id / fps, 6), *blob])
                frame_id += 1
    finally:
        cap.release()
    print(f"Processed {frame_id} frames. Frame zero has no motion reference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/vision"))
    run(**vars(parser.parse_args()))
