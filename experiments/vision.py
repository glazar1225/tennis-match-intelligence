"""Local, CPU-only YOLOX-S baseline on constant-frame-rate clips."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

WEIGHTS_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
CLASSES = {0: "person", 32: "sports_ball"}
SIZE = 640


def detect(net, frame, threshold):
    """Decode OpenCV Zoo YOLOX grid offsets to native image coordinates."""
    height, width = frame.shape[:2]
    scale = SIZE / max(height, width)
    w, h = int(width * scale), int(height * scale)
    padded = np.full((SIZE, SIZE, 3), 114, np.uint8)
    padded[:h, :w] = cv2.resize(frame, (w, h))
    net.setInput(cv2.dnn.blobFromImage(padded, swapRB=True))
    outputs = net.forward()[0]
    start = 0
    for stride in (8, 16, 32):
        side = SIZE // stride
        level = outputs[start : start + side**2]
        start += side**2
        # Each grid cell predicts an offset, log dimensions and class scores.
        y, x = np.mgrid[:side, :side]
        level[:, :2] = (level[:, :2] + np.column_stack((x.ravel(), y.ravel()))) * stride
        level[:, 2:4] = np.exp(level[:, 2:4]) * stride
    outputs[:, :2] -= outputs[:, 2:4] / 2
    outputs[:, :4] /= scale
    for index, label in CLASSES.items():
        scores = outputs[:, 4] * outputs[:, 5 + index]
        keep = scores >= threshold
        boxes = outputs[keep, :4]
        scores = scores[keep]
        for i in cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), threshold, 0.5):
            x, y, bw, bh = boxes[i]
            x1, x2 = np.clip(np.rint([x, x + bw]), 0, width - 1).astype(int)
            y1, y2 = np.clip(np.rint([y, y + bh]), 0, height - 1).astype(int)
            if x2 > x1 and y2 > y1:
                yield label, round(float(scores[i]), 4), x1, y1, x2, y2


def far_view(net, frame, threshold):
    # Fixed crop for this camera only. Return native full-frame coordinates.
    h, w = frame.shape[:2]
    left = w // 5
    region = frame[: int(h * 0.30), left : int(w * 0.72)]
    for label, score, x1, y1, x2, y2 in detect(net, region, threshold):
        yield label, score, x1 + left, y1, x2 + left, y2


def run(video, model, out, step, threshold, far_crop=False):
    if hashlib.sha256(model.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError(
            "Unexpected weights. Use the pinned OpenCV Zoo YOLOX-S export."
        )
    net = cv2.dnn.readNetFromONNX(str(model))
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Cannot open video or determine FPS for {video}")
    width, height = (
        int(capture.get(prop))
        for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
    )
    out.mkdir(exist_ok=True, parents=True)
    frames = samples = 0
    start = time.perf_counter()
    try:
        with (out / "detections.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["frame", "seconds", "label", "score", "x1", "y1", "x2", "y2"]
            )
            while capture.grab():
                index = frames
                frames += 1
                if index % step:
                    continue
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not decode frame {index}")
                samples += 1
                detector = far_view if far_crop else detect
                rows = list(detector(net, frame, threshold))
                for row in rows or [("",) * 6]:
                    writer.writerow([index, round(index / fps, 6), *row])
    finally:
        capture.release()
    if not samples:
        raise ValueError("No frames decoded")
    info = dict(
        far_crop=far_crop,
        source=video.name,
        width=width,
        height=height,
        fps=fps,
        frames=frames,
        duration=frames / fps,
        step=step,
        samples=samples,
        threshold=threshold,
        elapsed=round(time.perf_counter() - start, 2),
        opencv=cv2.__version__,
        model_sha256=WEIGHTS_SHA256,
    )
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/yolox_s.onnx"))
    parser.add_argument("--out", type=Path, default=Path("outputs/vision"))
    parser.add_argument("--step", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument(
        "--far-crop", action="store_true", help="Test the far court separately"
    )
    args = parser.parse_args()
    if args.step < 1 or not 0 < args.threshold < 1:
        parser.error("Use a positive frame step and a threshold between 0 and 1.")
    if args.far_crop:
        args.out = args.out / "far"
    run(**vars(args))
