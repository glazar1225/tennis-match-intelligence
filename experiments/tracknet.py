"""Run a pinned three-frame tennis TrackNet locally on a short CFR clip."""

import argparse
import csv
import hashlib
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from tracknet_weights import SHA256, read_weights

SIZE = (640, 360)


def exclusion_mask(vertices, size=SIZE):
    """Rasterize normalized image coordinates, leaving the source geometry intact."""
    if vertices is None:
        return None
    points = np.asarray(vertices, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 3
        or not np.isfinite(points).all()
        or (points < 0).any()
        or (points > 1).any()
    ):
        raise ValueError("Expected at least three [x,y] pairs between 0 and 1")
    polygon = np.rint(points * (np.array(size) - 1)).astype(np.int32)
    if cv2.contourArea(polygon) < 1:
        raise ValueError("Exclusion polygon has no area")
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(mask, [polygon], 1)
    if mask.all():
        raise ValueError("Exclusion covers the entire frame")
    return mask.astype(bool)


def build_model(weights, device):
    import torch
    from torch import nn

    # Conv, ReLU, batch norm in exactly that order for this checkpoint.
    channels = [
        64,
        64,
        128,
        128,
        256,
        256,
        256,
        512,
        512,
        512,
        256,
        256,
        256,
        128,
        128,
        64,
        64,
        256,
    ]
    model = nn.Sequential()
    inputs = 9
    for i, outputs in enumerate(channels, 1):
        block = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(outputs)
        )
        model.add_module(f"conv{i}", block)
        if i in (2, 4, 7):
            model.add_module(f"pool{i}", nn.MaxPool2d(2))
        elif i in (10, 13, 15):
            model.add_module(f"up{i}", nn.Upsample(scale_factor=2, mode="nearest"))
        inputs = outputs
    state = {
        name.replace(".block.", "."): torch.from_numpy(v)
        for name, v in read_weights(weights).items()
    }
    model.load_state_dict(state, strict=True)
    return model.eval().to(device=device, memory_format=torch.channels_last)


def stack_frames(history, gap):
    """Target the newest frame. Preserve OpenCV BGR channel order."""
    return np.concatenate([history[-1 - k * gap] for k in range(3)], axis=2)


def heatmap(model, stacked, device):
    import torch

    with torch.inference_mode():
        inputs = torch.from_numpy(stacked).to(device=device, dtype=torch.float32)
        logits = model(inputs.permute(2, 0, 1).unsqueeze(0) / 255.0)
        # The winning intensity class is unchanged by softmax.
        return logits[0].argmax(0).to(torch.uint8).cpu().numpy()


def decode(image, width, height, excluded=None):
    """Find the compact component with most intensity mass, or abstain."""
    if excluded is not None:
        # Suppress excluded responses before choosing the strongest region.
        image = np.where(excluded, 0, image)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (image > 0).astype(np.uint8)
    )
    best = None
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        if area < 4 or max(w, h) > 28:
            continue
        region = np.s_[y : y + h, x : x + w]
        data = np.where(labels[region] == k, image[region], 0)
        moments = cv2.moments(data)
        mass = moments["m00"]
        if best is None or mass > best[0]:
            u, v = x + moments["m10"] / mass, y + moments["m01"] / mass
            if excluded is not None and excluded[round(v), round(u)]:
                continue
            # A model pixel represents the center of a patch in the source.
            cx = (u + 0.5) * width / image.shape[1] - 0.5
            cy = (v + 0.5) * height / image.shape[0] - 0.5
            best = mass, round(cx, 2), round(cy, 2), int(data.max()), int(area)
    return None if best is None else best[1:]


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(video, model, out, device, gap, exclude=None):
    excluded = exclusion_mask(exclude)
    import torch

    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if (out / "candidates.csv").exists():
        raise ValueError("Choose a fresh --out to protect existing detections")
    network = build_model(model, device)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Cannot open video or read frame rate")
    width, height, expected = [
        round(cap.get(prop))
        for prop in (
            cv2.CAP_PROP_FRAME_WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT,
            cv2.CAP_PROP_FRAME_COUNT,
        )
    ]
    gap = max(1, round(fps / 30)) if gap is None else gap
    if gap < 1:
        raise ValueError("Frame gap must be positive")
    history = deque(maxlen=2 * gap + 1)
    out.mkdir(parents=True, exist_ok=True)
    info = dict(
        source=video.name,
        source_sha256=file_hash(video),
        width=width,
        height=height,
        fps=fps,
        gap=gap,
        device=device,
        torch=torch.__version__,
        opencv=cv2.__version__,
        weights_sha256=SHA256,
        exclude=exclude,
    )
    i = found = 0
    start = time.perf_counter()
    try:
        with (out / "track.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["frame", "seconds", "status", "x", "y", "peak_class", "area"]
            )
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                resized = cv2.resize(frame, SIZE)
                if excluded is not None:
                    resized[excluded] = 114
                history.append(resized)
                point = None
                status = "warmup"
                if i >= 2 * gap:
                    image = heatmap(network, stack_frames(history, gap), device)
                    point = decode(image, width, height, excluded)
                    status = "missing" if point is None else "detected"
                found += int(point is not None)
                writer.writerow([i, round(i / fps, 6), status, *(point or [""] * 4)])
                i += 1
                if i % 150 == 0:
                    f.flush()
                    print(
                        f"{i}/{expected} frames, {found} detections, {time.perf_counter() - start:.1f}s",
                        flush=True,
                    )
    finally:
        cap.release()
    if i <= 2 * gap or (expected > 0 and expected != i):
        raise ValueError(f"Insufficient or incomplete input ({i}/{expected} frames)")
    info.update(frames=i, detected=found, elapsed=round(time.perf_counter() - start, 2))
    with (
        (out / "track.csv").open(newline="") as src,
        (out / "candidates.csv").open("w", newline="") as dst,
    ):
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in reader if row["status"] == "detected")
    (out / "tracknet.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/tracknet_tennis.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/tracknet"))
    parser.add_argument("--device", choices=["mps", "cpu", "auto"], default="auto")
    parser.add_argument(
        "--exclude",
        type=json.loads,
        help="Polygon to ignore as JSON [[x,y],...] in 0–1 image coordinates",
    )
    parser.add_argument(
        "--gap", type=int, help="Frame interval in each stack, default ~1/30 s"
    )
    run(**vars(parser.parse_args()))
