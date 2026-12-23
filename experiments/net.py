"""Experimental net-error evidence for a raised fixed camera with a dark net cord."""

from statistics import median

import cv2
import numpy as np

NET_FIELDS = [
    "net_frame",
    "lift_px",
    "outcome_hint",
    "winner_end_hint",
    "outcome_evidence",
]


def cord_profile(frame):
    """Dark lower cord in narrow strips across the middle half of the image."""
    h, w = frame.shape[:2]
    y = round(h * 0.18)
    x = w // 4
    step = w // 32
    crop = frame[y : round(h * 0.42), x : x + 16 * step]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    profiles = gray.reshape(len(gray), 16, step).mean(axis=2)
    # The upper white tape should be roughly one net height above this cord.
    cord = profiles.argmin(axis=0)
    heights = np.arange(round(0.04 * h), round(0.09 * h))
    tape = profiles[np.maximum(0, cord - heights[:, None]), np.arange(16)].max(axis=0)
    valid = (profiles.min(axis=0) < 100) & (tape > 145) & (cord >= heights[0])
    return np.where(valid, cord + y, np.nan)


def net_contact(profiles, start, balls, info, end):
    """Look for sustained local lift near an arriving ball and a return to rest."""
    fps, h, w = info["fps"], info["height"], info["width"]
    scale = h / 1080
    baseline = round(fps * 0.12)
    duration = max(2, round(fps * 0.07))
    if len(profiles) < baseline + duration + 2:
        return None
    profiles = np.asarray(profiles)
    for strip, values in enumerate(profiles.T):
        rest = [v for v in values[:baseline] if np.isfinite(v)]
        if len(rest) < 0.75 * baseline or max(rest) - min(rest) > 4 * scale:
            continue
        bottom = median(rest)
        lift = bottom - values
        raised = (lift >= 8 * scale) & (lift <= 32 * scale)
        for i in np.flatnonzero(raised):
            if (
                i < baseline
                or i + duration > len(lift)
                or not raised[i : i + duration].all()
            ):
                continue
            recovery = lift[i + duration : i + duration + round(0.5 * fps)]
            if np.count_nonzero(abs(recovery) <= 4 * scale) < duration:
                continue
            # A camera movement can also lift the apparent cord across the image.
            shift = profiles[0] - profiles[i + duration // 2]
            stable = np.isfinite(shift) & (abs(shift) < 5 * scale)
            if stable.sum() < 5:
                continue
            center = w // 4 + (strip + 0.5) * (w // 32)
            arrival = start + i
            close = [
                j
                for j in range(arrival - round(fps * 0.16), arrival + 2)
                if j in balls
                and abs(balls[j][0][0] - center) <= w * 0.04
                and bottom - 80 * scale <= balls[j][0][1] <= bottom + 8 * scale
            ]
            if len(close) < 2:
                continue
            # A ball that continues across the court can have clipped the tape.
            beyond = [
                balls[j][0][1]
                for j in range(arrival, arrival + round(fps * 0.35))
                if j in balls
            ]
            if end == "far":
                passed = sum(y > bottom + 35 * scale for y in beyond)
            else:
                passed = sum(y < bottom - 100 * scale for y in beyond)
            if passed < 3:
                return arrival, round(float(max(lift[i : i + duration])), 1)
    return None


def suggest_net(video, shots, info, balls):
    """Conservative hints only. No service fault by itself identifies a winner."""
    fps = info["fps"]
    cap = cv2.VideoCapture(str(video))
    try:
        previous = None
        live = False
        for i, row in enumerate(shots):
            row.update({k: "" for k in NET_FIELDS})
            frame = int(row["frame"])
            serve = row["suggested_type"] == "serve"
            if serve:
                live = True
            elif (
                not previous
                or previous["end"] == row["end"]
                or (frame - int(previous["frame"]) > 2.5 * fps)
            ):
                live = False
            previous = row
            if not live:
                continue
            if i + 1 < len(shots) and int(shots[i + 1]["frame"]) - frame <= 2.5 * fps:
                continue
            profiles = []
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            for _ in range(min(round(1.4 * fps), info["frames"] - frame)):
                ok, image = cap.read()
                if not ok:
                    raise ValueError("Cannot decode net review window")
                profiles.append(cord_profile(image))
            found = net_contact(profiles, frame, balls, info, row["end"])
            if found:
                row["net_frame"], row["lift_px"] = found
                row["outcome_evidence"] = "ball_near_moving_net"
                if serve:
                    row["outcome_hint"] = "fault"
                else:
                    row["outcome_hint"] = "net"
                    row["winner_end_hint"] = "near" if row["end"] == "far" else "far"
    finally:
        cap.release()
