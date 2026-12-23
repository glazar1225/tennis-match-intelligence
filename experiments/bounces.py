"""Find possible first bounces from raw estimates of the two flight paths."""

import numpy as np

from impact import flights


def candidate(i, end, balls, info):
    """A bounce reduces downward image speed even when the ball keeps coming closer."""
    fps, width = info["fps"], info["width"]
    incoming, outgoing = flights(i, balls, fps, width, seconds=0.14)
    if incoming and not outgoing and incoming.velocity[1] > 0:
        # A player can obscure a few samples just after the landing.
        nearby = {
            k: balls[k]
            for k in range(i + 1, i + round(0.17 * fps) + 1)
            if k in balls
            and np.linalg.norm(balls[k][0] - incoming.point)
            < 0.035 * width + np.linalg.norm(incoming.velocity) * (k - i) / fps
        }
        _, outgoing = flights(i, nearby, fps, width, seconds=0.17)
    if not incoming or not outgoing or max(incoming.gap, outgoing.gap) > 0.070:
        return None
    scale = 1920 / width
    # Compare speeds in pixels per 1/60 second at the development resolution.
    (u, v), (s, t) = [flight.velocity * scale / 60 for flight in (incoming, outgoing)]
    drop = v - t
    if end == "near":  # moving away, usually a visible reversal
        if v < -0.55 or t > -1.1 or drop < 3.3:
            return None
    elif v < 6 or drop < 7 or t > 0.55 * v:
        return None
    if abs(s - u) > 4 + 0.6 * abs(u) or u * s < -6:
        return None
    error = np.linalg.norm(incoming.point - outgoing.point) * scale
    if error > 5 + 0.48 * drop:
        return None
    # The two fitted lines generally meet between frames. Adjust the time
    # toward their intersection but never move it by more than one frame.
    delta = (outgoing.point[1] - incoming.point[1]) / (
        incoming.velocity[1] - outgoing.velocity[1]
    )
    delta = np.clip(delta, -1 / fps, 1 / fps)
    pos = (
        incoming.point
        + outgoing.point
        + (incoming.velocity + outgoing.velocity) * delta
    ) / 2
    x, y = pos
    if not (0 <= x < width and 0 <= y < info["height"]):
        return None
    quality = drop / (1 + error / 6) * (incoming.count + outgoing.count)
    return dict(
        frame=i,
        x=float(x),
        y=float(y),
        gap=max(incoming.gap, outgoing.gap),
        score=float(quality),
        error=float(error / scale),
        speed_change=float(drop),
    )


def detect(shot, following, balls, info):
    """Rank nearby times together, then take the earliest credible change."""
    if shot.get("outcome_evidence") == "ball_near_moving_net":
        return None
    fps = info["fps"]
    start = int(shot["frame"])
    stop = min(start + round(2.4 * fps), info["frames"])
    if following:
        stop = min(stop, int(following["frame"]))
    # Bound the evidence window at the strokes too. Otherwise the next
    # racket strike could manufacture the change in velocity we are testing.
    track = {i: balls[i] for i in range(start + 1, stop) if i in balls}
    candidates = []
    for i in range(start + round(0.24 * fps), stop - max(3, round(0.065 * fps))):
        hit = candidate(i, shot["end"], track, info)
        if hit:
            candidates.append(hit)
    if not candidates:
        return None
    return max(
        (r for r in candidates if r["frame"] - candidates[0]["frame"] < 0.20 * fps),
        key=lambda r: r["score"],
    )
