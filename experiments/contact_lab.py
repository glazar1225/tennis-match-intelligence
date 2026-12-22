"""Contact experiments with cached player boxes and one TrackNet point per frame."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from review import contact_candidates, load_balls, load_players, nearby, turn_strength
from score import contact_list, contact_metrics, write_comparison
from tracknet import file_hash


@dataclass(frozen=True)
class Settings:
    cue: str = "motion"
    window: float = 0.18
    reach: float = 1.1
    departure: float = 0.6
    min_motion: float = 4.0
    continuity: bool = True


def clip_data(video, players, track):
    info, boxes = load_players(video, players)
    run = json.loads((track / "tracknet.json").read_text())
    if run["source_sha256"] != file_hash(video) or any(
        info[k] != run[k] for k in ("source", "width", "height", "fps", "frames")
    ):
        raise ValueError("Video, ball and player runs must describe the same clip")
    balls = load_balls(track / "candidates.csv")
    if len(balls) != run["detected"] or any(
        len(points) != 1 for points in balls.values()
    ):
        raise ValueError("Expected an intact single-ball TrackNet run")
    return info, boxes, balls


def positions(balls, length, fps, width):
    """Repair short gaps for motion measurements. Never modify raw detections."""
    xy = np.full((length, 2), np.nan)
    for i, points in balls.items():
        xy[i] = points[0]
    # Drop isolated spikes only when the two neighboring measurements agree.
    jump = width * 0.05 * 60 / fps
    delta = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    spikes = (
        (delta[:-1] > jump)
        & (delta[1:] > jump)
        & (np.linalg.norm(xy[2:] - xy[:-2], axis=1) < jump)
    )
    xy[1:-1][spikes] = np.nan
    good = np.flatnonzero(np.isfinite(xy[:, 0]))
    for i, j in zip(good, good[1:]):
        if 1 < j - i <= round(0.1 * fps) + 1 and np.linalg.norm(
            xy[j] - xy[i]
        ) < jump * (j - i):
            xy[i : j + 1] = np.linspace(xy[i], xy[j], j - i + 1)
    return xy


def around(gray, previous, point, height):
    """Mean absolute change in a player-scaled patch centered on the ball."""
    x, y = map(round, point)
    r = max(4, round(height / 3))
    patch = np.s_[max(0, y - r) : y + r, max(0, x - r) : x + r]
    return float(cv2.absdiff(gray[patch], previous[patch]).mean())


def median(points):
    valid = points[np.isfinite(points[:, 0])]
    return np.median(valid, axis=0) if len(valid) >= 2 else None


def features(video, info, boxes, balls, windows):
    """Measure video and trajectory evidence without reading any contact labels."""
    fps, length = info["fps"], info["frames"]
    xy = positions(balls, length, fps, info["width"])
    repaired = {i: [p] for i, p in enumerate(xy) if np.isfinite(p[0])}
    cap = cv2.VideoCapture(str(video))
    previous = None
    rows = []
    try:
        for i, point in enumerate(xy):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {i}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            prev, previous = previous, gray
            if prev is None or not np.isfinite(point[0]):
                continue
            t = min(round(i / info["step"]) * info["step"], max(boxes))
            for end, sign in (("near", 1), ("far", -1)):
                box = boxes[t][end]
                if box is None or not nearby(*point, box):
                    continue
                lft, top, right, bottom = box
                h = bottom - top
                center = np.array([(lft + right) / 2, (top + bottom) / 2])
                distance = float(np.linalg.norm(point - center) / h)
                # A pre-serve dribble stays at the server's end. A hit travels away.
                after = xy[i + round(0.18 * fps) : i + round(0.5 * fps)]
                before = xy[
                    max(0, i - round(0.5 * fps)) : max(0, i - round(0.18 * fps))
                ]
                outgoing = median(after)
                incoming = median(before)

                def travel(other):
                    return (
                        sign * (center[1] - other[1]) / h if other is not None else 0.0
                    )

                departure = travel(outgoing)
                approach = travel(incoming)
                motion = around(gray, prev, point, h)
                turn = turn_strength(i, *point, sign, balls) if i in balls else 0.0
                # A brief occlusion can interrupt a reversal. Require real
                # measurements on both sides before using the filled path.
                supported = all(
                    sum(i + side * j in balls for j in range(1, 6)) >= 2
                    for side in (-1, 1)
                )
                repaired_turn = (
                    turn_strength(i, *point, sign, repaired) if supported else 0.0
                )
                later = median(xy[i + round(0.4 * fps) : i + round(0.75 * fps)])
                travel_distance = (
                    np.linalg.norm(later - point) / h if later is not None else 0.0
                )
                for window in windows:
                    n = max(3, round(fps * window))
                    a = median(xy[max(0, i - n) : max(0, i - n // 2)])
                    b = median(xy[i + n // 2 : i + n + 1])
                    continuity = (
                        max(np.linalg.norm(point - a), np.linalg.norm(point - b)) / h
                        if a is not None and b is not None
                        else float("inf")
                    )
                    angle = 0.0
                    if a is not None and b is not None:
                        u, v = point - a, b - point
                        # Reward direction changes in either axis. Dampen jitter.
                        angle = 1 - np.dot(u, v) / max(
                            np.linalg.norm(u) * np.linalg.norm(v), 1.0
                        )
                        angle *= min(
                            1.0, min(np.linalg.norm(u), np.linalg.norm(v)) / (0.1 * h)
                        )
                    rows.append(
                        dict(
                            frame=i,
                            end=end,
                            x=point[0],
                            y=point[1],
                            height=h,
                            observed=i in balls and np.allclose(point, balls[i][0]),
                            distance=distance,
                            motion=motion,
                            approach=approach,
                            departure=departure,
                            continuity=continuity,
                            turn=turn,
                            scaled_turn=turn * fps / h,
                            repaired_turn=repaired_turn * fps / h,
                            travel_distance=travel_distance,
                            angle=angle,
                            window=window,
                        )
                    )
    finally:
        cap.release()
    return rows


def detect(rows, settings, fps):
    """Compare near-side turns with alternative cues for smaller far-side swings."""
    candidates = []
    for r in rows:
        if r["window"] != settings.window or r["distance"] > settings.reach:
            continue
        near = r["end"] == "near"
        if not near and settings.continuity and r["continuity"] > 1.0:
            continue
        if near and settings.departure and r["departure"] < settings.departure:
            continue
        if settings.cue == "travel" and not near:
            if r["motion"] < settings.min_motion or r["travel_distance"] < 1.25:
                continue
            score = r["motion"] * (1 + r["angle"])
            threshold = 0.0
        elif near and settings.cue == "travel":
            score = max(r["scaled_turn"], r["repaired_turn"])
            threshold = 0.8
        elif near or settings.cue == "scaled":
            score = r["scaled_turn"]
            threshold = 0.8
        elif settings.cue == "proximity":
            score = 1 / (0.35 + r["distance"])
            threshold = 0.0
        elif settings.cue == "angle":
            score = r["angle"]
            threshold = 0.45
        elif settings.cue in ("motion", "combined"):
            score = r["motion"]
            if settings.cue == "combined":
                score *= (1 + 0.5 * r["angle"]) / (0.7 + 0.5 * r["distance"])
            threshold = settings.min_motion
        else:
            raise ValueError("Unknown cue")
        if score >= threshold:
            candidates.append((float(score), r))
    selected = []
    for score, r in sorted(candidates, key=lambda e: -e[0]):
        if all(abs(r["frame"] - hit["frame"]) > 0.45 * fps for hit in selected):
            selected.append(dict(r, score=score))
    return sorted(selected, key=lambda r: r["frame"])


def pairs(hits):
    return [(r["frame"], r["end"]) for r in hits]


def table(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def export(hits, info, out):
    rows = [
        dict(
            r,
            seconds=round(r["frame"] / info["fps"], 5),
            video=info["source"],
            review_status="unverified",
        )
        for r in hits
    ]
    table(
        out / "contacts.csv",
        rows,
        "video frame seconds end x y observed motion distance scaled_turn repaired_turn travel_distance angle score review_status".split(),
    )


def experiment(
    video, players, track, out, reference=None, seconds=None, sweep=False, start=0.0
):
    if (reference is None) != (seconds is None) or (
        reference is None and (sweep or start)
    ):
        raise ValueError("Scoring requires --reference and --seconds together")
    info, boxes, balls = clip_data(video, players, track)
    fps = info["fps"]
    out.mkdir(parents=True, exist_ok=True)
    ref = contact_list(reference) if reference else []
    if (
        seconds is not None
        and not 0 <= start < start + seconds <= info["duration"] + 1e-6
    ):
        raise ValueError("Invalid scoring window")
    if sweep:
        if start:
            raise ValueError("Sweep only on a reviewed prefix")
        # Keep later frames out of all centered windows, even at the boundary.
        limit = int(np.ceil(seconds * fps))
        info = dict(info, frames=limit)
        balls = {i: b for i, b in balls.items() if i < limit}
    default = Settings()
    windows = [0.10, 0.18, 0.26] if sweep else [default.window]
    rows = features(video, info, boxes, balls, windows)
    travel = Settings(cue="travel", min_motion=5.0)
    hits = detect(rows, travel, fps)
    export(hits, info, out)
    (out / "settings.json").write_text(json.dumps(asdict(travel), indent=2) + "\n")
    if reference is None:
        print(len(hits), "unverified contacts")
        return
    old = [(i, e) for i, e, *_ in contact_candidates(balls, boxes, info)]
    results = []

    def assess(name, events, settings=None):
        metrics, details = contact_metrics(ref, events, fps, seconds, start=start)
        counts = {
            e: sum(r[2] == e and r[3] == "match" for r in details)
            for e in ("near", "far")
        }
        results.append(
            dict(
                method=name,
                start_seconds=start,
                **metrics,
                **counts,
                **(asdict(settings) if settings else {}),
            )
        )
        if name in ("baseline", "selected", "travel"):
            write_comparison(out / (name + ".csv"), details)
            print(
                name,
                metrics["matched"],
                "matches",
                metrics["extra"],
                "extra",
                metrics["missed"],
                "missed",
                counts,
            )

    assess("baseline", old)
    chosen = detect(rows, default, fps)
    assess("selected", pairs(chosen), default)
    assess("travel", pairs(hits), travel)
    if sweep:
        for cue in ("scaled", "proximity", "angle", "motion", "combined"):
            for window in windows:
                for reach in (0.9, 1.1, 1.3):
                    for dep in (0.0, 0.6):
                        for continuity in (False, True):
                            for minimum in (
                                (3.0, 4.0, 6.0)
                                if cue in ("motion", "combined")
                                else (4.0,)
                            ):
                                config = Settings(
                                    cue, window, reach, dep, minimum, continuity
                                )
                                if config != default:
                                    assess(
                                        "trial",
                                        pairs(detect(rows, config, fps)),
                                        config,
                                    )
    table(out / "results.csv", results, results[1].keys())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    for field in ("players", "track", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--sweep", action="store_true")
    experiment(**vars(parser.parse_args()))
