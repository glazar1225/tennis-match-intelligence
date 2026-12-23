"""Infer candidate contacts from two projected flight paths and local motion."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from contact_lab import Settings, clip_data, detect, features, pairs, table
from score import contact_list, contact_metrics, write_comparison


@dataclass(frozen=True)
class Flight:
    point: np.ndarray  # extrapolation at the candidate frame
    velocity: np.ndarray  # pixels per second
    count: int
    gap: float  # seconds to closest inlier


def fit_flight(offsets, points, tolerance):
    """Robust local line. Inputs are time offsets in seconds and raw pixel centers."""
    if len(points) < 3:
        return None
    a, b = np.triu_indices(len(points), 1)
    slopes = (points[b] - points[a]) / (offsets[b] - offsets[a])[:, None]
    velocity = np.median(slopes, axis=0)
    intercepts = points - offsets[:, None] * velocity
    residuals = np.linalg.norm(intercepts - np.median(intercepts, axis=0), axis=1)
    # Allow modest curvature at high speeds, but not a jump to another court.
    keep = residuals <= tolerance + np.linalg.norm(velocity) * 0.006
    if keep.sum() < max(3, 0.55 * len(points)):
        return None
    times = offsets[keep]
    design = np.column_stack([np.ones(len(times)), times])
    point, velocity = np.linalg.lstsq(design, points[keep], rcond=None)[0]
    return Flight(point, velocity, len(times), float(np.min(abs(times))))


def flights(frame, balls, fps, width, seconds=0.15):
    """Fit each side separately. The ball can be missing at impact."""
    span = max(4, round(seconds * fps))
    for direction in (-1, 1):
        indices = [frame + direction * j for j in range(1, span + 1)]
        indices = [i for i in indices if i in balls]
        points = np.asarray([balls[i][0] for i in indices])
        yield fit_flight((np.array(indices) - frame) / fps, points, 0.003 * width)


def close_box(boxes, frame, end, info):
    step = info["step"]
    center = round(frame / step) * step
    choices = (center, center - step, center + step)
    for t in sorted(choices, key=lambda i: abs(i - frame)):
        if abs(t - frame) <= 0.15 * info["fps"] and t in boxes:
            if boxes[t][end] is not None:
                return boxes[t][end]
    return None


def patch_motion(diff, x, y, radius):
    x, y, r = round(x), round(y), max(3, round(radius))
    crop = diff[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
    return float(crop.mean()) if crop.size else 0.0


def describe(frame, before, after, boxes, info, diff):
    width, height = info["width"], info["height"]
    if before is None and after is None:
        return None
    if after is None:
        x, y = before.point
    elif before is None:
        x, y = after.point
    else:
        x, y = (before.point + after.point) / 2
    if not (0 <= x < width and 0 <= y < height):
        return None
    end = "near" if y > 0.27 * height else "far"
    box = close_box(boxes, frame, end, info)
    if box is None:
        # A clipped near player can leave just the racket visible at the bottom.
        if end != "near" or y < 0.76 * height:
            return None
        h = height * 0.35
        distance = None
        relative_y = None
    else:
        left, top, right, bottom = box
        h = bottom - top
        if h <= 0:
            return None
        relative_y = (y - top) / h
        distance = np.hypot(x - (left + right) / 2, y - (top + bottom) / 2) / h
        if distance > 1.45 or relative_y > 1.05:
            return None
    if before is None:
        # Tosses can leave the picture. Only extrapolate back from a well
        # supported descending track very close to a far player's head.
        if (
            end != "far"
            or relative_y > 0.1
            or after.count < 4
            or after.velocity[1] < 1.3 * h
        ):
            return None
    if after is None:
        if before.count < 4 or before.gap > 0.065:
            return None
        # When a fast serve leaves a long gap, the final downward part of
        # the toss still localizes the strike above the near player's head.
        if end == "near" and (relative_y is None or relative_y >= 0):
            return None
    separation = (
        np.linalg.norm(before.point - after.point) / h if before and after else 0.0
    )
    if separation > 0.65:
        return None
    u = before.velocity / h if before else np.zeros(2)
    v = after.velocity / h if after else np.zeros(2)
    return dict(
        frame=frame,
        end=end,
        x=float(x),
        y=float(y),
        height=h,
        distance=distance,
        relative_y=relative_y,
        separation=separation,
        before=before.count if before else 0,
        after=after.count if after else 0,
        gap=max(before.gap if before else 0, after.gap if after else 0),
        vx_in=u[0],
        vy_in=u[1],
        vx_out=v[0],
        vy_out=v[1],
        change=np.linalg.norm(v - u),
        speed_in=np.linalg.norm(u),
        speed_out=np.linalg.norm(v),
        motion=patch_motion(diff, x, y, 0.18 * h),
        wide=patch_motion(diff, x, y, 0.35 * h),
    )


def travel(row, balls, fps):
    """Median displacement over several windows. Ignore missing detections."""

    def displacement(lo, hi):
        points = [
            balls[j][0]
            for j in range(
                row["frame"] + round(lo * fps), row["frame"] + round(hi * fps)
            )
            if j in balls
        ]
        if len(points) < 3:
            return 0.0
        return (
            np.median(np.linalg.norm(np.asarray(points) - [row["x"], row["y"]], axis=1))
            / row["height"]
        )

    row["approach"] = displacement(-0.9, -0.5)
    row["departure"] = displacement(0.25, 0.50)
    row["flight"] = max(displacement(0.5, 0.9), displacement(0.9, 1.25))


def measurements(video, info, boxes, balls):
    cap = cv2.VideoCapture(str(video))
    previous = None
    rows = []
    try:
        for i in range(info["frames"]):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {i}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                before, after = flights(i, balls, info["fps"], info["width"])
                diff = cv2.absdiff(gray, previous)
                row = describe(i, before, after, boxes, info, diff)
                if row is None and before is None and after is not None:
                    # A toss can disappear against the net. A longer fit is
                    # appropriate only for a slow toss over the near player.
                    toss, outbound = flights(i, balls, info["fps"], info["width"], 0.25)
                    row = serve_gap(i, toss, outbound, boxes, info, diff)
                if row is not None:
                    travel(row, balls, info["fps"])
                    rows.append(row)
            previous = gray
    finally:
        cap.release()
    return rows


def serve_gap(frame, toss, outbound, boxes, info, diff):
    if toss is None or outbound is None or outbound.count < 4:
        return None
    box = close_box(boxes, frame, "near", info)
    if not box:
        return None
    h = box[3] - box[1]
    if (
        h <= 0
        or toss.point[1] >= box[1]
        or np.linalg.norm(toss.velocity) > 2 * h
        or np.linalg.norm(outbound.velocity) < 2 * h
        or np.linalg.norm(toss.point - outbound.point) > h
    ):
        return None
    # Only use the incoming toss to locate the racket. Extrapolating the
    # fast outgoing arc back across a long gap tends to overshoot.
    row = describe(frame, toss, outbound, boxes, info, diff)
    if row is None or row["end"] != "near":
        return None
    x, y = toss.point
    if not 0 <= x < info["width"] or not 0 <= y < info["height"]:
        return None
    row.update(
        x=x,
        y=y,
        motion=patch_motion(diff, x, y, 0.18 * h),
        wide=patch_motion(diff, x, y, 0.35 * h),
        extended=True,
    )
    return row


def strength(r):
    """Within-stroke ranking, not a calibrated probability of impact."""
    if r["end"] == "near":
        if r.get("extended") and (r["motion"] < 4 or r["wide"] < 2):
            return 0.0
        # A slow reversal at shoe level is usually a bounce or a dribble.
        if (
            r["relative_y"] is not None
            and r["relative_y"] > 0.68
            and r["vy_out"] > -2.5
        ):
            return 0.0
        if not r["after"]:
            if (
                r["relative_y"] is None
                or r["relative_y"] >= 0
                or r["before"] < 4
                or r["vy_in"] < 0.22
                or r["motion"] < 4
                or r["wide"] < 2
                or r["departure"] < 0.8
            ):
                return 0.0
            return 0.65 * r["motion"]
        if (
            r["before"] < 3
            or r["after"] < 3
            or r["vy_in"] < 0.22
            or r["vy_out"] > -0.45
        ):
            return 0.0
        # A bounce can also reverse vertically. Look for broader swing motion.
        # The wider patch can still capture a racket at the frame edge.
        high = r["relative_y"] is not None and r["relative_y"] <= 0.10
        if (
            (r["motion"] < 2.6 and r["wide"] < 5)
            or r["wide"] < 1.05
            or (not high and r["departure"] < 0.65)
        ):
            return 0.0
        return max(r["motion"], r["wide"]) / (1 + 2 * r["separation"])

    # A high lob can exit the image before the long travel window.
    lift = r["vy_out"] < -2 and r["change"] > 3 and r["wide"] >= 4
    if (
        r["motion"] < 4.5
        or r["relative_y"] > 0.82
        or r["distance"] > 1.08
        or (r["flight"] < 1.55 and not lift)
    ):
        return 0.0
    overhead = (
        r["relative_y"] < 0.05
        and r["vy_out"] > 1.3
        and r["vy_in"] < 1.6
        and r["change"] > 3
    )
    if overhead:
        weight = 1.3 if r["before"] else 0.55
    else:
        # Penalize fast paths passing across the player on the way to a bounce.
        if (
            not r["before"]
            or r["speed_in"] > 4
            or r["vy_in"] > 1.6
            or (r["approach"] < 0.65 and r["wide"] < 4)
            or r["distance"] < 0.3
        ):
            return 0.0
        weight = 1 / (1 + 0.45 * r["speed_in"] ** 2)
        # Prefer a sudden change coincident with a swing over later motion
        # as the ball passes the player's body during the follow-through.
        if r["wide"] >= 4:
            weight *= 1 + 0.35 * np.clip(r["change"] - 2, 0, 2)
        if not r["after"]:
            if r["motion"] < 7 or r["wide"] < 3:
                return 0.0
            weight *= 0.8
    return weight * r["motion"] / (1 + 3 * r["separation"])


def select(rows, fps):
    """Suppress duplicate swings without forcing strict alternation across points."""
    peaks = []
    ranked = [(strength(row), row) for row in rows]
    for score, row in sorted(ranked, key=lambda pair: -pair[0]):
        if score <= 0:
            break
        if all(
            abs(row["frame"] - p["frame"])
            > fps * (1.08 if row["end"] == p["end"] else 0.5)
            for p in peaks
        ):
            peaks.append(dict(row, score=score))
    return sorted(peaks, key=lambda p: p["frame"])


def far_delay(fps, enabled=True):
    """26 far-side development hits had a median detection delay of one frame."""
    return int(enabled and abs(fps - 60) <= 1)


def adjust_timing(peaks, fps, enabled=True):
    """Subtract the development median lag only at the calibrated frame rate."""
    far_lag = far_delay(fps, enabled)
    hits = []
    for peak in peaks:
        i = peak["frame"]
        frame = max(0, i - far_lag) if peak["end"] == "far" else i
        hits.append(dict(peak, peak_frame=i, frame=frame))
    return hits


def save_candidates(out, hits, info):
    """All positions in this file are estimates, including when TrackNet saw a ball."""
    fields = "video frame seconds end peak_frame x y evidence player_box before after motion score isolated review_status".split()
    records = []
    for hit in hits:
        evidence = "both"
        if hit.get("extended"):
            evidence = "extended_toss"
        elif not hit["before"]:
            evidence = "outgoing_only"
        elif not hit["after"]:
            evidence = "incoming_only"
        # Useful for finding between-point taps and unreturned serves.
        # Preserve all such events in both the export and the evaluation.
        isolated = not any(
            h["end"] != hit["end"]
            and abs(h["frame"] - hit["frame"]) <= 2.5 * info["fps"]
            for h in hits
        )
        records.append(
            dict(
                hit,
                video=info["source"],
                peak_frame=hit.get("peak_frame", hit["frame"]),
                isolated=isolated,
                seconds=round(hit["frame"] / info["fps"], 5),
                x=round(hit["x"], 2),
                y=round(hit["y"], 2),
                evidence=evidence,
                player_box=hit["distance"] is not None,
                review_status="unverified",
            )
        )
    table(out / "contacts.csv", records, fields)


def evaluate(out, name, reference, events, info):
    if any(not 0 <= i < info["frames"] for i, _ in reference) or len(
        set(reference)
    ) != len(reference):
        raise ValueError(
            "Reference contains duplicate events or frames outside this clip"
        )
    result, details = contact_metrics(reference, events, info["fps"], info["duration"])
    write_comparison(out / f"{name}_matches.csv", details)
    for end in ("near", "far"):
        counts = [
            sum(r[2] == end and r[3] == status for r in details)
            for status in ("match", "extra", "miss")
        ]
        tp, fp, fn = counts
        result[end] = dict(
            matched=tp,
            extra=fp,
            missed=fn,
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / (tp + fn) if tp + fn else None,
        )
    print(
        f"{name}  {result['matched']} matched, {result['extra']} extra, {result['missed']} missed, F1 {result['f1']:.1%}"
    )
    return result


def run(
    video,
    players,
    track,
    out,
    reference=None,
    compare=False,
    review=False,
    correct_lag=True,
):
    if out.resolve() in {players.resolve(), track.resolve()}:
        raise ValueError("Use a separate directory for results")
    if reference is not None and reference.resolve() in {
        (out / name).resolve()
        for name in (
            "contacts.csv",
            "impact_matches.csv",
            "travel_matches.csv",
            "uncorrected_matches.csv",
        )
    }:
        raise ValueError("Keep reference labels separate from prediction files")
    start = perf_counter()
    info, boxes, balls = clip_data(video, players, track)
    out.mkdir(parents=True, exist_ok=True)
    rows = measurements(video, info, boxes, balls)
    peaks = select(rows, info["fps"])
    hits = adjust_timing(peaks, info["fps"], correct_lag)
    save_candidates(out, hits, info)
    report = dict(
        source=info["source"],
        fps=info["fps"],
        frames=info["frames"],
        candidates=len(hits),
        far_delay_frames=far_delay(info["fps"], correct_lag),
        elapsed_seconds=round(perf_counter() - start, 2),
    )
    print(f"{len(hits)} unverified candidates in {out / 'contacts.csv'}")
    methods = {}
    if compare or review:
        travel = Settings(cue="travel", min_motion=5.0)
        old = detect(
            features(video, info, boxes, balls, [travel.window]), travel, info["fps"]
        )
        methods["travel"] = (balls, pairs(old))
        report["travel_candidates"] = len(old)
    methods["impact"] = (balls, pairs(hits))
    labels = []
    if reference is not None:
        labels = contact_list(reference)
        report["metrics"] = {
            name: evaluate(out, name, labels, events, info)
            for name, (_, events) in methods.items()
        }
        if report["far_delay_frames"] and (compare or review):
            report["metrics"]["uncorrected"] = evaluate(
                out, "uncorrected", labels, pairs(peaks), info
            )
    (out / "impact.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if review:
        from compare import render

        render(video, out, info, methods, labels, info["duration"] if labels else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    for name in ("players", "track", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, help="Optional full-clip frame,end labels"
    )
    parser.add_argument(
        "--compare", action="store_true", help="Also run the previous travel rule"
    )
    parser.add_argument(
        "--review", action="store_true", help="Render a side-by-side comparison video"
    )
    parser.add_argument(
        "--no-lag-correction",
        dest="correct_lag",
        action="store_false",
        help="Use the original evidence peak for far hits at about 60 fps",
    )
    run(**vars(parser.parse_args()))
