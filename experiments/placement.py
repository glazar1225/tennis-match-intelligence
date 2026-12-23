"""Add review-only court positions and first-landing evidence to stroke proposals."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import bounces
import court
from contact_lab import clip_data, table

FIELDS = (
    "court_support player_x_m player_y_m serve_court_hint serve_transition "
    "position_attempt role_hint bounce_frame bounce_seconds bounce_x_px bounce_y_px "
    "bounce_error_px bounce_support landing_x_m landing_y_m line_margin_m "
    "landing_hint direction_hint depth_hint placement_type placement_reason "
    "receiver_x_m receiver_y_m serve_target_hint"
).split()


def ground_player(shot, boxes, info, matrix):
    """Estimate stance from the foot of nearby boxes, before the jump on serves."""
    if matrix is None:
        return None
    i = int(shot["frame"])
    serving = shot["suggested_type"] == "serve"
    low, high = (-0.43, -0.10) if serving else (-0.12, 0.12)
    positions = []
    step = info["step"]
    first = max(0, int((i + low * info["fps"]) // step) * step)
    last = min(info["frames"], int(i + high * info["fps"]) + 1)
    for t in range(first, last, step):
        if not low <= (t - i) / info["fps"] <= high:
            continue
        box = boxes.get(t, {}).get(shot["end"])
        if box and box[3] < info["height"] - 2:
            center = (box[0] + box[2]) / 2
            # A dissolve can leave the previous server visible during the toss.
            if (
                serving
                and shot.get("server_x")
                and abs(center - float(shot["server_x"])) > 0.07 * info["width"]
            ):
                continue
            positions.append([center, box[3]])
    if len(positions) < (2 if serving else 1):
        return None
    feet = np.median(positions, axis=0)
    x, y = court.project(np.linalg.inv(matrix), feet)
    depth = y if shot["end"] == "near" else -y
    if not (0 < depth < 20 and abs(x) < 9):
        return None
    return float(x), float(y)


def serve_court(stance, end):
    if stance is None or abs(stance[0]) < 0.20 or abs(stance[1]) < court.HALF - 2:
        return "unknown"
    # Right side as seen by the server faces opposite ways at the two ends.
    return "deuce" if (stance[0] > 0) == (end == "near") else "ad"


def serve_target(server, receiver, landing, lane):
    """Distinguish a middle landing from a possible serve at the returner's body."""
    if server is None or receiver is None:
        return lane
    x, y = landing
    sx, sy = server
    rx, ry = receiver
    if sy * ry >= 0 or ry * y <= 0 or abs(ry) <= abs(y):
        return lane
    at_receiver = sx + (x - sx) * (ry - sy) / (y - sy)
    return "body_proxy" if abs(rx - at_receiver) < 0.65 else lane


def link_serves(rows):
    """Compare serving halves. Never infer a winner from a change of half."""
    prev = None
    repeats = {}
    for i, r in enumerate(rows):
        if r["suggested_type"] != "serve":
            continue
        r.update(position_attempt="unknown", serve_transition="unknown")
        if prev is not None:
            a = rows[prev]
            if a["end"] != r["end"]:
                r["serve_transition"] = "end_changed"
            elif "unknown" not in (r["serve_court_hint"], a["serve_court_hint"]):
                if r["serve_court_hint"] != a["serve_court_hint"]:
                    r["serve_transition"] = "possible_new_point"
                elif 2.5 < float(r["seconds"]) - float(a["seconds"]) <= 20 and (
                    i == prev + 1
                    or (
                        i == prev + 2
                        and a["landing_hint"] == "out"
                        and rows[i - 1]["role_hint"] == "return"
                    )
                ):
                    r["serve_transition"] = (
                        "possible_fault_or_let"
                        if i == prev + 1
                        else "possible_fault_returned"
                    )
                    repeats[prev] = i
                else:
                    r["serve_transition"] = "same_half_review"
        prev = i
    seconds = set(repeats.values())
    for i, j in repeats.items():
        if i not in seconds and j not in repeats:
            rows[i]["position_attempt"] = "1"
            rows[j]["position_attempt"] = "2"


def placement(x, y, end, serve_side, origin_x, margin):
    """Classify a ground location, with a guard band around each relevant line."""
    depth = -y if end == "near" else y
    if depth < 0.30 or depth > 17 or abs(x) > 8:
        return "unknown", "unknown", "unknown"
    if serve_side:
        if serve_side not in ("deuce", "ad"):
            return "unknown", "unknown", "unknown"
        target_x = -x if (end == "near") == (serve_side == "deuce") else x
        clearance = min(target_x, court.SINGLE - target_x, depth, court.SERVICE - depth)
        lane = (
            "T"
            if target_x < court.SINGLE / 3
            else ("wide" if target_x > 2 * court.SINGLE / 3 else "middle")
        )
        length = "service_box" if depth <= court.SERVICE else "past_service_line"
    else:
        clearance = min(court.SINGLE - abs(x), depth, court.HALF - depth)
        length = (
            "short"
            if depth < court.SERVICE
            else "deep"
            if depth >= court.HALF - 2
            else "midcourt"
        )
        if abs(x) < 1:
            lane = "middle"
        elif origin_x is None or abs(origin_x) < 0.75:
            lane = "unknown"
        else:
            lane = "crosscourt" if x * origin_x < 0 else "down_the_line"
    call = "review" if abs(clearance) <= margin else "in" if clearance > 0 else "out"
    if serve_side and call == "out":
        lane = "unknown"
    return call, lane, length


def localize(hit, matrix):
    """Estimate ground position and a conservative, perspective-dependent line band."""
    x, y = hit["x"], hit["y"]
    inv = np.linalg.inv(matrix)
    spread = max(5.0, hit["error"] / 2)
    points = court.project(
        inv,
        [[x, y], [x - spread, y], [x + spread, y], [x, y - spread], [x, y + spread]],
    )
    margin = 0.16 + float(np.max(np.abs(points[1:] - points[0])))
    return *points[0], margin


def calibrate(video, frames, manual):
    """Fit each requested frame independently to handle edits and camera drift."""
    if manual is not None:
        fixed = court.from_corners(manual)
        return {i: (fixed, None) for i in frames}
    maps = {}
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(max(frames, default=-1) + 1):
            if not cap.grab():
                raise ValueError(f"Cannot read video at {i}")
            if i in frames:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode video at {i}")
                maps[i] = court.detect(frame)
    finally:
        cap.release()
    return maps


def analyze(rows, info, boxes, balls, hits, maps):
    previous = None
    for row, hit in zip(rows, hits):
        i = int(row["frame"])
        matrix, support = maps[i]
        stance = ground_player(row, boxes, info, matrix)
        serve = row["suggested_type"] == "serve"
        row.update(
            court_support=round(support, 3) if support is not None else "manual",
            serve_court_hint=serve_court(stance, row["end"]) if serve else "",
            landing_hint="unknown",
            direction_hint="unknown",
            depth_hint="unknown",
            placement_type=row["suggested_type"],
            role_hint="serve" if serve else "unknown",
            placement_reason="no_bounce_evidence",
        )
        if stance:
            row.update(player_x_m=round(stance[0], 2), player_y_m=round(stance[1], 2))
        if serve:
            other = "far" if row["end"] == "near" else "near"
            receiver = ground_player(
                dict(row, end=other, suggested_type="receiver"), boxes, info, matrix
            )
            row["serve_target_hint"] = "unknown"
            if receiver:
                row.update(
                    receiver_x_m=round(receiver[0], 2),
                    receiver_y_m=round(receiver[1], 2),
                )
        if (
            not serve
            and previous
            and row["end"] != previous["end"]
            and (i - int(previous["frame"]) <= 2.5 * info["fps"])
        ):
            row["role_hint"] = (
                "return" if previous["suggested_type"] == "serve" else "stroke"
            )
            if row.get("bounce_before") not in ("yes", "no") and previous.get(
                "bounce_frame"
            ):
                row["placement_type"] = "groundstroke"
            elif (
                stance
                and abs(stance[1]) < 0.75 * court.HALF
                and row["role_hint"] == "stroke"
                and not previous.get("bounce_frame")
                and row.get("bounce_before") not in ("yes", "no")
            ):
                span = range(int(previous["frame"]) + 1, i)
                if len(span) and sum(j in balls for j in span) / len(span) >= 0.85:
                    row["placement_type"] = (
                        "volley"
                        if row["type_evidence"] != "high_contact"
                        else "overhead"
                    )
        previous = row
        if not hit:
            continue
        m, bs = maps[hit["frame"]]
        row.update(
            bounce_frame=hit["frame"],
            bounce_seconds=round(hit["frame"] / info["fps"], 5),
            bounce_x_px=round(hit["x"], 1),
            bounce_y_px=round(hit["y"], 1),
            bounce_error_px=round(hit["error"], 2),
            bounce_support=round(bs, 3) if bs is not None else "manual",
        )
        if m is None:
            row["placement_reason"] = "no_bounce_calibration"
            continue
        x, y, margin = localize(hit, m)
        row["line_margin_m"] = round(margin, 2)
        if matrix is not None:
            drift = np.max(
                np.abs(
                    court.project(m, court.CORNERS)
                    - court.project(matrix, court.CORNERS)
                )
            )
            if drift > 0.055 * info["width"]:
                row["placement_reason"] = "camera_shift"
                continue
        if not np.isfinite([x, y, margin]).all() or abs(y) > 17 or abs(x) > 8:
            row["placement_reason"] = "implausible_position"
            continue
        row.update(landing_x_m=round(float(x), 2), landing_y_m=round(float(y), 2))
        call, direction, depth = placement(
            x,
            y,
            row["end"],
            row["serve_court_hint"],
            stance[0] if stance else None,
            margin,
        )
        reason = {
            "unknown": "check_end_or_serve_side",
            "in": "inside",
            "out": "outside",
            "review": "close_to_line",
        }[call]
        observed = (
            [i] + [j for j in range(i + 1, hit["frame"]) if j in balls] + [hit["frame"]]
        )
        if max(np.diff(observed)) > 0.50 * info["fps"]:
            call, reason = "review", "long_tracking_gap"
        if serve and call == "in":
            row["serve_target_hint"] = serve_target(stance, receiver, (x, y), direction)
        row.update(
            landing_hint=call,
            direction_hint=direction,
            depth_hint=depth,
            placement_reason=reason,
        )
    link_serves(rows)


def run(video, players, track, shots, out, corners=None):
    if shots.resolve() in {
        (out / name).resolve()
        for name in ("shots.csv", "courts.json", "summary.json", "serve_signals.csv")
    }:
        raise ValueError("Write to a separate location from the input")
    info, boxes, balls = clip_data(video, players, track)
    with shots.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {
            "frame",
            "end",
            "seconds",
            "video",
            "suggested_type",
            "suggested_side",
            "type_evidence",
        }
        if not required.issubset(fields) or set(FIELDS).intersection(fields):
            raise ValueError("Expected the original strokes CSV")
        rows = list(reader)
    frames = set()
    previous = -1
    for row in rows:
        i = int(row["frame"])
        if (
            row["video"] != video.name
            or row["end"] not in ("near", "far")
            or not 0 <= i < info["frames"]
            or i <= previous
            or not abs(float(row["seconds"]) - i / info["fps"]) < 0.002
        ):
            raise ValueError("Expected chronological stroke proposals for this clip")
        frames.add(i)
        previous = i
    hits = [
        bounces.detect(r, rows[j + 1] if j + 1 < len(rows) else None, balls, info)
        for j, r in enumerate(rows)
    ]
    frames.update(hit["frame"] for hit in hits if hit)
    maps = calibrate(video, frames, corners)
    analyze(rows, info, boxes, balls, hits, maps)
    report = dict(
        video=video.name,
        width=info["width"],
        height=info["height"],
        fps=info["fps"],
        contacts=len(rows),
        calibrated=sum(m is not None for m, s in maps.values()),
        sampled=len(maps),
        bounces=sum(bool(h) for h in hits),
        landings=Counter(r["landing_hint"] for r in rows),
        serve_courts=Counter(
            r["serve_court_hint"] for r in rows if r["serve_court_hint"]
        ),
        placement_types=Counter(r["placement_type"] for r in rows),
    )
    out.mkdir(parents=True, exist_ok=True)
    table(out / "shots.csv", rows, fields + FIELDS)
    # An editable copy needs stable identities and evidence for each result.
    # Do not convert localization margins or detector scores to probabilities.
    signals = [
        dict(
            frame=r["frame"],
            event="serve",
            end=r["end"],
            court_hint=r["serve_court_hint"],
            attempt_hint=r["position_attempt"],
            landing_hint=r["landing_hint"],
            transition=r["serve_transition"],
            video=video.name,
        )
        for r in rows
        if r["suggested_type"] == "serve"
    ]
    table(
        out / "serve_signals.csv",
        signals,
        "video frame event server court p_A p_B p_fault p_let p_replay confirmed end court_hint attempt_hint landing_hint transition".split(),
    )
    (out / "courts.json").write_text(
        json.dumps(
            {
                str(i): m.tolist() if m is not None else None
                for i, (m, _) in maps.items()
            },
            indent=2,
        )
        + "\n"
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    for k in ("players", "track", "shots", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument(
        "--corners",
        type=json.loads,
        help="Fixed view only. JSON doubles corners FL, FR, NR, NL.",
    )
    run(**vars(parser.parse_args()))
