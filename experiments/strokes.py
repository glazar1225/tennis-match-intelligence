"""Suggest unverified stroke sides and types for a fixed end-court camera."""

import argparse
import csv
from pathlib import Path
from statistics import median

from contact_lab import clip_data, table
from net import NET_FIELDS, suggest_net

EXTRA = [
    "suggested_type",
    "suggested_side",
    "type_evidence",
    "side_evidence",
    "shot_status",
    "server_x",
    "attempt_hint",
    "linked_frame",
    "attempt_evidence",
]
SEQUENCE_FIELDS = (
    "video start_frame start_seconds server_end second_serve_frame last_frame "
    "last_seconds contacts break_reason outcome_hint winner_end_hint review_status"
).split()


def side(offsets, end, hand):
    """Signed horizontal reach in body heights. The far player faces the camera."""
    if hand is None:
        return "unknown", "hand_unspecified"
    if (
        len(offsets) < 2
        or abs(median(offsets)) < 0.20
        or min(offsets) <= 0 <= max(offsets)
    ):
        return "unknown", "ambiguous_reach"
    right = median(offsets) > 0
    if end == "far":
        right = not right
    return (
        "forehand" if right == (hand == "right") else "backhand"
    ), f"{hand}_hand_reach"


def suggest(row, previous, info, boxes, balls, hand):
    i, end = int(row["peak_frame"]), row["end"]
    x, y = float(row["x"]), float(row["y"])
    fps, step = info["fps"], info["step"]
    bounce = row.get("bounce_before", "") or "unknown"
    if bounce not in ("yes", "no", "unknown"):
        raise ValueError("bounce_before must be yes, no, unknown or blank")

    def result(kind, evidence, stroke="unknown", reason="unknown"):
        return dict(
            row,
            suggested_type=kind,
            type_evidence=evidence,
            suggested_side=stroke,
            side_evidence=reason,
            shot_status="unverified",
            server_x=(
                round(median((left + right) / 2 for left, _, right, _ in samples), 2)
                if kind == "serve"
                else ""
            ),
            attempt_hint="unknown" if kind == "serve" else "",
            linked_frame="",
            attempt_evidence="",
        )

    anchor = round(i / step) * step
    samples = [
        boxes[j][end]
        for j in (anchor - step, anchor, anchor + step)
        if j in boxes and boxes[j][end] and abs(i - j) <= 0.16 * fps
    ]
    if not samples or row["player_box"] != "True":
        return result("unknown", "no_reliable_box")
    _, top, _, bottom = map(median, zip(*samples))
    h = bottom - top
    offsets = [(x - (x1 + x2) / 2) / (y2 - y1) for x1, y1, x2, y2 in samples]
    stroke, reason = side(offsets, end, hand)
    if reason == "ambiguous_reach" and min(offsets) * max(offsets) > 0:
        # A compact two-handed swing may stay close to the body. Require
        # consistent lateral separation over more frames for this fallback.
        widths = []
        for j in range(anchor - 2 * step, anchor + 2 * step + 1, step):
            if j in boxes and boxes[j][end] and abs(i - j) <= 0.25 * fps:
                left, _, right, _ = boxes[j][end]
                if right > left:
                    widths.append((x - (left + right) / 2) / (right - left))
        if len(widths) >= 4 and min(map(abs, widths)) >= 0.10:
            stroke, reason = side(widths, end, hand)
            if stroke != "unknown":
                reason = f"{hand}_hand_consistent_width"

    # These approximate image zones apply only to the development camera.
    foot = bottom / info["height"]
    deep = foot >= 0.70 if end == "near" else foot <= 0.22
    at_net = foot <= 0.55 if end == "near" else foot >= 0.26
    gap = (int(row["frame"]) - int(previous["frame"])) / fps if previous else None
    reply = previous is not None and previous["end"] != end and gap <= 2.5
    high = y < top - 0.08 * h

    opening = deep and bounce != "yes" and (gap is None or gap > 2.5)
    if opening and end == "far" and y < top + 0.25 * h:
        # A far toss sometimes goes outside the crop or is visible only just
        # before the swing. Require a fast departure toward the camera too.
        descending = sum(
            balls[j][0][1] > y + 0.7 * h
            for j in range(i + 1, i + round(0.30 * fps))
            if j in balls
        )
        if descending >= max(3, round(0.08 * fps)):
            if top < 0.04 * info["height"] and row.get("evidence") == "outgoing_only":
                return result("serve", "cropped_high_departure", reason="serve")
            late = sum(
                abs(balls[j][0][0] - x) < 0.4 * h and balls[j][0][1] < y
                for j in range(i - round(0.16 * fps), i - 1)
                if j in balls
            )
            if high and late >= max(3, round(0.08 * fps)):
                return result("serve", "short_high_toss_departure", reason="serve")

    if high and opening:
        # The toss stays above the shoulders and near the contact horizontally.
        # Count only original TrackNet observations before the immediate swing.
        support = sum(
            abs(balls[j][0][0] - x) < 0.65 * h and balls[j][0][1] < top + 0.25 * h
            for j in range(i - round(0.62 * fps), i - round(0.10 * fps))
            if j in balls
        )
        if support >= max(3, round(0.15 * fps)):
            return result("serve", "high_deep_toss_cluster", reason="serve")
        return result("unknown", "high_without_toss_support")

    if bounce == "yes":
        return result("groundstroke", "reviewed_bounce", stroke, reason)
    if bounce == "no":
        return result(
            "overhead" if high else "volley", "reviewed_no_bounce", stroke, reason
        )
    if high:
        return result("unknown", "high_contact", stroke, reason)
    if deep and reply:
        return result("groundstroke", "deep_reply_proxy", stroke, reason)
    if at_net and reply and gap <= 1.0:
        return result("volley", "quick_net_reply_proxy", stroke, reason)
    return result("unknown", "bounce_unresolved", stroke, reason)


def suggest_attempts(shots, width):
    """Flag isolated repeat serves from a similar starting position for review."""
    pairs = set()
    for i, (a, b) in enumerate(zip(shots, shots[1:])):
        if (
            a["suggested_type"] == b["suggested_type"] == "serve"
            and a["end"] == b["end"]
            and 2.5 < float(b["seconds"]) - float(a["seconds"]) <= 15
            and abs(a["server_x"] - b["server_x"]) <= 0.05 * width
        ):
            pairs.add(i)
    for i in pairs:
        # Three consecutive serves could include a let. Don't force a pairing.
        if i - 1 in pairs or i + 1 in pairs:
            continue
        a, b = shots[i : i + 2]
        for attempt, serve, other in [(1, a, b), (2, b, a)]:
            serve.update(
                attempt_hint=str(attempt),
                linked_frame=other["frame"],
                attempt_evidence="nearby_repeat_check_fault_let_or_cut",
            )


def sequences(shots):
    """Summarize tentative stretches of play without treating them as scored points."""
    current = None
    last_end = None
    for shot in shots:
        if shot["suggested_type"] == "serve":
            if (
                current
                and shot["attempt_hint"] == "2"
                and shot["linked_frame"] == current["start_frame"]
            ):
                current["second_serve_frame"] = shot["frame"]
            else:
                if current:
                    yield dict(current, break_reason="next_serve")
                current = dict(
                    video=shot["video"],
                    start_frame=shot["frame"],
                    start_seconds=shot["seconds"],
                    server_end=shot["end"],
                    second_serve_frame="",
                    contacts=0,
                    review_status="unverified",
                )
        elif current:
            gap = float(shot["seconds"]) - float(current["last_seconds"])
            if gap > 2.5 or shot["end"] == last_end:
                yield dict(current, break_reason="gap" if gap > 2.5 else "repeated_end")
                current = None
        if current:
            last_end = shot["end"]
            current.update(
                last_frame=shot["frame"],
                last_seconds=shot["seconds"],
                contacts=current["contacts"] + 1,
                outcome_hint=shot.get("outcome_hint", ""),
                winner_end_hint=shot.get("winner_end_hint", ""),
            )
    if current:
        yield dict(current, break_reason="clip_end")


def run(video, players, track, contacts, out, near_hand=None, far_hand=None, net=False):
    if contacts.resolve() in {
        (out / name).resolve() for name in ("shots.csv", "sequences.csv")
    }:
        raise ValueError("Keep suggestions separate from the original contacts")
    info, boxes, balls = clip_data(video, players, track)
    with contacts.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {
            "video",
            "frame",
            "seconds",
            "peak_frame",
            "x",
            "y",
            "player_box",
            "end",
        }
        if not required.issubset(fields) or set(EXTRA + NET_FIELDS).intersection(
            fields
        ):
            raise ValueError("Expected original impact contacts")
        rows = list(reader)
    shots = []
    previous = None
    for row in rows:
        end = row["end"]
        if (
            row["video"] != video.name
            or end not in ("near", "far")
            or not 0 <= int(row["peak_frame"]) < info["frames"]
            or not 0 <= int(row["frame"]) < info["frames"]
            or (previous is not None and int(previous["frame"]) >= int(row["frame"]))
        ):
            raise ValueError("Expected chronological contacts for this clip")
        hand = near_hand if end == "near" else far_hand
        shots.append(suggest(row, previous, info, boxes, balls, hand))
        previous = row
    suggest_attempts(shots, info["width"])
    if net:
        suggest_net(video, shots, info, balls)
    out.mkdir(parents=True, exist_ok=True)
    table(out / "shots.csv", shots, fields + EXTRA + (NET_FIELDS if net else []))
    table(out / "sequences.csv", list(sequences(shots)), SEQUENCE_FIELDS)
    print(len(shots), "unverified suggestions in", out / "shots.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--net", action="store_true", help="Check for net movement at rally ends"
    )
    for field in ("players", "track", "contacts", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    for end in ("near", "far"):
        parser.add_argument(
            "--" + end + "-hand",
            choices=("right", "left"),
            help="Omit to abstain on stroke side",
        )
    run(**vars(parser.parse_args()))
