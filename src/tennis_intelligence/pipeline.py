"""Normalize F³Set annotations without reconstructing points."""
import csv
import math
import re
from collections import Counter
from pathlib import Path

FIELDS = "end zone shot_type side technique direction approach label_outcome".split()
CODES = [
    {"near": "near", "far": "far"},
    {x: x for x in ("ad", "deuce", "middle")},
    {x: x for x in ("serve", "return", "stroke")},
    {"fh": "forehand", "bh": "backhand"},
    {"gs": "groundstroke", "drop": "drop shot", "slice": "slice",
     "lob": "lob", "volley": "volley", "smash": "smash"},
    {"B": "body", "T": "T", "W": "wide", "CC": "crosscourt",
     "DM": "down the middle", "DL": "down the line", "IO": "inside out", "II": "inside in"},
    {"approach": "approach"},
    {x: x for x in ("in", "winner", "forced-err", "unforced-err", "fault")},
]
META = [f"{end}_{key}" for end in ("near", "far")
        for key in ("name", "hand", "set", "game", "point")]
CLIP = "split video source_video start_frame end_frame num_frames fps event_count point_id point_winner".split() + META
SHOT = CLIP + "frame clip_seconds label outcome player unknown_codes".split() + FIELDS


def clean(value):
    return None if value in ("", "-", None) else value


def decode(label):
    if not isinstance(label, str) or not label.strip():
        raise ValueError("expected a nonempty label")
    parts = label.split("_")
    if len(parts) != len(FIELDS):
        raise ValueError(f"expected eight label fields in {label!r}")
    result = {}
    unknown = []
    for field, mapping, raw in zip(FIELDS, CODES, parts):
        code = clean(raw)
        if code and code not in mapping:
            unknown.append(f"{field}={code}")
        result[field] = mapping.get(code, code)
    return dict(result, unknown_codes="|".join(unknown))


def classify(rows):
    """Give each clip exactly one disposition for the body-serve question."""
    if not rows or rows[0]["shot_type"] != "serve":
        return "missing opening serve"
    serve = rows[0]
    if serve["outcome"] in ("fault", "forced-err", "unforced-err"):
        return "serve error"
    if serve["outcome"] == "winner" and len(rows) == 1:
        return "unreturned serve"
    if len(rows) < 3:
        return "incomplete sequence"
    _, ret, third = rows[:3]
    if any(r["unknown_codes"] or not r["outcome"] or
           r["outcome"] != r["label_outcome"] for r in rows[:3]):
        return "unknown or conflicting labels"
    if serve["outcome"] != "in" or ret["outcome"] != "in":
        return "invalid continuation"
    if serve["direction"] not in ("body", "wide", "T"):
        return "missing or invalid placement"
    if serve["direction"] != "body":
        return "other serve placement"
    if ret["shot_type"] != "return" or third["shot_type"] != "stroke":
        return "unexpected shot order"
    if not all(r["player"] for r in rows[:3]) or serve["player"] == ret["player"] or third["player"] != serve["player"]:
        return "unverified players"
    if not ret["side"] or not third["side"] or ret["direction"] not in (
        "crosscourt", "down the middle", "down the line", "inside out", "inside in"
    ):
        return "missing or invalid stroke attributes"
    if (ret["side"], ret["direction"]) != ("backhand", "crosscourt"):
        return "other return"
    return third["side"]


def normalize(data, split, match=None):
    if not isinstance(data, list):
        raise ValueError("expected a JSON list")
    clips, shots, results = [], [], []
    seen = set()
    for index, raw in enumerate(data):
        video = raw.get("video") if isinstance(raw, dict) else None
        bounds = re.fullmatch(r"(.+)_(\d+)_(\d+)", video or "") if isinstance(video, str) else None
        if not bounds:
            raise ValueError(f"invalid video at clip {index}")
        source, start, stop = bounds.groups()
        if match and source != match:
            continue
        start, stop = int(start), int(stop)
        if video in seen:
            raise ValueError(f"duplicate clip {video}")
        seen.add(video)
        fps, events = raw.get("fps"), raw.get("events")
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"invalid fps in {video}")
        if stop <= start or raw.get("num_frames", stop-start) != stop-start or not isinstance(events, list):
            raise ValueError(f"invalid bounds or events in {video}")
        clip = dict(split=split, video=video, source_video=source, start_frame=start,
                    end_frame=stop, num_frames=stop-start, fps=fps, event_count=len(events))
        clip.update({key: clean(raw.get(key)) for key in META})
        frames = {}
        for event in events:
            frame = event.get("frame") if isinstance(event, dict) else None
            if type(frame) is not int or not 0 <= frame < stop-start or frame in frames:
                raise ValueError(f"invalid or duplicate frame {frame} in {video}")
            label = event.get("label")
            decoded = decode(label)
            player = clip.get(f"{decoded['end']}_name")
            outcome = clean(event.get("outcome")) or decoded["label_outcome"]
            frames[frame] = dict(clip, **decoded, frame=frame, label=label, player=player,
                                 clip_seconds=frame/fps, outcome=outcome)
        rows = [frames[i] for i in sorted(frames)]
        clips.append(clip)
        shots.extend(rows)
        results.append((video, classify(rows)))
    if match and not clips:
        raise ValueError(f"no clips for {match}")
    return clips, shots, results


def report(clips, shots, results, split):
    counts = Counter(reason for _, reason in results)
    yes = counts.pop("forehand", 0)
    total = yes + counts.pop("backhand", 0)
    lines = [f"{split.upper()} | {len(clips)} clips | {len(shots)} events",
             f"Events with unknown codes: {sum(bool(s['unknown_codes']) for s in shots)}",
             "Body serve + crosscourt backhand return: server forehand?",
             f"{yes}/{total} eligible sequences" if total else "0/0 eligible sequences (undefined)",
             f"Excluded: {len(clips)-total}"]
    lines.extend(f"  {reason}: {count}" for reason, count in sorted(counts.items()))
    lines.append("Clip evidence (including exclusions)")
    lines.extend(f"{video}  {reason}" for video, reason in results)
    return "\n".join(lines)


def export(directory, clips, shots, summary):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in [("clips", CLIP, clips), ("shots", SHOT, shots)]:
        with (directory / f"{name}.csv").open("w", newline="", encoding="utf8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (directory / "summary.txt").write_text(summary + "\n", encoding="utf8")
