"""Score a manually reviewed prefix and sparse torso markers separately."""

import argparse
import csv
import json
from pathlib import Path

from review import load_people, players, read_csv


def match_contacts(reference, predicted, fps, tolerance=0.10):
    """Consume each same-end contact at most once, in chronological order."""
    pairs = []
    for end in ("near", "far"):
        targets = sorted(f for f, e in reference if e == end)
        guesses = sorted(f for f, e in predicted if e == end)
        i = j = 0
        while i < len(targets) and j < len(guesses):
            delta = (guesses[j] - targets[i]) / fps
            if abs(delta) <= tolerance:
                pairs.append((targets[i], guesses[j], end))
                i += 1
                j += 1
            elif delta < 0:
                j += 1
            else:
                i += 1
    return sorted(pairs)


def coverage(markers, people, zoom, info):
    """Markers were placed on 480 x 270 copies of the unannotated frames."""
    result = {}
    for end in ("near", "far"):
        total = full = chosen = 0
        for row in markers:
            if not row[end + "_x"]:
                continue
            i = int(row["frame"])
            if i % info["step"] or not 0 <= i < info["frames"]:
                raise ValueError(f"Missing sampled frame {i}")
            width, height = info["width"], info["height"]
            x = float(row[end + "_x"]) * width / 480
            y = float(row[end + "_y"]) * height / 270
            box = players(people[i], zoom[i], width, height)[end]
            total += 1
            full += any(
                left <= x <= right and top <= y <= bottom
                for left, top, right, bottom in people[i]
            )
            chosen += (
                box is not None and box[0] <= x <= box[2] and box[1] <= y <= box[3]
            )
        result[end] = dict(markers=total, any_full_frame_box=full, selected_box=chosen)
    return result


def contact_metrics(ref, pred, fps, seconds, *, start=0.0):
    """Report one fixed scoring window. Downstream observation cannot add matches."""
    ref = [(f, end) for f, end in ref if start <= f / fps < start + seconds]
    pred = [(f, end) for f, end in pred if start <= f / fps < start + seconds]
    if not ref:
        raise ValueError("No reference contacts in the reviewed window")
    matches = match_contacts(ref, pred, fps)
    tp = len(matches)
    errors = [abs(i - j) / fps for i, j, _ in matches]
    result = dict(
        reviewed_seconds=seconds,
        tolerance_seconds=0.10,
        matched=tp,
        extra=len(pred) - tp,
        missed=len(ref) - tp,
        precision=tp / len(pred) if pred else None,
        recall=tp / len(ref),
        f1=2 * tp / (len(pred) + len(ref)),
        mean_abs_seconds=sum(errors) / tp if tp else None,
    )
    details = [(i, j, end, "match") for i, j, end in matches]
    remaining = pred.copy()
    unmatched = ref.copy()
    for i, j, end in matches:
        remaining.remove((j, end))
        unmatched.remove((i, end))
    details.extend((i, "", end, "miss") for i, end in unmatched)
    details.extend(("", j, end, "extra") for j, end in remaining)
    return result, details


def write_comparison(path, details):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reference_frame", "prediction_frame", "end", "result"])
        writer.writerows(details)


def contact_list(path):
    rows = read_csv(path)
    if any(r["end"] not in ("near", "far") for r in rows):
        raise ValueError(f"Unknown player end in {path}")
    return [(int(r["frame"]), r["end"]) for r in rows]


def score(out, labels, seconds):
    info = json.loads((out / "run.json").read_text())
    fps = info["fps"]
    if not 0 < seconds <= info["duration"]:
        raise ValueError("Review window is outside clip duration")

    ref = contact_list(labels / "contacts.csv")
    pred = contact_list(out / "contacts.csv")
    result, details = contact_metrics(ref, pred, fps, seconds)
    write_comparison(out / "comparison.csv", details)
    result["player_coverage"] = coverage(
        read_csv(labels / "players.csv"),
        load_people(out / "detections.csv"),
        load_people(out / "far/detections.csv"),
        info,
    )
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/vision"))
    parser.add_argument("--labels", type=Path, default=Path("data/annotations"))
    parser.add_argument("--seconds", type=float, required=True)
    score(**vars(parser.parse_args()))
