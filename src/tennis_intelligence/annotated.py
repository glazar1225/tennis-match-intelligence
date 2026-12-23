"""Infer winners from F³Set outcomes. Keep tentative serve links out of the score."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .pipeline import META, normalize

ERRORS = {"forced-err", "unforced-err"}
SCORE = [f"{end}_{k}" for end in ("near", "far") for k in ("set", "game", "point")]
FIELDS = (
    "split source_video video start_frame end_frame fps event_count".split()
    + META
    + "server serve_zone terminal_frame terminal_player outcome evidence point_winner "
    "serve_number linked_video gap_frames link_evidence conditional_winner review_status "
    "score_check next_video".split()
)


def assess(clip, shots):
    """Return a reason and winner, with no guesses from missing contacts."""
    if not shots or shots[0]["shot_type"] != "serve":
        return "missing_opening_serve", None
    names = (clip["near_name"], clip["far_name"])
    if (
        not all(isinstance(n, str) and n.strip() for n in names)
        or len({n.strip().casefold() for n in names}) < 2
    ):
        return "unknown_identity", None
    for i, shot in enumerate(shots):
        if (
            shot["unknown_codes"]
            or shot["end"] not in ("near", "far")
            or not shot["outcome"]
            or shot["label_outcome"] != shot["outcome"]
        ):
            return "uncertain_annotation", None
        expected = "serve" if i == 0 else "return" if i == 1 else "stroke"
        if (
            shot["shot_type"] != expected
            or (i and shot["player"] == shots[i - 1]["player"])
            or (i < len(shots) - 1 and shot["outcome"] != "in")
        ):
            return "invalid_sequence", None

    last = shots[-1]
    outcome = last["outcome"]
    if outcome == "winner":
        return "winner", last["player"]
    if len(shots) == 1 and outcome in ERRORS | {"fault"}:
        return "serve_error", None
    if outcome in ERRORS:
        return outcome, next(n for n in names if n != last["player"])
    return "no_terminal_result", None


def check_score(left, right):
    """Check an existing winner hint against a simple within-game counter change."""
    candidate = left["point_winner"] or left["conditional_winner"]
    if not candidate or not right["server"]:
        return None
    same = (
        "source_video split fps near_name far_name server "
        "near_set far_set near_game far_game"
    ).split()
    if (
        any(left[k] != right[k] for k in same)
        or {left["serve_zone"], right["serve_zone"]} != {"ad", "deuce"}
        or any(type(r[k]) is not int or r[k] < 0 for r in (left, right) for k in SCORE)
        or (left["near_game"], left["far_game"]) == (6, 6)
    ):
        return None
    # Avoid assuming a convention for advantage and tie-break codes.
    counters = ("near_point", "far_point")
    if any(row[k] > 3 for row in (left, right) for k in counters):
        return None
    changes = tuple(right[k] - left[k] for k in counters)
    if changes not in ((1, 0), (0, 1)):
        return None
    advanced = left["near_name"] if changes == (1, 0) else left["far_name"]
    return "consistent" if advanced == candidate else "conflict"


def possible_pair(left, right, max_gap_seconds):
    """Use the nominal gap between source clip boundaries, never a point clock."""
    if left["evidence"] != "serve_error" or right["evidence"] not in ERRORS | {
        "winner",
        "serve_error",
    }:
        return False
    if left["serve_zone"] not in ("deuce", "ad"):
        return False
    if not all(
        type(row[k]) is int and row[k] >= 0 for row in (left, right) for k in SCORE
    ):
        return False
    fields = SCORE + [
        "split",
        "source_video",
        "fps",
        "near_name",
        "far_name",
        "server",
        "serve_zone",
    ]
    gap = right["start_frame"] - left["end_frame"]
    return (
        all(left[k] == right[k] for k in fields)
        and 0 <= gap <= left["fps"] * max_gap_seconds
    )


def infer(data, split, match=None, max_gap_seconds=10.0):
    """Keep one row per clip. Pairing is a review suggestion within one split."""
    if not math.isfinite(max_gap_seconds) or max_gap_seconds < 0:
        raise ValueError("Use a finite, nonnegative maximum gap")
    clips, shots, _ = normalize(data, split, match)
    if any(clip.get("split", split) != split for clip in data):
        raise ValueError("All clips must come from the specified split")
    grouped = defaultdict(list)
    for shot in shots:
        grouped[shot["video"]].append(shot)

    rows = []
    for clip in sorted(clips, key=lambda c: (c["source_video"], c["start_frame"])):
        events = grouped[clip["video"]]
        evidence, winner = assess(clip, events)
        serve = events[0] if events and events[0]["shot_type"] == "serve" else {}
        last = events[-1] if events else {}
        rows.append(
            dict(
                clip,
                server=serve.get("player"),
                serve_zone=serve.get("zone"),
                terminal_frame=last.get("frame"),
                terminal_player=last.get("player"),
                outcome=last.get("outcome"),
                evidence=evidence,
                point_winner=winner,
                serve_number="unknown",
                linked_video=None,
                gap_frames=None,
                link_evidence=None,
                conditional_winner=None,
                review_status="inferred" if winner else "unresolved",
            )
        )

    # Abstain if clips overlap or a serve belongs to two possible pairs.
    pairs = set()
    overlaps = set()
    latest_end = 0
    for i, row in enumerate(rows):
        if not i or rows[latest_end]["source_video"] != row["source_video"]:
            latest_end = i
            continue
        if rows[latest_end]["end_frame"] > row["start_frame"]:
            overlaps.update((latest_end, i))
        if rows[latest_end]["end_frame"] < row["end_frame"]:
            latest_end = i
        if possible_pair(rows[i - 1], row, max_gap_seconds):
            pairs.add(i - 1)
    for i in pairs:
        if i in overlaps or i + 1 in overlaps or i - 1 in pairs or i + 1 in pairs:
            continue
        first, second = rows[i : i + 2]
        for attempt, row, other in [(1, first, second), (2, second, first)]:
            row.update(
                serve_number=str(attempt),
                linked_video=other["video"],
                gap_frames=second["start_frame"] - first["end_frame"],
                link_evidence="serve error followed by same score, server, ends and court side",
                review_status="tentative_pair",
            )
        if second["evidence"] == "serve_error":
            second["conditional_winner"] = next(
                n
                for n in (second["near_name"], second["far_name"])
                if n != second["server"]
            )
    for i, (left, right) in enumerate(zip(rows, rows[1:])):
        if i not in overlaps and i + 1 not in overlaps:
            check = check_score(left, right)
            if check:
                left.update(score_check=check, next_video=right["video"])
            if check == "conflict":
                # Keep the source references for review, withdraw inferred results.
                if left["serve_number"] == "2":
                    rows[i - 1].update(
                        serve_number="unknown", review_status="score_conflict"
                    )
                left.update(
                    serve_number="unknown",
                    point_winner=None,
                    conditional_winner=None,
                    review_status="score_conflict",
                )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--split", required=True, choices=["train", "val", "test", "synthetic"]
    )
    parser.add_argument("--match")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-gap-seconds",
        type=float,
        default=10,
        help="Heuristic maximum clip gap for a tentative link (default 10)",
    )
    args = parser.parse_args(argv)
    try:
        rows = infer(
            json.loads(args.file.read_text(encoding="utf8")),
            args.split,
            args.match,
            args.max_gap_seconds,
        )
        winners = Counter(r["point_winner"] for r in rows if r["point_winner"])
        summary = dict(
            split=args.split,
            match=args.match,
            clips=len(rows),
            inferred_winners=sum(winners.values()),
            winners_by_player=dict(winners),
            unresolved_winners=len(rows) - sum(winners.values()),
            tentative_pairs=sum(r["serve_number"] == "2" for r in rows),
            possible_double_faults=sum(bool(r["conditional_winner"]) for r in rows),
            score_conflicts=sum(r.get("score_check") == "conflict" for r in rows),
            winner_score_checks=dict(
                Counter(
                    r["score_check"]
                    for r in rows
                    if r["point_winner"] and r.get("score_check")
                )
            ),
            conditional_score_checks=dict(
                Counter(
                    r["score_check"]
                    for r in rows
                    if r["conditional_winner"] and r.get("score_check")
                )
            ),
            max_gap_seconds=args.max_gap_seconds,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "annotated.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        text = json.dumps(summary, indent=2, ensure_ascii=False)
        (args.out / "summary.json").write_text(text + "\n", encoding="utf8")
        print(text)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
