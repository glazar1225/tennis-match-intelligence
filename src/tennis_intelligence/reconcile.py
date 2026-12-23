"""Rank alternative score histories for a continuous run of observed serves."""

import argparse
import csv
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from .match import read_rows, write_table
from .points import opponent
from .scoring import PLAYERS, Score

RESULTS = ("A", "B", "fault", "let", "replay")
FIELDS = (
    "frame observed_server observed_court server service_court attempt local_choice "
    "suggestion alternate changed reason point_winner before_games before_points "
    "after_games after_points completed_sets review_status"
).split()


@dataclass
class PathScore:
    score: Score
    attempt: int
    weight: float
    steps: list
    choice: str = ""  # No-ad receiver's selection persists through a service let/fault.


def choices(row):
    """Per-attempt likelihoods, independent of the next observed server and court."""
    lock = row.get("confirmed", "")
    if lock:
        if lock not in RESULTS:
            raise ValueError("Invalid confirmed result")
        return {lock: 1.0}
    if row.get("event") == "observe":
        if any(row.get("p_" + result) for result in RESULTS):
            raise ValueError("A final observation cannot have outcomes")
        return {"": 1.0}
    weights = {result: float(row.get("p_" + result) or 0) for result in RESULTS}
    if any(
        not math.isfinite(v) or not 0 <= v <= 1 for v in weights.values()
    ) or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6):
        raise ValueError("Supply nonnegative outcome probabilities summing to one")
    return {k: v for k, v in weights.items() if v}


def evidence(row, key, actual, allowed):
    """Optional exact constraints or noisy binary observations."""
    value = row.get(key, "")
    reliability = float(row.get(key + "_confidence") or 1)
    if not 0.5 <= reliability <= 1 or (value and value not in allowed):
        raise ValueError(f"Invalid {key} or confidence")
    if not value or actual == "receiver_choice":
        return 1
    return reliability if value == actual else 1 - reliability


def advance(path, result, row, local, weight):
    score = deepcopy(path.score)
    before = score.snapshot()
    server = score.server
    attempt = path.attempt
    choice = path.choice
    if score.service_court == "receiver_choice" and not choice:
        choice = (
            row.get("court", "") if float(row.get("court_confidence") or 1) == 1 else ""
        )
    half = choice or score.service_court
    winner = result if result in PLAYERS else ""
    reason = "point" if winner else result
    if result == "fault":
        if attempt == 1:
            attempt = 2
        else:
            winner = opponent(server)
            reason = "double_fault"
    elif result == "replay":
        attempt = 1
    if winner:
        score.award(winner)
        attempt, choice = 1, ""
    after = score.snapshot()
    step = dict(
        frame=row["frame"],
        observed_server=row.get("server", ""),
        observed_court=row.get("court", ""),
        server=server,
        service_court=half,
        attempt=path.attempt,
        local_choice=local,
        suggestion=result,
        changed=result != local,
        reason=reason or "next_serve",
        point_winner=winner,
        before_games=before["games"],
        before_points=before["points"],
        after_games=after["games"],
        after_points=after["points"],
        completed_sets=after["completed_sets"],
        review_status="confirmed" if row.get("confirmed") else "unverified",
    )
    key = (after["completed_sets"], after["games"], after["points"], attempt, choice)
    return key, PathScore(score, attempt, weight, path.steps + [step], choice)


def rank(rows, *, first_server, initial_attempt=1, **options):
    """Two-best Viterbi paths. Only histories with the same future can be merged."""
    if not rows or type(initial_attempt) is not int or initial_attempt not in (1, 2):
        raise ValueError("Need a continuous sequence and an initial attempt of 1 or 2")
    if len({r.get("video") for r in rows}) != 1:
        raise ValueError("Use a continuous segment from one recording")
    paths = [PathScore(Score(first_server, **options), initial_attempt, 0, [])]
    last = -1
    for i, row in enumerate(rows):
        frame = int(row["frame"])
        if frame <= last:
            raise ValueError("Frames must be strictly increasing and nonnegative")
        last = frame
        if row.get("event", "serve") not in ("serve", "observe"):
            raise ValueError(
                "Split at gaps. Supply one continuous run of serve attempts"
            )
        if row.get("event") == "observe" and (
            i != len(rows) - 1 or row.get("confirmed")
        ):
            raise ValueError("Only a final anchor can be observe")
        results = choices(row)
        local = max(results, key=results.get)
        groups = {}
        for path in paths:
            if path.score.winner:
                continue
            snapshot = path.score.snapshot()
            if any(
                row.get(key) and row[key] != snapshot[key]
                for key in ("points", "games", "completed_sets")
            ):
                continue
            if row.get("attempt") and str(path.attempt) != str(row["attempt"]):
                continue
            prob = evidence(row, "server", path.score.server, PLAYERS)
            prob *= evidence(
                row, "court", path.choice or path.score.service_court, ("deuce", "ad")
            )
            if not prob:
                continue
            for result, p in results.items():
                key, candidate = advance(
                    path, result, row, local, path.weight + math.log(prob) + math.log(p)
                )
                group = groups.setdefault(key, [])
                group.append(candidate)
                group.sort(key=lambda item: -item.weight)
                del group[2:]
        paths = [p for group in groups.values() for p in group]
        if not paths:
            raise ValueError(
                f"No legal history at frame {frame}. Check gaps, anchors and confirmed results"
            )
    paths.sort(key=lambda p: -p.weight)
    best = paths[0]
    gap = best.weight - paths[1].weight if len(paths) > 1 else None
    for i, step in enumerate(best.steps):
        step["alternate"] = paths[1].steps[i]["suggestion"] if gap is not None else ""
    summary = dict(
        suggested_score=best.score.snapshot(),
        next_attempt=None if best.score.winner else best.attempt,
        changed_frames=[step["frame"] for step in best.steps if step["changed"]],
        tied_best=gap is not None and gap < 1e-9,
        log_weight_gap=gap,
        review_required=True,
    )
    return best.steps, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-server", choices=PLAYERS, required=True)
    parser.add_argument("--initial-attempt", type=int, choices=(1, 2), default=1)
    parser.add_argument("--games", default="0-0")
    parser.add_argument("--points", default="0-0")
    parser.add_argument("--completed-sets", default="")
    parser.add_argument("--best-of", type=int, choices=(1, 3, 5), default=3)
    parser.add_argument("--no-ad", action="store_true")
    args = parser.parse_args(argv)
    try:
        out = args.out
        if args.file.resolve() in {
            (out / name).resolve() for name in ("suggestions.csv", "ranking.json")
        }:
            raise ValueError("Keep original evidence separate")
        rows = read_rows(args.file, ["frame"])
        events, summary = rank(
            rows, **{k: v for k, v in vars(args).items() if k not in ("file", "out")}
        )
        out.mkdir(parents=True, exist_ok=True)
        write_table(out / "suggestions.csv", FIELDS, events)
        body = json.dumps(summary, indent=2)
        (out / "ranking.json").write_text(body + "\n")
        print(body)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
