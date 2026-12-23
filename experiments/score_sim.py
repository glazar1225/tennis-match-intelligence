"""Synthetic stress test of score reconciliation with noisy, independent observations."""

import argparse
import json
from random import Random

from tennis_intelligence.points import opponent
from tennis_intelligence.reconcile import rank
from tennis_intelligence.scoring import Score

OUTCOMES = ("A", "B", "fault", "let")


def observe(score, rng):
    server, half = score.server, score.service_court
    return dict(
        server=server if rng.random() < 0.99 else opponent(server),
        server_confidence=0.99,
        court=half if rng.random() < 0.95 else ("ad" if half == "deuce" else "deuce"),
        court_confidence=0.95,
    )


def apply(score, attempt, result):
    if result == "let":
        return attempt
    if result == "fault":
        if attempt == 1:
            return 2
        result = opponent(score.server)
    score.award(result)
    return 1


def simulate(games, seed):
    rng = Random(seed)
    if games <= 0:
        raise ValueError("Use a positive game count")
    counts = {
        k: dict(attempts=0, outcomes=0, final_scores=0) for k in ("local", "sequence")
    }
    total = 0
    for _ in range(games):
        active = Score()
        attempt = 1
        records = []
        truth = []
        while active.server == "A":
            row = observe(active, rng)
            if rng.random() < 0.03:
                result = "let"
            elif rng.random() < (0.30 if attempt == 1 else 0.08):
                result = "fault"
            else:
                result = "A" if rng.random() < 0.55 else "B"
            signal = (
                result
                if rng.random() < 0.82
                else rng.choice([k for k in OUTCOMES if k != result])
            )
            row.update({"p_" + k: 0.82 if k == signal else 0.06 for k in OUTCOMES})
            records.append(dict(row, frame=len(truth)))
            truth.append((attempt, result))
            attempt = apply(active, attempt, result)
        records.append(dict(observe(active, rng), frame=len(truth), event="observe"))
        steps, _ = rank(records, first_server="A")
        total += len(truth)
        for method, field in (("local", "local_choice"), ("sequence", "suggestion")):
            score = Score()
            attempt = 1
            for step, (actual_attempt, result) in zip(steps, truth):
                counts[method]["attempts"] += int(attempt == actual_attempt)
                counts[method]["outcomes"] += int(step[field] == result)
                attempt = apply(score, attempt, step[field])
            counts[method]["final_scores"] += int(
                score.snapshot() == active.snapshot() and attempt == 1
            )
    return dict(synthetic=True, seed=seed, games=games, serves=total, correct=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    print(json.dumps(simulate(**vars(parser.parse_args())), indent=2))
