"""Replay confirmed observations from one continuous singles recording."""

from dataclasses import dataclass

from .scoring import PLAYERS, Score

ERRORS = {"out", "net", "error", "forced-err", "unforced-err"}
SCORE_FIELDS = ("points", "games", "sets", "completed_sets")
REVIEW_FIELDS = "video frame player event outcome review_status".split()
EVENT_FIELDS = (
    REVIEW_FIELDS
    + "seconds end shot_type side point_id server service_court serve_number role "
    "status point_winner reason".split()
)
POINT_FIELDS = (
    "video point_id start_frame end_frame server service_court serve_number "
    "status point_winner reason".split()
    + [f"{k}_{when}" for when in ("before", "after") for k in SCORE_FIELDS]
    + ["match_winner"]
)


def opponent(player):
    if player not in PLAYERS:
        raise ValueError("Expected player A or B")
    return "B" if player == "A" else "A"


@dataclass
class Point:
    """A fault changes the attempt. Only a terminal result changes the score."""

    server: str
    attempt: int
    next_hitter: str | None = None
    role: str = "serve"

    def observe(self, event, player, outcome, shot_type):
        """Return the point winner and reason, or no winner while play continues."""
        if event == "replay" and not outcome:
            self.attempt, self.next_hitter, self.role = 1, None, "serve"
            return None, "point_let"
        if event == "award" and self.next_hitter and not outcome and player in PLAYERS:
            return player, "reviewed_winner"
        if event == "serve" and self.role == "serve":
            if player != self.server:
                raise ValueError(f"Expected server {self.server}")
            if shot_type not in ("", "serve", "unknown"):
                raise ValueError("Conflicting serve type")
            if outcome == "let":
                return None, "service_let"
            if outcome == "fault":
                if self.attempt == 2:
                    return opponent(player), "double_fault"
                self.attempt = 2
                return None, "first_fault"
            if outcome in ("ace", "winner"):
                return player, outcome
            if outcome == "in":
                self.next_hitter, self.role = opponent(player), "return"
                return None, "in_play"
            raise ValueError("Expected serve outcome in, ace, winner, let or fault")
        if event == "shot" and self.next_hitter:
            if player != self.next_hitter:
                raise ValueError(f"Expected {self.role} by {self.next_hitter}")
            if shot_type not in ("", "unknown", "groundstroke", "volley", "overhead"):
                raise ValueError("Invalid rally shot type")
            if self.role == "return" and shot_type == "volley":
                if outcome != "volleyed_serve":
                    raise ValueError(
                        "A volleyed serve loses the point. Check the bounce"
                    )
            if outcome == "volleyed_serve":
                if self.role != "return" or shot_type == "groundstroke":
                    raise ValueError(
                        "Only a return before the bounce can volley a serve"
                    )
                return self.server, outcome
            if outcome == "winner":
                return player, outcome
            if outcome in ERRORS:
                return opponent(player), outcome
            if outcome == "in":
                self.next_hitter, self.role = opponent(player), "stroke"
                return None, "in_play"
            raise ValueError("Expected in, winner, volleyed_serve or a rally error")
        raise ValueError(f"Expected {self.role}, got {event!r}")


def check_order(rows):
    """Reject mixed video files and duplicate or out-of-order frames."""
    last = -1
    for row in rows:
        if not row["video"] or row["video"] != rows[0]["video"]:
            raise ValueError("Use a single continuous video per review")
        frame = int(row["frame"])
        if frame <= last:
            raise ValueError(
                f"Expected unique increasing nonnegative frames at {frame}"
            )
        last = frame


def service_stats(events):
    """Count only completed reviewed points and discard void attempts after a replay."""
    totals = {
        player: dict(
            first_in=0,
            first_attempts=0,
            second_in=0,
            second_attempts=0,
            double_faults=0,
            aces=0,
        )
        for player in PLAYERS
    }
    serves = []
    for event in events:
        if event.get("status") != "confirmed":
            continue
        if event["event"] == "replay":
            serves = []
        if event["event"] == "serve" and event["outcome"] != "let":
            serves.append(event)
        if event.get("point_winner"):
            for shot in serves:
                record = totals[shot["server"]]
                key = "first" if shot["serve_number"] == 1 else "second"
                record[key + "_attempts"] += 1
                record[key + "_in"] += int(shot["outcome"] != "fault")
                record["double_faults"] += int(shot["reason"] == "double_fault")
                record["aces"] += int(shot["outcome"] == "ace")
            serves = []
    for record in totals.values():
        n = record["first_attempts"]
        record["first_serve_pct"] = (
            round(100 * record["first_in"] / n, 1) if n else None
        )
    return totals


def reconstruct(rows, *, first_server, initial_attempt=1, **options):
    """Build an audit trail and point table. Stop at the first unresolved event."""
    if type(initial_attempt) is not int or initial_attempt not in (1, 2):
        raise ValueError("Initial serve attempt must be 1 or 2")
    check_order(rows)
    score = Score(first_server, **options)
    events, points = [], []
    active = None
    blocked_at = None
    for raw in rows:
        row = {
            k: raw.get(k, "")
            for k in REVIEW_FIELDS + ["seconds", "end", "side", "shot_type"]
        }
        events.append(row)
        event, outcome, frame = row["event"], row["outcome"], row["frame"]
        if blocked_at is not None:
            row["status"] = "blocked"
            continue
        if row["review_status"] not in ("confirmed", "unverified", ""):
            raise ValueError(f"Frame {frame} has an invalid review_status")
        if (
            row["review_status"] != "confirmed"
            or event == "gap"
            or (event in ("serve", "shot") and outcome in ("", "unknown"))
        ):
            blocked_at = int(frame)
            row["status"] = "needs_review"
            if active:
                points[-1]["reason"] = "needs_review"
            continue
        if event == "ignore" and not outcome:
            row["status"] = "ignored"
            continue
        if score.winner:
            raise ValueError(f"Frame {frame} follows a completed match")
        if row["side"] not in ("", "unknown", "forehand", "backhand"):
            raise ValueError(f"Frame {frame} has an invalid shot side")
        if active is None:
            if event != "serve":
                raise ValueError(f"Frame {frame} requires a serve to start a point")
            active = Point(score.server, 1 if points else initial_attempt)
            before = score.snapshot()
            point = dict(
                video=row["video"],
                point_id=len(points) + 1,
                start_frame=frame,
                server=score.server,
                service_court=score.service_court,
                status="incomplete",
                point_winner="",
                end_frame="",
                **{f"{k}_before": before[k] for k in SCORE_FIELDS},
            )
            points.append(point)

        # Capture the attempt *before* a first fault or a whole-point replay.
        row.update(
            point_id=point["point_id"],
            server=active.server,
            serve_number=active.attempt,
            service_court=point["service_court"],
            role=active.role if event in ("serve", "shot") else event,
        )
        try:
            winner, reason = active.observe(
                event, row["player"], outcome, row["shot_type"]
            )
        except ValueError as error:
            raise ValueError(f"Frame {frame} — {error}") from error
        row.update(point_winner=winner or "", reason=reason, status="confirmed")
        point["serve_number"] = row["serve_number"]
        if winner:
            score.award(winner)
            after = score.snapshot()
            point.update(
                status="complete",
                point_winner=winner,
                reason=reason,
                end_frame=frame,
                match_winner=score.winner or "",
                **{f"{k}_after": after[k] for k in SCORE_FIELDS},
            )
            active = None
        else:
            point["reason"] = (
                f"awaiting_serve_{active.attempt}"
                if active.role == "serve"
                else "awaiting_result"
            )

    if blocked_at is not None:
        action = "review"
    elif score.winner:
        action = "match_complete"
    elif active:
        action = points[-1]["reason"]
    else:
        action = f"awaiting_serve_{1 if points else initial_attempt}"
    summary = dict(
        completed_points=sum(p["status"] == "complete" for p in points),
        service_stats=service_stats(events),
        first_unresolved_frame=blocked_at,
        score=score.snapshot(),
        next_action=action,
    )
    return events, points, summary
