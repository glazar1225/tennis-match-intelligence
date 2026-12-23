"""Deterministic singles scoring from completed points in stable A-B order."""

import re

PLAYERS = ("A", "B")
POINTS = ("0", "15", "30", "40", "AD")


def _pair(score: str) -> tuple[int, int]:
    if not isinstance(score, str) or not re.fullmatch(r"[0-9]+-[0-9]+", score):
        raise ValueError(f"Expected a numeric score like 3-2, got {score!r}")
    a, b = score.split("-")
    return int(a), int(b)


def _finished_set(games):
    low, high = sorted(games)
    return (high == 6 and low <= 4) or (high == 7 and low in (5, 6))


def _live_points(score, tiebreak, no_ad):
    if tiebreak:
        a, b = _pair(score)
        if max(a, b) >= 7 and abs(a - b) >= 2:
            raise ValueError("Tie-break is already complete")
        return [a, b]
    if not isinstance(score, str):
        raise ValueError("Use a displayed point score like 30-15")
    parts = score.upper().split("-")
    if len(parts) != 2 or any(part not in POINTS for part in parts):
        raise ValueError(f"Invalid point score {score!r}")
    if "AD" in parts and (no_ad or sorted(parts) != ["40", "AD"]):
        raise ValueError("Advantage requires deuce and standard scoring")
    return [POINTS.index(part) for part in parts]


class Score:
    """Award one point at a time, independently of camera ends and shot labels.

    first_server is the match starter. To resume, provide completed set scores
    in chronological order, current games, and displayed points, all A first.
    At 6-6 the points field switches to numeric tie-break points.
    """

    def __init__(
        self,
        first_server="A",
        no_ad=False,
        best_of=3,
        *,
        completed_sets=(),
        games="0-0",
        points="0-0",
    ):
        if first_server not in PLAYERS:
            raise ValueError("First server must be A or B")
        if type(best_of) is not int or best_of not in (1, 3, 5):
            raise ValueError("Use best_of 1, 3 or 5")
        if not isinstance(no_ad, bool):
            raise ValueError("no_ad must be a boolean")
        self.first_server = first_server
        self.no_ad = no_ad
        self._needed = best_of // 2 + 1
        self._sets = [0, 0]
        self._completed = []
        if isinstance(completed_sets, str):
            completed_sets = completed_sets.split()
        for score in completed_sets:
            result = _pair(score)
            if not _finished_set(result):
                raise ValueError(f"Invalid completed set {score!r}")
            self._record_set(result)
            if self.winner:
                raise ValueError("Cannot resume a completed match")
        self._games = list(_pair(games))
        if max(self._games) > 6 or _finished_set(self._games):
            raise ValueError("Expected an unfinished set")
        self._points = _live_points(points, self.tiebreak, no_ad)

    def _record_set(self, games):
        a, b = games
        self._completed.append((a, b))
        self._sets[0 if a > b else 1] += 1

    @property
    def winner(self) -> str | None:
        if self._needed in self._sets:
            return PLAYERS[self._sets.index(self._needed)]
        return None

    @property
    def tiebreak(self) -> bool:
        return self._games == [6, 6]

    @property
    def server(self) -> str | None:
        if self.winner:
            return None
        games = sum(map(sum, self._completed)) + sum(self._games)
        # During a tie-break the first server serves once, then two each.
        # Once complete it counts as one game for next set's service order.
        switches = (sum(self._points) + 1) // 2 if self.tiebreak else 0
        return PLAYERS[(PLAYERS.index(self.first_server) + games + switches) % 2]

    @property
    def service_court(self) -> str | None:
        """The expected half for both attempts. A deuce reset removes two points."""
        if self.winner:
            return None
        if self.no_ad and not self.tiebreak and self._points == [3, 3]:
            return "receiver_choice"
        return ("deuce", "ad")[sum(self._points) % 2]

    def award(self, player: str) -> None:
        """Apply one resolved point. Faults and lets are handled upstream."""
        if self.winner:
            raise ValueError("Match already complete")
        if player not in PLAYERS:
            raise ValueError("Point winner must be A or B")
        i = PLAYERS.index(player)
        self._points[i] += 1
        target = 7 if self.tiebreak else 4
        margin = 1 if self.no_ad and not self.tiebreak else 2
        if (
            self._points[i] >= target
            and self._points[i] - self._points[1 - i] >= margin
        ):
            self._points = [0, 0]
            self._games[i] += 1
            if _finished_set(self._games):
                self._record_set(self._games)
                self._games = [0, 0]
        elif not self.tiebreak and self._points == [4, 4]:
            self._points = [3, 3]  # Back to deuce.

    def snapshot(self) -> dict[str, str]:
        """Display a score suitable for a CSV row, always ordered A then B."""
        a, b = self._points
        return {
            "points": f"{a}-{b}" if self.tiebreak else f"{POINTS[a]}-{POINTS[b]}",
            "games": f"{self._games[0]}-{self._games[1]}",
            "sets": f"{self._sets[0]}-{self._sets[1]}",
            "server": self.server or "",
            "winner": self.winner or "",
            "tiebreak": "yes" if self.tiebreak else "no",
            "completed_sets": " ".join(f"{x}-{y}" for x, y in self._completed),
        }
