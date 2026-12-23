"""Prepare an editable review and score confirmed singles events offline."""

import argparse
import csv
import json
from pathlib import Path

from .points import (
    EVENT_FIELDS,
    POINT_FIELDS,
    REVIEW_FIELDS,
    check_order,
    opponent,
    reconstruct,
)
from .scoring import PLAYERS

HINTS = (
    "suggested_type suggested_side attempt_hint linked_frame attempt_evidence "
    "outcome_hint winner_end_hint net_frame lift_px outcome_evidence "
    "serve_court_hint serve_transition position_attempt role_hint placement_type "
    "player_x_m player_y_m bounce_frame bounce_seconds landing_x_m landing_y_m "
    "line_margin_m landing_hint direction_hint depth_hint placement_reason "
    "receiver_x_m receiver_y_m serve_target_hint"
).split()
TEMPLATE = REVIEW_FIELDS + ["shot_type", "side", "seconds", "end"] + HINTS


def read_rows(path, required):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(required).issubset(fields):
            raise ValueError(
                f"Expected distinct columns including {', '.join(required)}"
            )
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("Wrong number of columns in a CSV row")
        return rows


def write_table(path, fields, rows, mode="w"):
    with path.open(mode, newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(shots, near_player):
    """Copy suggestions into a review queue. No inferred outcome is confirmed."""
    check_order(shots)
    mapping = {"near": near_player, "far": opponent(near_player)}
    for shot in shots:
        if shot["end"] not in mapping:
            raise ValueError("Expected a near or far camera end")
        yield dict(
            video=shot["video"],
            frame=shot["frame"],
            seconds=shot["seconds"],
            end=shot["end"],
            player=mapping[shot["end"]],
            event="serve" if shot["suggested_type"] == "serve" else "shot",
            outcome="",
            review_status="unverified",
            shot_type="",
            side="",
            **{k: shot.get(k, "") for k in HINTS},
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    template = cmds.add_parser(
        "prepare", help="Create review.csv from video suggestions"
    )
    template.add_argument("file", type=Path)
    template.add_argument("--near-player", required=True, choices=PLAYERS)
    template.add_argument("--out", type=Path, required=True)

    score = cmds.add_parser("score", help="Replay one reviewed continuous segment")
    score.add_argument("file", type=Path)
    score.add_argument(
        "--first-server", required=True, choices=PLAYERS, help="Match starter"
    )
    score.add_argument("--initial-attempt", type=int, choices=(1, 2), default=1)
    score.add_argument("--completed-sets", default="", help='For example "6-4 3-6"')
    score.add_argument("--games", default="0-0")
    score.add_argument("--points", default="0-0")
    score.add_argument("--best-of", type=int, choices=(1, 3, 5), default=3)
    score.add_argument("--no-ad", action="store_true")
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.out
    try:
        if args.command == "prepare":
            shots = read_rows(
                args.file,
                "video frame seconds end suggested_type suggested_side".split(),
            )
            rows = list(prepare(shots, args.near_player))
            out.mkdir(parents=True, exist_ok=True)
            # Never overwrite review work, even when rerunning the detector.
            write_table(out / "review.csv", TEMPLATE, rows, mode="x")
            print(f"{len(rows)} candidates in {out / 'review.csv'}")
            return

        if args.file.resolve() in {
            (out / name).resolve()
            for name in ("events.csv", "points.csv", "summary.json")
        }:
            raise ValueError("Keep the reviewed input separate from score outputs")
        rows = read_rows(args.file, REVIEW_FIELDS)
        options = {
            k: v for k, v in vars(args).items() if k not in ("file", "command", "out")
        }
        events, points, summary = reconstruct(rows, **options)
        summary["settings"] = options
        out.mkdir(parents=True, exist_ok=True)
        write_table(out / "events.csv", EVENT_FIELDS, events)
        write_table(out / "points.csv", POINT_FIELDS, points)
        text = json.dumps(summary, indent=2)
        (out / "summary.json").write_text(text + "\n", encoding="utf8")
        print(text)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
