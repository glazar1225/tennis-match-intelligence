# Tennis Match Intelligence

Review singles tactics through the clips behind each count. The original importer reads F³Set annotations. A separate singles scorekeeper uses confirmed events. [Video experiments](experiments/README.md) produce suggestions for review. See the [project brief](TENNIS_PROJECT.md) and [experiment log](PROGRESS.md).

## Offline quick start

Use Python 3.10+ from the repository root on macOS or Linux. No packages need downloading. Create an isolated interpreter once with `python3 -m venv .venv`.

Run the **synthetic** demo with one command.

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence tests/fixtures/synthetic.json --split synthetic
```

Run the tests with

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

The demo writes [shots](outputs/synthetic/shots.csv), [clips](outputs/synthetic/clips.csv) and a [summary](outputs/synthetic/summary.txt). Expect six clips, twelve contacts and one forehand in two eligible sequences. Each run replaces these three files in its destination. Use a different `--out` directory to keep another analysis.

## Score a synthetic game

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.match score tests/fixtures/points.csv --first-server A --out outputs/rules_demo
```

Open [points.csv](outputs/rules_demo/points.csv) to see the winner, reason and score before and after each point. [events.csv](outputs/rules_demo/events.csv) shows every attempt, return and rally shot. [summary.json](outputs/rules_demo/summary.json) holds the last known score, settings and first row needing review. In the demo, A wins the first point on a second serve after a let. A double fault makes it 15–15. A wins the next three points and leads 1–0 in games. B serves next. The sixth point stays incomplete.

The summary also counts first and second serves in, attempts, double faults and aces by player. A made 3/5 first serves (60%). Only completed reviewed points count. Lets, voided plays and unseen first serves are excluded. An empty denominator gives `null`.

The point tracker and the scoreboard answer different questions. The tracker decides whose turn it is and what ends a point. Only a resolved point calls `Score.award` once. A first fault keeps the same server, half and point ID. A second fault awards the receiver the point. A service let repeats that attempt. A whole-point let restarts on first serve. See [ITF Rules of Tennis 2026, rules 5–6 and 16–24](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf).

### Review a real sequence

Use one continuous segment with a known starting score. Follow the [video instructions](experiments/README.md#review-serves-shots-and-possible-net-errors) to prepare a review CSV, or copy the synthetic schema. Keep the model output intact. A and B identify people throughout. Near and far describe camera ends. Correct the player mapping whenever they change ends. Insert missed events and keep frame numbers unique, nonnegative and increasing. A cut in a highlight video may hide an entire point.

Set `review_status` to `confirmed` after checking each row. Leave `shot_type` and `side` blank when uncertain. The optional types are `serve`, `groundstroke`, `volley`, `overhead` or `unknown`. The side is `forehand`, `backhand` or `unknown`. A forehand volley has both a type and a side.

| event | player | outcome | Effect |
|---|---|---|---|
| `serve` | Server | `in`, `fault`, `let`, `ace`, `winner` | Starts a point or repeats a serve. A confirmed ace or service winner ends the point. |
| `shot` | Hitter | `in`, `winner`, `out`, `net`, `error`, `forced-err`, `unforced-err` | The first reply is the return. A winner credits the hitter. An error credits the opponent. |
| `shot` | Receiver | `volleyed_serve` | Returning a serve before the bounce loses the point. Verify this explicitly. |
| `replay` | Blank | Blank | Whole-point let during an open point. |
| `award` | Known winner | Blank | A reviewed result after a legal serve when the final contact is missing. Use a new frame. |
| `ignore` | Optional | Blank | Discard a false detection or abandoned toss. A swing and miss on serve is a fault. |
| `gap` | Blank | Blank | Stop before a cut or missing passage. |

An unverified event, unknown outcome or gap pauses scoring. Later events are marked blocked. Correct the input and rerun. Wrong servers, repeated hitters and illegal transitions raise a frame-specific error. Split the review at an unresolved cut and restart only with a known score. A missing return alone cannot distinguish an ace, a fault and a missed detection.

Scores use A–B order throughout. `--first-server` is the original match server. Defaults are best of three, advantage games and a seven-point tiebreak at 6–6 in every set, won by two. Use `--no-ad` for a deciding point at deuce and `--best-of 1` or `5` for other match lengths. Short sets and ten-point match tiebreaks are unsupported. A resumed match can use `--completed-sets "6-4 3-6" --games 2-1 --points 30-15`. Use numeric tiebreak points at 6–6. Use `--initial-attempt 2` only when a first fault before the recording is known.

## Reconsider an inconsistent score

Try a second **synthetic** example with conflicting observations.

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.reconcile tests/fixtures/score_signals.csv --first-server A --out outputs/reconcile_demo
PYTHONPATH=src .venv/bin/python experiments/score_sim.py --games 100 --seed 17
```

Read [the proposed history](outputs/reconcile_demo/suggestions.csv). The first local guess says A won. Observing the same server on the same half makes a first fault the best available explanation in this example. The last local guesses would give A a game. Seeing A serve again at frame 4000 contradicts that score. Changing the fourth point (frame 2100, a 54/46 call) explains the evidence and gives deuce. It cannot identify the ball that was out from player movement alone.

The Viterbi algorithm keeps the two best ways to reach each score and serve attempt. Future events have the same legal consequences for histories in the same state. We can drop lower-ranked histories there and still recover the best path and its closest competitor. We add log weights to avoid multiplying many small numbers. `ranking.json` reports a tie, the gap between the best two log weights and the changed frames. A small gap means a competing history fits nearly as well. The gap is not a probability of correctness. The reviewed scoreboard is untouched.

Use a short continuous sequence of serve attempts, with the same starting-score options as `match score`. An omitted attempt or cut can invalidate the whole sequence. Start a new input after a gap.

- Supply one row per serve, ordered by frame. Use outcome weights `p_A` and `p_B` for point winners, `p_fault` for a fault on this attempt, `p_let` for a service let, and optionally `p_replay` for a whole-point let. They sum to one. A second fault automatically awards the receiver the point. A reviewed `confirmed` result of `A`, `B`, `fault`, `let` or `replay` overrides the weights.
- Blank `server` and `court` are unknown. A given A/B server and deuce/ad court are exact constraints by default. Supply `server_confidence` or `court_confidence` between 0.5 and 1 for noisy cues. Optional `attempt`, `points`, `games` and `completed_sets` constrain the score immediately before the serve. A final `event=observe` row can provide evidence about the next server or score without awarding another point. Incompatible constraints raise an error.
- `placement.py` writes a starter `serve_signals.csv`. Work on a separate copy. The `*_hint` fields are unverified and ignored by reconciliation. On real video, add reviewed outcomes or calibrated weights first. Avoid counting the same evidence twice, for example using the next serve position to set a fault probability and also as an independent court observation.

## Local research data

For authorized research, place the [pinned F³Set tennis files](https://github.com/F3Set/F3Set/tree/04c6013d0aab13a3f92be58aed958becbcac392d/data/f3set-tennis) under ignored `data/f3/`. Keep private material there or outside the repo. Check Git status before committing. Only original synthetic fixtures belong in version control.

```sh
for split in train val; do
  PYTHONPATH=src .venv/bin/python -m tennis_intelligence "data/f3/$split.json" --split "$split" --match 20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic
done
```

Omit `--match` to process a whole split. The split is supplied by the caller. Use train, val, test or synthetic. A filter matches the entire ID before the last two numeric suffixes. No match raises an error.

### Experiment with annotated point endings

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.annotated data/f3/val.json --split val --match 20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic --out outputs/annotated
```

This separate experiment writes `annotated.csv` and `summary.json`. It infers winners from consistent terminal labels in alternating serve/return/stroke sequences. An isolated service error stays unresolved. Possible first/second pairs must be adjacent, non-overlapping, in the same video and split, within a nominal 10 seconds, and match on score, players, ends, server and service court. Overlapping and ambiguous chains are excluded. Two linked errors suggest only a `conditional_winner`. A simple same-game increase in one raw point counter with a change of service court can corroborate a result. Conflicts withdraw the hint. This limited consistency check cannot establish that the source omitted no points. These outputs never update the reviewed score.

## Reading the original importer tables

- Each clip retains its original video key, source ID, bounds, FPS, event count, names, handedness and raw set/game/point fields. Score codes are left uninterpreted. A fault or partial rally can occupy a clip. Point ID and winner stay blank.
- Each event inherits clip metadata and gets a player from that clip's near/far mapping. Names can swap ends. Sort by frame within each clip. Duplicate video keys or repeated contact frames within one clip fail validation to prevent double counting.
- The eight label positions are end, court zone, shot type, stroke side, technique, direction, approach and outcome. Direction encodes placement on serves. A dash, empty token or absent optional metadata becomes blank. Blank approach does not prove the player stayed back. Unknown tokens survive in their columns and in unknown_codes. The raw label stays intact. Explicit outcome takes precedence with label_outcome as fallback. Malformed label lengths, invalid FPS and out-of-range frames fail before export.
- Bounds use [start, end) because their difference matches num_frames throughout the snapshot. Approximate clip seconds use frame / FPS assuming frame zero starts the clip. No absolute video timestamps are inferred.
- The denominator requires an opening body serve in play, an in-play crosscourt backhand return by the opponent and a known forehand or backhand stroke by the server. All three require resolved players, consistent outcomes and no unknown codes. The third stroke can end in error. Later contacts do not change eligibility. One disposition per clip makes exclusions add up. Single serve winners are counted separately as unreturned. A lone in-play serve is incomplete. A serve error alone cannot distinguish first from second serve.
- The numerator counts eligible forehands. Read summary.txt for matching clips, counterexamples and exclusions. This conditional proportion describes observed sequences only. It cannot tell us whether changing serve placement would improve results.

## Optional video experiment

The [30-second computer vision baseline](experiments/README.md) runs locally in a separate environment. It exports candidate detections and a review video. Only verified shot labels belong in tactical summaries.

The [court and bounce experiment](experiments/README.md#court-geometry-and-first-landings) adds approximate player and landing coordinates, service half, possible first/second links, direction, depth and a review flag. Open the [local shot explorer](outputs/placement/index.html) or [combined candidate CSV](outputs/placement/placements.csv) after running it. The maps show estimated locations in the camera's orientation. Use the recording filter to avoid mixing players across end changes.
