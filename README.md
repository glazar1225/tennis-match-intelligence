# Tennis Match Intelligence

Review singles tactics through the clips behind each count. Milestone 1 imports existing F³Set annotations. It does no video inference. See the [project brief](TENNIS_PROJECT.md) and [experiment log](PROGRESS.md).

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

## Local research data

For authorized research, place the [pinned F³Set tennis files](https://github.com/F3Set/F3Set/tree/04c6013d0aab13a3f92be58aed958becbcac392d/data/f3set-tennis) under ignored `data/f3/`. Keep private material there or outside the repo. Check Git status before committing. Only the original synthetic fixture belongs in version control.

```sh
for split in train val; do
  PYTHONPATH=src .venv/bin/python -m tennis_intelligence "data/f3/$split.json" --split "$split" --match 20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic
done
```

Omit `--match` to process a whole split. The split is supplied by the caller. Use train, val, test or synthetic. A filter matches the entire ID before the last two numeric suffixes. No match raises an error.

## Reading the tables

- Each clip retains its original video key, source ID, bounds, FPS, event count, names, handedness and raw set/game/point fields. Score codes are left uninterpreted. A fault or partial rally can occupy a clip. Point ID and winner stay blank.
- Each event inherits clip metadata and gets a player from that clip's near/far mapping. Names can swap ends. Sort by frame within each clip. Duplicate video keys or repeated contact frames within one clip fail validation to prevent double counting.
- The eight label positions are end, court zone, shot type, stroke side, technique, direction, approach and outcome. Direction encodes placement on serves. A dash, empty token or absent optional metadata becomes blank. Blank approach does not prove the player stayed back. Unknown tokens survive in their columns and in unknown_codes. The raw label stays intact. Explicit outcome takes precedence with label_outcome as fallback. Malformed label lengths, invalid FPS and out-of-range frames fail before export.
- Bounds use [start, end) because their difference matches num_frames throughout the snapshot. Approximate clip seconds use frame / FPS assuming frame zero starts the clip. No absolute video timestamps are inferred.
- The denominator requires an opening body serve in play, an in-play crosscourt backhand return by the opponent and a known forehand or backhand stroke by the server. All three require resolved players, consistent outcomes and no unknown codes. The third stroke can end in error. Later contacts do not change eligibility. One disposition per clip makes exclusions add up. Single serve winners are counted separately as unreturned. A lone in-play serve is incomplete. A serve error alone cannot distinguish first from second serve.
- The numerator counts eligible forehands. Read summary.txt for matching clips, counterexamples and exclusions. This conditional proportion describes observed sequences only. It cannot tell us whether changing serve placement would improve results.

## Optional video experiment

The [30-second computer vision baseline](experiments/README.md) runs locally in a separate environment. It exports candidate detections and a review video. Only verified shot labels belong in tactical summaries.
