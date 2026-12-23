# First video baseline

This is a local experiment for a constant-frame-rate 1080p clip shot from behind the baseline. Use only permitted recordings. Video, manual labels, detector weights and results stay in ignored directories. The Milestone 1 importer runs independently.

## Run from the repository root

The original run used Python 3.13.5 on Apple Silicon. For a fresh environment, install the optional dependencies and the pinned [OpenCV Zoo YOLOX-S model](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox). The model directory includes an Apache 2.0 license. The script checks the ONNX file against the upstream SHA-256 before loading it.

```sh
python3.13 -m venv .venv-vision
.venv-vision/bin/python -m pip install -r experiments/requirements.txt
mkdir -p models
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox/object_detection_yolox_2022nov.onnx -o models/yolox_s.onnx
```

Run the following with the local clip. Set a new output directory for each recording so the cached tables stay together. Keep the clip separate from the output directory.

```sh
clip=data/raw/X15ayz_uIu4_72_102.mp4
out=outputs/vision
.venv-vision/bin/python experiments/vision.py "$clip" --out "$out"
.venv-vision/bin/python experiments/vision.py "$clip" --out "$out" --far-crop
.venv-vision/bin/python experiments/ball.py "$clip" --out "$out"
.venv-vision/bin/python experiments/review.py "$clip" --out "$out"
.venv-vision/bin/python -m unittest discover -s experiments
```

1. YOLOX-S processes every sixth frame. Each image is fit into a 640-pixel square. The person and sports-ball scores multiply objectness by the class score. A 0.30 threshold and non-maximum suppression at 0.50 remove weak and duplicate boxes. Each CSV retains full-resolution pixel coordinates. Blank rows indicate sampled frames without detections.
2. A separate pass crops the upper 30% between 20% and 72% of frame width. The far player occupies more pixels at the model input. This crop depends on the camera. Green indicates the tallest near-side candidate, blue the far candidate closest to horizontal center. Neither tracks player identity through time.
3. OpenCV checks every frame for small moving yellow-green regions using hue, saturation and brightness. Yellow circles in review.mp4 show all candidates. They include shoes and unrelated objects. The pixel and speed thresholds assume this recording's resolution and frame rate.
4. A vertical motion reversal near a player suggests a possible hit. The heuristic requires short, approximately straight paths on both sides, then suppresses nearby peaks within 0.35 s. A bounce can also reverse vertical motion. The score in contacts.csv is measured in pixels per frame, not a probability. The overlay flashes "Hit?" at the next sampled frame. Use the CSV for exact candidate times. The silent review plays at about 10 fps.

## Evaluate the reviewed part only

Manual files in data/annotations stay separate from predictions. For a new clip, supply its own labels directory. Mark torso points on 480 × 270 copies of the sampled frames in players.csv with columns `frame,near_x,near_y,far_x,far_y`. Leave invisible torsos blank. Put one visually reviewed contact per row in contacts.csv with columns `frame,end` using zero-based native frames and near or far. Include every contact from the start to the requested cutoff, in seconds.

```sh
.venv-vision/bin/python experiments/score.py --out outputs/vision --labels data/annotations --seconds 15
```

Player coverage checks how often a box contains the marked torso point across all labeled frames. It does not penalize extra boxes. Contact metrics apply only to the reviewed prefix. Chronological one-to-one matching requires the same end and a time difference of at most 0.10 seconds. Inspect comparison.csv for all matches, misses and extras and metrics.json for totals. No point winners or shot classes are inferred.

## TrackNet comparison

Use a short constant-frame-rate clip. TrackNet estimates a ball center from three frames. The separate contact rule still looks for a reversal near a player. Holding the player boxes, scoring window, timing tolerance and hit rule fixed isolates the effect of changing ball detectors.

The network follows [Huang et al.](https://arxiv.org/abs/1907.03698) using the 18-layer [yastrebksv tennis checkpoint](https://github.com/yastrebksv/TrackNet/tree/730ea17a324321c553c480179caa8ff13e4cf553). The [mirror](https://huggingface.co/kjfk/tracknet-tennis-ball-mirror/tree/1cd650376c405fed6ae5103bad704310a6e52dda) and the original Drive weights had the same SHA-256 at setup. We did not find an explicit upstream license. Keep this local for research and check terms before sharing weights or deploying.

From the repository root, install the extra dependency and download the pinned file once. The tested setup used Python 3.13 on Apple Silicon.

```sh
.venv-vision/bin/python -m pip install -r experiments/requirements-tracknet.txt
mkdir -p models
curl -fL https://huggingface.co/kjfk/tracknet-tennis-ball-mirror/resolve/1cd650376c405fed6ae5103bad704310a6e52dda/tracknet_tennis.pt -o models/tracknet_tennis.pt
```

The reader checks SHA-256 before parsing, accepts the specific tensor metadata and reads raw array bytes. A mismatched file fails. The legacy format was rejected by the installed PyTorch weights-only loader. The experiment never enables unrestricted checkpoint loading.

### Reproduce the comparison

The YOLOX and color baseline must already exist for the same file. The first command below runs inference once. Use a fresh output directory for a new run. The second command can be repeated from the cached results alone with the video and labels.

```sh
clip=data/raw/X15ayz_uIu4_72_102.mp4
.venv-vision/bin/python experiments/tracknet.py "$clip" --out outputs/tracknet
.venv-vision/bin/python experiments/compare.py "$clip" --baseline outputs/vision --out outputs/tracknet --labels data/annotations --seconds 15
```

- The local runtime selects Apple MPS when available, otherwise CPU. No training is involved. Each input stacks the newest BGR frame and two earlier ones scaled to 640 × 360, divided by 255. Spacing defaults to the nearest source-frame interval to 1/30 s. At 59.94 fps the input for frame 100 uses frames 100, 98 and 96. Predictions advance one frame at a time.
- The network predicts one of 256 intensity classes per pixel. We keep connected regions of nonzero intensity with at least four pixels and at most 28 pixels on either side. The intensity-weighted center of the region with the largest summed intensity maps back to source coordinates. This is our decoding choice. Peak class is an intensity index, not a calibrated probability.
- track.csv includes every frame, even the initial warmup and any misses. candidates.csv contains just detections. No interpolated positions enter scoring. contacts.csv has tentative hits from the same rule used for color. comparison.mp4 shows synchronized frames, candidate rings and brief hit indicators. Reference indicators come from the separate labels and do not influence detection.
- For scored runs, ball.csv in the labels directory contains frame,x,y at native resolution with a single visible ball per sampled frame. One candidate within 15 source pixels can match per marked frame. All other candidates on that frame are extras. Unmarked frames are unscored. ball_comparison.csv shows distances to the nearest candidate. The two method-specific comparison tables use the original same-end ±0.10 s rule. metrics.json keeps these tasks separate.

### Next footage

For a new permitted recording, keep the file local under ignored data/raw with an anonymous ID. Inspect timing before trimming, especially for variable-rate phone video. Choose an unedited 30-second sample before looking at predictions. Include a serve, return and rally with both players visible if possible. Keep a different match untouched for later testing.

Set `clip` to the new clip and `out` to a fresh directory such as `outputs/pilot01/color` in the four baseline commands above. Then run the following without the previous labels.

```sh
.venv-vision/bin/python experiments/tracknet.py "$clip" --out outputs/pilot01/tracknet
.venv-vision/bin/python experiments/compare.py "$clip" --baseline "$out" --out outputs/pilot01/tracknet
```

Check the crop against the new camera and review false hits before tuning. For a scored run, annotate that clip independently in its own directory. Do not reuse the development clip's labels or assume the same pixel thresholds will work on another camera.

### Excluding a neighboring court

For fixed-camera footage, pass `--exclude` a polygon of normalized image coordinates. Each point is [x,y], with [0,0] at the upper left and [1,1] at the lower right. Divide pixel positions by width and height to get approximate coordinates. List vertices around the boundary in order. Leaving out the option preserves the full image.

For the UTR clip the adjacent court occupies a wedge at upper right. The near baseline extends farther right, so cutting a vertical strip would hide legitimate play. This example keeps the lower part of the frame at full width. It relies on this camera angle. Recheck the boundary at several times, including changes of ends or edits, and use separate masks for substantially different shots. A ball from our court passing in front of a masked area will disappear there.

```sh
clip=data/raw/X15ayz_uIu4_72_102.mp4
mask='[[0.73,0],[1,0],[1,0.56],[0.79,0.333],[0.73,0.2]]'
.venv-vision/bin/python experiments/tracknet.py "$clip" --out outputs/court --exclude "$mask"
.venv-vision/bin/python experiments/compare.py "$clip" --original outputs/tracknet --out outputs/court --labels data/annotations --seconds 15
```

TrackNet sees neutral gray inside the polygon in each of the three inputs. The decoder also ignores that part of its heatmap before ranking ball candidates. This gives a weaker in-court candidate a chance to win. The source file and original coordinates stay unchanged. The mask is saved in tracknet.json. Use a fresh output directory for a new inference run.

The comparison command reuses outputs/vision for player boxes and requires the original, unmasked TrackNet run on the same clip. It checks that the original hit predictions reproduce. The left panel is the full-frame run. Gray on the right shows the excluded area. mask_audit.json counts detections in that area, replacements elsewhere and frames with no replacement. A replacement can still be wrong. Check the labeled ball positions and contact metrics separately. For new footage, omit both label arguments until the new clip has its own annotations.

### Contact candidates from cached detections

Use the matching two-pass player folder and masked TrackNet folder from the same local clip. Use a fresh output directory. This runs offline and needs no contact labels.

```sh
.venv-vision/bin/python experiments/contact_lab.py data/raw/X15ayz_uIu4_08_38.mp4 \
  --players outputs/contact_check/players --track outputs/contact_check/ball \
  --out outputs/contact_check/unlabeled
```

Each row in `contacts.csv` is a proposed racket hit. Frame numbers are zero-based and times are clip-relative seconds. End is camera-relative and can change for a given player. Coordinates are image pixels. `observed=False` means the ball position was estimated across a short gap. The score ranks candidates locally and has different units by end. It is not a probability. All rows require review. No point IDs, shot classes or outcomes are inferred.

The travel rule checks for a near-player reversal and subsequent departure. For the smaller far player it looks for local image motion around the tracked ball, favors changes in direction and requires displacement of at least 1.25 player heights by the median position 0.4–0.75 seconds later. At most one hit survives within 0.45 seconds. This can miss fast exchanges, occluded balls and shots near a cut. Tuned on fixed-camera video around 60 fps.

For evaluation add `--reference path/to/contacts.csv --start 15 --seconds 15`. Label every visible impact with absolute clip frame and end in a two-column CSV headed `frame,end`. Only scoring uses this interval. The default export still spans the full clip. The comparison files call the original detector baseline, the first motion variant selected, and the exported detector travel. Use `--sweep` only for development on a labeled prefix starting at zero. That mode truncates the clip before feature extraction and export.

### Recovering hits across tracking gaps

Run `impact.py` with a local fixed-camera clip, both passes of the player detector, and its matching single-ball TrackNet run. Use a fresh output directory. It reads existing coordinates and decodes the original clip once. The previous detectors still work independently.

```sh
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_120_150.mp4 \
  --players outputs/impact_test/players --track outputs/impact_test/ball \
  --out outputs/impact/unlabeled
```

To evaluate a **fully reviewed** clip, add `--reference data/annotations/impact/test.csv --compare` to the example. Use the matching labels for each clip. Use `--review` to render a local side-by-side `comparison.mp4` showing the old travel rule and the new detector. The rings in both panels show the same raw TrackNet measurements. They can disappear during a real hit. The text above each panel indicates a predicted contact and the footer shows the visual reference when supplied. Scoring reads labels only after prediction. Keep the source video, predictions, reference labels and any coach corrections separate.

#### How the detector decides

1. For each candidate frame, take up to 0.15 seconds of observed ball centers on each side, leaving the candidate frame out. Fit a short incoming line and a separate outgoing line for each image coordinate. Use the median of pairwise slopes to flag outliers, then least squares on inliers to project both paths to the proposed time of contact. A single misplaced point has less influence this way. The two lines can have different velocities. Interpolating straight through a hit would erase the change we want to measure.
2. Average the two projected locations and check their separation and distance to a recent player box. Normalize by the box height so a ten-pixel error counts more for a distant player. Inspect the grayscale change between consecutive frames in small and large patches around the estimated ball position. This measures motion, which can also come from a moving player, camera shake or an edit.
3. For the near player, look for downward then upward image motion plus evidence of a swing. A bounce alone often has the same reversal. For the far player, the ball can reverse in depth with little vertical reversal in the image. Check motion near the player and ball displacement over a longer interval. Allow a restricted one-sided estimate for a missing toss or an interrupted track. A clipped near player can also qualify at the lower edge with two flight paths.
4. Rank nearby candidates, keeping the strongest within 0.50 seconds across ends and 1.08 seconds at the same end. This reduces multiple detections of one stroke and can suppress rapid volleys. These thresholds are empirical for a raised baseline view at about 60 fps. The method uses future observations up to 1.25 seconds later and is intended for offline review.
5. The median signed timing error on the first four development clips was zero frames for 26 near hits and +1 for 26 far hits. At 59–61 fps the default subtracts that one frame from far-side peaks. This is a calibration for this setup. Use `--no-lag-correction` to keep the raw times. A labeled comparison reports both sets of scores when the correction is active.

Three situations need special care. A slow reversal in the bottom part of a near-player box is likely a dribble, though this filter can miss a soft, low shot. A far lob can leave the image before the travel check. It can qualify with strong upward acceleration and motion near the player. If the short fit loses an overhead toss, retry over 0.25 seconds and require a slow toss above the head plus fast outgoing flight. In this case the reported location comes from the incoming path and the evidence column reads `extended_toss`.

#### Reading the results

- `contacts.csv` lists the zero-based frame, clip-relative seconds and camera end. The **estimated** image coordinates and motion refer to `peak_frame`, the evidence peak before timing calibration. The `before` and `after` columns count supporting observations. Check rows marked `incoming_only`, `outgoing_only` or `player_box=False` first. The ranking score is local to a stroke and is not a probability. All rows start as unverified.
- `isolated=True` means there was no opposite-end candidate within 2.5 seconds before or after the proposed contact. Between-point taps, unreturned serves, long lobs and neighboring misses can all lead to this flag. It never removes a prediction from scoring or export.
- `impact.json` records runtime for the new detector given cached inputs, plus precision, recall, F1, timing error and end-specific counts when labels are supplied. The timing error only includes matched hits. `impact_matches.csv` and, with comparison, `travel_matches.csv` show individual matches, misses and extras.
- Use `frame,end` labels in the exact file's frame numbering. Score each visible racket strike once at the correct end within ±0.10 seconds. A late call can yield both a miss and an extra. Record ambiguous taps and fully off-camera exchanges separately. Neither a camera end nor an inferred contact determines the player name, point, outcome or shot class.

For a new match, check the camera mask, the vertical split at 27% of image height and player box selections before interpreting metrics. Different cameras, cropping, frame rates or lighting may need new settings. Reusing clips to change thresholds makes them development data. A different recording session is needed to estimate cross-match performance.

#### Artificial tracking gaps

On labeled **development** recordings, deliberately remove observations in memory at each reference frame and its immediate neighbors. The detector still sees the original pixels. This isolates dependence on the tracked coordinates and does not simulate a fully obscured racket. Labels determine where the gaps occur, so this is a sensitivity check. Keep it separate from blind evaluation.

```sh
.venv-vision/bin/python experiments/impact_stress.py data/raw/X15ayz_uIu4_72_102.mp4 \
  --players outputs/vision --track outputs/court \
  --reference data/annotations/impact/dev.csv --radius 1
```

The JSON on standard output includes the number of removed observations, how many hits were affected, and scores before and after the artificial gaps. This test uses uncorrected peak times for both conditions. The script leaves local detector outputs untouched.

## Review serves, shots and possible net errors

Run after `impact.py` using the same clip, player boxes and TrackNet cache. This example uses the locally permitted 215–245 s excerpt. Use a fresh directory for the review. All generated files stay under ignored `outputs/`.

```sh
.venv-vision/bin/python experiments/strokes.py data/raw/X15ayz_uIu4_215_245.mp4 \
  --players outputs/impact_last/players --track outputs/impact_last/ball \
  --contacts outputs/impact/last_v3/contacts.csv --near-hand right --far-hand right \
  --net --out outputs/strokes_net/last_v3
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.match prepare \
  outputs/strokes_net/last_v3/shots.csv --near-player A --out outputs/review_net/last_v3
.venv/bin/python experiments/evidence.py outputs/review_net/*/review.csv \
  --videos data/raw --out outputs/review_net/index.html
```

Open [the local index](../outputs/review_net/index.html) in a browser with MP4 support. Each video links to a time range in the original file. Keep the relative paths intact. The index highlights only possible serve pairs and net errors. Review the full CSV and footage for missed or unflagged events. The time listed on a card refers to its final contact or second serve.

- `shots.csv` preserves impact evidence and adds proposed shot type, side and rationale. A high strike from deep in the court after a pause with ball toss support suggests a serve. A far toss may be truncated. The fallback looks for a short high toss or cropped outgoing contact and rapid departure. Overheads can look similar. The heuristics assume the development camera geometry.
- Estimate reach relative to player box height, reverse the horizontal sign for the far end, then apply the hitter's handedness. Omit either hand flag to leave those sides unknown. The sample assumes two right-handers. A deep reply suggests a groundstroke. A quick reply close to the net suggests a volley. Review a bounce to distinguish them. A separate copy of the contacts file can supply `bounce_before` as `yes`, `no` or `unknown` for rally shots.
- A repeat serve can indicate a second attempt. Two adjacent serve suggestions must have the same end, player centers within 5% of frame width and a separation over 2.5 s and at most 15 s. Three linked serves are ambiguous. A let, edited gap, missed reply or change of ends can produce a false pair. An unpaired serve remains `unknown`.
- `sequences.csv` begins a candidate sequence at a serve. It keeps a proposed pair together and stops at the next new serve, a gap over 2.5 s, a repeated end or the clip boundary. It counts observed contacts including both serve proposals. A segment can be a partial point. An opening rally already in progress has no observed serve and remains only in `shots.csv`.
- With `--net`, check the last contact of an alternating sequence for local upward movement of the dark lower net cord near a tracked ball. The cord must settle back and other strips must remain stable. Suppress a call if the ball clearly continues through the image toward the opposite court. A possible rally error suggests the opposite end as winner. A serve hitting the net needs a landing and let check. The detector can miss net hits outside the center half of the picture or when the cord is hard to see. A partial track, camera motion, a cut or a ball clipping the tape can fool it. It does no line calling.
- `prepare` creates an editable `review.csv` and refuses to replace an existing one. The initial near player is a convenience for a fixed-end segment. Correct the IDs across end changes. Keep `suggested_*` and `*_hint` separate from the reviewed columns. The scorekeeper ignores all suggestion columns. A verified fault, including a missed serve swing, consumes one attempt.

Use the [review vocabulary and scoring options](../README.md#review-a-real-sequence) on one continuous segment with its actual starting score. The following command assumes a new match with A serving. On the untouched review it will correctly score zero points. Never carry an assumed score through the cuts in these highlights.

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.match score \
  outputs/review_net/last_v3/review.csv --first-server A --out outputs/scored
```

## Court geometry and first landings

Run after `strokes.py`. This example reuses one of the existing sets of cached detections. Use one output folder per clip. Keep the results private and preserve the original predictions. A separate review file protects edits from later detector runs.

```sh
clip=data/raw/X15ayz_uIu4_72_102.mp4
.venv-vision/bin/python experiments/strokes.py "$clip" \
  --players outputs/vision --track outputs/court --contacts outputs/impact/dev_v3/contacts.csv \
  --near-hand right --far-hand right --net --out outputs/placement_input/dev_v3
.venv-vision/bin/python experiments/placement.py "$clip" \
  --players outputs/vision --track outputs/court --shots outputs/placement_input/dev_v3/shots.csv \
  --out outputs/placement/dev_v3
.venv/bin/python experiments/explorer.py outputs/placement/*_v3 --videos data/raw --out outputs/placement
```

Open [the local explorer](../outputs/placement/index.html) in a browser with MP4 support. Select a dot or row to inspect the frozen frame, estimated court lines and possible bounce. **Play shot** starts before contact. Use the map selector to switch between landings and hitter positions. Density shows counts in one-metre squares. All charts use the filtered subset. The download contains every shot, including unresolved shots. The viewer runs offline and references the original videos by relative path. Keep that directory structure.

For a new run, create a review once. The existing command refuses to replace an existing review.

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.match prepare \
  outputs/placement/dev_v3/shots.csv --near-player A --out outputs/placement/dev_v3/review
```

Use the [review instructions](../README.md#review-a-real-sequence) to correct the contact list. A separate `serve_signals.csv` can seed a [score reconciliation experiment](../README.md#reconsider-an-inconsistent-score). Copy it before editing. Rerunning placement replaces the generated template, `shots.csv`, `courts.json` and `summary.json`. No visual suggestion can change a reviewed score.

### How to read the estimates

1. **Court.** Find long lines in an end view, group by slope and location, then test combinations of two sidelines and two baselines. A homography maps a flat court to the image. Select the map that aligns the nine painted line segments with bright stripes and refine it using local stripe centers. Reject weak fits. Refit each contact and candidate landing independently to handle edits. `court_support` and `bounce_support` measure stripe agreement, with higher values better. The camera can still shift during a dissolve. `courts.json` stores the matrices or null for failed fits. For a fixed camera, `--corners '[[675,170],[1200,180],[1830,902],[20,866]]'` illustrates manual calibration using the four **outer doubles** corners, far left, far right, near right, near left. Replace the example pixels with actual marks.
2. **Coordinates.** The origin is the center of the net. Positive x points right on screen and positive y toward the near baseline. Standard dimensions follow [ITF Rules of Tennis, Rule 1](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf). Map the player's estimated feet and the predicted bounce. A homography cannot recover the ground location of an airborne ball. A foot estimate can be wrong if the player jumps, is cropped or has a loose bounding box.
3. **Serve attempts.** Use the server's feet 0.10–0.43 s before the strike, rejecting boxes far from their position at contact. Reverse left and right for the far end. A different half at the next serve by the same end suggests a new point. The same half within 2.5–20 seconds can suggest a repeat if there is no intervening contact, or just one possible return of a serve estimated out. Three linked serves are ambiguous. `position_attempt` is the geometry-based candidate and `attempt_hint` preserves the earlier pixel-based guess. Verify player identity, lets, editing gaps and no-ad deciding points. A change of half cannot identify the winner.
4. **Bounces.** Search from 0.24 seconds after contact until the next shot or 2.4 seconds. Fit robust paths to raw ball measurements on either side of each time. Look for a sudden reduction in downward image velocity, consistent horizontal motion and close agreement of the two extrapolated positions. An approaching ball can continue moving down the image after a bounce. Pick the strongest time in the earliest credible cluster. Skip apparent net impacts. The first bounce can be missing or confused with a swing. `bounce_error_px` is the disagreement between paths. It does not measure error relative to a human label.
5. **In/out suggestions.** For serves check the diagonal service box. For other strikes use the opposing singles half. Propagate a pixel perturbation through the inverse homography and add 0.16 m as an empirical line buffer. Near a line or after a long tracking gap, show `review`. Missing or implausible evidence stays `unknown`. The buffer is a heuristic. These estimates are unsuitable for officiating.
6. **Shot labels.** `placement_type` combines the initial shot suggestion with the previous trajectory. A clear track with no detected bounce and an advanced hitter can suggest a volley. A missed bounce can mimic one. For compact strokes, a consistent offset relative to body width across at least four boxes can help when the height-based reach is ambiguous. Supply handedness only when known.
7. **Placement.** Service-box thirds give T, middle and wide. For an estimated in serve, `serve_target_hint` can separately flag `body_proxy` if a straight line from the hitter's stance through the bounce passes within 0.65 m of the receiver's initial lateral position at their depth. Spin and the true contact point are unknown. Rally direction uses the hitter's stance and the bounce side. Landings within 1 m of the center are middle. Otherwise, an origin within 0.75 m of center or a missing stance makes direction uncertain. A short shot lands before the service line, a deep shot in the final 2 m to the baseline or beyond. Check `landing_hint` separately for out balls.

On a new camera, review the overlay before interpreting any placement labels. Keep unknowns in the denominator when measuring coverage. Evaluate line calls independently of bounce timing and exclude edits when assessing score continuity.
