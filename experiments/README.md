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
