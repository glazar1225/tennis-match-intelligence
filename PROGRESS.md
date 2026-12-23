# Project handoff · 2026-12-22

## Feasibility and research review

A five-week part-time target is credible for coach-reviewed tags, retrieval and descriptive reports. Fully automatic amateur contact detection remains the largest uncertainty. Broadcast labels give contacts and categories, no continuous ball trajectory. Measure manual review time early and preserve a manual tagging path. Separate match/session splits before training because the Wimbledon example spans train and validation.

Inspected public repositories and dependency information. No external code or checkpoints executed. Keep future model environments separate and verify checkpoint provenance and loading safety before trying them.

- [F³Set main](https://github.com/F3Set/F3Set/tree/04c6013d0aab13a3f92be58aed958becbcac392d) documents Ubuntu 22.04 and a large environment with OS packages. [Weights](https://github.com/F3Set/F3Set/blob/04c6013d0aab13a3f92be58aed958becbcac392d/f3set-model/README.md) link to Drive. Availability of individual checkpoints unverified. No root license found. Restrict this check to local research and clarify reuse before distribution or commercial work.
- [Match Charting Project master](https://github.com/JeffSackmann/tennis_MatchChartingProject/tree/4d704ceefc1348940b5daaab15d8c424ee21d984) supplies tactical data under CC BY-NC-SA 4.0. Credit Tennis Abstract and contributors, observe noncommercial and share-alike terms. The [independent chart](https://www.tennisabstract.com/charting/20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic.html) requires manual alignment.
- [TennisProject main](https://github.com/yastrebksv/TennisProject/tree/b7552e955253c008c7612298cb40694682a74ef9) combines TrackNet, court detection and CatBoost bounce prediction. Legacy torch 1.5 and NumPy 1.19 pins and no apparent root license make direct integration risky.
- [Tennis Vision main](https://github.com/philippdubach/tennis-vision/tree/a501953194f5207534273c7b2b59c0b642df7a05) uses Python 3.11–3.12, OpenCV and cached tracking outputs. Its MIT license covers its own code. Check upstream patches and model terms separately. Borrow the idea of caching detections for repeatable downstream experiments.

## Milestone 1 files and decisions

Preserved existing Git repository and brief. Extended .gitignore, updated README.md and added pyproject.toml, src/tennis_intelligence/{__init__,__main__,pipeline}.py, tests/fixtures/synthetic.json, tests/test_pipeline.py and PROGRESS.md. Standard library only. Local .venv uses Python 3.14.2. Source annotations, outputs and environment are ignored. No publishing or footage transfer.

## Commands and observed results

Ran `python3 -m venv .venv`, then the following from the repository root.

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
PYTHONPATH=src .venv/bin/python -m tennis_intelligence tests/fixtures/synthetic.json --split synthetic
for split in train val; do
  PYTHONPATH=src .venv/bin/python -m tennis_intelligence "data/f3/$split.json" --split "$split" --match 20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic
done
```

Seven tests passed. Synthetic demo produced 6 clips and 12 events. Forehand 1/2 (practice_100_200), backhand counterexample practice_400_500. Four exclusions, one each for serve error, unreturned serve, unknown code and incomplete sequence.

Downloaded train.json, val.json, test.json and videos.csv from the pinned F³Set revision into data/f3. Network access required sandbox escalation. Full schema check via normalize found zero unknown codes and the following counts.

| Split | Clips | Events | Wimbledon clips | Wimbledon events | Wimbledon forehands / eligible |
|---|---:|---:|---:|---:|---:|
| train | 7436 | 27118 | 99 | 384 | 0/6 |
| val | 1883 | 6994 | 21 | 74 | 0/1 |
| test | 2265 | 8717 | 0 | 0 | undefined |

Test filter returned the expected no-match error. No model evaluation. Total 11,584 clips and 42,829 events, 17 fewer than the brief's paper figure. Cause unresolved. Of 114 distinct annotated source IDs, three lack exact matches among 151 videos.csv IDs. Avoid automatic fuzzy joins.

Wimbledon totals match the prior 120 clips and 458 events. Of 113 exclusions, 50 were other placements, 30 serve errors, 12 unreturned serves, 12 incomplete sequences and 9 other returns. Seven eligible sequences are too few for a tactical recommendation. Validation _8925_9152 at 25 FPS matches videos.csv ID TUikJi0Qhhw. Frames 18, 41, 73, 103 give 0.72, 1.64, 2.92, 4.12 clip seconds. Federer body serve, Djokovic crosscourt backhand return, Federer crosscourt backhand, Djokovic unforced backhand error.

## Limitations and next experiment

No permitted video in the workspace and ffprobe absent. No visual timing check or inference yet. Obtain a local 30-second fixed-camera singles clip under data/ with explicit analysis permission, anonymous player/end mapping and original timing information. Confirm separate permissions for training or public display. Inspect duration, dimensions, frame rate and variable timing with a video probe. Hand-mark racket contacts frame by frame, then compare a baseline using one-to-one matches within a predeclared ±0.10 seconds. Record misses, false positives, timing errors and runtime. Separately verify the four Wimbledon contacts against an authorized matching source before deriving absolute links. Keep human corrections separate from predictions.

## 2026-12-22 · First local video experiment

Gil confirmed permission to use a local copy of [Luke Maxwell's UTR 9 vs UTR 8 highlights](https://www.youtube.com/watch?v=X15ayz_uIu4&t=72s). Used 01:12–01:42 for a private development check only. No upload, redistribution or training. This is edited junior tournament footage. A crossfade at about 15 s, a visible adjacent court and a player moving out of frame complicate scoring.

Changed .gitignore and README.md. Added experiments/{README.md,requirements.txt,vision.py,ball.py,review.py,score.py,test_vision.py}. Python 3.13.5 in .venv-vision, distinct from the original .venv. Pinned OpenCV Zoo YOLOX-S ONNX at 48b10fa505aeb51fbd127fc60a5c660040e823b7. Verified upstream SHA-256 before loading via OpenCV DNN. See [commands and assumptions](experiments/README.md) for setup and reruns.

The local clip came from yt-dlp 2026.12.12 with `--download-sections '*00:01:12-00:01:42' --force-keyframes-at-cuts` and a video-only MP4 stream. FFmpeg vfrdet reported no variable frame intervals. 1920 × 1080, 59.94 fps, 1,799 frames, 30.013 s. Clip SHA-256 `3832441cdb3bcc75565331d32e8edae479c026549f346640475b485cfe069b6b`. Use this file for the saved frame labels, since a new cut may shift the reference.

```sh
clip=data/raw/X15ayz_uIu4_72_102.mp4
.venv-vision/bin/python experiments/vision.py "$clip"
.venv-vision/bin/python experiments/vision.py "$clip" --far-crop
.venv-vision/bin/python experiments/ball.py "$clip"
.venv-vision/bin/python experiments/review.py "$clip"
.venv-vision/bin/python experiments/score.py --seconds 15
.venv-vision/bin/python -m unittest discover -s experiments
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

- Both YOLOX passes used 300 frames at stride 6, taking 27.73 s full frame and 28.97 s cropped on CPU. At threshold 0.30 the whole frame yielded a person in 297 samples, often including a neighboring player. No sports-ball boxes. The two passes alone took longer than real time.
- I marked visible torso points approximately once per second in the original frames. Excluded frame 900 for the edit and four near-side markers for insufficient visibility. Corrected one misread near x-coordinate at frame 300 by rechecking the unmarked image. The full-frame boxes covered 25/25 near and 19/29 far markers. The selected full-frame near and cropped far boxes covered 25/25 and 29/29. This is sparse coverage on the development camera. Extra detections and identity switches remain unmeasured.
- Full-rate color plus brightness change generated 2,702 possible ball blobs in 1,481 frames. Shoes triggered many false alarms. Requiring short consistent paths on both sides of a reversal and excluding more of the shoe area reduced tentative contacts from 26 to 14 over 30 s. Lower counts alone cannot establish better accuracy.
- I visually estimated seven reference contacts in the first 15 seconds from close-up frame sequences. These provisional labels have no independent coach verification. No scoring of the second segment. With same-end, one-to-one matching at ±0.10 s, two matched (reference/prediction frames 309/309 and 467/466), five were missed including all three far-side shots, and five were extra, four before the serve. Precision, recall and F1 each 0.286. Mean absolute timing error 8.3 ms over just two matches. These results are in-sample because the heuristics were developed here.
- Five experiment tests and seven importer tests passed. FFmpeg decoded the complete local outputs/vision/review.mp4 without errors. Raw predictions, candidates, comparison.csv and metrics.json stay in outputs/vision. The separate visual reference labels are in data/annotations. Keep predictions out of the verified shot table.

Next, compare a tennis-specific temporal ball tracker against this color method on the same frames. Mark ball centers around the missed far-side contacts. Check a new permitted unedited rally without intervening tuning before drawing conclusions. The fixed crop needs rechecking for different camera positions. No automatic stroke labels, point reconstruction or winner inference yet.

## 2026-12-22 · TrackNet versus color on the same match

**Decision.** Keep TrackNet as the next ball-detection baseline. The camera-specific hit rule still misses every far-side contact in this rally. Do not feed the provisional contacts into tactical reports. No client recording has been tested yet.

**Experiment.** Used the exact local clip and SHA-256 above, with the original cached YOLOX player boxes, contact rule, seven visually marked hits, 15-second reviewed prefix and ±0.10 s same-end matching. The comparison script recomputes the color hits and checks that they reproduce the original frames and ends. The original results remain in outputs/vision. The entire 30 seconds ran locally without training, video uploads or paid compute.

**Model and reproducibility.** Used the [TrackNet paper](https://arxiv.org/abs/1907.03698), [PyTorch implementation conventions](https://github.com/yastrebksv/TrackNet/tree/730ea17a324321c553c480179caa8ff13e4cf553) and [mirrored tennis weights](https://huggingface.co/kjfk/tracknet-tennis-ball-mirror/tree/1cd650376c405fed6ae5103bad704310a6e52dda). Original Drive file and mirror both hashed to c735bc1a1b13a35f179c6492f778ef4ebb9bffd512a96f4d970b32e076653076. No clear upstream reuse license. Keep local for research. PyTorch 2.16.0 rejected the old pre-zip file in weights-only mode. Added a digest-gated, restricted reader for the specific metadata and tensor buffers. No unrestricted torch.load. PyTorch initialization failed inside the sandbox, so inference used local Apple M4 MPS with sandbox escalation.

**Files.** Added experiments/tracknet.py, tracknet_weights.py, compare.py, test_tracknet.py and requirements-tracknet.txt. Extracted shared helpers in experiments/review.py and score.py. Updated experiments/README.md with setup and unscored pilot instructions. Stored new independent visual markings separately in ignored data/annotations/ball.csv. Marked the visible ball center in native pixels at offsets −8, −4, 0, +4, +8 around each reference hit. Checked the 35 crops against the original frames. These are approximate annotations from this session and have no independent human review.

**Commands.** See [setup](experiments/README.md#tracknet-comparison) for the optional dependencies and weights. Rerun only compare.py for cached results. Use a fresh --out for new inference.

```sh
clip=data/raw/X15ayz_uIu4_72_102.mp4
.venv-vision/bin/python experiments/tracknet.py "$clip" --device mps
.venv-vision/bin/python experiments/compare.py "$clip" --baseline outputs/vision --out outputs/tracknet --labels data/annotations --seconds 15
.venv-vision/bin/python -m unittest discover -s experiments
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv-vision/bin/ruff check experiments
```

**Results.** The 59.94 fps source was processed at each native frame using current, two-back and four-back BGR frames to approximate 30 fps training intervals. At 640 × 360 we took the intensity-weighted center of the strongest compact region and rescaled to 1920 × 1080. No gap filling. The 249.93 s inference pass produced 1,429 detections, 366 missing frames and four warmup frames. This is availability, not accuracy. Full clip tentative hits were 14 for color and 10 for TrackNet. Only the first 15 seconds were scored for contacts.

| Measurement | Color + motion | TrackNet |
|---|---:|---:|
| Ball within 15 source pixels on marked frames | 17/35 | 27/35 |
| Extra ball candidates on those frames | 45 | 0 |
| Matched near contacts | 2/4 | 4/4 |
| Matched far contacts | 0/3 | 0/3 |
| Extra hits / missed hits | 5 / 5 | 2 / 3 |
| Contact precision / recall / F1 | 28.6% / 28.6% / 28.6% | 66.7% / 57.1% / 61.5% |
| Mean absolute timing error on matched hits | 8.3 ms (2) | 29.2 ms (4) |

At frame 388 (6.47 s) color selected the near player's shoes. TrackNet localized the ball by the far racket. All three far-side contact frames (388, 549, 725) had a TrackNet position within 15 pixels and inside the player's extended box. Maximum eligible vertical reversal strengths within the matching windows were 0.81, 1.55 and 1.77 px/frame, below the 4 px/frame cutoff. Gaps around impact and the small image displacement at the far end make this rule brittle. Both remaining extras occurred before the serve. The matched timing errors refer to different subsets of contacts. This is a development comparison on one edited rally with correlated samples.

**Checks and outputs.** Twelve experiment tests and seven importer tests passed. Lint and pip check passed. Verified all 1,799 frames of [comparison.mp4](outputs/tracknet/comparison.mp4) decode, and inspected overlays. See outputs/tracknet/{track.csv,contacts.csv,tracknet.json,metrics.json,ball_comparison.csv,color_comparison.csv,tracknet_comparison.csv}. Raw footage, labels, weights and results are ignored by Git.

**Next experiment.** With permission for analysis, save the coach's original recording under data/raw with an anonymous name. Keep it local. Check timing, framing and visibility. Select an unedited sample before viewing predictions, label both ends, and run the unchanged comparison in separate output folders. Reserve another match or session for independent testing. Then test a longer observation window and motion relative to player size for far-end hits. Avoid fitting the rule to these three misses. Obtain separate permission for training or public use.

## 2026-12-22 · Adjacent court exclusion

Gil noticed a second match interfering with TrackNet. Inspection of the original upper-right predictions confirmed switches to the neighboring court, including its serve at 25.6 s. A vertical crop would also remove our player's wide shot. Added an optional polygon mask to experiments/tracknet.py. It grays out the specified area of every input and removes any remaining heatmap responses there before choosing a ball. The default remains full-frame. Updated experiments/compare.py to show original versus masked runs and audit affected frames. Added three tests to experiments/test_tracknet.py and usage notes to experiments/README.md. No modifications to raw video, existing predictions or hit thresholds.

```sh
clip=data/raw/X15ayz_uIu4_72_102.mp4
mask='[[0.73,0],[1,0],[1,0.56],[0.79,0.333],[0.73,0.2]]'
.venv-vision/bin/python experiments/tracknet.py "$clip" --device mps --out outputs/court --exclude "$mask"
.venv-vision/bin/python experiments/compare.py "$clip" --original outputs/tracknet --out outputs/court --labels data/annotations --seconds 15
.venv-vision/bin/python -m unittest discover -s experiments
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv-vision/bin/ruff check experiments
```

- Reran 1,799 frames in 256.58 s on the local Apple GPU. Original run had 119 predictions in the excluded area. The new run had none by construction. Of the 119, 89 now have a candidate elsewhere and 30 have no detection. The 89 replacements have not all been validated.
- On the unchanged 35 positions, both runs matched 27 within 15 native pixels. On the original seven contacts in the first 15 seconds, both matched four and had two extras (F1 0.615). Both missed all three far-side hits. The neighboring game and the contact rule are separate issues.
- Marked 16 additional frames from raw video in ignored data/annotations/court_check.csv, including serve preparation, the high ball and wide shot. Kept this targeted check separate from the original benchmark. Correct locations increased from 5/16 to 14/16 using the same 15-pixel radius. Frame 280 remained incorrect. At 1535 the masked result located the wide ball, then at 1536 it abstained. The frames were deliberately chosen after inspecting failures and are unsuitable for estimating general performance.
- [Comparison video](outputs/court/comparison.mp4), [mask counts](outputs/court/mask_audit.json), [spot check](outputs/court/spot_check.csv) and [original benchmark results](outputs/court/metrics.json) remain local. Fifteen experiment tests and seven importer tests passed. Lint passed.

To reproduce the extra position counts with the local labels, run from the project root.

```sh
PYTHONPATH=experiments .venv-vision/bin/python - <<'PY'
from pathlib import Path
from compare import ball_metrics, load_balls, read_csv
rows = read_csv(Path("data/annotations/court_check.csv"))
points = [(int(r["frame"]), float(r["x"]), float(r["y"])) for r in rows]
for folder in ("tracknet", "court"):
    balls = load_balls(Path("outputs") / folder / "candidates.csv")
    print(folder, ball_metrics(points, balls)[0])
PY
```

For the coach's sample inspect the camera angle and any edits before choosing its own exclusion boundary. Leave room around the court for wide shots and high balls. A true ball entering the excluded area is invisible to this method. Do not transfer this polygon blindly to a new recording. Next address the far-side contact rule with a separate controlled comparison.

## 2026-12-22 · Far-side contact research

Research only. The cropped person detector covered 29/29 sparse far torso markers. TrackNet located the ball at the three missed far-side contact frames, but the current motion rule rejected all three. A player box containing a torso does not establish that a wrist or racket is localized.

- [Tennis tracking](https://github.com/skr3178/tennis_tracking) runs a pose detector on the full frame and a separate enlarged far-player crop. Its detailed far-player comparison is a single-frame illustration.
- [CourtHawk](https://github.com/AgentXCross/courthawk#shot-detection) proposes shots at local minima in player-to-ball distance. [Tennis Vision](https://github.com/philippdubach/tennis-vision/blob/a501953194f5207534273c7b2b59c0b642df7a05/src/tennis_vision/events/hit_detector.py) starts from wrist-speed peaks and scores ball proximity and direction changes. It allows missing ball observations around impact.
- [Santra et al., CVPR 2025, Fig. S3](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Santra_Precise_Event_Spotting_CVPR_2025_supplemental.pdf) report average precision of 94.40% for far and 98.02% for near regular swing contacts at ±1 frame on pro broadcasts. Different metric, data and tolerance from our contact F1.
- [Huang et al., Table 4](https://www.isca-archive.org/avsp_2011/huang11_avsp.pdf) combine visual evidence with impact sounds and timing. Preserve original audio on permitted new clips. Our existing excerpt is silent and a second court can generate unrelated hits.

Run the frozen baseline on independently marked unedited footage. Then compare adding distance minima and two-dimensional trajectory changes scaled by player size over a longer time window. Evaluate precision, recall, F1 and timing errors separately by end. Check wrist keypoint quality before adding a pose cue. Leave a separate session untouched for final testing.

### 2026-12-22 | Contact timing and CSV experiment

Implemented `experiments/contact_lab.py` using cached player boxes and single-ball TrackNet candidates. Kept existing baseline intact. Added absolute start times to contact scoring. Used the same adjacent-court mask on a second permitted 30-second excerpt from the same match (08–38 s, 1,799 frames, 1,227 detections). Local annotations, model outputs and footage stay ignored. Visual timing is approximate. Match once per hit on the same end within 0.10 s.

Tried 324 settings across player-scaled reversal, proximity, 2D angle, image motion and combined scores on the first seven hits. These settings share data and features. Peak development F1 was 85.7%, 93.3%, 85.7%, 100% and 100% respectively. Twenty-seven of 108 motion variants tied at 100%. The frozen motion rule produced five extras on the second excerpt. After inspecting those errors we treated its first half as development data. The revised travel rule checks later displacement in both axes, ranks motion peaks with turn angle and also checks repaired near-side trajectories. The final half remained unscored and unseen by the tuning process until the rule was frozen. These are short segments from one camera, not an independent match.

| Local clip and seconds | Visible hits | Baseline matched / extra | Motion matched / extra | Travel matched / extra | Travel F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 72–102, 0–15 development | 7 | 4 / 2 | 7 / 0 | 7 / 0 | 100% |
| 08–38, 0–15 development | 6 | 2 / 0 | 4 / 5 | 5 / 0 | 90.9% |
| 08–38, 15–30 final check | 4 | 1 / 1 | 2 / 1 | 2 / 0 | 66.7% |

Second excerpt approximate visible reference frames were 52 far, 95 near, 611 far, 685 near, 778 far, 864 near, 1030 far, 1538 far, 1702 far, 1782 near. Excluded an apparent off-screen return with no visible impact. The final two matched far hits were each one frame off. Missed the serve at 1030 during a dissolve with no tracked ball on 1026–1033 and the near hit at 1782 with a gap on 1781–1784. Development miss at 95 included a spurious jump. Travel detected 5/6 visible far hits and 2/4 near hits across this second excerpt. Treat all outputs as review candidates.

```sh
.venv-vision/bin/python experiments/contact_lab.py data/raw/X15ayz_uIu4_72_102.mp4 --players outputs/vision --track outputs/court --reference data/annotations/contacts.csv --seconds 15 --sweep --out outputs/contact_lab
.venv-vision/bin/python experiments/contact_lab.py data/raw/X15ayz_uIu4_08_38.mp4 --players outputs/contact_check/players --track outputs/contact_check/ball --reference data/annotations/contact_check/contacts.csv --seconds 15 --out outputs/contact_check/eval
.venv-vision/bin/python experiments/contact_lab.py data/raw/X15ayz_uIu4_08_38.mp4 --players outputs/contact_check/players --track outputs/contact_check/ball --reference data/annotations/contact_check/contacts.csv --start 15 --seconds 15 --out outputs/contact_check/final
.venv-vision/bin/python -m unittest discover -s experiments
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv-vision/bin/ruff check experiments
```

21 experiment tests and 7 core tests passed. Ruff passed. Label-free export matched the scored CSV byte for byte. See experiments/README.md for usage.

Next freeze travel on unedited coach footage with both baselines in frame, mark visible contacts before checking predictions and report errors by end. Investigate gaps using wrist motion or audio if available. Keep a separate match for validation. Review contacts and group into points before adding serve, forehand, backhand and unknown labels to the CSV. End alone cannot determine a player's identity or handedness.

### 2026-12-22 | Robust contact detection from one camera

- Kept the GitHub checkpoint's `contact_lab.py` travel detector as the comparison. Added `experiments/impact.py` for robust flight projections, `experiments/impact_stress.py` for a controlled missing-data experiment, and `experiments/test_impact.py`. Extended `experiments/compare.py` with titles for the two detectors. The run guide and model assumptions are in `experiments/README.md`.
- Reused the two original excerpts, manually labeled the rest of 72–102 s, and processed additional non-overlapping 30-second excerpts of the same permitted match locally. The direct video format failed with HTTP 403. The available 1080p60 HLS stream worked. Verified the same camera geometry on sampled frames. Used the same adjacent-court exclusion and two player passes. One player sometimes leaves the frame. Results concern visible impacts, with approximate visual frame labels. No model training or redistribution.
- A vertical reversal alone picked up bounces. Interpolating missing ball centers through the collision can hide the actual change in speed. Project up to 0.15 s of raw observations on each side separately. Initialize each short line with median pairwise slopes and refit inliers by least squares. Evaluate proximity, projection disagreement, motion in two player-scaled image patches and subsequent travel. No new model weights. Keep inference independent of labels. Limited one-sided estimates are flagged in the CSV.
- Applied one-to-one matching at the same end within ±0.10 s throughout. In the newly reviewed portion of 72–102 s, frame inspection after a detector proposal exposed an overlooked backhand. Corrected that development reference before the full comparison. The 38–68 s validation segment initially matched 11/13 with two late calls. Changes to handle missing outgoing paths and favor agreement between projections recovered both. The next 120–150 s segment was labeled before scoring. The first frozen revision got 11/15, two extra, F1 78.6%, compared with travel at 8/15, one extra, F1 66.7%. Two far calls were late, one near hit was at the edge of frame, and a serve had no immediate outgoing track. Preserved this first result in `outputs/impact/test/`.
- Promoted those clips to development data. Wider swing motion can support a short apparent approach or a clipped racket. A descending toss, above-head motion and subsequent travel can support a near serve across a longer tracking gap. On these four development clips, travel had 32 matches, 7 extras, 20 misses and F1 70.3%. The revised detector matched 52/52 with no extras, 26 per end. Of those, 38 were within one frame and 47 used both flight paths. Mean absolute error was 16 ms. These data influenced the rules and are optimistic.
- Reserved the 185–215 s excerpt for a separate check. Marked 13 visible in-play strikes before seeing predictions. Two apparent non-rally racket taps are listed separately for sensitivity analysis. Fully off-camera returns have no reliable reference time. This is still one edited match, the same camera and the same pair of players.

Reproduce from the local clips and cached runs with the following commands. The frame labels and outputs are ignored. Different source cuts can shift frame numbering.

```sh
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_72_102.mp4 --players outputs/vision --track outputs/court --out outputs/impact/dev_v2 --reference data/annotations/impact/dev.csv --compare --no-lag-correction
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_08_38.mp4 --players outputs/contact_check/players --track outputs/contact_check/ball --out outputs/impact/check_v2 --reference data/annotations/contact_check/contacts.csv --compare --no-lag-correction
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_38_68.mp4 --players outputs/rallies/players --track outputs/rallies/ball --out outputs/impact/rallies_v2 --reference data/annotations/impact/rallies.csv --compare --no-lag-correction
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_120_150.mp4 --players outputs/impact_test/players --track outputs/impact_test/ball --out outputs/impact/test_v2 --reference data/annotations/impact/test.csv --review --no-lag-correction
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_185_215.mp4 --players outputs/impact_final/players --track outputs/impact_final/ball --out outputs/impact/final_v2 --reference data/annotations/impact/final.csv --review --no-lag-correction
.venv-vision/bin/python experiments/impact_stress.py data/raw/X15ayz_uIu4_72_102.mp4 --players outputs/vision --track outputs/court --reference data/annotations/impact/dev.csv --radius 1
.venv-vision/bin/python -m unittest discover -s experiments
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv-vision/bin/ruff check experiments
```

**First blind check.** On 185–215 s, uncalibrated travel matched 6 of 13, with 2 extras and F1 57.1%. The new rule matched 12 of 13, with 3 extras and F1 85.7%. It matched all 6 near and 6 of 7 far. One far hit was six frames late, 0.1001 s at 59.94 fps, just beyond tolerance. The other two extras coincided with the two possible taps. Including both as references gave 14/15 and F1 93.3%. Kept the strict in-play score as the primary number. The local side-by-side render shows the same ball observations under both detectors.

**Robustness.** Ran the artificial-gap experiment above on all four development clips. Removing the contact frame and one neighbor on each side eliminated 102 observed centers across 44 of 52 reference windows. The remaining eight already lacked all three positions. With access to the original pixels the uncorrected detector still matched 50/52, with 2 extras and F1 96.2%. This tests tracking gaps on development data, not occlusion of the actual video or generalization.

**Timing calibration.** After inspecting the first blind result, used only the four earlier development sets to measure the median of predicted frame minus reference frame. For the far end the median was +1, and for the near end it was 0. The median minimizes absolute error for a constant offset. At 59–61 fps, move far timestamps one frame earlier. Preserve `peak_frame`, evidence coordinates and the uncorrected scores. On the four original development sets the number within one frame rose from 38 to 44 of 52. On the now-inspected 185–215 s segment the adjusted result was 13/13 with two extras, F1 92.9%. The new `isolated` flag marked both suspected taps. It also can flag unreturned serves. No rows are removed. This rescore is exploratory.

Before scoring the final timing check, labeled eight visible in-play contacts in a non-overlapping 150–180 s sample. One additional near-player ball pickup was marked separately. No adjustment to the ±0.10 s tolerance.

```sh
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_185_215.mp4 --players outputs/impact_final/players --track outputs/impact_final/ball --out outputs/impact/final_review --reference data/annotations/impact/final.csv --review
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_150_180.mp4 --players outputs/timing_check/players --track outputs/timing_check/ball --out outputs/impact/timing_blind --reference data/annotations/impact/timing.csv --review
```

**Timing check and failure analysis.** The 150–180 s sample scored 5/8 with four extras and F1 58.8%, below the travel baseline (4/8 with one extra, F1 61.5%). This happened with and without lag correction. The detector preferred late motion on a far shot, missed an upward lob when the long travel window lacked coordinates, lost a fast near serve across a long tracking gap and confused low bounces with returns. Kept the original blind outputs in `outputs/impact/timing_blind`. This sample then became development data.

**Revision after that failure.** In `impact.py` added a low, slow reversal filter, allowed high upward launch with broad swing motion when a far lob leaves the image, gave extra weight to an abrupt trajectory change during a swing, and added a 0.25-second fallback for the near serve toss. This uses a separate evidence code and the incoming estimate only for location. An initial version of the velocity weighting introduced two timing regressions. Restricting the bonus to a large velocity change with motion in the wider patch preserved the prior cases. The detector still uses handcrafted thresholds, which can overfit this match.

The commands above describe earlier runs. The original local CSV and video artifacts are preserved. The current program includes the latest rules even with lag correction disabled. Repeated the six development evaluations into `outputs/impact/*_v3` using these clips and cached tracks. Results for visible rally strikes at ±0.10 s were 36/36 near and 37/37 far with two extra far calls (the possible taps), F1 98.6%, mean absolute timing error 15.8 ms. This is a regression result, not a forecast. Verified that label-free export and labeled prediction agreed byte for byte on the 185–215 s sample before the gap revision.

The next sample, 215–245 s, has six manually marked visible rally strikes. An additional uncertain far-player touch was listed separately. References were set before scoring. The camera is slightly reframed, the players can leave the picture and there are long gaps between points. No further threshold search on this segment.

```sh
.venv-vision/bin/python experiments/vision.py data/raw/X15ayz_uIu4_215_245.mp4 --out outputs/impact_last/players && .venv-vision/bin/python experiments/vision.py data/raw/X15ayz_uIu4_215_245.mp4 --out outputs/impact_last/players --far-crop
.venv-vision/bin/python experiments/tracknet.py data/raw/X15ayz_uIu4_215_245.mp4 --out outputs/impact_last/ball --device mps --exclude '[[0.73,0],[1,0],[1,0.56],[0.79,0.333],[0.73,0.2]]'
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_150_180.mp4 --players outputs/timing_check/players --track outputs/timing_check/ball --out outputs/impact/timing_updated --reference data/annotations/impact/timing.csv --review
.venv-vision/bin/python experiments/impact.py data/raw/X15ayz_uIu4_215_245.mp4 --players outputs/impact_last/players --track outputs/impact_last/ball --out outputs/impact/last_v3 --reference data/annotations/impact/last.csv --review
```

**Separate 215–245 s result.** The previous travel rule matched 3/6 with one extra, F1 60.0%. The latest detector matched 6/6 (near 2/2, far 4/4), one extra at frame 1034, precision 85.7%, recall 100%, F1 92.3%. Mean absolute timing error on matches was 27.8 ms. Five were within one frame. The far serve at 1374 was called five frames late. Without the one-frame adjustment, that serve fell outside tolerance and F1 was 76.9%. Counting an uncertain far touch at 1052 as a seventh reference instead gives 6/7 with one extra and F1 85.7%. The call at 1034 is too early to match it. Left the rules frozen.

| First pass on fresh footage | Previous travel F1 | Detector F1 at that stage |
| --- | ---: | ---: |
| 120–150 s | 66.7% | 78.6% |
| 185–215 s | 57.1% | 85.7% |
| 150–180 s | 61.5% | 58.8% |
| 215–245 s | 60.0% | 92.3% |

Across those first passes, the successive detector versions gave 34 matches, 10 extras and 8 misses (79.1% pooled F1), compared with 21 matches, 5 extras and 21 misses (61.8%) from travel. This describes the experiment history. Only the last six-hit segment was unseen by the latest version. All seven 30-second excerpts share one edited match. No claim of cross-match accuracy. The latest version has more evidence for recovering hits than for avoiding extra calls.

**Verification.** 40 vision tests and 7 core tests pass. Ruff and git diff checks pass. Reran the last sample without labels and compared the candidate exports byte for byte. Checked decoding of the first, middle and last frames of the local 1,799-frame comparison at `outputs/impact/last_v3/comparison.mp4`. The matching `contacts.csv` contains all seven unverified proposals. Inputs and outputs stay local and ignored. No new GitHub push.

**Next.** Freeze the detector on a different permitted, unedited fixed-camera match. Label a continuous sample including serves, dead time, lobs and off-screen returns before opening predictions. Score by end and separately count unobservable strikes. Measure false alarms per minute and review burden. Check isolated and one-sided estimates first. Only move on to shot classes after confirming contact quality on new sessions.

### 2026-12-23 | Serve attempts, winners and singles scoring

**Goal.** Gil requested a coordinated implementation of tennis rules, first/second serves and point winners while waiting for the coach's footage. Three collaborators worked on scoring, initial stroke suggestions and F³Set inference. Integrated those components with a reviewed point tracker, a net-motion experiment and an offline review page. The original importer still keeps point IDs and winners blank. No publishing, footage transfer or training.

**Files.** Added `src/tennis_intelligence/{points,match,scoring,annotated}.py`, `tests/{test_points,test_scoring,test_annotated}.py`, `tests/fixtures/points.csv`, `experiments/{strokes,net,evidence}.py` and their three tests. Updated both READMEs and allowed only the new synthetic CSV through the existing ignore rules. Preserved the earlier contact work.

**How it works.** Followed [ITF Rules of Tennis 2026, rules 5–6 and 16–24](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf). A point is a small state machine. It expects a serve, then a return, then alternating strokes. A first fault changes the attempt and a second fault gives the point to the receiver. A service let preserves the attempt, while a whole-point let resets it. Credits aces and winners to the hitter, errors to the opponent, and a volleyed serve to the server. A reviewed award is available when the final impact is missing and the winner is known. Unknown outcomes, unverified events and marked gaps pause the score. Edits require review and a known score to restart. Wrong turns and duplicate frames fail validation. Keep one stable A/B identity mapping, including across changes of ends.

Only a resolved point advances the score. Defaults are best of three with advantage and a standard seven-point tiebreak at 6–6 in each set. Optional no-ad, best of one or five, resume with prior set scores, game and point score and a known prior fault. Tiebreak service order rotates after the first point and then every two. No short sets, match tiebreak, automatic end-change identification, penalty framework or automatic score recovery across cuts.

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.match score tests/fixtures/points.csv --first-server A --out outputs/rules_demo
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv-vision/bin/python -m unittest discover -s experiments
.venv-vision/bin/ruff check src tests experiments
git diff --check
```

The synthetic game produced winners A, B, A, A, A. Point one kept the second serve after a let. A double fault on point two tied the score at 15–15. A led 1–0 in games, B served next and play paused at frame 1750. On an untouched real review, no point was awarded. Confirmed the earlier synthetic import still reports 1/2 eligible. All 37 core and 52 experiment tests passed. Ruff checks, formatting of new code and diff checks passed.

A seeded regression test (seed 19) simulated 120 matches covering both first servers, standard and no-ad games, and best of one, three and five. For each point it replayed the same winner through a simple ace or return winner and through a longer history including faults, lets, replays or rally endings. Both encodings gave the intended winners for all 18,406 points and the same final scores as direct point awards. This checks the integration of the event tracker with the scoreboard. Both paths use the same scoring class.

**Real annotation check.** The optional CLI uses a separate output file. It checks shot order, player alternation, outcome consistency and unknown codes before inferring the terminal winner. An isolated serve error has no known attempt number. Same-split candidate links require adjacent non-overlapping clips from the same source within 10 nominal seconds with matching server, court half, ends and score. No links across splits or ambiguous chains. A second serve error produces a conditional receiver only. The next clip can corroborate a result when just one raw point counter increases by one within the same game, with the same players, server and a switch of service court. Excludes overlapping clips, tiebreaks and codes above 3. These are checks within one annotation source. They cannot measure prediction accuracy or prove continuity.

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.annotated data/f3/val.json --split val --match 20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic --out outputs/annotated
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.annotated data/f3/train.json --split train --match 20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic --out outputs/annotated_train
for split in train val; do
  PYTHONPATH=src .venv/bin/python -m tennis_intelligence.annotated "data/f3/$split.json" --split "$split" --out "outputs/annotated_all/$split"
done
```

| Subset | Clips | Inferred winners | Unresolved | Possible pairs | Possible double faults | Winner checks consistent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wimbledon final train | 99 | 74 | 25 | 14 | 1 | 40 |
| Wimbledon final val | 21 | 16 | 5 | 0 | 0 | 3 |
| All train | 7436 | 6079 | 1357 | 504 | 67 | 2467 |
| All val | 1883 | 1546 | 337 | 31 | 5 | 177 |

The Wimbledon subsets are contained in the last two rows. In the validation clip ending `_8925_9152`, Djokovic's backhand error infers Federer. The training clips starting 109715 and 109948 suggest two Federer faults. The subsequent Djokovic point increment agrees, but the link remains tentative. In the full training run two of the original 506 tentative pairs contradicted the next counter increase. Both looked like double faults, yet the server's counter increased. Possible causes include omitted clips or inconsistent labels. Changed the inference to withdraw the attempt numbers and winner on conflict, keep source links for review, and report `score_conflicts`. Of the remaining possible double faults, 28 train and two val have corroborating counter changes. No tentative result enters a score.

**Private video check.** Reused seven existing 30-second excerpts and cached detections. See [experiment guide](experiments/README.md#review-serves-shots-and-possible-net-errors) for the commands and assumptions. Use a new output folder for each new review. For the current runs substitute the following clip suffix and paths, relative to `outputs/` for the caches, into the guide. Inputs are `impact/<run>/contacts.csv`, suggestions are `strokes_net/<run>/` and reviews are `review_net/<run>/`.

| Clip | Run | Players | Ball | Serve reference frames (camera end) |
| --- | --- | --- | --- | --- |
| 08_38 | check_v3 | contact_check/players | contact_check/ball | 52, 611, 1030, 1538 far |
| 38_68 | rallies_v3 | rallies/players | rallies/ball | 960, 1285 far, 1698 near |
| 72_102 | dev_v3 | vision | court | 309, 1110 near |
| 120_150 | test_v3 | impact_test/players | impact_test/ball | 563, 1198, 1750 near |
| 150_180 | timing_v3 | timing_check/players | timing_check/ball | 469, 1023, 1331 near |
| 185_215 | final_v3 | impact_final/players | impact_final/ball | 646 near |
| 215_245 | last_v3 | impact_last/players | impact_last/ball | 602, 918, 1374 far |

- Initially 9 serve suggestions matched 9 visual marks on 08_38, 72_102 and 120_150. On expansion the long toss rule missed three far serves. Added support for a short toss with fast outward flight and for an outgoing-only high contact close to the cropped frame edge. After inspection and adjustment, one-to-one same-end comparison via `score.contact_metrics` at ±0.10 seconds matched 19 of 19 listed serve frames with no extras. All seven excerpts are development data from the same edited match. The reference set uses earlier contact marks and subsequent visual inspection. This is a regression check. Attempt numbers and outcomes require separate labels.
- Of 82 candidate contacts, 19 suggested serves, 47 groundstroke proxies and 16 unknown types. Side suggestions were 42 forehands, 17 backhands and 23 unknown including serves, assuming two right-handers. Volley logic is unit-tested and uses reviewed bounce evidence or a quick net reply. No automatic volley suggestions in these clips. No side or volley accuracy estimate. Near A is only a placeholder in the generated reviews. The 120_150 clip changes ends.
- The repeat-serve rule found one possible first/second pair at 17.18 and 25.64 s of 08_38, same far end with no intervening contact detected. The first contact overlaps a dissolve. A let, cut or missing return could explain this. Left 17 serves unnumbered. The 18 rows across `sequences.csv` files are provisional stretches starting at serves. A repeated end or gap can truncate one.
- Added an optional detector for localized lower net cord motion near a tracked ball. Visually checked several net impacts while developing it. Two rally-error hints suggest far wins in 38_68 after frame 1334, and near wins in 215_245 after frame 760. Two possible service faults in 150_180 at 1332 and 215_245 at 1379 have no winner. No general out, ace or double-bounce detector. Unreviewed winners are never silently scored.
- Open [the local evidence index](outputs/review_net/index.html) for these five review items. Verified all links, decoded the start, midpoint and end of every linked time range, and compared review columns to original predictions. Browser playback varies by local MP4 support. No footage or real annotations added to Git. No new push.

**Next experiment.** Obtain a permitted unedited continuous game with starting server, known score, scoring format, player IDs and handedness. Mark serve contacts, attempt, faults, lets, point endings and winners before inspecting predictions. Include missing or unobservable contacts explicitly. Expand to 20–30 points across games. Freeze these rules and report first/second confusion, fraction with an attempt or winner proposed, correctness among proposed winners, game-score drift and review time. Keep an independent recording for evaluation. Verify ambiguous calls with the coach before using tactical counts.

## 2026-12-23 · Court positions, shot review and score reconciliation

**What changed.** The video pipeline now produces a reviewable row per proposed contact. Start with the [local shot explorer](outputs/placement/index.html) or [combined CSV](outputs/placement/placements.csv). The explorer links to local clips and supports a court overlay, landing and hitter locations, one-meter density bins, filters and CSV download. Videos, generated outputs and private reviews stay outside Git. The [experiment guide](experiments/README.md#court-geometry-and-first-landings) covers the assumptions and manual corner override.

- `experiments/court.py` fits the doubles corners and scores the alignment of nine court markings. It refits at each contact and possible bounce because the framing changes. Use the inverse perspective transform only for points assumed to be on the court surface, such as feet and bounce locations. The projected position of an airborne ball can be far from its true location.
- `experiments/bounces.py` fits local paths to raw TrackNet observations on both sides of a possible bounce. An approaching ball can still move downward in the image after bouncing. A drop in vertical velocity with horizontal continuity is more useful than requiring a reversal. Missing samples still cause errors.
- `experiments/placement.py` checks the opposing singles half or diagonal service box. Close calls are flagged using the effect of pixel uncertainty on court coordinates plus a 0.16 m buffer. Long gaps also trigger review. Service-box thirds, estimated direction, depth and a receiver-relative body target are separate fields. The body estimate extrapolates a straight ground path to the receiver and uses a 0.65 m tolerance. Five of eight provisionally in serves met this criterion. It needs validation.
- The server's stance suggests deuce or ad court. A dissolve at frame 1285 in 38_68 initially pulled in the previous point's stance. Filtering pre-serve boxes against the position at contact corrected the suggestion to ad. Repeating a half may mean a second serve, a let or an edit. A switch supports a completed point but cannot identify the winner. One possible dead return can intervene if the previous serve appears out. Keep ambiguous attempts unknown.
- `experiments/strokes.py` now checks a consistent lateral offset relative to body width over at least four player boxes for compact swings. The previous flight supplies bounce evidence for volleys. The runs assume two right-handed players. The initial near player A in each review is a placeholder. Check identity at changes of ends, especially in 120_150.
- The review importer preserves the new suggestions. Only reviewed events feed the score and service statistics. The synthetic points fixture gives A 3/5 first serves in and 1/2 second serves in. Missing denominators stay empty. Untouched video review still awards zero points.

**Reproduce the development run.** The table below recreates the local run list from the earlier cached player, ball and contact outputs. Use a fresh review directory for new manual work. The prepare command protects existing reviews and should only be run once per directory.

```sh
mkdir -p outputs/placement_lab
cat > outputs/placement_lab/runs.txt <<'RUNS'
72_102 vision court dev_v3
08_38 contact_check/players contact_check/ball check_v3
38_68 rallies/players rallies/ball rallies_v3
120_150 impact_test/players impact_test/ball test_v3
150_180 timing_check/players timing_check/ball timing_v3
185_215 impact_final/players impact_final/ball final_v3
215_245 impact_last/players impact_last/ball last_v3
RUNS
while read -r clip players ball run; do
  video="data/raw/X15ayz_uIu4_${clip}.mp4"
  .venv-vision/bin/python experiments/strokes.py "$video" --players "outputs/$players" --track "outputs/$ball" --contacts "outputs/impact/$run/contacts.csv" --near-hand right --far-hand right --net --out "outputs/placement_input/$run"
  .venv-vision/bin/python experiments/placement.py "$video" --players "outputs/$players" --track "outputs/$ball" --shots "outputs/placement_input/$run/shots.csv" --out "outputs/placement/$run"
  if [ ! -f "outputs/placement/$run/review/review.csv" ]; then
    PYTHONPATH=src .venv/bin/python -m tennis_intelligence.match prepare "outputs/placement/$run/shots.csv" --near-player A --out "outputs/placement/$run/review"
  fi
done < outputs/placement_lab/runs.txt
.venv/bin/python experiments/explorer.py outputs/placement/*_v3 --videos data/raw --out outputs/placement
```

**Observed output on seven edited excerpts from one match.** These are counts of suggestions. The clips have been used for development throughout.

| Measure | Observed |
| --- | --- |
| Contact candidates | 82, with 71 hitter stance estimates |
| Court fits returned | 153/153 sampled contact and landing frames |
| First landing candidates | 71 total, with 53 in, 4 out (all serves), 14 for review (12 close to a line and 2 long gaps). Another 11 contacts had no estimate |
| Types | 19 serves, 52 groundstrokes, 1 volley (72_102 frame 800), 10 unknown |
| Swing sides | 42 forehands, 20 backhands, 20 unknown including serves |
| Serve positions | 9 deuce, 10 ad, 6 possible changes of point |
| Tentative first/second links | 08_38 frames 52/610 and 1030/1537, 150_180 frames 470/1023. The other 13 serves have no attempt number |

Inspected court overlays on a 21-frame sample, the serves and proposed landing frames. A returned fit measures coverage only. The 23 clear non-serve examples selected from dev_v3 and final_v3 went from 21 matching sides and two abstentions to 23 matches after tuning. Those two compact swings were frames 798 and 1325 in 185_215. Rough bounce marks from the raw tracks matched within one frame for 11/12 dev_v3 and 12/13 final_v3 examples. There was also a no-bounce example before a volley. Interrupted detections after contacts 549 and 1418 caused misses. These small checks reuse development evidence and cannot establish accuracy, precision or recall. Local inspection files are in `outputs/placement_lab/`.

**Using later serves to revisit a score.** `tennis_intelligence.reconcile` uses a two-best Viterbi search. For each legal scoring state it keeps the two most likely histories, adding log weights for local outcomes, server and service court. The state includes the score, completed sets, attempt and deciding court. Confirmed results and fixed score observations constrain the search. It reports conflicts, alternatives and the gap in log weights. It leaves verified events and the original line evidence unchanged. This requires continuous, correctly segmented observations. The per-clip `serve_signals.csv` templates leave outcome weights blank because real video probabilities have yet to be calibrated.

```sh
PYTHONPATH=src .venv/bin/python -m tennis_intelligence.reconcile tests/fixtures/score_signals.csv --first-server A --out outputs/reconcile_demo
PYTHONPATH=src .venv/bin/python experiments/score_sim.py --games 100 --seed 17
```

In the [worked example](outputs/reconcile_demo/suggestions.csv), the repeat deuce serve supports a fault at frame 100. Seeing A still serving from deuce at frame 4000 conflicts with a proposed game for A. The preferred history revises the weak 54/46 point at frame 2100 to B, yielding 40–40. More than one history can fit. A proposed change does not prove a particular bounce was in.

| Synthetic check | Independent choices | Sequence search |
| --- | ---: | ---: |
| Correct attempt number | 786/866 | 822/866 |
| Correct outcome | 706/866 | 741/866 |
| Exact final game score | 32/100 | 88/100 |

The simulator assumes uninterrupted games starting with A serving, 30% first faults, 8% second faults, 3% lets and 55% A wins on played points. It assumes the strongest local outcome signal is correct 82% of the time, server observations 99% and service court observations 95%. It includes the following serve as a noisy cue. These are chosen assumptions. The gain cannot be transferred to camera footage without evaluation.

**Verification.** 47 core tests and 64 experiment tests passed, including comparisons with exhaustive search for 12 six-point sequences. Ruff lint, formatting checks on changed Python files and `git diff --check` passed. A second run produced byte-identical combined CSV and HTML. All 153 linked frames decoded locally. The browser skill could not connect. Simulated controls checked all 82 selections, 71 map dots, local links, filters, overlays and empty results. Playback in a live browser remains unverified. No new push.

**Next experiment.** Freeze this version before opening the coach's footage. Start with one permitted uncut game through the next game's first serve, with the actual starting score, server, player mapping, scoring format and handedness. Label contacts, bounces, attempts, lets, faults, winners and unobservable events independently of the predictions. Then expand to 20–30 points over multiple games. Report coverage separately from accuracy by near/far end, measure errors on close lines, and compare score drift and review time with and without sequence inference. Keep an independent recording for a final evaluation.

## 2026-12-23 · Baseline before the first full match

Use the Git tag `pre-full-match` to reproduce the code and tests before tuning on continuous coach footage. The checkpoint includes the scoring and review pipeline, computer vision experiments, local explorer template, documentation and synthetic fixtures. The 47 core tests and 64 experiment tests passed again, along with Ruff lint. Private video, model weights, annotations and generated outputs remain local.

For the first full match, record the commit, camera settings, handedness, court corners if supplied and the actual starting score. Save predictions in a fresh output directory before making any changes. Preserve that run to compare future versions against the same independent labels.
