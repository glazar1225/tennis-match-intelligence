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
