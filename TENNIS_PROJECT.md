# Tennis Match Intelligence | Codex project brief

## Start here

Work with Gil on a five-week, part-time project called tennis-match-intelligence. Gil studies statistics and data science, played competitive tennis, trained a tennis image classifier in PyTorch and worked with YOLOv8 and geospatial data. Explain decisions so he can defend them in interviews. Keep progress in the repo so another Codex session can pick up the work.

**First request: implement Milestone 1 below, run the tests and demonstrate the output.** Read existing project instructions and inspect the workspace first. Preserve existing work. If starting from an empty folder, initialize a local Git project. Keep it local and private. No remote publishing, paid compute or uploads of player footage without explicit approval.

## Product and user

A match strategy coach watches entire matches to advise players. A potential pilot coach may have around eight clients and existing footage. Access, consent, recording conditions, labels and coach participation are unconfirmed. The initial user is a coach looking for tactical patterns and specific video examples. Focus on singles strategy. Save biomechanics, spin estimation and line calling for future research.

**Target workflow:** Open a fixed-camera match, identify points, review uncertain shots, correct mistakes, select a tactical question and jump directly to the rallies behind the answer. Export a verified CSV and short report. Keep the original model predictions separate from human corrections.

**First useful question:** After a serve to a particular location, what return did the opponent play, and did the server get a forehand on the next shot? Show the sample size, missing labels and clickable evidence. Report unreturned serves separately. A coach should be able to find counterexamples too.

## Milestone 1 | Build a testable data pipeline

1. Create a minimal Python package under src/tennis_intelligence, pyproject.toml, tests, README, .gitignore and PROGRESS.md. Ignore raw footage, extracted frames, annotations, client data, model weights, databases, secrets and generated outputs. Commit only synthetic test fixtures or appropriately licensed examples. Use few dependencies. No GPU, database server or web framework required yet.
2. Implement a command-line importer for local F³Set tennis JSON. Inspect the actual schema if available. Accept a split name and optional match filter. Preserve the original label, source video identifier, clip frame bounds, event frame, FPS, near/far identity, score fields, outcome and source split. Decode player, court zone, shot type, forehand/backhand, technique, direction and approach. Preserve unknown codes and explain missing fields. Treat placeholders as missing.
3. Produce shots.csv with one row per annotated event, clips.csv with one row per source clip and a human-readable summary. Include frame and clip-relative time. Only derive absolute timestamps after verifying frame conventions and source FPS. A clip can contain a first-serve fault or partial rally. Do not assume one clip equals one completed point. Keep point IDs and point winners unknown until verified.
4. Include an original synthetic fixture that runs offline. Cover a body serve, crosscourt backhand return, server forehand, a separate fault, swapped player ends and an unknown label. Test event order, frame conversion, missing fields, malformed input, identities, duplicate handling and summary denominators. Document a one-command demo and a test command. Execute both.
5. Demonstrate one tactical query using complete, eligible sequences only. Show numerator, denominator, exclusions and clip references. Clearly mark synthetic output. If local video is available, support opening one short permitted clip and inspect duration, resolution and frame rate. Otherwise document exactly what the next session needs.
6. When authorized public annotations are available, run a separate real-data check against the match below. If access fails, keep the offline demo working and record the failure. Never invent metrics or silently substitute synthetic results. End with changed files, commands, actual results, limitations and the next experiment in PROGRESS.md.

## Research and reproducibility

- [F³Set repository](https://github.com/F3Set/F3Set) and [tennis annotations](https://github.com/F3Set/F3Set/tree/main/data/f3set-tennis). Inspect train.json, val.json, test.json and videos.csv. The paper reports 114 professional broadcasts, 11,584 rally clips and 42,846 annotated shots. Labels mark racket contacts and categorical shot attributes. They do not supply continuous ball coordinates. Check the current branch, available weights, annotation conventions and terms before using them.
- [2019 Wimbledon final video](https://www.youtube.com/watch?v=TUikJi0Qhhw&t=357s) and [Tennis Abstract chart](https://www.tennisabstract.com/charting/20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic.html). The independent chart is not synchronized automatically. Prior inspection found 99 training clips and 21 validation clips totaling 458 events for this match. Recheck counts against the version used. This is a parser sanity check, never an independent test of pretrained accuracy.
- Match prefix: 20190714-M-Wimbledon-F-Roger_Federer-Novak_Djokovic. Validation clip suffix _8925_9152 at 25 FPS. Expected contact frames within the clip are 18, 41, 73 and 103. Federer serves to the body, Djokovic returns crosscourt with a backhand, Federer hits a crosscourt backhand and Djokovic makes a backhand error. Check video alignment visually before trusting timestamps.
- [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) for tactical data, [TennisProject](https://github.com/yastrebksv/TennisProject) for tracking and [Tennis Vision](https://github.com/philippdubach/tennis-vision) for integration ideas. Inspect dependencies, security and licenses before running third-party code. Keep research dependencies isolated. F³Set is intended for research and the Match Charting Project has noncommercial terms. Do not assume rights to redistribute footage or commercialize derived models. Track sources, versions and permitted uses.

## Five-week plan

| Week | Build | Completion check |
|---|---|---|
| 1 | Milestone 1, then one 30-second video baseline | View detections on a permitted clip and compare contacts with human timestamps. Distinguish label parsing from actual inference. |
| 2 | Interview the coach and label a small amateur pilot | Start with 20–30 points including faults and short rallies. Time the work before expanding toward 200–300 rallies. |
| 3 | Measure transfer to new cameras and players | Compare pretrained predictions with a fine-tuned head and selective fine-tuning if enough labels exist. Save errors and runtime. |
| 4 | Store verified points and shots in SQL and build tactical queries | Produce serve-plus-one, return direction and rally length reports with video links, counts and uncertainty. |
| 5 | Build a Streamlit review app and test with the coach | Compare manual and assisted review time, correction count and useful patterns on an unseen match. Provide a local demo and reproducible instructions. |

Budget roughly 15–25 hours per week. If tracking fails, ship manual tagging with automatic clip retrieval and tactical summaries. Add PostgreSQL, FastAPI, Docker and deployment only when the local workflow works and there is a clear need.

## Coach interview and data collection

Ask to see one permitted match alongside the coach’s finished report. Ask which AI tools he uses, what he corrects, what consumes the most time, which decisions matter, and whether he already records scores, timestamps or shot tags. Establish permission separately for analysis, model training and any public demo. For minors, arrange appropriate guardian permission. Use anonymous IDs and keep private data local. Work with synthetic examples until permission is clear.

Request a short representative sample before requesting full matches. Record angle, frame rate, lighting, obstructions and full-court visibility. Prefer a stationary elevated camera centered behind the baseline, ideally 1080p at 60 FPS. Test existing footage before requiring re-recording.

## Modeling decisions and risks

- Start with court geometry and player tracking, then contact detection and broad stroke classes. Evaluate YOLO, ByteTrack, OpenCV homography, a TrackNet-style ball tracker and F³ED separately. Only integrate components that help the coach. Avoid estimating airborne ball positions on the ground plane.
- Protect against domain shift. Evaluate professional and amateur footage separately. Group splits by match and session, hold out players and opponents where feasible, and document any overlap. With eight confirmed clients, consider five for training, one for validation and two for testing. Keep test matches untouched during tuning.
- Agree on shot definitions with the coach. Manually verify score, player identity across end changes, first and second serves, lets and subjective outcomes. Sample confident predictions as well as uncertain ones to find systematic mistakes. Track annotation time.
- Measure event precision, recall and F1 with a declared one-to-one temporal tolerance. Score classification macro F1 on matched contacts and separately measure end-to-end shot sequences, missed points, timestamp error, inference time and corrections per point. Use appropriate spatial metrics for detection and tracking. Initial stretch goals are 90% rally detection F1, 85% forehand/backhand macro F1, 80% direction macro F1 and 50% less review time. These are hypotheses to test.
- Control compute costs by processing short clips, caching predictions and measuring speed before a full match. Avoid excessive downsampling for ball tracking. Handle uncertain events explicitly to prevent cascading errors.
- Start with descriptive results and video evidence. Distinguish association from causation. If enough data accumulates, predict point wins using only information available at the prediction time. Compare logistic regression and XGBoost on held-out matches, check calibration and consider player and match random effects. Never leak final outcomes or future rally length into predictors.

## Definition of a useful prototype

The coach can verify shots, filter tactical patterns, watch supporting clips and export a report for one unseen match. Report what was automatic, what required correction, what was excluded and whether it saved time. Preserve a reproducible, permission-safe demonstration for interviews.
