# Proposal

## Why

Two scores that `thresh-eval` reports are not what their names say.

- **IDF1** should tell how well a tracker keeps one identity per target. `compute_idf1` and `MotMetricsBuilder` count matches frame by frame, as MOTA does, and never look at identities across frames. A target that is covered by three successive tracks scores a perfect 1.0.
- **AMOTA** should average a recall-normalised MOTA over many confidence thresholds. `compute_amota` ignores its thresholds and returns plain MOTA. AMOTP does not exist, although the spec requires it. The code comment says that the two are equal when all scores are equal; they are not (0.925 against 0.95 in the example of the spec).

The live spec already asks for the real definitions, so a reader who trusts it draws the wrong conclusion from the numbers.

## What Changes

- IDF1 comes from one optimal one-to-one matching of ground-truth trajectories to tracks over the whole sequence.
- The dashboard's incremental builder gives the same IDF1 as the batch function. It adds a way to take in a frame without computing the scores, so that loading a recording solves the matching once and not once per frame.
- **BREAKING** `compute_amota` takes a confidence score per track and returns AMOTA and AMOTP as the nuScenes tracking code computes them. Without scores there is no AMOTA: it is absent from the report, never 0 and never MOTA.
- **BREAKING** `ClassReport` gains IDF1, AMOTA and AMOTP, and `EvalReport` gains the class-averaged AMOTA and AMOTP. Reports written before this change still load.
- `eval-nuscenes` reports AMOTA and AMOTP. Its detections come from the annotations and all have the score 1.0, so the output says that the scores are uniform.
- Reference values from the nuScenes devkit and TrackEval are checked in as fixtures. Python is needed to regenerate them, not to run the tests.
- Published IDF1 values are measured again, or marked as the old per-frame definition where the data is not available.

No baseline changes: IDF1 is identical in all seven benchmark scenarios that the synthetic, ballistic and orbital CI gates run.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `evaluation-metrics`: exact definition of IDF1, of AMOTA and AMOTP, and of what a report holds when there are no scores.
- `automotive-evaluation`: per-class identity metrics, and AMOTA of the nuScenes driver with uniform scores.
- `track-dashboard`: the cost rule separates taking in a frame from reading IDF1.

## Impact

- **Code:** `crates/thresh-eval` (`metrics.rs`, `builder.rs`, `per_class.rs`, `report.rs`, two new modules), `crates/thresh-viz/src/app.rs`, `crates/thresh/src/bin/eval-nuscenes.rs`.
- **Callers of IDF1 without a code change:** `thresh-data` benchmarks, `eval-tracker`, the integration and OTHR tests. Their IDF1 falls wherever a target changes track.
- **API:** `compute_amota` has no caller outside its own module. Code that builds `ClassReport` or `EvalReport` with a struct literal needs the new fields.
- **Dependencies:** none added.
- **Docs:** `docs/eval/*`, `CHANGELOG.md`, `docs/analysis/spec-code-audit-2026-12.md`.
