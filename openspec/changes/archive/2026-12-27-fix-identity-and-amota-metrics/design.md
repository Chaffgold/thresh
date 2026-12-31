# Design

## Context

- `match_frame` pairs ground truth and tracks within one frame. MOTA, IDF1, HOTA and ANEES all use it. A pair is close enough if its distance is strictly below the threshold.
- `compute_idf1` and `MotMetricsBuilder::snapshot` add up the matches of `match_frame`. The result is the F1 score of the detections. It equals IDF1 only if no identity changes.
- `compute_amota` returns `compute_mot_metrics(...).0`. Nothing calls it. `FrameData`, tracks and the tracker have no confidence score; only detections do (`Detection3D::confidence`, `BoundingBox3D::score`).
- The builder is used by the dashboard, which calls `update` for each frame, also when it loads a recording.

**Effect on today's numbers**, measured on `develop` with a throwaway patch:

| Scenario | Old IDF1 | New IDF1 | ID switches |
|---|---|---|---|
| All 7 CI-gated scenarios (4 synthetic, 1 ballistic, 2 orbital) | 0.686 to 0.999 | identical | 0 |
| `eval-tracker`, 3 scenarios | 0.944 to 0.949 | identical | 0 |
| `scenarios/synth-low-pd.toml` | 0.8662 | 0.8428 | 1 |
| `scenarios/synth-maneuvering.toml` | 0.8316 | 0.8047 | 1 |

The ADS-B scenarios were not measured. They have no IDF1 baseline.

## Goals / Non-Goals

**Goals:**
- IDF1 as defined by Ristani et al. and computed by TrackEval.
- AMOTA and AMOTP that agree with the nuScenes devkit on the same input.
- No score that is silently a different score.

**Non-Goals:**
- A confidence score inside the tracker. This change takes scores from the caller; computing them from detection confidence belongs with the learned detector.
- A nuScenes submission. The devkit also filters by class range and interpolates ground truth; the driver does neither.
- Changes to MOTA, MOTP, HOTA, GOSPA or `match_frame`, or to any baseline.
- HOTA: the report uses one distance threshold and matches without the global alignment of TrackEval. This stays in the audit document. Only its module comment, which says IoU, is corrected here.

## Decisions

### 1. IDF1: one matching over the whole sequence

For each frame, every pair closer than the threshold adds one to the overlap count of that pair of identities. IDTP is the largest total overlap of a one-to-one matching. With G ground-truth and T track observations, IDFN = G − IDTP, IDFP = T − IDTP, and IDF1 = 2·IDTP / (G + T).

The overlap counts all close pairs, not only those that `match_frame` chose. TrackEval does the same. Using the chosen pairs would hide overlaps when two targets are near each other.

`hungarian_assignment` solves it with cost `max_overlap − overlap` and gate `max_overlap + 1`. All values are whole numbers, so the result is exact. Which of several equally good matchings it picks does not affect IDTP. Identities without any close pair stay out of the matrix.

Identities must be unique within a frame, as every metric here already assumes. Callers that join sequences keep identities distinct, as `eval-nuscenes` does.

### 2. The builder separates taking in a frame from reading

`MotMetricsBuilder` stores the overlap counts, which grow with the identities that were close to each other, not with the frames. `ingest(&frame)` updates counts only. `snapshot()` solves the matching. `update()` stays as `ingest` followed by `snapshot`. The dashboard uses `ingest` in its loop and `snapshot` once per batch of new frames.

Time of one matching, release build, targets each split into ten tracks: 0.3 ms for 20 targets and 200 tracks, 1.5 ms for 50 and 500, 7 ms for 100 and 1000. This was a favourable case without crossing overlaps. Solving separate groups on their own was faster, but it is not needed at these sizes.

`compute_idf1` and the builder share the overlap code, so they cannot drift apart.

### 3. AMOTA follows the nuScenes code where it differs from its README

The two do not agree in every point, and the code is the benchmark's official evaluation. The reference is `nuscenes-devkit` (`eval/tracking/algo.py`, `metrics.py`, configuration `tracking_nips_2019`) with `motmetrics` 1.4.0:

1. **Score of a track:** the mean of its box scores.
2. **Matching:** a target keeps its previous track while that track is closer than the threshold. The remaining pairs are matched with as many pairs as possible first and the smallest total distance second. This differs from `match_frame`, so AMOTA has its own matcher.
3. **Thresholds:** all tracks are matched once. The scores of the matches, without ID switches, are sorted in descending order; the k-th gives recall k / GT. The score threshold of each recall point is interpolated linearly, and the highest score is used below the first recall. Points above the highest recall are not reached.
4. **MOTAR** at each threshold is `max(0, 1 − (FN + IDS + FP − (1 − r)·GT) / (r·GT))` with r = matches without ID switches / GT.
5. **MOTP** is the mean distance of matches and ID switches.
6. A point that is not reached, or has no match, counts as 0 and as the distance threshold.

**What this means for ID switches.** With this r, MOTAR reduces to `max(0, 1 − FP / matches)`: ID switches cancel. They lower AMOTA only because they lower the highest recall. One target covered without a gap by ten successive tracks still has AMOTA 0.9. The documentation of `compute_amota` says so and points to IDF1.

*Alternative:* the README formula with ID switches counted in the recall. It is closer to the text, but its values would differ from those of the official evaluation.

### 4. No scores, no AMOTA

```rust
pub fn compute_amota(
    frames: &[FrameData],
    track_scores: &HashMap<u64, f64>,
    params: &AmotaParams,
) -> Result<Option<Amota>, AmotaError>;
```

One score per track is enough because of point 1. A helper computes the means from single observations. `Ok(None)` means that there is no ground truth. `Amota` holds `amota`, `amotp`, the number of recall points, how many were reached, and the number of different thresholds.

`AmotaParams::nuscenes()` gives 2 m, ground-plane distance, 40 points from 0.1. The distance can also be 3D for aerospace targets.

*Alternative:* treat missing scores as 1.0. It would give a number for every run, but that number describes one operating point and looks like a benchmark result.

### 5. Report

`ClassReport` gains `idf1`, `amota` and `amotp`; `EvalReport` gains `amota` and `amotp`. All five are `Option<f64>` and left out of the JSON when absent, as the GOSPA section is. `build_classed_report` keeps its signature and fills IDF1. `build_classed_report_with_scores` also fills AMOTA.

`eval-nuscenes` passes the score 1.0, which is what `NuScenesBridge` gives each annotation, and prints that the scores are uniform. The live `automotive-evaluation` spec asks this driver for AMOTA.

### 6. Independent reference values

`test-data/golden/evaluation/identity-amota.json` holds sequences with the values of the devkit's own `TrackingEvaluation` class and of TrackEval's `Identity`. The generator `python/scripts/gen_identity_amota_fixtures.py` names the exact versions and commits, as the other fixture generators there do. CI reads the fixtures only.

The sequences cover: fragments, swaps, crossing targets, misses, false tracks with low and high scores, equal scores, a case where keeping the previous match and matching anew differ, a case where most pairs and smallest distance differ, and generated random scenes. The examples of the spec are derived by hand as well.

An exhaustive matching over small random overlap tables checks IDTP without the Hungarian solver.

## Risks / Trade-offs

- **IDF1 values fall and look like a regression.** → The changelog and `docs/eval` say that the definition changed. Documents give old and new values where they can be measured.
- **The published nuScenes mini result (IDF1 0.9708 with 336 ID switches) cannot be measured again here,** because the dataset is not on this machine. → It is marked as the old per-frame definition. A new run stays a follow-up.
- **A long session with thousands of nearby false tracks makes reading IDF1 slow,** since the solver is cubic in the worst case. → Only identities with a close pair enter. A test measures the time at 100 targets and 1000 tracks.
- **AMOTA and MOTA of one report use different matching rules.** → Documented at `compute_amota` and `compute_mot_metrics`. Changing MOTA would alter every baseline.

## Found on the way, not part of this change

`scenarios/synth-cv-clean.toml` in the repository root fails its own MOTA baseline on `develop` (0.58 against 0.80). CI runs only the files in `crates/thresh-data/scenarios/`.

## For the maintainer to confirm

- **MD1** (Decision 3): AMOTA follows the nuScenes code, not the README text.
- **MD2** (Decision 4): without track scores there is no AMOTA.
- **MD3** (Decision 5): `eval-nuscenes` reports AMOTA with uniform scores and says so.
