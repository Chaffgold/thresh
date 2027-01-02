# Tasks

Paths are under `crates/thresh-data/` unless stated.

## 1. Find the causes

- [x] 1.1 Correct the units and the speed of the flights separately, and measure.
  - **Verify:** the table in design.md, "Context".

## 2. Repair

- [x] 2.1 Convert truth and detections to ENU with one method in `src/benchmark.rs`; split the runner into loading, binning and tracking.
  - **Verify:** `adsb_truth_and_detections_share_one_frame` passes, and fails with truth in degrees.
- [x] 2.2 Return trajectories in ICAO24 order in `src/adsb.rs`, and document the units.
  - **Verify:** `ground_truth_is_in_icao24_order` passes, and fails with a hash map.
- [x] 2.3 Add `src/adsb_fixtures.rs` and `src/bin/gen_adsb_fixtures.rs`, and replace both JSON files.
  - **Verify:** the three tests of `adsb_fixtures` pass; `stated_velocity_matches_the_positions` fails on the old files.

## 3. Gates

- [x] 3.1 Calibrate and set the baselines and the gate in both manifests, and correct the comments.
  - **Verify:** `calibrate_adsb_baselines` prints the numbers in design.md, Decision 5.
- [x] 3.2 Test that the scenarios pass, repeat exactly and fail for a mistuned tracker.
  - **Verify:** `committed_adsb_scenarios_track_every_aircraft`, `adsb_benchmark_repeated_runs_identical` and `adsb_baselines_catch_a_mistuned_tracker`.
- [x] 3.3 Shuffle the detections of each second, and measure wrong associations in a scratch copy.
  - **Verify:** `adsb_detections_arrive_in_varying_order`, and the table in design.md, Decision 3.
- [x] 3.4 Run all tests of the crate in the ADS-B job of `.github/workflows/ci.yml`, not only the library tests.

## 4. Document and validate

- [x] 4.1 `CHANGELOG.md`.
- [x] 4.2 Workspace tests, clippy with the default toolchain and 1.101.0, also with the `adsb` feature, rustfmt, rustdoc, `openspec validate --all --strict`.
