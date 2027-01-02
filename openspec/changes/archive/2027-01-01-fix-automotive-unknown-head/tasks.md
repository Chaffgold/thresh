# Tasks

Paths are under `crates/thresh-tracker/` unless stated.

## 1. Find the cause

- [x] 1.1 Measure `eval-nuscenes` on `v1.0-mini` for versions between the June run and `develop`.
  - **Verify:** the last version before #133 gives 336 ID switches, #133 gives 958.
- [x] 1.2 Put the old process noise back on `develop`, for all heads and for the `Unknown` head alone.
  - **Verify:** the numbers are in design.md, "Cause, measured".

## 2. Fix

- [x] 2.1 Add `TrackHead::automotive_unknown` and `HeadRegistry::automotive` in `src/heads.rs`, and use the registry in `MultiObjectTracker::new_automotive_enu`.
  - **Verify:** unit tests `automotive_registry_replaces_only_the_unknown_head`, `automotive_unknown_head_is_road_scale` and `only_the_automotive_tracker_has_the_automotive_unknown_head`.
- [x] 2.2 Test the two behaviours of the requirement: static objects 6 m apart keep their identities with 0.3 m noise, and an object at 40 m/s is one track.
  - **Verify:** the first test fails with the aerospace head, the second with the values tuned for static objects, and the first also fails when the constructor does not use the registry.
- [x] 2.3 Correct the comment on `preexisting_heads_default_to_cv_model`.

## 3. Measure

- [x] 3.1 `eval-nuscenes` on `v1.0-mini` with σ = 0 and 0.3 m.
  - **Verify:** 0.9381 / 56 and 0.8928 / 895 (MOTA / ID switches).
- [x] 3.2 The nine CI benchmark scenarios, the four root scenarios and `eval-tracker`.
  - **Verify:** identical to `develop`.

## 4. Document and validate

- [x] 4.1 `docs/eval/automotive-tracking.md`, `docs/automotive/getting-started.md`, `CHANGELOG.md`.
- [x] 4.2 Workspace tests, clippy with the default toolchain and 1.101.0, rustfmt, rustdoc, `openspec validate --all --strict`.
