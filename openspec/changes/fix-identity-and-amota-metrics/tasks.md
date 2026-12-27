# Tasks

## 1. Reference values

- [ ] 1.1 Write the generator script for the fixtures of design Decision 6. It drives the devkit's `TrackingEvaluation` and TrackEval's `Identity` at pinned versions. **Verify:** two runs give identical files, and the values for the examples of the spec equal the hand-derived ones.
- [ ] 1.2 Check in the fixtures with versions and commits. **Verify:** the fixtures contain each case that Decision 6 lists, and no code or data of the devkit or TrackEval.

## 2. IDF1

- [ ] 2.1 Add the overlap table and its matching as a module of `thresh-eval`, split into phase helpers. Test it against exhaustive matching on random tables, and for empty input and a pair exactly at the threshold. **Verify:** `cargo test -p thresh-eval` passes.
- [ ] 2.2 Rewrite `compute_idf1` on it and correct its documentation. Add the tests for all four scenarios of "IDF1 computation" and for the fixtures. **Verify:** the tests for fragments and swaps fail with the old code.
- [ ] 2.3 Rework `MotMetricsBuilder` (`ingest`, `snapshot`, `update`) and its module documentation. Compare it with `compute_idf1` after every frame on generated sequences. **Verify:** both scenarios of "Incremental IDF1" have a test.
- [ ] 2.4 Use `ingest` and one `snapshot` per batch in `crates/thresh-viz/src/app.rs`. **Verify:** `cargo test -p thresh-viz` passes, a test counts one matching when a recording is loaded, and the matching at 100 targets and 1000 tracks is timed.

## 3. AMOTA and AMOTP

- [ ] 3.1 Add the matcher of Decision 3, point 2, with tests for a kept match, an ID switch, and most pairs before smallest distance. **Verify:** `match_frame` and the MOTA tests are unchanged.
- [ ] 3.2 Replace `compute_amota` as in Decisions 3 and 4, with `AmotaParams`, `Amota`, `AmotaError` and the helper for mean scores. **Verify:** each scenario of "AMOTA computation for 3D tracking" and "Track scores for AMOTA" has a test, and the fixtures agree within 1e-9.

## 4. Report and driver

- [ ] 4.1 Extend `ClassReport`, `EvalReport`, the table and `per_class.rs` as in Decision 5. **Verify:** each scenario of "Evaluation report generation" and "Per-class MOT metrics" has a test, including a JSON report from before this change.
- [ ] 4.2 Pass uniform scores in `eval-nuscenes` and print the note. **Verify:** it compiles with `--features nuscenes-eval`, and a unit test without the dataset covers the report and the note.

## 5. Documentation

- [ ] 5.1 Measure IDF1 again for `docs/eval/flight-data-training-pipeline.md`. Mark the nuScenes mini values in `docs/eval/automotive-tracking.md` as the old definition and rewrite its scope note on AMOTA. **Verify:** no document gives an old IDF1 without saying so.
- [ ] 5.2 Update `CHANGELOG.md` under `[Unreleased]`, with the breaking changes. Mark the two rows as resolved in `docs/analysis/spec-code-audit-2026-12.md`, and narrow the row on the report to HOTA. Correct the IoU comment in `hota.rs`. **Verify:** `grep -rn "Simplified: compute MOTA\|mirroring .compute_idf1" crates` prints nothing.

## 6. Integrated verification

- [ ] 6.1 Run the CI lanes locally. **Verify** that each passes:
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`, and the same with the stable toolchain of CI
  - `cargo test --workspace --exclude thresh-py`, and the same with `--no-default-features`
  - `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps`
  - `openspec validate --all --strict --no-interactive`
- [ ] 6.2 Run all benchmark scenarios of the CI gates, ADS-B included. **Verify:** each passes with no edited baseline, and the pull request lists old and new IDF1.
- [ ] 6.3 Map every scenario of the deltas to its test in the pull request. **Verify:** no scenario is unmapped.

## Workflow follow-up

- After the merge, archive the change in a separate pull request.
- The SonarCloud gate can only be read on the pull request: it must report no new `rust:S3776` issue.
