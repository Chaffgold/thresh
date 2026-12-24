# Tasks

Paths are under `crates/thresh-tracker/` unless stated. Commands use at most three build jobs.

## 1. Reproduce

- [ ] 1.1 Add `tests/imm_class_births.rs`: every class with a head of at least 6D, through `cv_ca`, `cv_ctrv` and `cv_ca_ctrv_ct`, with assertions on the tracking result.
  - **Verify:** before the fix, the ballistic cases fail with a matrix shape panic and the 6D classes pass.
- [ ] 1.2 Check the neighbouring paths for the same fault: reclassification of IMM tracks to and from the ballistic class, JPDA and MHT association in an IMM tracker, a custom `HeadRegistry`, and the ECEF, great-circle, stereographic and recentred-ENU trackers.
  - **Verify:** findings are recorded in design.md, "Related findings".

## 2. Decide and measure

- [ ] 2.1 Measure a ballistic target through each stock bank with the restricted birth prior, against the single-model 7D head on the same data: confirmation scan, hits, identities, RMS errors and covariance conditioning.
  - **Verify:** the numbers are in design.md, "Measured behaviour".

## 3. Fix

- [ ] 3.1 In `src/tracker.rs`, restrict the head's birth moments to the common state when the tracker has an IMM bank (helper `restrict_to_imm_common`), for both the track and `ImmFilter::new`.
  - **Verify:** `cargo test -p thresh-tracker --test imm_class_births` passes; with the restriction disabled, 9 of its 10 tests fail.
- [ ] 3.2 Refuse a head shorter than the common state with a panic that names the class and the dimensions.
  - **Verify:** `head_shorter_than_common_state_is_rejected_at_birth` and the helper's unit tests pass.
- [ ] 3.3 Tests of the result: birth moments equal the head's leading block; an exo-atmospheric ballistic arc in every stock bank; a reentry arc in `cv_ca` and in a custom CA + reentry bank; reclassification; a custom 8D head; the learned-IMM tracker under `--features learned-imm`.
  - **Verify:** `cargo test -p thresh-tracker` and the same with `--features parallel`, `--features streaming` and `--features learned-imm`.
- [ ] 3.4 Rustdoc on `new_imm_position`, `new_imm_position_learned`, `step_classed` and `reclassify`; `CHANGELOG.md` under `[Unreleased]`.
  - **Verify:** `RUSTDOCFLAGS=-Dwarnings cargo doc -p thresh-tracker --no-deps` passes.

## 4. Validate

- [ ] 4.1 `cargo fmt --all -- --check`; `cargo clippy -p thresh-tracker --all-targets -- -D warnings` with the default toolchain and with 1.101.0.
- [ ] 4.2 `cargo test -p thresh-data benchmark --release`: the expected values are unchanged.
- [ ] 4.3 `openspec validate --all --strict --no-interactive`, and a trial archive on a temporary copy.
