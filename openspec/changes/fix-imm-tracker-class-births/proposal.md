# Proposal

## Why

An IMM tracker (`MultiObjectTracker::new_imm_position`, and the learned variant) panics when a ballistic-classified detection starts a track. `birth_track` builds the 7D reentry state `[x, vx, y, vy, z, vz, β]` of the ballistic head and hands it to `ImmFilter::new`, which accepts moments in the bank's 6D common state only. Every stock bank fails, with a matrix shape error from inside `nalgebra` that names neither the class nor the cause.

`reclassify` already documents the intended rule for IMM tracks ("the bank owns the common 6D space", only the class tag changes), but births do not follow it, and `track-management` says nothing about IMM trackers.

## What Changes

- In an IMM tracker, a new track takes its class head's birth state and covariance **restricted to the common state** `[x, vx, y, vy, z, vz]`. The ballistic head's β is not carried by the track. Heads that are already 6D are unaffected: their birth moments are bit-identical to before.
- A birth from a head with fewer than six state components, which cannot seed the bank, panics with a message that names the class and the dimensions. It panicked before too, with a shape error.
- `track-management` gains one requirement, "IMM tracker class births", that states this rule and the reclassification rule that already held.
- Rustdoc on `new_imm_position`, `new_imm_position_learned`, `step_classed` and `reclassify` states the rule.

Not changed: Hungarian, JPDA and MHT association; the head definitions; every single-model (non-IMM) tracker path; the IMM bank itself (`thresh-filter`); dependencies.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `track-management`: one ADDED requirement, "IMM tracker class births". No existing requirement is modified.

## Impact

- Code: `crates/thresh-tracker/src/tracker.rs` (birth path, one helper, rustdoc).
- Tests: new `crates/thresh-tracker/tests/imm_class_births.rs`; a small unit-test module for the helper.
- Behaviour: ballistic-classified detections, and custom heads longer than 6D, now start tracks in an IMM tracker instead of panicking. No working configuration changes its results.
- Docs: `CHANGELOG.md`.
