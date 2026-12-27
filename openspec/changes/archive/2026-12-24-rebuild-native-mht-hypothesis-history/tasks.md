# Tasks

Groups 1–5 are **PR 2a**. Groups 6–10 are **PR 2b**. Group 11 was added later and is the **speed-up PR**, which comes between the two. With the archive PR that makes four pull requests. Every group leaves the workspace building and its tests passing. Paths are relative to the repository root. Run Cargo commands with `RUSTFLAGS=-Dwarnings`, as CI does. "The gate" means `PYO3_NO_PYTHON=1 bash scripts/check-native-reference-tests.sh`.

New functions stay at a cognitive complexity of 15 or less, using the phase-helper rule in `CLAUDE.md`.

## 1. PR 2a: decisions and starting point

- [x] 1.1 Record the maintainer's answers to MD1–MD5 in `design.md`, each with its date. If an answer differs from the recommendation, update the specs, design and tasks that the entry names before writing code. **Verify:** `grep -c "^\*\*Decided" openspec/changes/rebuild-native-mht-hypothesis-history/design.md` prints 5, and `openspec validate rebuild-native-mht-hypothesis-history --strict --no-interactive` passes.
- [x] 1.2 Rebase on `develop`. Check whether #176, #178, #179 and #180 have merged. If #176 has, confirm that this change's two `track-management` blocks still equal the live text apart from the added sentences, the added scenarios and the condition on "Single detection initialization". **Verify:** `openspec validate --all --strict --no-interactive` passes, and an archive run on a temporary copy, deleted afterwards, changes only the requirements named in `proposal.md`.

## 2. PR 2a: extend the exhaustive reference

- [x] 2.1 Move the 8 unit tests of `tests/support/mht_oracle.rs` into `tests/mht_reference.rs`, and the fixture builders into `tests/support/mht_fixtures.rs`, so that a second target can share the support module. Declare it with `#[allow(dead_code)]`. Rename the 8 manifest entries. **Verify:** `cargo test -p thresh-association --test mht_reference` reports 30 passed and 0 ignored, and the gate passes.
- [x] 2.2 Add the N-scan rule to the reference as a std-only replay over truncated enumerations, applied after every scan (design Decision 10). Add C6. Assert kept counts, committed decisions and final best scores for C1–C5 at N = 1 and N = 2 and for C6 at N = 1, 2 and 3, on both enumeration orders. **Verify:** `cargo test -p thresh-association --test mht_reference n_scan_rule` runs at least 3 tests, which reproduce the design's tables at atol 1e-10 plus rtol 1e-9.
- [x] 2.3 Add the crossing fixture with a std-only two-state filter per axis, checked against a second enumeration order. **Verify:** `cargo test -p thresh-association --test mht_reference crossing` passes with 13, 169, 1183 and 15,379 histories, best score 21.266217728563273 and gap 0.45454594295229356, in under 10 s in a debug build.
- [x] 2.4 Extend the `include_str!` source checks to the new support files. Update the module docs, which now assert the N-scan rule but still no native output. Add the new tests to the manifest and update the counts and descriptions in `docs/native-reference-tests.md`. **Verify:** the gate passes, and the documented total equals `grep -Evc '^(#|$)' scripts/native-reference-manifest.txt`.

## 3. PR 2a: make room for the new tree

- [x] 3.1 Turn `crates/thresh-association/src/mht.rs` into `mht/mod.rs` plus `mht/legacy.rs`, with the old code and its 9 tests unchanged and re-exported from `mht`. Add a doc note (not `#[deprecated]`) that the old tree is replaced in the next pull request. **Verify:** `cargo test -p thresh-association --lib mht` reports 9 passed, and `cargo check --workspace --all-targets` passes with no edit in `crates/thresh-tracker`.

## 4. PR 2a: ranked assignment and the hypothesis tree

- [x] 4.1 In `mht/kbest.rs`, implement the private assignment solver and the k-best search across parents. Commit it together with 4.2: without its caller, the library build fails under `-Dwarnings` as dead code. Unit tests:
  - the solver equals brute force on seeded random problems of up to 5 × 7, including forbidden cells and infeasible rows;
  - the k best children across several parents equal full enumeration for every k, on seeded problems without ties;
  - zero detections, fewer than k children, and an unlimited k;
  - the solution count is at most `H + k·M`.

  **Verify:** `cargo test -p thresh-association --lib mht::kbest` passes.
- [x] 4.2 In `mht/tree.rs`, add the interface of design Decision 2: `TrackModel`, `Innovation`, `MhtTreeConfig` with `validate()`, `TrackKey`, `ScanRecord`, `Leaf`, and `MhtTree` with `new`, `step`, `leaves` and `edit_track`. `step` is the phase sequence of Decision 3. Include shared states, new-track branches, commitment before k-best, and retirement. Document every public item, including the score terms, density units, gate, tie behaviour and storage bound. If a name changes, update Decision 2 and the migration table. **Verify:** `cargo clippy -p thresh-association --all-targets -- -D warnings` passes, no `allow(dead_code)` was added under `src/mht/`, and `cargo test -p thresh-association --lib mht::tree` passes tests for:
  - configuration rejection, each parameter separately, with λ_B = 0 accepted;
  - a non-finite detection scoring the same as its absence, and an innovation covariance that is not positive definite being infeasible;
  - a gated assignment that scores below a miss still being generated;
  - retirement ending the miss score;
  - the window records and the committed record giving the state after the scan of every assigned track, including one that retired inside the window;
  - every detection of a first scan with M = 49 detections having a kept single-birth hypothesis at k = 50 and λ_B < λ_FA;
  - `edit_track` changing the track in every leaf.
- [x] 4.3 Add storage and cost tests with a counting model: 200 scans at fixed N and k. **Verify:** `cargo test -p thresh-association --lib mht::tree::tests::storage` and `mht::tree::tests::cost` pass. After every scan the stored records are at most k × N and the live state count (a drop counter that includes the states held by records) does not grow. Predictions per scan equal the number of distinct track states that the leaves held before the scan.
- [x] 4.4 Add `benches/mht.rs` with a constant-velocity model on three axes, 10 targets at 20 m spacing, about 20 detections, k = 100 and N = 3. **Verify:** `cargo bench -p thresh-association --bench mht` runs, and the median per scan and the machine are recorded in the PR. If it exceeds 10 ms, stop and report before starting PR 2b.

## 5. PR 2a: native conformance and close-out

- [x] 5.1 Add the target `tests/mht_conformance.rs`. Its adapter implements `TrackModel` with its own filter and calls none of the oracle's helpers. After every scan it compares kept histories, scores, best history and committed decisions with the reference for C1–C5 (unpruned, N = 1, N = 2), C6 (N = 1, 2, 3) and the crossing fixture (unpruned, N = 1, 2, 3). **Verify:** `cargo test -p thresh-association --test mht_conformance` passes. Then change one score term temporarily and confirm that it fails; revert.
- [x] 5.2 In the same target, add one test for each remaining scenario:
  - history-dependent scores in C1 (−1.0471246793032758 and −2.230062255676194);
  - metres and kilometres;
  - C1 at k = 2 and k = 3, and C2 at N = 2 and k = 5 (3, 5, 5);
  - "Retaining top 50 hypotheses": the crossing fixture at k = 50 keeps 13, 50, 50 and 50. Its fourth scan has 650 feasible children, and the kept scores equal the 50 highest of their enumeration;
  - repeated runs of C4, which has ties;
  - the C4 birth at 5.0 present, absent and present again under the same key at N = 2.

  **Verify:** the same command passes, and every `mht-tracking` scenario that needs no tracker, including those of "Hypothesis tree maintenance" and "K-best pruning", is named in a test's doc comment.
- [x] 5.3 Protect the target: list its tests in the manifest, add it to `REQUIRED_TARGETS`, add one line to `valid_manifest_body`, and update the table in `docs/native-reference-tests.md`. State there that the generic tree is verified and the tracker does not use it yet. **Verify:** `bash scripts/check-native-reference-tests.sh --self-test` and the gate pass. Marking one test `#[ignore]` temporarily makes the gate fail; revert.
- [x] 5.4 Add a CHANGELOG entry under `[Unreleased]` → Added: the new tree, not yet used by the tracker. Leave the rustdoc warning on `AssociationStrategy::Mht` unchanged. **Verify:** `grep -n "not yet a working MHT" crates/thresh-tracker/src/tracker.rs` still matches.
- [x] 5.5 Run the full checks for PR 2a. **Verify** that each passes:
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace --exclude thresh-py`
  - `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps`
  - the gate
  - `openspec validate --all --strict --no-interactive`
  - `git diff --stat develop -- crates/thresh-tracker Cargo.lock` prints nothing

**PR 2a ends here. Merge it, and then the speed-up PR of group 11, before starting group 6. Do not archive the change.**

## 6. PR 2b: prepare the tracker without changing behaviour

- [x] 6.1 Start from `develop` with 2a merged, and with #179 merged or its state recorded. Extract the bodies of single-model prediction, the Kalman update, the padded observation matrix and birth initialisation into free functions that both paths can call. **Verify:** `cargo test -p thresh-tracker` passes with no edited test, `cargo test -p thresh-data benchmark --release` passes with no edited expected value, and the benchmark CLI prints identical metrics before and after the extraction for every scenario below. Record both outputs in the PR:
  - `cargo build -p thresh-data --bin thresh-data`, then `./target/debug/thresh-data run <file>` for each `crates/thresh-data/scenarios/synth-*.toml` and `ballistic-*.toml`
  - `cargo build -p thresh-data --features orbital --bin thresh-data`, then the same for each `orbital-*.toml`

## 7. PR 2b: switch MHT to the new tree

- [x] 7.1 Add the private module `crates/thresh-tracker/src/mht.rs` with the tracker's `TrackModel`: Cholesky-based innovation, births with measurement-noise covariance on measured components, lifecycle through `update_lifecycle`, retirement on Deleted, `history` cleared in tree states, and the NIS value of the last counted update in the state. The module has no caller until 7.3, so declare it with a commented `#[allow(dead_code)]`. **Verify:** `cargo clippy -p thresh-tracker --all-targets -- -D warnings` passes, and `cargo test -p thresh-tracker --lib mht::` passes unit tests for:
  - birth covariance under MHT for the Unknown, Ballistic (7-D) and Orbital heads, and unchanged Hungarian births;
  - a non-finite detection giving no birth and no assignment;
  - an innovation covariance that is not positive definite being infeasible, without a panic.
- [x] 7.2 Change the public API:
  - add `birth_density` to `AssociationStrategy::Mht`;
  - add `AssociationStrategy::validate()` and the documented panic in `new_cv_position_with_strategy`;
  - in that constructor, check the gate and the measurement noise when the strategy is MHT (design Decision 9). Hungarian and JPDA construction does not change;
  - make `association_strategy` private, with a getter.

  **Verify:** unit tests reject each invalid parameter by name, including a NaN gate, a negative gate, and a noise of 0 or NaN. An infinite gate is accepted, and a Hungarian tracker still accepts every one of those values. A `compile_fail` doctest shows that the field cannot be assigned. A test shows that an IMM tracker reports Hungarian. `cargo test -p thresh-tracker --doc` passes.
- [x] 7.3 Branch `step` and `step_classed` to the MHT path before prediction. Publish `tracks` from the best leaf, sorted by ID. Keep published history per ID and drop it when no leaf holds the ID. Remove `step_mht`, `build_mht_likelihoods`, the `HypothesisTree::new(100, 3)` fallback and the `#[allow(dead_code)]` of 7.1. **Verify:** `grep -n "allow(dead_code)" crates/thresh-tracker/src/lib.rs crates/thresh-tracker/src/mht.rs` and `grep -n "HypothesisTree\|build_mht_likelihoods" -r crates/thresh-tracker` print nothing, and `cargo test -p thresh-tracker` passes with `mht_dense_clutter_maintains_track` replaced in the same commit by 8.1's clutter test.
- [x] 7.4 Route `reclassify`, `nis_stats` and `reset_nis_stats` through the tree (design Decision 8). **Verify:** `cargo test -p thresh-tracker --lib mht::` passes tests that:
  - reclassify a track from 6-D to 7-D and then force a change of best hypothesis;
  - count 17 NIS samples on the clean target;
  - on the clean target with λ_FA = 5e-6, λ_B = 5e-7 and N = 5, report no track before scan 5, 2 samples after scan 5 and 17 after scan 20. Counting only the best hypothesis's newest update at each scan gives 16, so this is the test that catches that mistake;
  - count only later updates after a reset.
- [x] 7.5 Delete `crates/thresh-association/src/mht/legacy.rs` with its 9 tests and re-exports. **Verify:** `grep -rn "HypothesisTree" crates` prints nothing, and `cargo test --workspace --exclude thresh-py` passes.

## 8. PR 2b: tracker acceptance tests

- [x] 8.1 Add the target `crates/thresh-tracker/tests/mht_tracker.rs` with fixed seeds and these tests:
  - **clean target:** no track after scans 1 and 2. After scan 3, one confirmed track with 3 hits and age 2. One ID ever, and 20 hits at the end. This is the test for "Hit counts follow the reported history";
  - **withdrawn and restored:** λ_FA = 1e-8, λ_B = 2e-8, N = 3, k = 50, detections at scans 1, 3 and 4. Check the `TrackId`, `total_hits`, `age` and lifecycle after each scan: one tentative track, none, the same ID with 2 hits, then confirmed with 3 hits;
  - **deleted and restored:** the scene of "A deleted track is restored by a rival hypothesis": absent after scan 13, and back after scan 14, confirmed, with its original ID and 10 hits. The two hypotheses are 0.3 nats apart at scan 13, so confirm the scan numbers on the real implementation;
  - **repeatability:** the clutter scene run twice gives identical reported tracks after every scan, once IDs are mapped by order of first appearance;
  - **clutter:** the old test's scene, seed and settings with λ_B = 1e-7 per m³. One confirmed ID follows the target from its first confirmation to scan 40, with at least 36 hits and a final position error below 15 m;
  - **window too short:** N = 1 never reports a track;
  - **gap:** a confirmed track missed for 3 scans keeps its ID;
  - **deletion:** a vanished target's track ends no later than the head's coast limit, without clutter;
  - **classes:** `step_classed` births with class heads, and one 7-D ballistic track is held through the real reentry model with λ_FA of at most 1e-10 per m³;
  - **moving platform:** `step_with_ego` keeps one ID for a stationary object;
  - **empty first scan, and several births in one scan.**

  Write the clean-target and clutter tests after 7.2 and before 7.3, and confirm that both fail against the old path. **Verify:** `cargo test -p thresh-tracker --test mht_tracker` passes in under 30 s in a debug build, and the PR records the two failures on the old path.

  Note on the clean target: the test asserts age 3 after scan 3, not 2. A track has age 1 at its birth (`Track::new`) under every strategy, and the track of scan 3 was born at scan 1.
- [x] 8.2 Add two characterisation tests to that target, named `characterisation_*` and documented as not being requirements:
  - ten simultaneous targets of class Unknown, 200 m apart with a common velocity: 5 m noise, no clutter, λ_FA = 1e-6 and λ_B = 1e-7 per m³, N = 3, k = 50, 40 scans, fixed seed. Record the scan at which all are confirmed, and assert only that all ten are tracked at the end. Also record the result at 20 m spacing, without an assertion: 4 to 6 of 10 were confirmed in the review runs;
  - crossing targets in clutter over at least 10 seeds: MHT keeps both IDs in at least as many runs as Hungarian.

  **Verify:** the same command passes within the same 30 s. If either test fails, report the measured values to the maintainer instead of loosening the assertion.
- [x] 8.3 Protect the target in the manifest, `REQUIRED_TARGETS`, `valid_manifest_body` and `docs/native-reference-tests.md`. **Verify:** the self-test and the gate pass.
- [x] 8.4 Add an MHT case (10 targets, 10 clutter detections, k = 100, N = 3) to `crates/thresh-tracker/benches/tracker_step.rs`. **Verify:** `cargo bench -p thresh-tracker --bench tracker_step -- mht` runs, and the median is at most 10 ms per scan on the machine recorded in the PR. If it is not, report before merging.

## 9. PR 2b: documentation

- [x] 9.1 Replace the "Warning: not yet a working MHT" rustdoc on `AssociationStrategy::Mht` with usage documentation that covers every item of this list:
  - density units, and suggested starting values: the real clutter density, and a birth density of 0.01 to 0.1 of it;
  - the score condition for starting a track, and the N = 1 example that never starts one;
  - the smallest `k_best` for a given number of detections per scan;
  - the limit on simultaneous targets, with class and spacing;
  - the honest-noise requirement, and the upper limit on λ_FA that the noise implies, with the 100 m example;
  - scan cost growing with the number of clutter detections;
  - no tuned settings for the ballistic and orbital heads;
  - empty scans, withdrawn and restored tracks, and no IMM;
  - `gate_threshold` and `measurement_noise` not being checked again after construction.

  Document `tracks` as a view under MHT: edits to it are lost at the next scan, and `reclassify` is the supported edit. Update the NIS and strategy docs that mention MHT. **Verify:** `grep -rn "not yet a working\|rebuild is planned" crates` prints nothing, `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps` passes, and the PR description quotes the rustdoc sentence for each list item.
- [x] 9.2 Update `CHANGELOG.md` under `[Unreleased]`: the breaking changes with the migration table of `design.md`, the old and new test, and the *Amended* and *Corrections* notes about native MHT, which now say that the rebuild resolved them. Also correct the migration text of the bridge-wrapper bullet under *Removed* ("no working replacement yet") and the bullet under *Migration* ("the interim MHT gap"). Do not edit released sections. **Verify:** `git diff develop -- CHANGELOG.md` touches only `[Unreleased]`, every row of the migration table appears, and `grep -n "interim MHT gap\|no working replacement\|not yet a working MHT" CHANGELOG.md` prints nothing.
- [x] 9.3 Remove the statements that native MHT has an interim gap. Keep the IMM's remaining gap, the deferred maneuvering-detection requirement, wherever it is mentioned.
  - **Docs:** `docs/bridge-runtime.md`, `docs/bridge-testing.md` (two places), `docs/bridge-references.md` and `docs/bridge-detections.md`.
  - **Code and CI text:** the crate rustdoc of `crates/thresh-bridge/src/lib.rs`, the message printed by `crates/thresh-bridge/tests/run_boundary_tests.py`, and the comment on the Stone Soup boundary job in `.github/workflows/ci.yml`.
  - **Dated analysis:** append a dated resolution to the correction in `docs/analysis/advanced-methods-integration.md`, item "JPDA/MHT"; do not rewrite it. If #176 has merged, mark the `mht-tracking` entry of `docs/analysis/spec-code-audit-2026-12.md` as resolved.
  - **Reference docs:** update `docs/native-reference-tests.md`, including its sentence that neither reference certifies native MHT, and add a dated run record.

  **Verify:** `grep -rn "interim gap\|interim MHT\|not yet a working MHT\|no working replacement\|rebuild-native-mht-hypothesis-history" docs crates .github CHANGELOG.md` prints only lines about the IMM gap, dated history that is followed by its resolution, and past-tense references. List the remaining matches in the PR.

  Note: #176 had not merged when this was done (2026-12-24), so `docs/analysis/spec-code-audit-2026-12.md` does not exist on this branch. Its `mht-tracking` entry is still to be marked as resolved, in whichever of the two pull requests merges second.
- [x] 9.4 Add a dated note to `docs/analysis/advanced-methods-integration.md` at its three mentions of `murty-k-best-assignment` (the summary table, the P1 table and the proposed-changes list). It says that the MHT part is done, that a public reusable k-best API remains, for example for PMBM, and why `hungarian.rs` was not used (design Decision 3). **Verify:** `grep -n "murty-k-best-assignment" docs/analysis/advanced-methods-integration.md` shows the note at each mention.

## 10. PR 2b: integrated verification

- [x] 10.1 Run the CI lanes locally. **Verify** that each passes:
  - the checks of 5.5, except its last item; `git diff develop -- Cargo.lock` prints nothing
  - `PYO3_NO_PYTHON=1 cargo test --locked --workspace --exclude thresh-py --no-default-features`
  - `cargo test -p thresh-tracker --features parallel`, `--features streaming` and `--features learned-imm`
  - `cargo test -p thresh --features training-export`
  - `cargo test -p thresh-data benchmark --release`, with no edited expected value
  - the benchmark CLI runs of 6.1, with every scenario passing its regression check and the same metrics as before 6.1
- [x] 10.2 In the PR description, map every scenario of this change's deltas to the test that covers it, including the scenarios restated in MODIFIED blocks ("Expanding hypotheses at a new scan", "Retaining top 50 hypotheses"). Also map the unchanged live scenario "Extracting confirmed tracks". Map "Track identity across hypotheses" to the tracker test **withdrawn and restored** as well as to the tree test of 5.2. **Verify:** no scenario is unmapped except "Multi-sensor corroborated initialization", which is marked as existing and not implemented.
- [x] 10.3 Confirm the SonarCloud gate on the PR. **Verify:** it reports "Passed" with no new `rust:S3776` issue, and the link is in the PR.
  Result on #185 (2026-12-24): quality gate passed, no new issues, 99.4% coverage on new code. https://sonarcloud.io/dashboard?id=Chaffgold_thresh&pullRequest=185
- [x] 10.4 Repeat 1.2's check that the deltas apply to the current live specs. **Verify:** the trial archive on a temporary copy succeeds, and `openspec validate --all --strict --no-interactive` passes there.

**PR 2b ends here.**

## 11. Speed-up pull request (between 2a and 2b)

Target: a median of at most 10 ms per scan at about 50 detections on the maintainer's machine, and as low as reasonable at 100, with identical results (design Decision 13). Nothing outside `crates/thresh-association`, `CHANGELOG.md` and this change is touched.

- [x] 11.1 Extend `benches/mht.rs` to about 20, 50 and 100 detections per scan. Profile the tree of PR 2a at each size and record the split in design Decision 13. **Verify:** `cargo bench -p thresh-association --bench mht` prints a median for each of the three cases.
- [x] 11.2 In `mht/kbest.rs`, search over tracks only with implicit private columns, trim the queue to the children still needed, and reject subsets by their score bound before solving them. **Verify:**
  - `cargo test -p thresh-association --lib mht::` passes, including the unedited tests of `mht/tree.rs`;
  - `cargo test -p thresh-association --test mht_conformance --test mht_reference` passes, and `git diff --stat 692ca14 -- crates/thresh-association/tests crates/thresh-tracker Cargo.lock` prints nothing.
- [x] 11.3 Keep the previous ranking as a test-only reference in `mht/kbest/reference.rs`. Compare choices, order and score bits on at least 500 seeded problem sets: detections without tracks, exact ties within and between parents, zero tracks, zero detections, k = 1, k beyond the number of children, near-overflow values and filtered parents. Keep the comparisons with full enumeration and the solution bound `H + k·M`. Also test that the score bound is never below the best score, and that it avoids most solutions. **Verify:** `cargo test -p thresh-association --lib mht::kbest` passes. Then remove the rounding margin temporarily and confirm that a test fails; revert.
- [x] 11.4 Measure before and after on the same machine and record the medians in design Decision 13. Update "Limits" in the rustdoc of `MhtTree` and the entry under `[Unreleased]` in `CHANGELOG.md`. **Verify:** the medians at about 20 and 50 detections are at most 10 ms.
- [x] 11.5 Run the checks for this pull request. **Verify** that each passes:
  - `cargo fmt --all -- --check`
  - `cargo clippy -p thresh-association --all-targets -- -D warnings`, and the same with `cargo +1.101.0`
  - `cargo test -p thresh-association`
  - the gate
  - `RUSTDOCFLAGS=-Dwarnings cargo doc -p thresh-association --no-deps`
  - `openspec validate --all --strict --no-interactive`

**The speed-up PR ends here.**

## Workflow follow-up

- After PR 2b merges, open a separate archive PR from `develop` with `openspec archive rebuild-native-mht-hypothesis-history`.
- In that PR, edit the Purpose of `openspec/specs/mht-tracking/spec.md` by hand:
  - replace "expanded at each scan with new-track and false-alarm options and scored by cumulative log-likelihood" with "expanded at each scan with new-track and false-alarm options and scored by a cumulative log-likelihood ratio";
  - replace "N-scan pruning that merges hypotheses agreeing on older associations while preserving recent ambiguity" with "N-scan pruning that commits the best hypothesis's older decisions and removes the hypotheses that disagree".

  OpenSpec does not apply a delta Purpose to an existing capability.
- Confirm that `track-management` still contains #176's wording and that `openspec validate --all --strict --no-interactive` passes.
- Propose clustering, analytic IMM tracks under MHT, or `murty-k-best-assignment` as separate changes if the maintainer wants them.
