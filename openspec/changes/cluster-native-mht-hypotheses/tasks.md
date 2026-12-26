# Tasks

One pull request. Every group ends in a state in which the workspace builds and its tests pass. Paths are relative to the repository root. Run Cargo commands with `RUSTFLAGS=-Dwarnings`. "The gate" means `PYO3_NO_PYTHON=1 bash scripts/check-native-reference-tests.sh`.

New functions stay at a cognitive complexity of 15 or less, using the phase-helper rule in `CLAUDE.md`. No existing assertion, expected value or fixture value is loosened. If one fails, report the measured value.

## 1. Extend the exhaustive reference

- [x] 1.1 Add the fixtures C7 (two separate groups), C8 (meeting groups) and C9 (joining birth) to `crates/thresh-association/tests/support/mht_fixtures.rs`, with the values of the spec scenarios. In `tests/mht_reference.rs`, assert the hypothesis counts of the spec's table and the final best scores of design Decision 8 without pruning and at N = 1 and N = 2, on both enumeration orders. For C7, assert that the maximum score is the sum of C2's and C3's. Add the tests to the manifest. **Verify:** `cargo test -p thresh-association --test mht_reference` passes in under 30 s in a debug build, and the gate passes.

## 2. Share the scan code

- [x] 2.1 Move `ScanWork` and its helpers from `mht/tree.rs` to `mht/scan.rs`, so that one scan serves several lists and one list advances with a subset of the detections. Add `score` to `TrackRecord`. `MhtTree` keeps its public behaviour. **Verify:** `cargo test -p thresh-association` passes, and `git diff develop -- crates/thresh-association/tests/mht_conformance.rs crates/thresh-association/src/mht/kbest` prints nothing. Existing unit tests of `tree.rs` are not edited, except where a moved private name forces it.
- [x] 2.2 Add a unit test that, after every scan, the score of a hypothesis equals its parent's score plus the terms in its newest record. **Verify:** `cargo test -p thresh-association --lib mht::` passes.

## 3. The clustered tree

- [x] 3.1 In `mht/cluster.rs`, merge lists into their k best combinations and join their windows by scan (design Decision 4). Unit tests:
  - the merged scores equal the k highest of all combinations, on at least 200 seeded cases with 1 to 4 lists, ties included, for several k and without a limit;
  - windows that start at different scans;
  - tracks in the order of `Leaf::tracks`;
  - a combination with a non-finite score is dropped, and the best one survives.

  **Verify:** `cargo test -p thresh-association --lib mht::cluster` passes.
- [x] 3.2 In the same file, split a list on its kept decisions. Unit tests:
  - a detection in two gates that no kept hypothesis assigns links nothing;
  - a detection that is a false alarm in every hypothesis becomes a part with one hypothesis;
  - a track born in one hypothesis stays with its detection;
  - a track that retired in one hypothesis stays in the part, with its records;
  - duplicates are removed, and the parts are ranked;
  - a list that is one component keeps its records without copying them.

  **Verify:** the same command passes.
- [x] 3.3 In `mht/forest.rs`, add `MhtForest` and `MhtCluster` with the interface of design Decision 1. Reuse the union-find helpers of `jpda.rs`. Document every public item, including the meaning of `Leaf::score` in a cluster, the storage bound, the limits and the invariant on addresses. Unit tests:
  - `step` returns a record for every t > N, also for an empty scene;
  - a cluster disappears when its last scan is committed;
  - 60 detections in a first scan with k = 2 give 60 clusters, each with a birth hypothesis;
  - 200 scans at fixed N and k: at most k × N records per cluster, the bound on the number of clusters, and a live state count that does not grow;
  - one prediction per distinct state over all clusters;
  - an unusable detection adds nothing to a score;
  - a merged list is limited before the scan is expanded, seen in the number of assignment problems solved.

  **Verify:** `cargo test -p thresh-association --lib mht::forest` passes, and `cargo clippy -p thresh-association --all-targets -- -D warnings` passes, also with `cargo +1.101.0`.

## 4. Conformance of the clustered tree

- [x] 4.1 In `tests/mht_conformance.rs`, run `MhtForest` over C1–C5 (no pruning, N = 1, 2), C6 and the crossing fixture (no pruning, N = 1, 2, 3) and C7–C9 (no pruning, N = 1, 2). After every scan, compare all combinations of the lists with the reference: histories, scores, best history and committed decisions. For C7–C9, also assert the list lengths of design Decision 8. Existing tests are not edited. Correct the module docs, which still say that the tracker does not use the tree. **Verify:** `cargo test -p thresh-association --test mht_conformance` passes in under 60 s in a debug build.
- [x] 4.2 Add the comparison of `MhtForest` with `MhtTree` on generated scenes (design Decision 2), in the ranges given there, on at least 300 scenes, each stopped at 2,000 hypotheses. Compare histories, current tracks, scores and committed decisions after every scan. A scene may end early only at a commitment that is tied within 1e-9, and at most 1% of the scenes may do so. Require at least 20 each of: merges of clusters, scans after which two tracks of one cluster are in two, births that were kept, scans in which only some hypotheses had retired a track, and edits. Add scenes if a count is too low. **Verify:** the same command passes, and the test prints the counts.
- [x] 4.3 Add tests with a limit:
  - k = 2, 3, 5 and 8 on generated scenes: every combination is in the exhaustive enumeration with the same score and starts with the committed decisions, and no list exceeds k;
  - two runs with merging, splitting and ties give the same clusters in the same order.

  **Verify:** the same command passes.
- [x] 4.4 Show that the tests can fail. Temporarily leave out the merge of two clusters that share a detection, and separately leave out the link between a birth and its detection. Each defect must fail a test of 4.1 or 4.2. Revert both. Add the new tests to the manifest. **Verify:** the names of the failing tests are recorded for the pull request, `git status` is clean after the commit, and the gate passes.

## 5. Switch the tracker

- [x] 5.1 Move `Hypotheses` in `crates/thresh-tracker/src/mht.rs` to `MhtForest`: report, histories, `edit_track`, NIS statistics, and the reset by `MhtForest::scan()`. In existing unit tests, change only how they reach the hypotheses. Add unit tests with two separate targets:
  - the sample count is the sum of those of two trackers with one target each, and so is the sum of the samples up to rounding, and a reset ends the count for both;
  - reclassifying one leaves the other unchanged;
  - a track that ended is forgotten while the other continues;
  - a reset in a scene without clusters excludes nothing later.

  **Verify:** `cargo test -p thresh-tracker` passes, and `git diff develop -- crates/thresh-tracker/tests/mht_tracker.rs` prints nothing at this point.
- [x] 5.2 Add two acceptance tests to `crates/thresh-tracker/tests/mht_tracker.rs` for the scenarios "Fifty targets appear together" and "Twenty targets in clutter", with seed 42, and one for two formations that pass each other and keep their IDs. Update the comments there that say that one list covers the scene. Add the tests to the manifest. **Verify:** `cargo test -p thresh-tracker --test mht_tracker` passes in under 30 s in a debug build, the gate passes, and the two scenario tests fail against `develop`'s tracker. Recorded: there, 14 of 50 targets were confirmed after scan 40, and all 20 targets in clutter only at scan 24. The clustered tracker confirmed all at scans 7 and 4.

## 6. Time per scan

- [x] 6.1 Add the case of design Decision 7 to `crates/thresh-tracker/benches/tracker_step.rs`: 50 Aircraft in a line 400 m apart, 20 false alarms per scan, k = 50, N = 3. It prints the median, the longest scan and the number of confirmed tracks. **Verify:** `cargo bench -p thresh-tracker --bench tracker_step -- mht` prints medians of at most 10 ms for the existing case and at most 20 ms for the new one, and `cargo bench -p thresh-association --bench mht` prints at most 10 ms at about 20 and 50 detections. Record medians, longest scans, machine and load in design Decision 7. If a budget is exceeded, report before going on.

- [x] 6.2 Decide pairs of a track and a detection that one component of the residual places outside the gate without computing the full distance (design Decision 7). Add a unit test that the gated detections do not change. **Verify:** `cargo test -p thresh-tracker --lib mht::` passes, the reports of short runs with several classes, gates and limits are bit for bit those from before, and the new times are in design Decision 7.

## 7. Documentation

- [x] 7.1 Measure on the finished tracker, with four seeds, the scenes of the table under "Limits" in the rustdoc of `AssociationStrategy::Mht`, the 50- and 100-target scenes of design "Context", and the `k_best` examples. Update the rustdoc:
  - `k_best` limits each group; its minimum is the detections that one group receives in a scan plus one;
  - what links two targets, and that wide gates of young tracks link distant ones;
  - the table with the new values, and that a close group still competes;
  - time per scan with the number of targets, and the longest scans seen;
  - storage per cluster.

  Remove the sentences that say that one list covers the scene. Use only measured values. **Verify:** `grep -rn "One list of hypotheses covers\|not split into independent groups\|about ten well-separated" crates/thresh-tracker` prints nothing, `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps` and `cargo test -p thresh-tracker --doc` pass, and the measured values are listed for the pull request.
- [x] 7.2 Update the module docs of `mht/mod.rs` and "Limits" of `MhtTree`, which point to `MhtForest` for larger scenes. Update `docs/native-reference-tests.md`: counts, descriptions and a dated run record. Update `CHANGELOG.md` under `[Unreleased]` only. **Verify:** the documented total equals `grep -Evc '^(#|$)' scripts/native-reference-manifest.txt`, and `git diff develop -- CHANGELOG.md` touches only `[Unreleased]`.

## 8. Integrated verification

- [x] 8.1 Run the CI lanes locally. **Verify** that each passes:
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`, and the same with `cargo +1.101.0`
  - `cargo test --workspace --exclude thresh-py`
  - `PYO3_NO_PYTHON=1 cargo test --locked --workspace --exclude thresh-py --no-default-features`
  - `cargo test -p thresh-tracker --features parallel`, `--features streaming` and `--features learned-imm`
  - `cargo test -p thresh-data benchmark --release`, with no edited expected value
  - `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps`
  - the gate and its `--self-test`
  - `openspec validate --all --strict --no-interactive`
  - `git diff develop -- Cargo.lock '*Cargo.toml'` prints nothing
- [x] 8.2 Map every scenario of the delta to the test that covers it, including the restated ones, and list CD1 to CD3 for the maintainer. **Verify:** no scenario is unmapped. The map is design Decision 9, and CD1 to CD3 are at the end of the design. The pull request links to both.
- [x] 8.3 Archive the change on a temporary copy, deleted afterwards. **Verify:** only `mht-tracking` changes, with 6 requirements added and 7 modified, and `openspec validate --all --strict --no-interactive` passes there.

## Workflow follow-up

- After the merge, archive the change in a separate pull request. OpenSpec does not apply a Purpose to an existing capability, so edit the one of `openspec/specs/mht-tracking/spec.md` by hand: "a tree of global track-detection association hypotheses" becomes "a tree of track-detection association hypotheses for each independent cluster of tracks and detections", and "k-best pruning that keeps only the top-scoring hypotheses" becomes "k-best pruning that keeps only the top-scoring hypotheses of each cluster".
- The SonarCloud gate can only be read on the pull request: it must report no new `rust:S3776` issue.
