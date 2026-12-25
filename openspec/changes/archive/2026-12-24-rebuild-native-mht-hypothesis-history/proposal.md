# Proposal

## Why

`AssociationStrategy::Mht` does not track. On one clean target observed for 20 scans it produced 20 track IDs, and no track had more than one hit (prototype run against the current tracker, for the Unknown, Aircraft and Car heads). The `mht-tracking` spec already requires more than the code does: a new-track option on every detection, N-scan pruning, and track states taken from the best hypothesis.

The archived change `resolve-stonesoup-mht-imm-claims` made native `mht-tracking` the only MHT contract, added an exhaustive reference to test it against, and named this change as the rebuild.

## What Changes

One OpenSpec change, delivered as three implementation pull requests and one archive pull request.

**PR 2a: a new hypothesis tree in `thresh-association`, tested against the reference.** The tracker does not use it yet.
- Every global hypothesis carries its own track states, so an assignment is scored against that hypothesis's own history.
- An explicit score: a likelihood ratio for an assignment, `ln(1 − P_D)` for a miss, 0 for a false alarm, `ln(λ_B / λ_FA)` for a new track. A separate gate decides which assignments are feasible.
- New tracks are a branch inside the tree.
- N-scan pruning commits the best hypothesis's older decisions and removes hypotheses that disagree.
- The k best children are found directly, by ranked assignment across all parents. Generating every child first is not feasible at tracker sizes.
- Bounded memory, non-finite input handled without a panic, and repeatable results.
- A new protected test target, `mht_conformance`, compares the tree with the exhaustive reference after every scan. The reference gains a five-scan fixture, a two-dimensional crossing fixture and the N-scan rule.

**Speed-up PR, between 2a and 2b: faster ranked assignment.** No behaviour, public API or requirement changes.
- The tree of PR 2a needs about 20 ms per scan for 50 detections and 100 ms for 100. The target is a median of at most 10 ms at 50.
- The kept hypotheses, their order and their scores stay the same, bit for bit (design Decision 13).

**PR 2b: the tracker uses the new tree.**
- **BREAKING (behaviour):** under `AssociationStrategy::Mht` the tree owns the track states. `MultiObjectTracker::tracks` becomes a view of the best hypothesis, rewritten at every scan.
- **BREAKING (API):** `AssociationStrategy::Mht` gains a required `birth_density`. `MultiObjectTracker::association_strategy` becomes private with a getter. `HypothesisTree`, `Hypothesis` and their methods are deleted.
- Under MHT, a new track's measured components start with the measurement-noise covariance instead of the class head's position variance. Hungarian and JPDA births do not change.
- IMM tracks are not supported under MHT, and the API no longer offers a way to combine them.
- An MHT tracker cannot be constructed with an invalid setting. That includes a NaN or non-positive gate and a non-positive measurement noise, which today give no tracks and no error.
- Tracker tests that could not fail are replaced, the rustdoc warning is removed, and the CHANGELOG and docs stop describing an interim gap.

**Not included:** splitting the scene into independent clusters, IMM tracks under MHT, per-target detection probabilities, and any change to Hungarian or JPDA association.

**Known limit.** One list of `k_best` hypotheses covers the whole scene. The practical limit is about ten well-separated targets, and fewer for closely spaced targets of a class with a wide velocity prior. In prototype runs with `k_best = 100`, ten Unknown targets 200 m apart were all confirmed by scans 12 to 14. At 20 m apart only 6 to 9 of the ten were confirmed after 30 scans. Clutter uses the same list: `k_best` must also exceed the number of detections per scan, or some detections can never start a track. See design.md, Decision 6 and MD2.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `mht-tracking`:
  - **MODIFIED (3):**
    - "Hypothesis tree maintenance". The current text requires every child to be generated and scores by likelihood alone. The new text defines the possible children, refers to the score model, and lets the tree skip children that pruning would discard.
    - "N-scan pruning". The current text merges hypotheses that agree on old scans and keeps every recent possibility. The new rule commits the best hypothesis's old decisions and removes the hypotheses that disagree (design Decision 12).
    - "K-best pruning". The rule is the same; its scenario no longer assumes that all 500 candidates are generated first.
  - **ADDED (20):**
    - tree: "Per-hypothesis track states", "Hypothesis score model", "Gating within the hypothesis tree", "New-track branch", "Order of pruning within a scan", "Exact k-best expansion", "Repeatable hypothesis ranking", "Finite hypothesis scores", "Bounded hypothesis storage", "Native conformance with the exhaustive reference";
    - tracker: "Track lifecycle within a hypothesis", "ID retirement across hypotheses", "Track identity across hypotheses", "Birth state under multi-hypothesis tracking", "Track initiation within the N-scan window", "Hypothesis limit needed for track initiation", "Multi-hypothesis tracker configuration", "Association strategy fixed at construction", "Reclassification across hypotheses", "Innovation statistics across hypotheses".
  - The Purpose is edited by hand at archive time, because OpenSpec ignores a delta Purpose for an existing capability.
  - Every other requirement is unchanged. "Best-hypothesis track extraction" is already worded correctly; this change makes it true.
- `track-management`:
  - **MODIFIED (2):** "Track birth from unassigned detections" and "Track identity management". The added text applies only to multi-hypothesis tracking. The scenario "Single detection initialization" now says that it describes Hungarian and JPDA association, and two scenarios describe births under multi-hypothesis tracking.
  - The scenario "Multi-sensor corroborated initialization" is restated because a MODIFIED block must carry the whole requirement. It is not implemented today and this change does not implement it.

## Impact

- **Code:** `crates/thresh-association/src/mht.rs` becomes a module directory; `crates/thresh-tracker/src/tracker.rs` and a new private `crates/thresh-tracker/src/mht.rs`; benches in both crates.
- **Tests:** new protected targets `thresh-association/mht_conformance` and `thresh-tracker/mht_tracker`; additions to `mht_reference`; `scripts/native-reference-manifest.txt` and `scripts/check-native-reference-tests.sh`.
- **Docs:** `docs/native-reference-tests.md`, `docs/bridge-runtime.md`, `docs/bridge-testing.md`, `docs/bridge-references.md`, `docs/bridge-detections.md`, `docs/analysis/advanced-methods-integration.md`, `CHANGELOG.md`, rustdoc.
- **Statements of the interim gap outside the docs:** crate rustdoc in `crates/thresh-bridge/src/lib.rs`, the message printed by `crates/thresh-bridge/tests/run_boundary_tests.py`, and a comment in `.github/workflows/ci.yml`. Only text changes.
- **Consumers:** no code in this repository outside `tracker.rs` selects MHT, assigns `association_strategy` or uses `HypothesisTree`. Streaming, visualisation, Python bindings, evaluation and benchmarks use Hungarian and only read the `tracks` list, the counts and the NIS statistics, so they need no change.
- **Dependencies:** none added.
- **Coordination with planned work:** the roadmap in `docs/analysis/advanced-methods-integration.md` lists `murty-k-best-assignment` as a separate P1 change, to be wired into MHT and reused for PMBM. This change delivers the MHT part with a private solver. A public, reusable API remains for that change.
- **Coordination with open pull requests:**
  - #176 edits two other `track-management` requirements. This change does not restate them.
  - #179 fixes the UAV head and edits `heads.rs` and `tracker.rs`. PR 2b starts from `develop` after it merges.
  - #178 bumps the OpenSpec version. These artifacts must pass under whichever version `develop` pins.
  - #180 archives the IMM change. It shares no capability with this one.
