# Design

## Context

See proposal.md, "Why". Line numbers below refer to `develop` at `347ea27`.

**The current code.**
- `HypothesisTree` (`crates/thresh-association/src/mht.rs`) expands every parent with one shared likelihood matrix, so a child's score ignores its parent's history. It has no new-track branch, stores only the current scan's assignments, and `prune_n_scan` has no caller outside its own unit test.
- `MultiObjectTracker::step_mht` (`crates/thresh-tracker/src/tracker.rs:661`) keeps one global track list. It scores an assignment as `ln(P_D · N(z))` with no miss term and uses `ln(λ_FA)` as a gate. If the strategy field was changed after construction, it silently builds `HypothesisTree::new(100, 3)` (`:679`).
- `mht_dense_clutter_maintains_track` (`tracker.rs:1469`) passes although no track is ever updated: it accepts any live track within 150 m of the target, and the last detection starts one.

**The reference.** `crates/thresh-association/tests/mht_reference.rs` and `tests/support/mht_oracle.rs` enumerate every hypothesis of fixtures C1–C5. In this document, C1 is the deferred-resolution fixture, C2 the gated two-detection fixture, C3 the gated non-nested fixture, C4 the birth fixture and C5 the empty-final-scan fixture. The live spec allows N-scan, identity and native-conformance assertions once requirements define them. This change's deltas are those requirements.

**Evidence labels.** The prototypes were throwaway code and are not committed. Every number needed later is restated here.

| Label | Source |
|---|---|
| **[P-tree]** | A prototype of this design on a single thread in release mode, with the tracker's real Kalman filter and class heads. It matched the reference on C1–C5 at N = 1, N = 2 and unpruned, with a maximum score error of 3.6e-15. 10 to 50 random seeds per case, so success-rate differences below about 0.1 mean nothing. |
| **[P-tracker]** | A second, separately written prototype used for tracker questions. One seed per scene. Not checked against the reference. |
| **[E]** | Enumeration or single-target recursion repeated for this document in a third, independent implementation. |
| **[R]** | Multi-target runs made while reviewing this plan, by two more separately written implementations of this design. Ranges cover both. 2 to 8 seeds per case. |

Timings came from a shared machine. Treat every prototype figure as direction and rough size, not as an acceptance value, unless a spec scenario states it.

## Goals / Non-Goals

**Goals:**
- Native MHT that satisfies every `mht-tracking` requirement and is compared with the exhaustive reference after every scan.
- A tree that is generic over state, likelihood and birth, so that the one-dimensional reference fixtures and the tracker run the same code.
- Pull requests that each leave the workspace building and passing.

**Non-Goals:**
- Splitting the scene into independent clusters (MD2), IMM tracks under MHT (MD3), per-track detection probability.
- Promising better identity than Hungarian in every scene. Without clutter at a shallow crossing angle there was no measurable difference (0.70 against 0.65 of runs kept both IDs) [P-tree].
- Fixing defects that are not MHT's. A NaN detection starts a NaN track on the Hungarian path [P-tracker]; that needs its own change. The UAV head's dimension error is fixed by #179.

## Outline defaults and what the evidence did to them

| Default | Outcome |
|---|---|
| D1 one change, two PRs | **Kept.** Added a rule: 2a puts the new tree beside the old one, and 2b deletes the old one. A small speed-up PR between the two was added later (Decision 13). |
| D2 score terms and χ² gate | **Kept.** Two additions: a birth's position covariance is the measurement noise (Decision 5, MD1), and both densities are required values (Decision 9, MD4). |
| D3 per-hypothesis states, generic, reclaimed | **Kept, made precise.** States are shared between hypotheses that have the same history for that track. Expansion uses ranked assignment, because full enumeration is not feasible. The model interface also needs retirement and an edit operation. |
| D4 births inside the tree | **Kept.** |
| D5 N-scan rule R1 | **Kept.** Decision 12 defines it and lists the rejected alternatives. The order is now fixed: N-scan before k-best. R1 combined with a broad birth prior can permanently prevent a track from starting, so the condition is specified and documented. |
| D6 output and IDs | **Kept, one correction.** The ID belongs to the birth detection and is shared by all hypotheses, not issued per hypothesis. |
| D7 IMM refused with a construction error | **Changed.** No constructor combines IMM and MHT. The only route is assigning the public `association_strategy` field, so there is no construction to refuse. The field becomes private instead. |
| D8 no dependencies, NaN, tie-break | **Kept, tie-break weakened.** Results are repeatable, but the order inside a tie is not canonical. C2's tied pair is not bitwise equal, so summation order decides it [P-tree]. The spec does not promise an order. |

### Commitments of the archived Change 2 plan

`resolve-stonesoup-mht-imm-claims` listed what this change should contain. Its other items are delivered as planned.

| Archived commitment | Outcome | Reason |
|---|---|---|
| "Hypothesis tree maintenance" MODIFIED, naming the score terms | **Kept.** The terms are in the new requirement "Hypothesis score model", which it refers to. | The live text also requires every child to be generated, which Decision 3 rules out. |
| "K-best pruning" text unchanged | **Changed.** It is MODIFIED too. | Its scenario assumes that all 500 candidates are generated first. |
| "Best-hypothesis track extraction" MODIFIED with the ID policy | **Moved** to the new requirement "Track identity across hypotheses". The live text stays true. | The policy needs its own scenarios. |
| `track-management` MODIFIED for M-of-N counting | **Moved** to `mht-tracking`, "Track lifecycle within a hypothesis". | #176 is editing the lifecycle requirement, and the rule applies only to MHT. |
| Canonical tie-break | **Weakened** to repeatable runs. | Mathematically tied scores need not be bitwise equal, so no order can be promised (Decision 4). |
| Arena and orphan reclamation | **Replaced** by reference counting. | It releases the same storage without a collection step (Decision 2). |

## Decisions

### 1. Two implementation PRs; the new tree starts beside the old one

- `tracker.rs:9` imports `HypothesisTree`, so 2a cannot delete it without also changing the tracker, and `#[deprecated]` would fail CI, which treats warnings as errors.
- 2a turns `mht.rs` into a directory: `mht/legacy.rs` holds the old code and its 9 unit tests unchanged, re-exported from `mht`. The new code goes in `mht/tree.rs` and `mht/kbest.rs`. New type names do not collide with the old ones.
- 2b switches the tracker and deletes `mht/legacy.rs` and those 9 tests.
- The deltas reach the live specs only after 2b, in the archive PR. Until then the 2a tests cite this change's requirements by name.
- *Alternative:* patch the tracker minimally in 2a. Rejected: 2b would throw that work away.

### 2. The tree

The design follows Reid's hypothesis-oriented form. A hypothesis (a leaf) holds a cumulative score, its current tracks, and at most N records of recent scans.

**Interface.** Signatures only. Names may change during implementation; the information they carry may not.

```rust
pub trait TrackModel {
    type State;
    type Prediction;
    type Detection;
    fn predict(&self, state: &Self::State) -> Self::Prediction;
    /// Squared distance and log density; `None` if S is not positive definite.
    fn innovation(&self, p: &Self::Prediction, z: &Self::Detection) -> Option<Innovation>;
    fn update(&self, p: &Self::Prediction, z: &Self::Detection) -> Self::State;
    fn miss(&self, p: &Self::Prediction) -> Self::State;
    /// `None` if the detection is unusable: it can then only be a false alarm.
    fn birth(&self, z: &Self::Detection) -> Option<Self::State>;
    fn is_retired(&self, _state: &Self::State) -> bool { false }
}

pub struct Innovation { pub d2: f64, pub log_density: f64 }

pub struct MhtTreeConfig {
    pub detection_prob: f64,
    pub false_alarm_density: f64,
    pub birth_density: f64,            // 0 disables births
    pub n_scan: Option<NonZeroUsize>,  // None: never commit
    pub k_best: Option<NonZeroUsize>,  // None: keep every hypothesis
}
// fn validate(&self) -> Result<(), String>

pub enum TrackKey { Prior(usize), Born { scan: usize, detection: usize } }
pub enum TrackEvent { Missed, Detected(usize) }
pub enum DetectionLabel { FalseAlarm, NewTrack(TrackKey) }

/// One track that existed before the scan.
pub struct TrackRecord<S> { pub key: TrackKey, pub event: TrackEvent, pub state: Rc<S> }
/// One scan of one hypothesis.
pub struct ScanRecord<S> {
    pub scan: usize,
    pub tracks: Vec<TrackRecord<S>>,
    pub unassigned: Vec<(usize, DetectionLabel)>,
}

impl<S> MhtTree<S> {
    /// `initial` seeds prior tracks as `Prior(0)`, `Prior(1)`, ...
    pub fn new(config: MhtTreeConfig, initial: Vec<S>) -> Result<Self, String>;
    /// Processes one scan. Returns the scan it committed, if any.
    pub fn step<M: TrackModel<State = S>>(
        &mut self, model: &M, detections: &[M::Detection], gate: Option<f64>,
    ) -> Option<Rc<ScanRecord<S>>>;
    /// Ranked, best first.
    pub fn leaves(&self) -> &[Leaf<S>];
    pub fn edit_track(&mut self, key: TrackKey, f: impl FnMut(&S) -> S) -> bool;
}
// Leaf<S>, read-only:
//   score() -> f64
//   tracks() -> &[(TrackKey, Rc<S>)]
//   window() -> the uncommitted ScanRecords, oldest first
```

- **Records.** A record holds each existing track's state after that scan, including a state that has just retired, and a label for each unassigned detection. The tracker reads innovation statistics from these states (Decision 8). `step` returns the committed scan in the same form. Commitment compares keys, events and labels by value, never `Rc` identity.
- **One call per scan.** `step` runs the whole scan. The model is passed on each call because the tracker's model depends on the elapsed time, the current heads and the detections' classes.
- **Shared states.** Tracks and records are held by `Rc`. Two leaves that agree on one track's history hold the same state. Prediction runs once per distinct state, and each (state, detection) update, miss and birth is computed once per scan. Sharing cut predictions by a factor of 13 to 36 at k = 100 [P-tracker]. The tracker is already not `Send` (it owns a `Box<dyn Fn() -> ImmConfig>`), so `Rc` removes nothing.
- **Reclamation.** Each leaf holds its records in a window. Committing drops the oldest record together with its state handles, and dropping a leaf releases whatever only it used. There is no arena and no collection step. At most k × N records exist after a scan. The committed scan is returned to the caller, not stored.
- **Track keys.** A track is identified inside the tree as a prior track (fixtures) or by its birth scan and detection index.
- **Editing.** `edit_track(key, f)` applies a change to that track in every leaf, once per distinct state. Records of past scans keep the states they had. The tracker needs it for `reclassify`.
- **No iteration over hash maps**, whose order varies between runs. Lookup by key is allowed.
- *Alternative:* copy every state into every hypothesis. Rejected for cost.
- *Alternative:* track-oriented MHT. It was excluded by the archived change `jpda-mht-association`.

### 3. Expansion by ranked assignment (Murty's method)

- Each scan is an assignment problem per parent: every detection takes a gated track, its own false-alarm column or its own new-track column. An assignment's value is its score minus the track's miss score, so the misses become a constant.
- Phases: `predict → build one problem per parent → best child of each parent → commit → k best children across the remaining parents → build the leaves`.
- **Committing first costs nothing.** Every parent already carries the decisions being committed, because N ≥ 1. The best child overall is the best of the parents' best children, so it decides the commitment before any of the k budget is spent.
- **Why not enumerate.** With gating, 10 tracks and 20 detections gave a mean of 8.5e10 joint events per scan and a maximum of 2.3e12, because each unassigned detection doubles the count [P-tree].
- **Why not branch and bound.** It returned the same scores, but one dense case (10 targets, 20 detections, 20 m spacing) did not finish within 110 s [P-tree].
- **Cost bound.** At most one assignment solution per parent plus one per detection for each kept child: `H + k·M`. For H = k = 100 and M = 20 that is 2,100. The prototype used 600 to 1,500.
- **A small private solver** (shortest augmenting path, about 40 lines) is added in `kbest.rs`. `hungarian.rs` does not fit: it pads with a gate value and treats entries within 1e-10 of zero as zero, while this step needs forbidden cells and exact comparison.
- **Overlap with the roadmap.** `docs/analysis/advanced-methods-integration.md` plans `murty-k-best-assignment` as its own change, built on `hungarian.rs`, wired into MHT and reused for PMBM. This change delivers the MHT part. The solver stays private until a second user such as PMBM needs it, so a public k-best API remains for that change. Task 9.4 records this in the roadmap.

### 4. Score, gate and numerics

- The score terms are those of "Hypothesis score model". They are the likelihood ratio against "every detection is a false alarm", which removes the common factor λ_FA^M and leaves score differences unchanged.
- The gate acts on squared distance only. Today's `ln(λ_FA)` gate is one of the reasons nothing associates.
- Distance and log density come from one Cholesky factor of S, computed once per distinct prediction. An S without such a factor is infeasible, so the panics in `mahalanobis_squared` and `KalmanFilter::update` cannot be reached from the tree.
  - *Found on the 2b implementation (2026-12-24):* the factor alone does not keep `KalmanFilter::update` from panicking. It inverts S with `try_inverse`, which for a 3×3 matrix tests the determinant, and with variances of about 1e-108 and below that product underflows to 0 while the factor still exists. A noise of 1e-60 m and two scans at the same time gave "Innovation covariance S is singular". The tracker's model therefore also requires that `try_inverse` succeeds on S, which the update forms by the same expression from the same values; otherwise the track is unassignable in that scan. A unit test in `crates/thresh-tracker/src/mht.rs` covers it.
- Scores are compared with `total_cmp`. Exact ties fall back to parent index, then the assignment vector. This makes runs repeatable. It is not a canonical order and the documentation says so.

### 5. Births start with the measurement-noise covariance

- λ_B is a uniform density over position. A track started by one measurement under a uniform prior has position covariance R. The reference's birth fixture already does this.
- The head's position variance is broader (the Unknown head's is 10,000 m²). It lowers the score of the second detection, and N-scan pruning then commits "false alarm" before the evidence recovers.
- Effect with the settings of the existing clutter test (Unknown head, 5 m noise, λ_FA = 1e-6 per m³, k = 50, 40 scans, 10 clutter detections per scan):

  | Birth position covariance | N | λ_B / λ_FA | Result over 20 seeds [P-tree] |
  |---|---|---|---|
  | Head | 3 | 1, 0.1, 0.01 | no track in any seed |
  | Head | 5 | 0.1 | no track in 40% of seeds |
  | R | 3 | 0.1, 0.01 | 40 of 40 hits, one ID |

- On the clean target of the spec, the head's covariance never starts a track at N = 3 and ratio 0.1. With R, one track is reported and confirmed at scan 3, keeps one ID and ends with 20 hits [E].
- Velocity and all unmeasured components keep the values that Hungarian births use, including the orbital head's radius-dependent velocity variance and the ballistic coefficient.
- This applies to MHT only. See MD1 for what it demands of callers.

### 6. When a track can start

**Condition 1: the score.** A birth survives only if it is in the best hypothesis when its scan is committed, N scans later. For a target detected at each of those scans, that requires

`ln(λ_B/λ_FA) + Σ_{i=1..N} ln(P_D · N(z_i)/λ_FA) > 0`.

Largest λ_FA per m³ that satisfies it for P_D = 0.9 and λ_B = 0.1 λ_FA, with birth covariance R and one second between scans:

| Head, noise, speed along one axis | N = 1 | N = 2 | N = 3 | N = 5 |
|---|---|---|---|---|
| Unknown, 5 m, 30 m/s [E] | 1.1e-7 | 1.5e-6 | 3.8e-6 | 8.1e-6 |
| Aircraft, 5 m, 30 m/s [E] | 1.6e-7 | 1.8e-6 | 5.4e-6 | 1.4e-5 |
| Car, 0.5 m, 15 m/s [E] | 9.7e-6 | 2.9e-4 | 9.1e-4 | 2.2e-3 |
| Ballistic, 5 m, constant-velocity stand-in, 3 km/s [P-tree] | not recorded | not recorded | 5e-8 | not recorded |
| Orbital, 5 m, constant-velocity stand-in, 7.6 km/s [P-tree] | not recorded | not recorded | 3e-8 | not recorded |

**Measured on the 2b implementation (2026-12-24),** through the tracker's public API, by bisection on λ_FA with detections without error:
- The first three rows are reproduced to the digits shown. The condition, evaluated with a separate Kalman recursion, agrees with the tracker to six digits.
- With the real reentry and Kepler models in place of the stand-ins, the ballistic row (3 km/s) is 1.2e-13, 1.7e-9, 5.3e-8 and 8.5e-7 for N = 1, 2, 3 and 5, and the orbital row (7.5 km/s) is 1.5e-14, 6.9e-10, 3.3e-8 and 9.1e-7.
- The rustdoc of `AssociationStrategy::Mht` gives these five rows.

**Condition 2: the hypothesis limit.** When λ_B < λ_FA, `k_best` must be at least the number of detections in a scan plus one, with a margin.

- In the first scan, "all false alarms" ranks first, followed by one hypothesis per detection that contains only that birth. Those hypotheses have exactly equal scores.
- If the limit falls among them, some detections get no birth. Which ones is decided by detection index, so the same position in the list can lose at every scan. With k = 50, 50 detections lose one and 60 detections lose 11.
- With 60 clutter detections and the target listed first, the target's scan-1 birth was lost in every run, and the target was confirmed late or not at all in 40 scans. With the target listed last, or with 40 clutter detections, it was confirmed at scan 3 [R].
- The condition is necessary, not sufficient: later scans share the same limit among many parents.

**Notes.**

- The table is a guide for average residuals, not a guarantee. Missed detections make the condition harder.
- Workable values differ by more than four orders of magnitude between heads, so no single default is safe (MD4).
- The rustdoc of `AssociationStrategy::Mht` states both conditions, the units and the N = 1 example that never starts a track. A wrong unit fails without any error: a per-km³ value used with metres (1e2 instead of 1e-7) gave no track in any seed [P-tree].

### 7. Tracker ownership and dispatch

- `step` and `step_classed` branch to the MHT path before `predict_all_tracks`. The shared-list sequence of predict, associate, lifecycle and birth cannot represent per-hypothesis states. Hungarian and JPDA code paths do not change.
- The code goes in a new private module `crates/thresh-tracker/src/mht.rs`. `tracker.rs` is already over 2,300 lines.
- The tree's state type is a `Track` with an empty `history`, plus the NIS value of its last event if that event was an update that counts (past the warm-up and finite). After a miss or an excluded update it holds none. Prediction, update, birth and `update_lifecycle` reuse the existing logic, with the bodies extracted into free functions where they currently need `&mut self`. Seven-dimensional reentry tracks therefore work through the same padded observation matrix.
- A track whose lifecycle becomes Deleted is retired: it leaves that hypothesis and stops paying miss scores. A rival hypothesis that still holds the track keeps paying, which biases scores slightly toward deletion. The reference has no deletion, so conformance tests run without it.
- Deletion in one hypothesis does not retire the ID. If a rival that still holds the track wins, the track is reported again with its old ID. In a scene with 8 clean scans, 4 empty ones and then detections 80 m higher, the track is absent after scan 13 and confirmed again after scan 14 with 10 hits [E].
- `tracks` is rebuilt from the best leaf after each scan, sorted by ID. Edits a caller makes to it are lost at the next scan; `reclassify` is the supported edit.
- `Track::history` is kept per ID from the published states, not in the tree, and dropped when no leaf holds the ID. `Track::advance` pushes a copy of the state at every step, so the tree clears it after the lifecycle update. It must not be disabled with `max_history = 0`, which would make `advance` remove from an empty list and panic.
- Any detection may update a track of another class, as with the other strategies.
- An empty scan is a full scan: every track pays a miss, and N-scan pruning commits. `StreamingTracker` sends empty scans when it lags, so lag uses up the window. The rustdoc says so.

### 8. Identity and NIS

- **IDs.** The birth state for one detection is computed once per scan and shared, so `Track::new` runs once and every hypothesis gets the same `TrackId`. Issuing one per hypothesis relabelled tracks more often: 1.98 against 1.45 per run in one crossing case, and 1.05 against 0.55 in another [P-tree]. In C4, three of the six hypotheses after scan 1 contain the track born at 5.0; they would carry three IDs.
- **NIS.** `nis_stats()` is the total over committed scans plus the best leaf's window. Both are read from the states in the scan records, so an update of a track that has since retired still counts. The total is updated from the record that `step` returns. `reset_nis_stats()` clears the total and ignores records up to the current scan.
- **Why not add the best leaf's newest update at each scan.** It misses updates made before their history became the best one. The clean target cannot show this: both methods give 17 samples. With λ_FA = 5e-6, λ_B = 5e-7 and N = 5 the track is first reported at scan 5, and after 20 scans the right count is 17 while the shortcut gives 16 [E]. The spec tests that case.

### 9. Configuration checks

- The tree accepts λ_B = 0, which the reference fixtures need. The tracker requires λ_B > 0, because an MHT tracker has no other way to start a track.
- `new_cv_position_with_strategy` returns `Self`. It follows `new_imm_position`: a public `AssociationStrategy::validate()` returns an error message, and the constructor panics with that message. The panic is documented. No signature changes.
- The gate and the measurement noise are constructor arguments, so `validate()` cannot see them. The constructor checks both, only when the strategy is MHT, so Hungarian and JPDA do not change:
  - **Gate:** must be positive; infinity means "no gate". A NaN or negative gate makes every assignment infeasible and gives no track and no error.
  - **Measurement noise:** must be finite and positive. NaN has the same silent effect. Zero is refused because it gives births a singular covariance.
    - *Added on the 2b implementation (2026-12-24):* the square of the noise must be finite and positive as well. The tracker works with the variance, and a noise of 1e-170 or 1e160 passed the check above although its variance is 0 or infinite: the first gave tracks a singular covariance, the second tracks that were never updated.
- `gate_threshold` and `measurement_noise` stay public fields and are not checked again after construction. The rustdoc says so.

### 10. Conformance tests

- **New target `mht_conformance`.** It runs native code against the reference and is separate from `mht_reference`, which states that it asserts no native output.
- **What is compared after every scan:** the set of kept histories, each cumulative score, the best history and the committed decisions. The best score alone is weak evidence: at N = 2 it equals the unpruned maximum in all of C1–C5.
- **N-scan rule in the reference.** A std-only replay truncates the enumeration to k scans, keeps the histories that match the committed prefix, and commits from the best. It is applied after every scan. Applying it once at the end gives different counts (C4 at N = 1: 9 instead of 6).
- **Committed decisions of the rule [E]** (`A`/`B` is the track given detection z0; "none" means both missed):

  | Fixture | N = 1, after scans 2 and 3 | N = 2, after scan 3 |
  |---|---|---|
  | C1 | B, B | A |
  | C2 | B, A | A |
  | C3 | A, B | B |
  | C4 | "A z0, z1 false alarm", A | "A z0, z1 new" |
  | C5 | B, B | B |

  The smallest score margin behind any of these commitments is 0.143 (C3, scan 2), so none depends on a tie.
- **Final best score at N = 1 [E]:** C1 −4.36634826630236 (rank 2 of the unpruned list), C2 −1.3983633581276353 (rank 2), C3 −7.83469287881025 (rank 4), C4 11.044462926042648 (rank 2), C5 −6.741456196614258 (rank 1).
- **C6, the five-scan N = 3 fixture:** C1's model with scans 2.1, 3.0, 5.0, 4.4, 0.3. It has 243 histories and no ties (smallest adjacent gap 3.1e-4). It gives different results for each depth [E]:

  | N | Kept after scans 1–5 | Final best score | Rank |
  |---|---|---|---|
  | none | 3, 9, 27, 81, 243 | −5.8862025153065165 | 1 |
  | 1 | 3, 3, 3, 3, 3 | −5.8862025153065165 | 1 |
  | 2 | 3, 9, 9, 9, 9 | −6.4059991137972965 | 3 |
  | 3 | 3, 9, 27, 27, 27 | −6.039152683541779 | 2 |

- **Crossing fixture:** 13, 169, 1183, 15,379 histories, best score 21.266217728563273, gap 0.45454594295229356. N = 3 keeps 13, 169, 1183, 1183; N = 2 keeps 13, 169, 91, 91; N = 1 keeps 13, 13, 7, 13. Three separately written enumerators agree. It tests vector states and size, not pruning: every depth gives the same best history. The axes are independent, so the std-only oracle needs only a two-state filter per axis.
- **k-best cases must not cut a tie.** k = 5 on C2 at N = 2, and k = 2 and 3 on C1, are safe. k = 10 on C2 and k = 4 or 15 on C4 are not.
- **The oracle's helpers are not used by the adapter.** The adapter's filter is written separately. Otherwise the comparison would check the oracle against itself.
- **Support tests.** Two targets that both declare `mod support;` would each compile the 8 unit tests inside `mht_oracle.rs`, and the gate rejects unlisted tests. Those 8 tests move into `mht_reference.rs`.

### 11. Performance budget

| Case (k = 100, N = 3, release) | Prototype [P-tree] | Budget |
|---|---|---|
| 5 targets, about 10 detections | 1.0 ms per scan | — |
| 10 targets, about 20 detections, 20 m spacing | 6.2 ms mean, 13.9 ms maximum | 10 ms median per scan on the maintainer's machine |
| 1 target, 40 clutter detections | 20 ms mean, 80 ms maximum | none; documented |

**Measured on the 2a implementation (2026-12-24), before Decision 13.** `benches/mht.rs` with only its clutter count changed, 10 targets, k = 100 and N = 3, on an Apple A18 Pro that was also running other work (load average about 20):

| Detections per scan | Median per scan | Longest |
|---|---|---|
| about 20 | 3.0 ms | 16 ms |
| about 50 | 18 ms | 53 ms |
| about 100 | 97 ms | 158 ms |

The original budget covers the first row only. The other rows led to the speed-up pull request, which extends the budget to 50 detections and records its own measurements in Decision 13. The tracker's dynamic matrices will add to these times (task 8.4).

**Measured on the 2b tracker (2026-12-24),** same machine, load average 11 to 19:
- The bench of task 8.4 (10 targets 20 m apart, 10 false alarms per scan, k = 100, N = 3): a median of 1.0 to 1.6 ms per scan in three runs.
- One target among 40 false alarms per scan, k = 100: a median of 0.9 to 1.3 ms and a longest scan of 7 ms in two runs. With k = 250 and 10, 40, 100 and 200 false alarms: medians of 0.8 to 1.0, 1.7 to 2.5, 5.0 to 7.6 and 11 to 15 ms. The rustdoc gives the k = 250 values.

- The time budget is measured by a Criterion bench and recorded. It is not a CI gate, because shared runners are too noisy.
- Two counts are checked in CI: predictions per scan equal the number of distinct track states that the leaves held before the scan (states kept only in records do not count), and assignment solutions per scan are at most `H + k·M`.
- Debug builds were about 25 times slower, so tracker tests use k ≤ 50 and few targets. The whole `mht_tracker` target must finish within 30 s in a debug build.

### 12. N-scan commit rule

**R1 (chosen).** After scan t > N, take the best hypothesis and commit its decisions for scans 1 to t − N. Remove every hypothesis that decided any of those scans differently.

**Rejected alternatives:**
- **R2, commit only what every hypothesis agrees on** (the design of the archived `jpda-mht-association` change). It never prunes in C1–C5 at N = 1 or N = 2: at every scan it could commit, at least three different decisions remained [E].
- **R3, merge hypotheses whose old decisions agree** (today's spec text). Hypotheses with the same old decisions and different recent ones must stay distinct to preserve the recent ambiguity, so the merge bounds nothing. Different old decisions are never resolved.

**What R1 costs [E]:**
- It discards recent possibilities that no surviving hypothesis repeats. After scan 3, 2 of the 7 recent existing-track patterns are gone in C2 at N = 1, and 1 of 5 in C3 at N = 2.
- A committed decision can be wrong. At N = 1 the final best hypothesis ranks 2, 2, 4, 2 and 1 in the unpruned lists of C1 to C5. At N = 2 it ranks first in all five.

### 13. Faster ranked assignment, with the same results

The maintainer approved a separate, small speed-up pull request between 2a and 2b on 2026-12-24. Target: a median of at most 10 ms per scan at about 50 detections on the maintainer's machine, and as low as reasonable at 100.

**Where the time went.** Profile of the bench scene with 10 targets, k = 100 and N = 3, mean per scan. The machine was heavily loaded, so only the proportions matter:

| Detections | Assignment solutions | Building the matrices | Searching them | Choices and scores | Prediction, gating, records |
|---|---|---|---|---|---|
| about 20 | 1,512 | 1.0 ms | 2.5 ms | 0.6 ms | 0.8 ms |
| about 50 | 3,750 | 6.3 ms | 19.6 ms | 2.5 ms | 1.4 ms |
| about 100 | 7,578 | 33.7 ms | 113.2 ms | 7.5 ms | 2.0 ms |

- Every solution built and scanned a dense matrix with one column per track and one per detection. A detection has at most one usable cell per track plus its own.
- Over 90% of the solved subsets were still in the queue when the scan ended. They had been solved for nothing.
- In this scene, 77 of 100 detections have a track in their gate, because the gates are wide and the clutter box is small. Treating detections without a track separately would have saved little.

**What changes**, all of it private to `mht/kbest.rs` except for how `mht/tree.rs` hands over the options:

1. **Private columns are implicit.** The solver searches over tracks only. A row's own column can be entered only from that row, and once matched, nothing leads back to that row. So such a column is never crossed by a path and its potential stays zero. The remaining steps are those of the dense solver, in the same order and with the same rounding.
2. **The queue is trimmed.** The best subset is always taken next. With r children still to take, a subset behind r others is never reached, because later insertions can only push it further back. This holds for any scores, rounded or not. At most k subsets are stored, so copying their choices is cheap and shared prefixes are not needed.
3. **Most subsets are rejected before they are solved.** Miller, Stone and Cox (1997) describe this use of the dual solution. Give each track a price p ≥ 0. The score of a child is then at most the decided score, plus all prices, plus for each open detection the largest value minus price among its choices. This holds for any such prices; those of the solver make it tight. Excluding a choice changes the term of one detection, so a bound costs one pass over that detection's tracks. A subset whose bound is below everything a full queue holds is skipped.

**Why the results cannot change.**
- Steps 1 and 2 involve no approximation, not even in rounding.
- Step 3 compares rounded sums, so it adds a margin of `8 · n · ε · Σ|terms|` for n terms. The rounding errors of bound and score together stay below half of that. Overflow makes the bound infinite or NaN, which rejects nothing.
- The previous ranking is kept as a test-only reference. The new one must return the same children, order and score bits on seeded problems that include exact ties, near-overflow values, filtered parents and detections without tracks.
- A tie at the cut is therefore also resolved as before.

**Result.** Medians per scan on an Apple A18 Pro that was also running other work (load average 12 to 28). Both versions were run alternately, twice; the ranges cover both rounds:

| Detections per scan | Before | After | Solutions per scan after, besides one per parent |
|---|---|---|---|
| about 20 | 4.2 to 5.5 ms | 1.0 to 1.6 ms | 281 |
| about 50 | 21 to 31 ms | 1.5 to 2.0 ms | 334 |
| about 100 | 103 to 148 ms | 3.2 to 4.2 ms | 390 |

- With the machine quieter (load average about 5), the finished version took 0.7, 1.2 and 2.1 ms. The old one was not measured again under that load.
- The bound `H + k·M` of Decision 3 still holds and is tested. The savings are typical, not guaranteed. Without a limit k, nothing is rejected.
- With λ_B = λ_FA, hypotheses hold many more tracks, and the gain is smaller: 22 ms before and 9 ms after at 100 detections.
- *Alternative:* reuse the parent's solution when partitioning. Rejected: it can pick another member of a tied group than before, and the bound already avoids most solutions.
- *Alternative:* sparse solver and trimmed queue without the bound. It reached 50 detections in about 5 ms and 100 in 11 to 28 ms, depending on the load. The bound brought a further factor of about four at 100 for one small type.

## Decisions for the maintainer

The maintainer approved all five recommendations on 2026-12-24, and the artifacts are written for them. Each entry keeps the alternatives and what they would have changed.

The maintainer also approved the N-scan commit rule (Decision 12) on the same date. It replaces the live spec's merge rule with "trust the best explanation about anything older than N scans". A different rule would change the "N-scan pruning" requirement, the reference counts in 2.2 and the conformance tests.

### MD1. How uncertain should a new MHT track's position be?

**Decided (maintainer, 2026-12-24):** Option A. A new MHT track's position is as uncertain as the measurement.

- **Option A (recommended): as uncertain as the measurement.** MHT works with the settings the repository already uses, and it matches how the reference starts tracks.
- **Option B: keep the wide per-class value.** Nothing about births changes, but the default class never starts a track with today's test settings. You would have to use N = 5 or more, and that still failed in 40% of runs with births at a tenth of the clutter density.
- **Option C: a new setting on each class head.** Most flexible, and one more number to get wrong.

**What A means in practice:** `measurement_noise_sigma` must be honest. The Ballistic head assumes 1 km because long-range radar errors are that large. If a caller says 5 m for such a radar, MHT will believe it and probably fail to follow the target. Hungarian and JPDA keep the wide value.
**If you choose differently:** the "Birth state" requirement, the three initiation scenarios and Decision 6's table change.

### MD2. Is a limit of about ten well-separated targets acceptable for the first release?

**Decided (maintainer, 2026-12-24):** Option A. The first release ships with the limit documented; clustering is a separate change.

One list of hypotheses covers the whole scene. If ten targets appear together, their uncertainties multiply and use up the list. Closely spaced targets use it up faster, because each detection could belong to several of them.

**Ten targets appearing together.** 5 m noise, no clutter, k = 100, N = 3, λ_FA = 1e-6 and λ_B = 1e-7 per m³ [R]:

| Class | Spacing | All ten confirmed |
|---|---|---|
| Aircraft | 200 m | at scan 9 |
| Aircraft | 20 m | at scans 12 to 18 |
| Unknown | 200 m | at scans 12 to 14 |
| Unknown | 20 m | not within 30 scans: 6 to 9 of 10 |

- Hungarian confirmed ten aircraft after 4.3 scans on average [P-tree].
- *Measured on the 2b implementation (2026-12-24), four seeds, 40 scans, k = 50, with k = 100 in brackets.* Scan at which all ten were confirmed: Aircraft 200 m 11 to 13 (8 to 9), Unknown 200 m 14 to 17 (13 to 14). Confirmed after 40 scans at 20 m: Aircraft 7 to 9 of 10 (7 to 9), Unknown 3 to 6 (5 to 8). Hungarian confirmed all ten at scan 3 at 200 m, and 6 to 9 of 10 after 40 scans at 20 m. Twenty Unknown targets 200 m apart were all confirmed at scans 29 to 33 (28 to 29). The rustdoc gives the k = 50 values.
- Five Unknown targets 20 m apart, with k = 50, were all confirmed by scans 10 to 12 [R].
- With births at a tenth of the clutter density, 20 targets were tracked 75 to 84% of the time and 50 targets 23 to 31%, while Hungarian tracked them all. k = 1000 only reached 88% at 20 [P-tracker].
- Clutter uses the same list. `k_best` must also exceed the number of detections per scan (Decision 6).

**Options:**
- **Option A (recommended): ship with the limit documented,** and plan clustering as its own change. The limit is about ten well-separated targets, and fewer for closely spaced targets of a class with a wide velocity prior, such as Unknown. The tree is usable for small ambiguous scenes: a few targets that cross or run close together.
- **Option B: add clustering now.** Distant groups of targets get separate lists, which removes the limit for spread-out scenes. It does not help one close group, because that is a single cluster. It adds rules for merging and splitting groups that no reference fixture covers, and would make 2a much larger.

**If you choose B:** 2a needs new requirements, new fixtures and probably a third PR.

### MD3. May `association_strategy` stop being a public field?

**Decided (maintainer, 2026-12-24):** Option A. `association_strategy` becomes private with a getter.

- **Option A (recommended): make it private with a getter.** Code that reads it adds parentheses. Code that assigns it no longer compiles; nothing in this repository does. This removes the only way to combine IMM with MHT, and the hidden fallback that ignores the caller's settings.
- **Option B: keep it public and return an error or panic at the next scan** when the combination is unsupported. Nothing breaks at compile time, but the failure appears late.

**What else A removes.** JPDA on an IMM tracker also becomes unreachable: that combination was reachable only by assigning the public field, and it never updated the IMM bank, because `step_jpda` writes the track but not its `ImmFilter`.

**About IMM.** Including ordinary IMM tracks looks affordable later: saving and restoring filter states through the existing public API was exact, at about 44 µs per prediction against 1.2 µs [P-tracker]. It is left out because the project has not defined how an IMM track should score a detection, and there is no reference to test it against. The learned IMM needs new API as well.
**If you choose B:** "Association strategy fixed at construction" is replaced by a runtime check.

### MD4. Must callers always give the clutter and birth densities?

**Decided (maintainer, 2026-12-24):** Option A. Callers always give both densities; there are no defaults.

- **Option A (recommended): yes, both, with no defaults.** Any positive birth density is accepted, including one above the clutter density, which is right for a scene with almost no clutter. The documentation suggests starting with the real clutter density and a birth density of 0.01 to 0.1 of it.
- **Option B: also reject a birth density at or above the clutter density.** This blocks a setting that produced several times more false tracks (6.4 against 0.65 per run for aircraft [P-tree]), but also blocks legitimate low-clutter scenes.
- **Option C: provide defaults.** Convenient, but workable values differ by more than four orders of magnitude between target classes, and a wrong one shows up only as "no tracks".

**If you choose B or C:** one clause of "Multi-hypothesis tracker configuration" and its test change.

### MD5. May a reported track disappear and come back?

**Decided (maintainer, 2026-12-24):** Option A. A reported track may disappear and return with its old ID.

The output is always the currently best explanation. When that changes, a track started within the last N scans may vanish or be replaced, and may return with its old ID. A track that was deleted after a long gap can return too, if a rival explanation still held it.

- **Option A (recommended): yes, and the spec says so.** Output has no extra delay. In the clutter runs that confirmed the target, its confirmed ID never changed (39 runs [P-tracker]). When two targets cross, IDs can still swap.
- **Option B: report a track as confirmed only once its start is settled.** Confirmation comes up to N scans after birth, and confirmed tracks then disappear only by deletion.
- **Option C: report only settled decisions.** ID changes fell by roughly 15 to 65% in crossing runs but did not disappear [P-tree], and all output is N scans late.

**If you choose B or C:** the identity and lifecycle requirements and the clean-target scan numbers change.

## Risks / Trade-offs

- **[A wrong density or a too-short window gives no tracks and no error]** → Required values, the documented condition and table, and a test that pins a configuration known never to start a track.
- **[More detections in a scan than `k_best` can hold]** Some detections then never get a birth, without an error → Decision 6, condition 2; stated in the spec and the rustdoc; a tree test at the limit.
- **[Densities must match the measurement noise]** At a noise of 100 m per axis the peak density is about 6e-8 per m³, so λ_FA = 1e-6 makes a miss beat a correct association at any time → stated in the rustdoc.
- **[More targets than the hypothesis list can hold]** → MD2; the limit is documented with class and spacing; a characterisation test uses ten targets 200 m apart.
- **[Uncommitted tracks can change]** → MD5; the spec bounds it to births within the window and to deletion. A track that one hypothesis deleted can return with its old ID while a rival still holds it.
- **[Score bias from deletion]** → Accepted. A vanished target's track ended after a median of 5 scans, the head's limit, but lasted 15 in the worst of 20 seeds [P-tree]. The tracker test uses a scene without clutter, where the track must end no later than the head's limit.
- **[Ballistic and orbital heads are only lightly covered]** The prototype used a constant-velocity stand-in for both → 2b tests one 7-D ballistic track through the real model, and the documentation claims no tuned settings for either head.
- **[Prototype code is not reviewed code]** → The implementation is written from this design and must pass the conformance target. No acceptance value depends on the prototype alone, except the clutter scenario's hit count (36 of 40, against 40 of 40 observed in all 20 seeds).
- **[Extracting shared functions could change Hungarian results]** → Existing tracker tests must pass unedited, and the benchmark CLI that CI runs must print the same metrics for every synthetic, ballistic and orbital scenario before and after the extraction (task 6.1). The `thresh-data` unit tests alone do not compare those scenarios with their baselines.
- **[Merge conflicts with #176 and #179]** → 2b starts from `develop` after #179; the trial archive is repeated after each rebase.
  - *State when 2b started (2026-12-24):* #176, #178 and #179 were still open. #179, at `95ea791`, makes the UAV head 6-D and adds one test at the end of `mod tests` in `tracker.rs`. Until it merges, the UAV head is 5-D and panics at its first prediction, so no 2b test uses a UAV-classed track, and 2b adds nothing at the end of that module. The 2b branch also contains #184 (`fix-imm-tracker-class-births`), which `develop` did not have yet.

## Migration Plan

1. **PR 2a.** Adds the tree, its tests, the gate entries and these artifacts. `AssociationStrategy::Mht` behaves as before and keeps its warning. Rollback: revert the PR.
2. **Speed-up PR.** Makes the tree faster without changing its results (Decision 13). Rollback: revert the PR; 2a and 2b do not depend on it.
3. **PR 2b.** Switches the tracker and deletes the old tree. Rollback: revert the PR; 2a stands alone.
4. **Archive PR.** Syncs the deltas and edits the `mht-tracking` Purpose by hand.

**For callers:**

| Before | After |
|---|---|
| `AssociationStrategy::Mht { n_scan, k_best, detection_prob, clutter_density }` | add `birth_density`, per m³ |
| `tracker.association_strategy` | `tracker.association_strategy()`; choose the strategy at construction |
| `HypothesisTree::expand` with a likelihood matrix | implement `TrackModel` and call `MhtTree::step` |
| `prune_k_best`, `prune_n_scan` | done inside `step`, which returns the committed `ScanRecord`; set `MhtTreeConfig::k_best` and `n_scan` |
| `consistent_track_assignments`, `best_hypothesis` | `leaves()[0]`: `tracks()` and `window()` |
| `marginal_probabilities` | removed; it had no caller, and its result ignored history |

**Later changes this one makes possible, none of them started here:** clustering, analytic IMM tracks under MHT, a public k-best assignment API (`murty-k-best-assignment`), and rejecting non-finite detections under Hungarian and JPDA.
