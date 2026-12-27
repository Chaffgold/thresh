# Design

## Context

See `proposal.md` for motivation and scope. Baseline: `develop` at `df61626`.

**The defect.** `MultiObjectTracker::birth_track` builds a newborn track's state and covariance from the class head, then, in an IMM tracker, passes them to `ImmFilter::new`. That constructor takes moments in the bank's common state `[x, vx, y, vy, z, vz]` and projects them into each mode with `StateMapping::from_common`. A head whose state is not 6D therefore fails inside the mappings.

Measured on the baseline, six scans of `step_classed` per class and stock bank:

| Head | `cv_ca` | `cv_ctrv` | `cv_ca_ctrv_ct` |
|---|---|---|---|
| Ballistic (7D) | panic: matrix addition dimensions mismatch | panic: "Unable to copy from a matrix with a different shape" | panic: same as `cv_ctrv` |
| UAV (5D on the baseline) | panic: "Matrix index out of bounds" | panic: same as Ballistic | panic: "Matrix index out of bounds" |
| the nine 6D heads | one confirmed 6D track | one confirmed 6D track | one confirmed 6D track |

**What already holds.**
- `reclassify` leaves an IMM track's state alone and documents why: "the bank owns the common 6D space"; only the class tag changes. A 6D IMM track can therefore already carry the ballistic tag.
- In an IMM tracker the head's motion model is never run: `predict_imm` steps the bank. An orbital-classified track is followed by the bank's modes, not by Kepler+J2.
- `ImmConfig::cv_ca_ctrv_ct` documents that reentry dynamics enter an IMM bank as a mode, through `Reentry7Mapping`, and that the stock banks are deliberately not extended.

## Goals / Non-Goals

**Goals.**
- A track of any class with a head of at least 6D can be born, confirmed and followed in an IMM tracker.
- The rule is written down in `track-management` and in rustdoc.
- 6D heads keep bit-identical birth moments.

**Non-Goals.**
- Running a head's own motion model for some tracks inside an IMM tracker.
- Any change to association, the head definitions, the single-model tracker paths or `thresh-filter`.
- The other defects listed under "Related findings".

## Decisions

### 1. An IMM track is born in the common state: the head's moments, truncated

`birth_track` computes the head's birth state and covariance as before. In an IMM tracker it then keeps the leading six components and the leading 6×6 covariance block, and uses the result both for the track and for `ImmFilter::new`. Every head lays out its state with `[x, vx, y, vy, z, vz]` first, which is what `reclassify` and `adapt_track_dimension` already rely on, so the restriction is a truncation. The orbital head's measured-radius velocity prior is applied before the truncation and survives it.

The track's own state is truncated too, not only the bank's input: otherwise a ballistic track would report a 7D state at birth and a 6D one after its first prediction.

Consequences for the ballistic head:
- its position prior (1 km)² and velocity prior (≈ 3.2 km/s)² carry over unchanged. They are what lets a zero-velocity birth re-associate with a target that moves kilometres per scan;
- β is not estimated by the track. A bank mode that has a β (a `Reentry7Mapping` mode) starts it from the mapping's `beta_init` and `beta_var`, not from the head's.

**Alternatives considered.**
- *Reject ballistic births in an IMM tracker with a clear error.* Rejected: it keeps the class unusable in IMM trackers, although `reclassify` already produces ballistic-tagged IMM tracks, and it blocks the documented route of a custom reentry bank, which also needs a ballistic birth to succeed.
- *Keep 7D classes on their head's single model inside an IMM tracker.* This gives the best reentry accuracy without a custom bank, and it is the literal reading of the live scenario "Ballistic head uses the reentry model". Rejected for this fix: prediction, update, reclassification and filter clean-up would each need a second per-track path, and `reclassify` would have to move tracks between the bank and a single filter. It also contradicts the documented rule that the bank owns the state of an IMM track. It remains possible as a separate feature.
- *Take the common-state width from the bank's mappings (`StateMapping::common_dim`).* Rejected: every library mapping, the tracker's 3×6 observation matrix and `ImmFilter` itself fix it at six. A private constant states that in one place.

### 2. A head shorter than the common state is refused at birth, by name

A head with fewer than six components leaves part of the kinematic state without a prior. No value here could be defended for the missing variance, and zero would make the covariance singular. The birth therefore panics with a message that names the class, the head's dimensions and the common state. It panicked before as well, with an index or shape error.

The check is at birth, not at construction, because `MultiObjectTracker::heads` is a public field that callers replace after construction.

On the baseline the default UAV head is such a head (5D). It is malformed for the single-model tracker too, which panics on a UAV track's first prediction, and correcting it is a head change outside this fix. Once that head is 6D, UAV births work in an IMM tracker with no further change; this was checked by running the new tests against a 6D UAV head.

### 3. Spec delta: one ADDED requirement, one MODIFIED

`track-management` gains "IMM tracker class births". It states the birth rule and, as scenarios, two rules that already held in the code: reclassification leaves an IMM track in the common state, and the bank's modes, not the head's motion model, propagate it.

Two live requirements say otherwise, with no exception for IMM trackers, so adding the new one alone would leave the capability contradicting itself:

- **"Ballistic and orbital track heads"** says a ballistic track runs the 7D reentry model and exposes β, and an orbital track runs Kepler+J2. The code never did that for orbital tracks in an IMM tracker, and after this change does not for ballistic ones. This requirement is MODIFIED: its body says a tracker with an IMM bank does not run a head's motion model, and its two scenarios apply to "a tracker without an IMM filter bank". Nothing it says about such trackers changes. No pending work touches this requirement, and a trial archive of this change and `rebuild-native-mht-hypothesis-history` in either order gives the same specs.
- **"Class-specific track heads"**, scenario "Class reclassification", says a reclassified track switches motion model "with state vector adaptation". This one is left alone. A MODIFIED requirement replaces the live text in full at archive time, and other pending work rewrites the scenario "Heterogeneous target class tracking" of the same requirement directly in the live spec; a delta written from today's text would undo that edit. The new scenario "Reclassification of an IMM track" states the IMM rule and says in so many words that no state vector adaptation takes place. Scoping the older scenario is left to a later change.

**Alternative considered.** *Only add the new requirement.* It keeps the delta to one block, but after archive the capability would state both "a ballistic track exposes the ballistic coefficient" and "the ballistic coefficient is not part of the track's state".

### 4. Tests live apart from the tracker's main test module

The tracker-level tests are a new integration target, `tests/imm_class_births.rs`, and the helper's unit tests are a separate module at the end of `tracker.rs`. Other open work edits the main `tests` module of `tracker.rs` and `heads.rs`.

The every-class test selects classes by head dimension, not by name, so it does not depend on whether the UAV head is 5D or 6D.

## Measured behaviour

One ballistic-classified detection per second for 40 scans, Gaussian position noise σ = 50 m (seed 7), tracker noise 50 m, gate 500. Truth is propagated by the ballistic head's own reentry model. RMS errors are over scans 11–40.

Exo-atmospheric arc (400 km up, ≈ 3 km/s, gravity only):

| Tracker | Confirmed at | Hits | Track identities | RMS position | RMS velocity | Worst condition number, scan ≥ 3 |
|---|---|---|---|---|---|---|
| single-model 7D head (reference) | scan 2 | 40 | 1 | 47 m | 9 m/s | 1.9e5 |
| IMM `cv_ca` | scan 2 | 40 | 1 | 53 m | 19 m/s | 31 |
| IMM `cv_ctrv` | scan 2 | 40 | 1 | 61 m | 32 m/s | 179 |
| IMM `cv_ca_ctrv_ct` | scan 2 | 40 | 1 | 55 m | 22 m/s | 163 |

Reentry arc (60 km up, descending at ≈ 3 km/s, drag rising to several g):

| Tracker | Confirmed at | Hits | Track identities | RMS position | RMS velocity |
|---|---|---|---|---|---|
| single-model 7D head (reference) | scan 2 | 40 | 1 | 42 m | 21 m/s |
| IMM `cv_ca` | scan 2 | 40 | 1 | 357 m | 242 m/s |
| IMM `cv_ca_ctrv_ct` | scan 2 | 40 | 1 | 346 m | 343 m/s |
| IMM custom CA + reentry bank | scan 2 | 40 | 1 | 49 m | 21 m/s |

Covariance consistency on the same two runs: position NEES (the squared position error in units of the reported 3×3 position covariance; about 3 when the covariance is honest), scans 11–40:

| Tracker | Exo-atmospheric, mean / max | Reentry, mean / max |
|---|---|---|
| single-model 7D head (reference) | 2.5 / 12 | 1.9 / 13 |
| IMM `cv_ca` | 2.4 / 13 | 119 / 514 |
| IMM `cv_ctrv` | 3.8 / 13 | 72 / 644 |
| IMM `cv_ca_ctrv_ct` | 2.4 / 12 | 111 / 494 |
| IMM custom CA + reentry bank | 2.4 / 12 | 2.0 / 12 |

Reading:
- The wide velocity prior behaves well in the bank. The track confirms at the second scan, and the prior is forgotten within two updates: the covariance stays positive definite with a condition number below 200, lower than the reference's because there is no β.
- Above the atmosphere the stock banks follow the target about as well as the reentry head. They have no gravity model and absorb the 8.7 m/s² fall in the acceleration mode and process noise.
- During reentry the stock banks keep the track but lag badly: at scan 24 the `cv_ca` error is 0.7 km and 400 m/s while the reported position sigma is 33 m. No stock mode models drag. This is a property of the banks, not of the birth, and a bank with a reentry mode removes it.
- The stock banks' reported covariance is honest above the atmosphere and not through reentry, where the worst scan of `cv_ca` is 738 m off with a reported 3D position sigma of 56 m. A consumer that gates or fuses on that covariance is misled. The lag belongs to the banks whatever the class tag; it is stated in the rustdoc of `new_imm_position` and in the CHANGELOG, and not corrected here.
- With the same data classified `Unknown` (tight velocity prior) no track ever confirms on the exo-atmospheric arc: 40 scans start 40 tracks. The head's prior is what makes the birth work.
- With a gate of 16 instead of 500 the IMM `cv_ca` tracker and the single-model reference each lose and restart the track once on the exo-atmospheric arc. The gate, not the bank, causes that.

## Related findings (not fixed here)

- **JPDA association in an IMM tracker does not update the bank.** `association_strategy` is a public field, so an IMM tracker can be switched to JPDA. `step_jpda` writes the updated moments to the track but never to its `ImmFilter`, and the next `predict_imm` overwrites the track from the bank, which has seen no measurement. Measured with a 50 m/s aircraft and `cv_ca`: the position error grows every scan (−327 m after 15 scans) and `mode_probabilities` stays unset. All classes are affected; it is not a dimension fault.
- **MHT association in an IMM tracker** does not associate ballistic births (40 scans, 40 track identities). This is the documented state of `AssociationStrategy::Mht`, which `rebuild-native-mht-hypothesis-history` replaces.
- **The default UAV head is 5D** with a 6D motion model (Decision 2).
- The ECEF, great-circle, stereographic and recentred-ENU trackers use neither the head registry nor an IMM bank, and always give a new track a 6D state. They are not affected.

## Risks / Trade-offs

- A caller who tags detections ballistic in an IMM tracker with a stock bank now gets a track without drag modelling, where there was a panic. Through reentry that track lags, and its covariance understates the error by a wide margin ("Measured behaviour"). The rustdoc of `new_imm_position` says so and points to `Reentry7Mapping`.
- The new requirement fixes a panic as the outcome for a short head. Turning it into an error would change the signature of `step` and its siblings.
