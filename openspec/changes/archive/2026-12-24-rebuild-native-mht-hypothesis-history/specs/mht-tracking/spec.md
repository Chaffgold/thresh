# Spec Delta

## MODIFIED Requirements

### Requirement: Hypothesis tree maintenance

The system MUST maintain a hypothesis tree where each node represents a global association hypothesis at one scan, with branches representing different feasible track-detection assignments. The possible children of a hypothesis are all feasible global assignments of the scan: each detection goes to at most one track, or is a false alarm or a new track. Children that N-scan or k-best pruning would discard need not be generated.

#### Scenario: Expanding hypotheses at a new scan

- **WHEN** a new scan arrives with M detections and a hypothesis has T existing tracks
- **THEN** the children kept for that hypothesis are the ones that would remain if every feasible global assignment were enumerated, scored and then pruned
- **AND** each child's cumulative score is its parent's score plus the terms that "Hypothesis score model" defines for the scan

### Requirement: N-scan pruning

The system MUST implement N-scan pruning with a configured depth N of at least 1. After scan t, when t > N, it SHALL commit the association decisions of the highest-scoring hypothesis for scans 1 to t − N, and SHALL remove exactly those hypotheses whose decisions at those scans differ from the committed decisions. Committed decisions SHALL NOT change at later scans. This step SHALL keep every hypothesis that agrees with the committed decisions, whatever its score.

#### Scenario: Pruning with N=3

- **WHEN** the hypothesis tree has accumulated 5 scans of data, N-scan depth is configured to 3 and there is no k-best limit
- **THEN** the pruner commits the highest-scoring hypothesis's association decisions at scans 1 and 2 and removes every hypothesis that decided either scan differently, even when no kept hypothesis repeats its decisions at scans 3 to 5
- **AND** every association possibility within the most recent 3 scans that is feasible under the committed decisions is preserved

#### Scenario: Committed decisions are not revisited

- **WHEN** the deferred-resolution model is run on the scans 2.1, 3.0, 5.0, 4.4 and 0.3 with N = 3 and no k-best limit
- **THEN** 3, 9, 27, 27 and 27 hypotheses are kept after scans 1 to 5
- **AND** scan 4 commits detection 2.1 to track A, and scan 5 commits detection 3.0 to track B
- **AND** the final maximum score is −6.039152683541779, although the maximum over all 243 unpruned histories is −5.8862025153065165

### Requirement: K-best pruning

The system MUST implement k-best pruning that retains only the top k global hypotheses ranked by cumulative score, and SHALL release the storage that only the discarded hypotheses used. "Exact k-best expansion" defines the candidates and the treatment of ties.

#### Scenario: Retaining top 50 hypotheses

- **WHEN** a scan has at least 500 feasible child hypotheses across the parents that agree with the committed decisions, and k is configured to 50
- **THEN** exactly the 50 highest-scoring children are kept
- **AND** no storage is held for the others

## ADDED Requirements

### Requirement: Per-hypothesis track states

Each global hypothesis SHALL carry its own track states. The feasible assignments, assignment scores and updated states of a child hypothesis SHALL be computed from its parent's track states, predicted to the time of the scan. Track states that result from one association history SHALL NOT be used to expand a hypothesis in which the same track has a different association history.

#### Scenario: The same assignment scores differently under different histories

- **WHEN** the deferred-resolution fixture assigns its scan-3 detection 5.0 to track B
- **THEN** the scan-3 score is −1.0471246793032758 for the parent that gave both earlier detections to track A, and −2.230062255676194 for the parent that gave both to track B

### Requirement: Hypothesis score model

A child hypothesis SHALL score its parent's cumulative score plus, for the scan:

- ln(P_D × predicted measurement density / λ_FA) for each track assigned a detection;
- ln(1 − P_D) for each missed track;
- 0 for each false alarm;
- ln(λ_B / λ_FA) for each new track.

P_D is the detection probability. λ_FA and λ_B are the false-alarm and birth densities, per unit volume of the measurement space.

#### Scenario: Changing the measurement unit does not change the scores

- **WHEN** the same scans are processed once in metres and once in kilometres, with states, covariances and both densities converted consistently
- **THEN** every hypothesis has the same cumulative score, within the reference tolerance

### Requirement: Gating within the hypothesis tree

An assignment of a detection to a track SHALL be feasible only when the squared Mahalanobis distance of its innovation, under the parent hypothesis's prediction, is at most the configured gate. An infeasible assignment SHALL generate no child hypothesis. The gate SHALL NOT depend on the false-alarm density or on the assignment's score.

#### Scenario: Broad prior with a small residual

- **WHEN** a detection lies within the gate of a track whose position variance is so large that the assignment scores below a miss plus a false alarm
- **THEN** the assignment is still a feasible child hypothesis, so that later scans can favour it

### Requirement: New-track branch

For every detection that a hypothesis assigns to no existing track, the tree SHALL offer a false-alarm branch and, when the birth density is positive and every component of the detection is finite, a new-track branch. A new-track branch SHALL add to that child hypothesis one track that starts from the detection. A birth density of zero SHALL disable new-track branches.

#### Scenario: Birth recovered after a miss

- **WHEN** the birth fixture is processed without N-scan or k-best pruning
- **THEN** 6, 20 and 185 hypotheses exist after scans 1, 2 and 3
- **AND** the highest-scoring hypothesis after scan 3 contains the track born from the scan-1 detection at 5.0

### Requirement: Order of pruning within a scan

In each scan the system SHALL apply N-scan pruning before k-best pruning, so that the k-best limit counts only hypotheses that agree with the committed decisions.

#### Scenario: N-scan pruning precedes k-best pruning

- **WHEN** the gated two-detection fixture is processed with N = 2 and k = 5
- **THEN** 3, 5 and 5 hypotheses are kept after scans 1, 2 and 3

### Requirement: Exact k-best expansion

The hypotheses kept after a scan SHALL be the k highest-scoring feasible children of all parents that agree with the committed decisions, or all of them when there are fewer than k. The limit SHALL apply across parents, not to each parent separately. Among children whose scores are equal within 1e-9 at the cut, any may be kept.

#### Scenario: A small limit can lose the best history

- **WHEN** the deferred-resolution fixture is processed without N-scan pruning
- **THEN** k = 3 ends with the maximum score −4.056137962656715, and k = 2 ends with −4.36634826630236

#### Scenario: Agreement with full enumeration

- **WHEN** a scan is small enough to enumerate every feasible child
- **THEN** the kept scores equal the k highest enumerated scores within the reference tolerance

### Requirement: Repeatable hypothesis ranking

Processing the same scans with the same configuration SHALL produce the same kept hypotheses in the same order, the same committed decisions and the same reported tracks, apart from the numeric values of track IDs. Best-hypothesis selection, N-scan commitment and k-best pruning SHALL use one ranking by descending cumulative score. The order among hypotheses whose scores are equal within 1e-9 is not otherwise specified.

#### Scenario: Repeated runs agree

- **WHEN** a scan sequence that contains equal-scoring hypotheses is processed twice with the same configuration
- **THEN** the kept histories, their order, their scores and the committed decisions are identical, and the reported tracks are identical apart from ID values

### Requirement: Finite hypothesis scores

No kept hypothesis SHALL have a non-finite score. An assignment whose squared distance or score is not finite, or whose innovation covariance is not positive definite, SHALL be infeasible. A detection with a non-finite component SHALL be neither assigned nor used to start a track.

#### Scenario: Non-finite detection

- **WHEN** a scan contains one valid detection and one detection with a NaN component
- **THEN** the scan is processed without a panic
- **AND** the kept scores equal those of a scan with the valid detection alone

### Requirement: Bounded hypothesis storage

After each scan, the hypothesis tree SHALL hold track states and association records only for kept hypotheses and their most recent N scans, and SHALL release everything else, including the track states of a committed scan. Outside the tree, the tracker may keep, for each ID that a kept hypothesis contains, a published state history bounded by the track's configured maximum length, and innovation statistics of constant size.

#### Scenario: Storage does not grow with time

- **WHEN** 200 scans are processed with fixed N, fixed k and a fixed number of tracks and detections
- **THEN** after every scan the number of stored per-scan association records is at most k × N

### Requirement: Track lifecycle within a hypothesis

Each hypothesis SHALL apply the confirmation and deletion policies of a track's class to that track's own association history in that hypothesis. A track deleted in a hypothesis SHALL take no part in, and add no score to, that hypothesis's later scans. The reported lifecycle state, hit count and age of a track SHALL be those of the highest-scoring hypothesis.

#### Scenario: Hit counts follow the reported history

- **WHEN** the highest-scoring hypothesis changes to one that assigned detections to a track at scans the previous one had labelled false alarms
- **THEN** the reported hit count is the number of detections the new hypothesis assigned to the track, including its birth

#### Scenario: Deleted track stops scoring

- **WHEN** a track reaches its class's deletion condition in a hypothesis
- **THEN** that hypothesis adds no miss score for the track at any later scan

### Requirement: ID retirement across hypotheses

Deletion of a track in one hypothesis SHALL NOT retire its ID while another kept hypothesis holds the track. The ID SHALL be retired when no kept hypothesis holds the track. The reported lifecycle state may change without a direct lifecycle transition when the highest-scoring hypothesis changes.

#### Scenario: A deleted track is restored by a rival hypothesis

- **WHEN** the clean target of "Track initiation within the N-scan window" is detected at scans 1 to 8, not detected at scans 9 to 12, and detected from scan 13 at its true x and y but 80 m higher in z
- **THEN** the track is absent after scan 13, because the highest-scoring hypothesis has deleted it
- **AND** after scan 14 it is reported again, confirmed, with its original ID and 10 hits

### Requirement: Track identity across hypotheses

A track's ID SHALL be fixed by the detection that starts it and SHALL be the same in every hypothesis that contains that track. An ID SHALL NOT denote tracks started by different detections. When the highest-scoring hypothesis changes, a reported track may be withdrawn and may later be restored with the same ID. A track whose birth is committed SHALL be withdrawn only when the reported hypothesis has deleted it.

#### Scenario: An uncommitted birth is withdrawn and restored

- **WHEN** the birth fixture is processed with N = 2
- **THEN** the track born at 5.0 is in the highest-scoring hypothesis after scan 1, absent after scan 2, and present after scan 3 with the ID it had after scan 1

#### Scenario: A reported track is withdrawn and restored by the tracker

- **WHEN** the clean target of "Track initiation within the N-scan window" is detected at scans 1, 3 and 4 but not at scan 2, with λ_FA = 1e-8 per m³, λ_B = 2e-8 per m³ and the other values unchanged
- **THEN** one tentative track is reported after scan 1 and none after scan 2
- **AND** the track of scan 1 is reported with the same ID and 2 hits after scan 3, and confirmed with 3 hits after scan 4

### Requirement: Birth state under multi-hypothesis tracking

Under multi-hypothesis tracking, a new track SHALL start at the detection that started it. Its measured components SHALL have the tracker's measurement-noise covariance, and every other component SHALL start with the value and variance that the other association strategies give it. Births under the other association strategies SHALL NOT change.

#### Scenario: Unknown-class birth

- **WHEN** a tracker with 5 m measurement noise starts a track of class Unknown from a position detection
- **THEN** under multi-hypothesis tracking its position variance is 25 m² per axis and its velocity variance is the Unknown head's
- **AND** under Hungarian association its position variance is the Unknown head's

### Requirement: Track initiation within the N-scan window

A detection SHALL start a lasting track only when the highest-scoring hypothesis labels it a new track at the scan that commits it. A detection committed as a false alarm SHALL NOT start a track later. The documentation of the multi-hypothesis configuration SHALL state this condition, the units of both densities, and a worked example of a configuration that never starts a track.

#### Scenario: Clean target

- **WHEN** a class-Unknown target moving at (5, 3, 0) m/s is detected without error at 20 scans one second apart, with 5 m measurement noise, gate 50, P_D = 0.9, λ_FA = 1e-6 per m³, λ_B = 1e-7 per m³, N = 3 and k = 50
- **THEN** one track is reported and confirmed by scan 3, no other ID is ever reported, and after scan 20 the track has 20 hits

#### Scenario: Target in clutter

- **WHEN** the committed fixed-seed scene is processed with the same configuration. In that scene the target starts at (100, 200, 50) m and is first detected one step later at (105, 203, 50) m. It is observed for 40 scans, each with 10 additional detections drawn uniformly from [0, 1000] × [0, 1000] × [0, 100] m
- **THEN** a confirmed track follows the target from its first confirmation to the last scan under one ID, with at least 36 hits
- **AND** this scenario does not constrain other tracks started by clutter

#### Scenario: Window too short to start a track

- **WHEN** the clean target is processed with N = 1 and the other values unchanged
- **THEN** every detection is committed as a false alarm and no track is ever reported

### Requirement: Hypothesis limit needed for track initiation

When the birth density is below the false-alarm density, a hypothesis limit smaller than the number of detections in a scan plus one leaves some detections without a new-track hypothesis. The documentation of the multi-hypothesis configuration SHALL state this minimum. With a limit at or above the minimum, every detection of the first scan SHALL have a new-track hypothesis.

#### Scenario: The hypothesis limit covers every first-scan birth

- **WHEN** the first scan has M detections far from each other, there are no existing tracks, 0 < λ_B < λ_FA and k is at least M + 1
- **THEN** for every detection, a kept hypothesis contains the track started by that detection

### Requirement: Multi-hypothesis tracker configuration

The tracker SHALL refuse to be constructed with a multi-hypothesis configuration that has a detection probability outside (0, 1); a false-alarm density, birth density or measurement-noise standard deviation that is not finite and positive; a gate that is NaN or not positive; or an N-scan depth or hypothesis limit of 0. The refusal SHALL name the invalid parameter and its value. The caller SHALL supply both densities; the system SHALL NOT substitute a default.

#### Scenario: Invalid configuration

- **WHEN** a caller supplies a detection probability of 1, a false-alarm density of 0, a NaN birth density, an N-scan depth of 0, a hypothesis limit of 0, a NaN or negative gate, or a measurement-noise standard deviation of 0 or NaN
- **THEN** construction is refused with a message naming that parameter, before any scan is processed

#### Scenario: Infinite gate

- **WHEN** a caller supplies an infinite gate and an otherwise valid configuration
- **THEN** construction succeeds, and no assignment is excluded because of its distance

### Requirement: Association strategy fixed at construction

A tracker's association strategy SHALL be readable but SHALL NOT be changeable after construction. No way of constructing a tracker SHALL combine multi-hypothesis tracking with interacting-multiple-model tracks, and the documentation SHALL state that the combination is unsupported.

#### Scenario: Strategy cannot be switched

- **WHEN** code outside the tracker assigns a new association strategy to an existing tracker
- **THEN** it does not compile

#### Scenario: Interacting-multiple-model tracker

- **WHEN** a tracker is constructed with interacting-multiple-model tracks
- **THEN** its reported association strategy is not multi-hypothesis tracking

### Requirement: Reclassification across hypotheses

Under multi-hypothesis tracking, reclassifying a reported track SHALL apply to that track in every kept hypothesis that contains it.

#### Scenario: Reclassification survives a change of hypothesis

- **WHEN** a track is reclassified and a later scan changes the highest-scoring hypothesis to another one that contains the track
- **THEN** the reported track has the new class and its state dimension

### Requirement: Innovation statistics across hypotheses

Under multi-hypothesis tracking, the tracker's normalized-innovation-squared statistics SHALL contain exactly the updates on the association history of the highest-scoring hypothesis since the last reset, under the same warm-up and finiteness exclusions as other hard-assigned updates.

#### Scenario: Clean-target sample count

- **WHEN** the clean target of "Track initiation within the N-scan window" has been processed for 20 scans
- **THEN** the statistics contain 17 samples: 19 updates after the birth, less the 2 warm-up updates

#### Scenario: Updates made before the history became the best one

- **WHEN** the clean target is processed for 20 scans with λ_FA = 5e-6 per m³, λ_B = 5e-7 per m³ and N = 5, and the other values unchanged
- **THEN** no track is reported before scan 5
- **AND** after scan 5 the reported track has 5 hits and the statistics contain 2 samples
- **AND** after scan 20 the statistics contain 17 samples

### Requirement: Native conformance with the exhaustive reference

The native hypothesis tree SHALL be compared with the exhaustive reference after every scan of the committed fixtures, for kept histories, cumulative scores, best history and committed decisions. The comparison SHALL run without pruning and with N = 1 and N = 2, and with N = 3 on one five-scan fixture. It SHALL include one fixture with a vector state and a two-component measurement. These tests SHALL meet the protection rules of the native reference lane.

#### Scenario: Kept hypotheses under N-scan pruning

- **WHEN** the committed fixtures are processed natively without a k-best limit
- **THEN** the histories kept after each scan equal the reference's, with these counts:

  | Fixture | No pruning | N = 1 | N = 2 |
  |---|---|---|---|
  | Deferred-resolution | 3, 9, 27 | 3, 3, 3 | 3, 9, 9 |
  | Gated two-detection | 3, 9, 51 | 3, 3, 5 | 3, 9, 17 |
  | Gated non-nested | 3, 7, 13 | 3, 3, 2 | 3, 7, 4 |
  | Birth | 6, 20, 185 | 6, 3, 6 | 6, 20, 30 |
  | Empty-final-scan | 3, 9, 9 | 3, 3, 1 | 3, 9, 3 |

#### Scenario: Crossing fixture with a vector state

- **WHEN** two tracks with prior mean position (0, 0) and velocity (1, 1), and position (0, 4) and velocity (1, −1), are processed natively under this model:
  - **State:** constant velocity over unit time steps, prior variance 1 for position and 0.25 for velocity, and process covariance 0.05 × [[1/3, 1/2], [1/2, 1]] on each axis (position, velocity).
  - **Measurement:** two-component position with variance 0.25 per component.
  - **Densities:** P_D = 0.9 and λ_FA = 0.01, with no births and no gate.
  - **Scans:** {(1.2, 0.9), (0.9, 3.1), (2.5, 2.2)}, {(2.3, 1.9), (1.8, 2.2), (2.6, 2.8)}, {(3.1, 2.7), (3.4, 1.5)}, {(4.2, 3.9), (3.9, 0.3), (6, 6)}.
- **THEN** 13, 169, 1183 and 15,379 hypotheses are kept without pruning, and the maximum score is 21.266217728563273
- **AND** the same histories and scores are produced by the reference
