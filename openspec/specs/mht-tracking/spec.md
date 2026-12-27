# mht-tracking Specification

## Purpose
Multi-hypothesis tracking (MHT): a tree of track-detection association hypotheses for each independent cluster of tracks and detections, expanded at each scan with new-track and false-alarm options and scored by a cumulative log-likelihood ratio; N-scan pruning that commits the best hypothesis's older decisions and removes the hypotheses that disagree; k-best pruning that keeps only the top-scoring hypotheses of each cluster; and extraction of track states, covariances, and consistent track IDs from the highest-scoring hypothesis.

## Requirements

### Requirement: Hypothesis tree maintenance

The system MUST maintain, for each cluster, a hypothesis tree where each node represents an association hypothesis of the cluster at one scan, with branches representing different feasible track-detection assignments. The possible children of a hypothesis are all feasible assignments of the cluster's detections: each detection goes to at most one track, or is a false alarm or a new track. Children that N-scan or k-best pruning would discard need not be generated.

#### Scenario: Expanding hypotheses at a new scan

- **WHEN** a new scan gives a cluster M detections and a hypothesis of that cluster has T existing tracks
- **THEN** the children kept for that hypothesis are the ones that would remain if every feasible assignment were enumerated, scored and then pruned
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

The system MUST implement k-best pruning that retains, in each cluster, only the top k hypotheses ranked by cumulative score, and SHALL release the storage that only the discarded hypotheses used. The limit SHALL apply to each cluster separately, not to the scene. "Exact k-best expansion" defines the candidates and the treatment of ties.

#### Scenario: Retaining top 50 hypotheses

- **WHEN** a scan has at least 500 feasible child hypotheses in one cluster, across the parents that agree with the committed decisions, and k is configured to 50
- **THEN** exactly the 50 highest-scoring children are kept
- **AND** no storage is held for the others

### Requirement: Best-hypothesis track extraction

The system MUST extract track states from the highest-scoring global hypothesis for output to downstream consumers.

#### Scenario: Extracting confirmed tracks

**WHEN** the tracker is queried for current track states after an MHT update cycle

**THEN** it selects the highest-scoring global hypothesis and returns the track states and covariances associated with that hypothesis

**SHALL** provide consistent track IDs across timesteps, with ID continuity determined by the best hypothesis's association history

### Requirement: Exhaustive reference verification
The project SHALL maintain an exhaustive reference enumeration of global association hypotheses for multi-scan MHT fixtures. The reference SHALL be authored independently of the production hypothesis tree and share no code with it. The committed fixtures SHALL be wholly invented, and each SHALL have at most 100,000 global hypotheses so that exhaustive enumeration stays practical in the native test lane.

#### Scenario: Deferred-resolution fixture
- **WHEN** the fixture is configured as follows:
  - **Tracks and model:** two scalar random-walk tracks A and B with prior means 0 and 4 and prior variances 1, process variance 0.5 per scan and measurement variance 0.5.
  - **Detection and births:** detection probability 0.9 and false-alarm density 0.05, with no births and no gate.
  - **Scans:** one detection per scan, at 2.1, 3.0 and 5.0.
  - **Per-scan score:**
    - an assignment scores ln(detection probability × predicted Gaussian density / false-alarm density);
    - a miss scores ln(1 − detection probability);
    - a false alarm scores 0.
- **THEN** the reference enumerates exactly 27 hypotheses, and no hypothesis assigns one detection to two tracks
- **AND** the maximum-score history is A, A, B, with per-scan scores −1.7802254585825268, −1.228787824770912 and −1.0471246793032758, and cumulative score −4.056137962656715
- **AND** the runner-up is B, B, B with −4.36634826630236

### Requirement: Exhaustive enumeration of association events
For each scan, the exhaustive reference SHALL enumerate every feasible global association event:
- each existing track is either missed or assigned at most one detection;
- each detection is assigned to at most one track, or labelled a false alarm, or labelled a new track when the fixture enables births;
- detections outside a fixture's gate are infeasible for that track.

#### Scenario: Gated, empty-scan and birth fixtures
- **WHEN** the deferred-resolution model is reused with these variations:
  - **Gated two-detection fixture:** gate 9 on the squared normalised innovation and scans {2.5}, {0.5}, {2.5, 5.0}.
  - **Gated non-nested fixture:** gate 9 and scans {2.5}, {5.0}, {−2.0}.
  - **Empty-final-scan fixture:** no gate and scans {2.1}, {3.0}, {}.
  - **Birth fixture:**
    - one track with prior mean 0 and variance 0.25;
    - false-alarm density 0.01 and birth density 0.02, with a new track scoring ln(birth density / false-alarm density) and starting at its detection with variance 0.5;
    - gate 9 and scans {0.1, 5.0}, {−0.1}, {0.0, 5.2}.
- **THEN** hypothesis counts and maximum cumulative scores are:

  | Fixture | Hypotheses | Maximum cumulative score |
  |---|---|---|
  | Gated two-detection | 51 | −1.1827855182382336 |
  | Gated non-nested | 13 | −4.919774326293078 |
  | Empty-final-scan | 9 | −6.741456196614258 |
  | Birth | 185 | 11.96617537989422 |
- **AND** the birth fixture's best history contains a track born from the scan-1 detection at 5.0, missed at scan 2 and re-detected at 5.2 in scan 3

### Requirement: Reference hypothesis scores and fixture models
Each reference hypothesis SHALL carry the sum of its per-scan log scores along its complete history. Every fixture SHALL declare its score, state, birth and gate models. A fixture's declared models define only that fixture's expected values; they do not specify the production tracker's scoring, birth initialisation or gating.

Expected values SHALL be committed at full float64 precision with hand-derived anchors and compared with an absolute tolerance of 1e-10 plus a relative tolerance of 1e-9.

#### Scenario: Fixture models and precision are declared
- **WHEN** a committed reference fixture is inspected
- **THEN** it declares its score, state, birth and gate models
- **AND** its expected values are committed at full float64 precision with hand-derived anchors

### Requirement: Contract-neutral reference assertions
Contract-neutral reference assertions SHALL be limited to properties implied by this capability's hypothesis-tree, k-best and extraction requirements:
- exact hypothesis sets and counts;
- exact cumulative scores;
- no detection reused within a scan;
- score ranking, compared as ordered groups of scores tied within 1e-9;
- the maximum-score hypothesis without pruning.

#### Scenario: Tied cumulative scores
- **WHEN** a fixture contains distinct hypotheses whose cumulative scores are equal within 1e-9
- **THEN** ranking is asserted as ordered tie groups, with membership-only comparison within each group, never as an arbitrary order inside a group, and no asserted prefix ends inside a tie group

### Requirement: Rule-specific assertions require defining requirements
Assertions of an N-scan commit rule, a track-identity policy, a tie-break order or native conformance SHALL be added only together with requirements of this capability that define them.

#### Scenario: Reference evidence is not native conformance
- **WHEN** the reference suite passes
- **THEN** it certifies only the reference enumeration of the committed fixtures
- **AND** native hypothesis-tree conformance, N-scan commitment and track identity count as verified only through assertions that requirements of this capability define and that compare native output with this reference

### Requirement: Reference tests run in the native lane
The required reference tests SHALL run in the native test lane without Python. That lane SHALL fail when a required reference test is missing, renamed without a manifest update, ignored, failing, or when the target executes zero tests.

#### Scenario: Reference tests cannot disappear
- **WHEN** a required reference test is removed, renamed without a manifest update, marked ignored, filtered out, or fails, or the target runs zero tests
- **THEN** the native lane fails rather than reporting the reference as verified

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

In each scan the system SHALL apply N-scan pruning before k-best pruning, so that the k-best limit counts only hypotheses that agree with the committed decisions. The limit on a merged list, which "Merging clusters" defines, applies to the parents and precedes both.

#### Scenario: N-scan pruning precedes k-best pruning

- **WHEN** the gated two-detection fixture is processed as one list with N = 2 and k = 5
- **THEN** 3, 5 and 5 hypotheses are kept after scans 1, 2 and 3

### Requirement: Exact k-best expansion

The hypotheses kept of a cluster after a scan, before it is split, SHALL be the k highest-scoring feasible children of all its parents that agree with the committed decisions, or all of them when there are fewer than k. The limit SHALL apply across the parents of the cluster, not to each parent separately. Among children whose scores are equal within 1e-9 at the cut, any may be kept.

#### Scenario: A small limit can lose the best history

- **WHEN** the deferred-resolution fixture is processed as one list without N-scan pruning
- **THEN** k = 3 ends with the maximum score −4.056137962656715, and k = 2 ends with −4.36634826630236

#### Scenario: Agreement with full enumeration

- **WHEN** a scan is small enough to enumerate every feasible child
- **THEN** the kept scores equal the k highest enumerated scores within the reference tolerance

### Requirement: Repeatable hypothesis ranking

Processing the same scans with the same configuration SHALL produce the same clusters and kept hypotheses in the same order, the same committed decisions and the same reported tracks, apart from the numeric values of track IDs. In each cluster, best-hypothesis selection, N-scan commitment and k-best pruning SHALL use one ranking by descending cumulative score. The order among hypotheses whose scores are equal within 1e-9 is not otherwise specified.

#### Scenario: Repeated runs agree

- **WHEN** a scan sequence that contains equal-scoring hypotheses is processed twice with the same configuration
- **THEN** the kept histories, their order, their scores and the committed decisions are identical, and the reported tracks are identical apart from ID values

#### Scenario: Repeated runs with merging and splitting clusters agree

- **WHEN** a scan sequence in which clusters merge and split is processed twice with the same configuration and a hypothesis limit
- **THEN** the clusters, their order and the hypotheses in each are identical

### Requirement: Finite hypothesis scores

No kept hypothesis SHALL have a non-finite score. An assignment whose squared distance or score is not finite, or whose innovation covariance is not positive definite, SHALL be infeasible. A detection with a non-finite component SHALL be neither assigned nor used to start a track.

#### Scenario: Non-finite detection

- **WHEN** a scan contains one valid detection and one detection with a NaN component
- **THEN** the scan is processed without a panic
- **AND** the kept scores equal those of a scan with the valid detection alone

### Requirement: Bounded hypothesis storage

After each scan, the hypothesis trees SHALL hold track states and association records only for kept hypotheses and their most recent N scans, and SHALL release everything else, including the track states of a committed scan. Every cluster SHALL contain a current track, or a track or detection of an uncommitted record. Outside the trees, the tracker may keep, for each ID in a kept hypothesis, a state history bounded by the track's maximum length, and innovation statistics of constant size.

#### Scenario: Storage does not grow with time

- **WHEN** 200 scans are processed with fixed N, fixed k and a fixed number of tracks and detections
- **THEN** after every scan the number of stored per-scan association records of each cluster is at most k × N
- **AND** the number of clusters is at most the number of distinct tracks and detections that the hypotheses and their uncommitted records contain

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

When the birth density is below the false-alarm density, a hypothesis limit smaller than the number of detections that a cluster receives in a scan plus one leaves some of them without a new-track hypothesis. The documentation of the multi-hypothesis configuration SHALL state this minimum. With a limit of at least 2, every detection of the first scan SHALL have a new-track hypothesis when there are no existing tracks.

#### Scenario: The hypothesis limit covers every first-scan birth

- **WHEN** the first scan has M detections far from each other, there are no existing tracks, 0 < λ_B < λ_FA and k is at least M + 1
- **THEN** for every detection, a kept hypothesis contains the track started by that detection

#### Scenario: A small limit covers the first scan of a large scene

- **WHEN** the first scan has 60 detections, there are no existing tracks, 0 < λ_B < λ_FA and k is 2
- **THEN** there are 60 clusters, and in each of them a kept hypothesis contains the track started by its detection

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

### Requirement: Independent hypothesis clusters

The multi-hypothesis tracker SHALL keep one ranked list of hypotheses per cluster, a set of tracks and uncommitted detections. No track and no detection SHALL be in two clusters. A global hypothesis is one hypothesis from every cluster, and its score is the sum of their scores and of the terms of the committed scans. The highest-scoring global hypothesis SHALL be the combination of the best hypothesis of every cluster.

#### Scenario: Two distant groups have separate lists

- **WHEN** the "two separate groups" fixture is processed without pruning. It has the model and the scans of the gated two-detection fixture, and beside them the two tracks and the scans of the gated non-nested fixture, all shifted by 1000
- **THEN** after scans 1, 2 and 3 there are two lists, with 3 and 3, 9 and 7, and 51 and 13 hypotheses
- **AND** they represent 9, 63 and 663 global hypotheses, whose maximum score after scan 3 is −6.10255984453131, the sum of the maximum scores of the two fixtures

### Requirement: Merging clusters

At the start of a scan, the clusters in which some kept hypothesis has a track whose gate contains the same usable detection SHALL be merged, and the detection SHALL join them. A detection in no such gate SHALL start a cluster of its own. The merged list SHALL hold the k highest-scoring combinations of one hypothesis per merged cluster, or all of them without a limit. The clusters may differ in the scan of their oldest uncommitted decision.

#### Scenario: A rival hypothesis links two clusters

- **WHEN** the "meeting groups" fixture is processed with N = 2: the model of the gated two-detection fixture, tracks with prior means 0 and 8 and prior variances 1, and scans {0.1, 7.8}, {4.0}, {0.2, 8.1}, {−0.1, 7.9}
- **THEN** there are two lists of 2 hypotheses after scan 1
- **AND** scan 2 merges them into one list of 8, although only hypotheses that missed a track at scan 1 have detection 4.0 in a gate

#### Scenario: Clusters of different age merge

- **WHEN** the "joining birth" fixture is processed without pruning: the model and the prior track of the birth fixture, and scans {0.1}, {−0.1, 6.0}, {3.0}, {0.0, 6.1}, {0.1, 5.9}
- **THEN** the track that can start from detection 6.0 is in a second cluster after scan 2, and both are in one list of 84 hypotheses after scan 3
- **AND** the global hypotheses after scans 1 to 5 number 3, 20, 84, 940 and 14,447, with a maximum score of 17.47698432362521

#### Scenario: Merging under a limit is exact

- **WHEN** up to four lists are merged with a limit of k
- **THEN** the scores of the merged list equal the k highest of all enumerated combinations within the reference tolerance

### Requirement: Splitting clusters

After a scan, each cluster SHALL be split into the connected components of its tracks and uncommitted detections, where a detection is linked to a track if a kept hypothesis assigned it to the track or started the track from it. Being inside a gate SHALL NOT link them. Each component SHALL keep every distinct set of its uncommitted decisions that a kept hypothesis contains, ranked by score. A cluster SHALL be removed when its hypotheses and uncommitted records name no track and no detection.

#### Scenario: Groups separate once their shared detection is committed

- **WHEN** the "meeting groups" fixture is processed with N = 2
- **THEN** 4, 8, 4 and 16 global hypotheses are kept after scans 1 to 4
- **AND** after scan 4, which commits detection 4.0 as a false alarm, the two tracks are in separate lists of 4 hypotheses

#### Scenario: Detection that every hypothesis calls a false alarm

- **WHEN** every kept hypothesis labels a detection a false alarm
- **THEN** the detection links no tracks, is reported as a false alarm in the committed decisions of its scan, and is held by no cluster after that scan is committed

### Requirement: Clustering without a hypothesis limit

Without a hypothesis limit, and for every N-scan depth, the global hypotheses that the clusters represent, their scores, the best one and the committed decisions SHALL be those of one list for the whole scene. Where scores are equal within 1e-9, the best hypothesis and the committed decisions, and what follows from them, may differ. A tree with one list for the whole scene SHALL remain available for this comparison.

#### Scenario: Conformance with the exhaustive reference

- **WHEN** every committed reference fixture is processed by the clustered tree at each N-scan depth used for the single list, and the three clustering fixtures without pruning, with N = 1 and with N = 2
- **THEN** after every scan the represented histories, their scores, the best history and the committed decisions equal the reference's, with these counts for the clustering fixtures:

  | Fixture | No pruning | N = 1 | N = 2 |
  |---|---|---|---|
  | Two separate groups | 9, 63, 663 | 9, 9, 10 | 9, 63, 68 |
  | Meeting groups | 4, 8, 32, 128 | 4, 1, 4, 4 | 4, 8, 4, 16 |
  | Joining birth | 3, 20, 84, 940, 14447 | 3, 6, 3, 6, 9 | 3, 20, 23, 42, 115 |

#### Scenario: Agreement with the single list on generated scenes

- **WHEN** fixed-seed scenes with births, tracks that retire in some hypotheses only, prior tracks, empty scans, unusable detections and edited tracks are processed by both forms without a hypothesis limit, at N = 1, 2, 3 and without N-scan pruning
- **THEN** after every scan both forms represent the same histories and current tracks with the same scores within the reference tolerance, and return the same committed decisions

### Requirement: Clustering under a hypothesis limit

With a hypothesis limit, every global hypothesis that the clusters represent SHALL be feasible, SHALL agree with every committed decision and SHALL have the score that "Hypothesis score model" gives its history. It may be one that a single list for the merged clusters had already discarded.

#### Scenario: Represented hypotheses are feasible

- **WHEN** fixed-seed scenes are processed with limits of 2, 3, 5 and 8, and every combination of the lists is compared with the exhaustive enumeration of the same scans
- **THEN** each combination is in the enumeration with the same score, and starts with the committed decisions
- **AND** no list is longer than the limit

### Requirement: Simultaneous separate targets

Targets whose tracks and detections form separate clusters SHALL NOT compete for the hypothesis limit. The documentation of the multi-hypothesis configuration SHALL state that the limit applies to each cluster, what links two targets, and that targets in one close group still compete.

#### Scenario: Fifty targets appear together

- **WHEN** 50 class-Unknown targets start in the same scan in a line, 400 m apart, move at (5, 3, 0) m/s and are each detected at 40 scans one second apart with 5 m of noise per axis from a fixed seed, under the configuration of "Clean target"
- **THEN** after some scan no later than scan 10, every target has a confirmed track within 25 m
- **AND** the same holds after scan 40

#### Scenario: Twenty targets in clutter

- **WHEN** 20 class-Aircraft targets are processed in the same way, with 8 false alarms per scan drawn uniformly from [0, 8000] × [−500, 500] × [−500, 500] m
- **THEN** after some scan no later than scan 10, every target has a confirmed track within 25 m
- **AND** the same holds after scan 40
