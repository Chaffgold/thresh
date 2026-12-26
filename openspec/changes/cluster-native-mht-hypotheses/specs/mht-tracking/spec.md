# mht-tracking Delta Specification

## ADDED Requirements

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

## MODIFIED Requirements

### Requirement: Hypothesis tree maintenance

The system MUST maintain, for each cluster, a hypothesis tree where each node represents an association hypothesis of the cluster at one scan, with branches representing different feasible track-detection assignments. The possible children of a hypothesis are all feasible assignments of the cluster's detections: each detection goes to at most one track, or is a false alarm or a new track. Children that N-scan or k-best pruning would discard need not be generated.

#### Scenario: Expanding hypotheses at a new scan

- **WHEN** a new scan gives a cluster M detections and a hypothesis of that cluster has T existing tracks
- **THEN** the children kept for that hypothesis are the ones that would remain if every feasible assignment were enumerated, scored and then pruned
- **AND** each child's cumulative score is its parent's score plus the terms that "Hypothesis score model" defines for the scan

### Requirement: K-best pruning

The system MUST implement k-best pruning that retains, in each cluster, only the top k hypotheses ranked by cumulative score, and SHALL release the storage that only the discarded hypotheses used. The limit SHALL apply to each cluster separately, not to the scene. "Exact k-best expansion" defines the candidates and the treatment of ties.

#### Scenario: Retaining top 50 hypotheses

- **WHEN** a scan has at least 500 feasible child hypotheses in one cluster, across the parents that agree with the committed decisions, and k is configured to 50
- **THEN** exactly the 50 highest-scoring children are kept
- **AND** no storage is held for the others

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

### Requirement: Bounded hypothesis storage

After each scan, the hypothesis trees SHALL hold track states and association records only for kept hypotheses and their most recent N scans, and SHALL release everything else, including the track states of a committed scan. Every cluster SHALL contain a current track, or a track or detection of an uncommitted record. Outside the trees, the tracker may keep, for each ID in a kept hypothesis, a state history bounded by the track's maximum length, and innovation statistics of constant size.

#### Scenario: Storage does not grow with time

- **WHEN** 200 scans are processed with fixed N, fixed k and a fixed number of tracks and detections
- **THEN** after every scan the number of stored per-scan association records of each cluster is at most k × N
- **AND** the number of clusters is at most the number of distinct tracks and detections that the hypotheses and their uncommitted records contain

### Requirement: Hypothesis limit needed for track initiation

When the birth density is below the false-alarm density, a hypothesis limit smaller than the number of detections that a cluster receives in a scan plus one leaves some of them without a new-track hypothesis. The documentation of the multi-hypothesis configuration SHALL state this minimum. With a limit of at least 2, every detection of the first scan SHALL have a new-track hypothesis when there are no existing tracks.

#### Scenario: The hypothesis limit covers every first-scan birth

- **WHEN** the first scan has M detections far from each other, there are no existing tracks, 0 < λ_B < λ_FA and k is at least M + 1
- **THEN** for every detection, a kept hypothesis contains the track started by that detection

#### Scenario: A small limit covers the first scan of a large scene

- **WHEN** the first scan has 60 detections, there are no existing tracks, 0 < λ_B < λ_FA and k is 2
- **THEN** there are 60 clusters, and in each of them a kept hypothesis contains the track started by its detection
