# evaluation-metrics Specification

## Purpose
Multi-object tracking evaluation of tracker output against ground truth: MOTA, IDF1, HOTA with independently reportable DetA and AssA across position-distance thresholds, and, for 3D tracking, AMOTA as defined by the nuScenes tracking benchmark together with AMOTP, delivered as a structured report (JSON and human-readable table) with per-class breakdowns and aggregate values.

## Requirements

### Requirement: MOTA computation
The system SHALL compute Multi-Object Tracking Accuracy: MOTA = 1 - (sum_t FN_t + FP_t + IDSW_t) / (sum_t GT_t), where FN = false negatives, FP = false positives, IDSW = identity switches, GT = ground truth objects. MOTA can be negative.

#### Scenario: Perfect tracking
- **WHEN** all ground truth objects are tracked with correct identity and no false alarms
- **THEN** MOTA SHALL equal 1.0

#### Scenario: Tracking with identity switches
- **WHEN** two tracks swap identities mid-sequence
- **THEN** MOTA SHALL reflect the identity switches as penalties, and the IDSW count SHALL be 2

### Requirement: IDF1 computation
The system SHALL compute IDF1 = 2 * IDTP / (2 * IDTP + IDFP + IDFN). IDTP is the largest total number of frames that a one-to-one matching of ground-truth trajectories to tracks over the whole sequence can cover, where a frame counts for a pair if both are present and closer than the distance threshold. IDFN and IDFP are the remaining ground-truth and track observations. IDF1 SHALL be 0 when the sequence holds neither.

#### Scenario: IDF1 with fragmented tracks
- **WHEN** a single ground truth trajectory of 100 frames is covered by 3 separate predicted tracks of 40, 30 and 30 frames
- **THEN** IDF1 SHALL penalize the fragmentation through increased IDFN for the unmatched portions: IDTP is 40, IDFN and IDFP are 60, and IDF1 is 0.4

#### Scenario: Two tracks swap targets
- **WHEN** two targets are tracked without a miss or a false track for 100 frames and their tracks swap at half time
- **THEN** IDF1 SHALL be 0.5

#### Scenario: The matching is optimal over all trajectories
- **WHEN** target A is close to track X for 5 frames and to track Y for 4 others, target B is close to track X for 4 others, and nothing else is observed
- **THEN** IDTP SHALL be 8 (A with Y, B with X), not 5, and IDF1 SHALL be 16/26

#### Scenario: No identity error
- **WHEN** over the whole sequence every target is within the threshold of at most one track and every track of at most one target, and the per-frame matching leaves out no such pair
- **THEN** IDF1 SHALL equal the F1 score of the per-frame matches

### Requirement: HOTA computation
The system SHALL compute Higher Order Tracking Accuracy: HOTA = sqrt(DetA * AssA) integrated (averaged) over caller-supplied position-distance thresholds in metres, nominally 0.5 m to 9.5 m in 0.5 m steps. Matching uses Euclidean position error, not IoU. DetA (detection accuracy) and AssA (association accuracy) SHALL be independently reportable.

#### Scenario: HOTA decomposition
- **WHEN** a tracker has perfect detection but poor association (many ID switches)
- **THEN** DetA SHALL be high, AssA SHALL be low, and HOTA SHALL reflect the geometric mean — penalizing the poor association

#### Scenario: Distance threshold sweep
- **WHEN** HOTA is computed
- **THEN** the HOTA computation SHALL return HOTA, DetA, and AssA at each individual distance threshold as well as the integrated (averaged) HOTA

### Requirement: AMOTA computation for 3D tracking
The system SHALL compute AMOTA and AMOTP of one class as the nuScenes tracking benchmark code does: the mean of the recall-normalised MOTA (MOTAR) and of MOTP over 40 recall points from 0.1 to 1. Each point keeps the tracks whose mean score reaches the threshold for that recall. A recall point that the tracker does not reach SHALL count as 0 for AMOTA and as the distance threshold for AMOTP. The recall points and the distance threshold SHALL be configurable.

#### Scenario: Distance-dependent recall
- **WHEN** tracking quality degrades with distance (more misses at long range)
- **THEN** AMOTA SHALL capture this degradation by averaging MOTAR across recall operating points rather than at a single threshold

#### Scenario: A false track with a low score
- **WHEN** two targets are present for 100 frames, one track follows the first throughout with score 0.9, one follows the second for the last 80 frames with score 0.6, both 0.5 m off, a false track with score 0.2 is present throughout, and the threshold is 2 m
- **THEN** AMOTA SHALL be 0.875 and AMOTP 0.6875 m, while MOTA is 0.4

#### Scenario: Equal scores do not give MOTA
- **WHEN** one target is present for 100 frames and one track follows it for the last 95, 0.5 m off, with a threshold of 2 m
- **THEN** AMOTA SHALL be 0.925 and AMOTP 0.6125 m, while MOTA is 0.95

#### Scenario: Agreement with the benchmark code
- **WHEN** the checked-in reference sequences are evaluated
- **THEN** AMOTA and AMOTP SHALL agree with the values that the nuScenes devkit computed for them within 1e-9

### Requirement: Evaluation report generation
The system SHALL produce a structured evaluation report (JSON and human-readable table) containing all computed metrics, per-class breakdowns, and summary statistics for a given tracker output against ground truth. The aggregate AMOTA and AMOTP SHALL be the means over the classes that have ground truth. A metric that was not computed SHALL be absent from the JSON and shown as "-" in the table.

#### Scenario: Per-class metric breakdown
- **WHEN** evaluating a tracker on a multi-class scenario (aerodynamic, UAV, ballistic targets) with track scores
- **THEN** the report SHALL include MOTA, IDF1, HOTA, and AMOTA broken down by target class as well as aggregate values

#### Scenario: No track scores
- **WHEN** a report is built without track scores
- **THEN** it SHALL hold MOTA, IDF1 and HOTA per class and in aggregate, and no AMOTA or AMOTP

#### Scenario: JSON output format
- **WHEN** evaluation completes
- **THEN** the system SHALL output a JSON document with all metrics keyed by metric name and class, parseable by downstream tools

#### Scenario: Report from an earlier version
- **WHEN** a JSON report without per-class IDF1, AMOTA and AMOTP is loaded
- **THEN** it SHALL load, with these values absent

### Requirement: Track scores for AMOTA
AMOTA and AMOTP SHALL be computed only from confidence scores that the caller supplies, one finite value per track. The system MUST NOT substitute MOTA or a default score. A track without a score, or with a score that is not finite, SHALL be an error that names the track. A sequence without ground truth has no AMOTA. The result SHALL state how many recall points were reached and how many different score thresholds they used.

#### Scenario: A track has no score
- **WHEN** AMOTA is computed and a track in the sequence has no score or the score NaN
- **THEN** the system SHALL return an error that names the track, and no value

#### Scenario: No ground truth
- **WHEN** a class has tracks but no ground truth
- **THEN** AMOTA and AMOTP of that class SHALL be absent, and the class SHALL NOT enter the class averages

#### Scenario: Nothing is tracked
- **WHEN** a class has ground truth and no track comes closer than the distance threshold
- **THEN** AMOTA SHALL be 0 and AMOTP SHALL be the distance threshold

#### Scenario: Uniform scores are visible
- **WHEN** all tracks have the same score
- **THEN** the result SHALL report one score threshold

### Requirement: Incremental IDF1
The incremental metrics builder SHALL give the same IDF1 as the batch function for the same frames, after every frame. It SHALL allow a frame to be taken in without computing the metrics.

#### Scenario: Builder and batch agree after every frame
- **WHEN** a sequence with fragmented tracks, swaps, misses and false tracks is fed to the builder one frame at a time
- **THEN** after every frame, IDF1 SHALL equal `compute_idf1` of the frames so far exactly

#### Scenario: IDF1 can fall after a frame without errors
- **WHEN** a target is followed by track 1 for 10 frames and then by track 2
- **THEN** IDF1 SHALL be 1 after frame 10 and lower after frame 11, although every frame has a match
