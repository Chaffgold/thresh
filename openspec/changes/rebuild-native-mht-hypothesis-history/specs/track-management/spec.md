# Spec Delta

## MODIFIED Requirements

### Requirement: Track birth from unassigned detections
The system SHALL create new tentative tracks from detections that were not assigned to any existing track during association. Each new track SHALL be initialized with state derived from the detection (position, velocity if available) and default covariance. Under multi-hypothesis tracking, only a detection that the reported hypothesis labels a new track starts a reported track, and `mht-tracking` defines its initial covariance.

#### Scenario: Single detection initialization
- **WHEN** a single unassigned detection with position [x, y, z] is received under Hungarian or JPDA association
- **THEN** a new tentative track SHALL be created with state [x, 0, y, 0, z, 0] (zero velocity) and configurable initial covariance

#### Scenario: Multi-sensor corroborated initialization
- **WHEN** unassigned detections from multiple sensors fall within a spatial gate of each other within the same frame
- **THEN** the system SHALL create a single track initialized from the fused measurement rather than multiple redundant tracks

#### Scenario: Detection labelled a false alarm under multi-hypothesis tracking
- **WHEN** multi-hypothesis tracking is selected and the reported hypothesis labels an unassigned detection a false alarm
- **THEN** the output of that scan contains no track started by that detection, although a later scan may report one while the decision is uncommitted

#### Scenario: Track reported once its birth hypothesis ranks first
- **WHEN** multi-hypothesis tracking processes the clean target of `mht-tracking` "Track initiation within the N-scan window", whose birth density is below its false-alarm density
- **THEN** no track is reported after scans 1 and 2
- **AND** after scan 3 the track started by the scan-1 detection is reported with 3 hits

### Requirement: Track identity management
The system SHALL assign globally unique track IDs and maintain identity through occlusions, sensor gaps, and re-associations. Track IDs SHALL never be reused within a session. Under multi-hypothesis tracking, the reported tracks are those of the highest-scoring hypothesis, so a change of that hypothesis may withdraw, replace or restore a track as `mht-tracking` "Track identity across hypotheses" describes. A deleted track's ID is then retired only when no kept hypothesis holds the track.

#### Scenario: Identity preservation through occlusion
- **WHEN** a confirmed track coasts for 3 frames and then re-associates with a detection
- **THEN** the track SHALL retain its original ID

#### Scenario: Unique ID guarantee
- **WHEN** 10,000 tracks are created and deleted over a session
- **THEN** no two tracks SHALL ever share the same ID
