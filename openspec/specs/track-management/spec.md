# track-management Specification

## Purpose
Management of tracks from birth to deletion: a Tentative → Confirmed → Coasting → Deleted lifecycle governed by configurable M-of-N confirmation and max-coast-age deletion policies, creation of tentative tracks from unassigned detections, and globally unique track IDs that persist through occlusions and are never reused within a session. Class-specific track heads let different target classes (for example aerodynamic, ballistic, or orbital) use different motion models, process noise parameters, and track management policies, with the ballistic head using the 7D ballistic reentry model and the orbital head the Kepler+J2 orbital model.

## Requirements

### Requirement: Track lifecycle state machine
The system SHALL manage tracks through a lifecycle: Tentative → Confirmed → Coasting → Deleted. Transitions SHALL be governed by configurable policies (M-of-N for confirmation, max-coast-age for deletion).

#### Scenario: M-of-N track confirmation
- **WHEN** a new tentative track receives M successful associations out of N consecutive frames (e.g., 3-of-5)
- **THEN** the track SHALL transition to Confirmed state and be reported as an active track

#### Scenario: Track coasting on missed detection
- **WHEN** a confirmed track receives no association for a single frame
- **THEN** the track SHALL transition to Coasting state and continue state propagation via prediction only (no measurement update)

#### Scenario: Track deletion after max coast age
- **WHEN** a coasting track has not received an association for `max_coast_age` consecutive frames (configurable; the policy default is 5 and class-specific heads override it)
- **THEN** the track SHALL be deleted and its ID retired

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

### Requirement: Class-specific track heads
The system SHALL support class-specific tracking configurations where different target classes (e.g., aerodynamic, ballistic, orbital) use different motion models, process noise parameters, and track management policies.

#### Scenario: Heterogeneous target class tracking
- **WHEN** detections are classified as either aircraft (using the constant-velocity model) or ballistic (using the ballistic reentry model)
- **THEN** each track SHALL use the motion model and noise parameters appropriate to its classified target type

#### Scenario: Class reclassification
- **WHEN** a track's classification confidence changes (e.g., initially classified as aerodynamic, later reclassified as ballistic after observing trajectory)
- **THEN** the track SHALL switch to the appropriate motion model with state vector adaptation

### Requirement: Ballistic and orbital track heads
The ballistic head SHALL use the physics-based 7D ballistic reentry model (position, velocity, ballistic coefficient) rather than a generic constant-acceleration model, and a dedicated orbital head SHALL exist that uses the Kepler+J2 orbital motion model on a 6D ECI Cartesian state. A tracker built with an IMM filter bank SHALL NOT run a head's motion model; "IMM tracker class births" governs its tracks.

#### Scenario: Ballistic head uses the reentry model
- **WHEN** a tracker without an IMM filter bank creates a track for a target classified as ballistic
- **THEN** its filter SHALL run the 7D ballistic reentry motion model, and the track's state SHALL expose the estimated ballistic coefficient alongside position and velocity

#### Scenario: Orbital head tracks a satellite
- **WHEN** a tracker without an IMM filter bank creates a track for a target classified as orbital
- **THEN** its filter SHALL run the Kepler+J2 orbital motion model, and prediction between measurement gaps SHALL follow the orbit (curving with gravity) rather than a straight-line or constant-acceleration extrapolation

### Requirement: Track identity management
The system SHALL assign globally unique track IDs and maintain identity through occlusions, sensor gaps, and re-associations. Track IDs SHALL never be reused within a session. Under multi-hypothesis tracking, the reported tracks are those of the highest-scoring hypothesis, so a change of that hypothesis may withdraw, replace or restore a track as `mht-tracking` "Track identity across hypotheses" describes. A deleted track's ID is then retired only when no kept hypothesis holds the track.

#### Scenario: Identity preservation through occlusion
- **WHEN** a confirmed track coasts for 3 frames and then re-associates with a detection
- **THEN** the track SHALL retain its original ID

#### Scenario: Unique ID guarantee
- **WHEN** 10,000 tracks are created and deleted over a session
- **THEN** no two tracks SHALL ever share the same ID

### Requirement: IMM tracker class births
A tracker built with an IMM filter bank SHALL give a track of any class the bank's common 6D state [x, vx, y, vy, z, vz]. A new track SHALL take its class head's birth state and covariance restricted to those six components, so a head component beyond them, such as the ballistic coefficient, is not part of the track's state. The head's confirmation and deletion policies SHALL apply. A birth from a head with fewer than six state components SHALL panic with a message that names the class.

#### Scenario: Ballistic birth in an IMM tracker
- **WHEN** an IMM tracker with the `cv_ca`, `cv_ctrv` or `cv_ca_ctrv_ct` bank receives an unassigned ballistic-classified detection at position [x, y, z]
- **THEN** a tentative track of class ballistic is created with state [x, 0, y, 0, z, 0]
- **AND** its covariance is the leading 6×6 block of the ballistic head's birth covariance

#### Scenario: Birth from a head already in the common state
- **WHEN** an IMM tracker receives an unassigned detection of a class whose head has a 6D state
- **THEN** the new track's state and covariance equal those the same head gives a new track in a single-model tracker

#### Scenario: Ballistic target followed by a stock bank
- **WHEN** an IMM tracker with any of the three stock banks, 50 m measurement noise and a gate of 500 receives one ballistic-classified detection per second for 40 scans from a target 400 km up that moves at about 3 km/s under gravity alone
- **THEN** one track is confirmed at the second scan and updated at every scan
- **AND** its covariance is positive definite at every scan
- **AND** its RMS position error from scan 11 on is below 100 m

#### Scenario: Reclassification of an IMM track
- **WHEN** a live track of an IMM tracker is reclassified to or from the ballistic class
- **THEN** its state remains the 6D common state, with no state vector adaptation, and its identity is kept
- **AND** the confirmation and deletion policies of the new class apply

#### Scenario: Head motion model in an IMM tracker
- **WHEN** an IMM tracker with a stock bank predicts a ballistic- or orbital-classified track across a scan without a detection
- **THEN** the bank's modes propagate the track
- **AND** the head's reentry or Kepler+J2 motion model is not run, so the prediction carries no gravity or drag

#### Scenario: Head shorter than the common state
- **WHEN** an IMM tracker receives an unassigned detection of a class whose head has fewer than six state components
- **THEN** the birth panics, and the message names the class and the head's dimensions

### Requirement: Fallback head of automotive trackers
A tracker for road scenes SHALL start tracks of objects of unknown class with a fallback head on the scale of road objects, not with the aerospace fallback head. That head SHALL fit both static objects and vehicles at motorway speed. Classes with a head of their own SHALL keep it, and trackers for other domains SHALL keep the aerospace fallback head.

#### Scenario: Row of static unclassified objects
- **WHEN** an automotive tracker receives detections with 0.3 m noise, at 2 Hz, of 20 static objects of unknown class that stand 6 m apart, come into view one after another, and are each hidden for 2 frames in 7
- **THEN** every object SHALL keep one track identity

#### Scenario: Fast unclassified object
- **WHEN** an automotive tracker receives detections, at 2 Hz, of one object of unknown class moving at 40 m/s
- **THEN** the object SHALL be one confirmed track

#### Scenario: Other trackers are unaffected
- **WHEN** a tracker that is not built for road scenes starts a track for an object of unknown class
- **THEN** the track SHALL use the aerospace fallback head
