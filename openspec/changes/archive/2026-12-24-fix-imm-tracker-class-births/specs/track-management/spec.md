# Spec Delta

## ADDED Requirements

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

## MODIFIED Requirements

### Requirement: Ballistic and orbital track heads
The ballistic head SHALL use the physics-based 7D ballistic reentry model (position, velocity, ballistic coefficient) rather than a generic constant-acceleration model, and a dedicated orbital head SHALL exist that uses the Kepler+J2 orbital motion model on a 6D ECI Cartesian state. A tracker built with an IMM filter bank SHALL NOT run a head's motion model; "IMM tracker class births" governs its tracks.

#### Scenario: Ballistic head uses the reentry model
- **WHEN** a tracker without an IMM filter bank creates a track for a target classified as ballistic
- **THEN** its filter SHALL run the 7D ballistic reentry motion model, and the track's state SHALL expose the estimated ballistic coefficient alongside position and velocity

#### Scenario: Orbital head tracks a satellite
- **WHEN** a tracker without an IMM filter bank creates a track for a target classified as orbital
- **THEN** its filter SHALL run the Kepler+J2 orbital motion model, and prediction between measurement gaps SHALL follow the orbit (curving with gravity) rather than a straight-line or constant-acceleration extrapolation
