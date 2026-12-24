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
- **THEN** its state remains the 6D common state and its identity is kept
- **AND** the confirmation and deletion policies of the new class apply

#### Scenario: Head shorter than the common state
- **WHEN** an IMM tracker receives an unassigned detection of a class whose head has fewer than six state components
- **THEN** the birth panics, and the message names the class and the head's dimensions
