# Delta for adsb-benchmarks

## Purpose
The ADS-B benchmark scenarios of `thresh-data`: the frame in which tracks are compared with truth, the synthetic flights that are tracked, and the gates that let CI detect a broken pipeline, a mistuned filter or mixed-up aircraft.

## ADDED Requirements

### Requirement: Truth and tracks in one frame
The ADS-B benchmark SHALL convert reported truth positions and detections to the same local East-North-Up frame in metres, about the scenario's reference point, before it compares tracks with truth.

#### Scenario: Truth and noise-free detection coincide
- **WHEN** a scenario is prepared without measurement noise
- **THEN** the truth position and the detection of each report SHALL be the same point in East-North-Up metres

### Requirement: Physically consistent flights
The committed ADS-B benchmark flights SHALL come from a deterministic generator in this repository. The stated speed, track and climb rate of a report SHALL match the change of position between reports, and no two aircraft SHALL be at the same place at the same time.

#### Scenario: Stated velocity matches the positions
- **WHEN** the positions of two consecutive reports of an aircraft are compared
- **THEN** their difference SHALL match the stated velocity to within 1 m/s

#### Scenario: Committed files match the generator
- **WHEN** the flights are generated again
- **THEN** they SHALL equal the committed files to within 1 cm in position

### Requirement: ADS-B benchmark gates
Each committed ADS-B scenario SHALL declare positive floors for MOTA and IDF1 and two-sided bounds for ANEES and average NIS, calibrated over many noise seeds. CI SHALL fail when a run violates one of them, and repeated runs SHALL give identical results.

#### Scenario: Correct tracker passes
- **WHEN** a committed ADS-B scenario is run
- **THEN** every aircraft SHALL be tracked without an identity switch, from the third report on, and all baselines SHALL hold

#### Scenario: Mistuned filter fails
- **WHEN** the scenario with several aircraft is run with a process noise of 0.1 or 50 m/s², in place of 10 m/s²
- **THEN** the regression check SHALL fail, although MOTA stays above its floor

#### Scenario: Association by list position fails
- **WHEN** the scenario with several aircraft is run with a tracker that pairs detections with tracks by their position in the list
- **THEN** the regression check SHALL fail, because the order of the detections changes from step to step

#### Scenario: Gate that rejects correct detections fails
- **WHEN** a committed ADS-B scenario is run with a squared-distance gate of 1
- **THEN** the regression check SHALL fail
