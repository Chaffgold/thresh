# Delta for adsb-ingest

## MODIFIED Requirements

### Requirement: Extract ground truth trajectories
Interpolate ADS-B positions to a regular time grid for ground truth trajectories (ADS-B is itself the "truth" for cooperative targets). The system MUST support this. Trajectories SHALL be returned in ascending ICAO24 order. Their positions SHALL be latitude and longitude in degrees and altitude in metres, as reported.

#### Scenario: Interpolate positions to regular time grid
- **WHEN** irregularly-spaced ADS-B reports for a single ICAO24 are processed for ground truth
- **THEN** the extractor SHALL produce a uniformly-sampled trajectory with interpolated positions and velocities

#### Scenario: Order of several aircraft
- **WHEN** reports of several aircraft are processed for ground truth, in any order
- **THEN** the trajectories SHALL come back in ascending ICAO24 order, the same in every run
