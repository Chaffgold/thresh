# Delta for track-management

## ADDED Requirements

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
