# Proposal

## Why

On nuScenes mini with ideal detections, `eval-nuscenes` gives 958 ID switches and MOTA 0.891, against 336 and 0.925 in June 2026. The change comes from `orbital-ballistic-filter-models` (#133): since then each constant-velocity track is predicted with the process noise of its own class head, where every track used 5 m/s² before. That is right for the road classes. But objects of class `Unknown` (cones, barriers, debris) get the aerospace `Unknown` head, which is sized for radar plots: 10 m/s² process noise and a 100 m position prior, on sub-metre detections of objects a few metres apart.

## What Changes

- New `TrackHead::automotive_unknown()`: a fallback head on the scale of the road-user heads (2 m/s² process noise, 2 m position prior, 10 m/s speed prior).
- New `HeadRegistry::automotive()`: the default heads with that fallback in place of the aerospace one.
- `MultiObjectTracker::new_automotive_enu` uses this registry. Detections of class `Unknown`, and all detections of the classless `step`, start tracks with the new fallback. This changes the results of automotive trackers.
- A test comment that called the dispatch of #133 "behavior-preserving" is corrected.
- The nuScenes results page gets the new measurement and the cause.

Not changed: `TrackHead::unknown()` and `HeadRegistry::default()`, which the synthetic and ADS-B benchmark gates are calibrated with; the six road-user heads; association; every other constructor.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `track-management`: one ADDED requirement, "Fallback head of automotive trackers".

## Impact

- Code: `crates/thresh-tracker/src/heads.rs`, `crates/thresh-tracker/src/tracker.rs`. Two new public functions, no removed or changed signature.
- Behaviour: only trackers built with `new_automotive_enu`. Only the tracks of `Unknown` objects get another head, but association ignores the class, so classed objects near them can get other results too. In this repository that is `eval-nuscenes` and the automotive tests.
- Lost against the old fallback: unclassified objects faster than about 43 m/s at 2 Hz, and some tracks through hard braking or tight turns (design.md, Risks).
- Docs: `docs/eval/automotive-tracking.md`, `docs/automotive/getting-started.md`, `CHANGELOG.md`.
