# Proposal

## Why

The benchmark scenarios `adsb-single-flight` and `adsb-tracon` score MOTA -0.23 and -0.96 and have no floor, so CI passes whatever they score. Their comments blame confirmation lag. That costs two frames per track, or 0.03 and 0.02 of MOTA. The real causes are in the benchmark, and have been there since it was added in #41:

1. `run_adsb_benchmark` compares truth positions in degrees of latitude and longitude with tracks in ENU metres.
2. The fixtures state 180 m/s but move at 1040 to 1580 m/s, and all four aircraft of `adsb-tracon` end at the same point at the same time.

With both corrected, the unchanged tracker scores 0.97 and 0.98.

## What Changes

- The runner converts the truth to ENU with the same function as the detections.
- `extract_ground_truth` returns trajectories in ICAO24 order. The order came from a hash map, so target IDs, and with them the score, could differ between runs.
- Both fixtures are replaced by flights from a deterministic Rust generator: new module `thresh_data::adsb_fixtures` and binary `gen-adsb-fixtures`. `adsb-tracon` now has six aircraft, with turns onto final and two crossings 1000 ft above an arrival.
- The runner shuffles the detections of each second. The files list the aircraft in a fixed order, and a tracker that paired them by list position would score like a correct one.
- Both manifests get a gate of 50 instead of 500, floors for MOTA and IDF1, bounds for ANEES and ANIS, and correct comments.
- CI runs all tests of `thresh-data` with the `adsb` feature, not only the library tests.

Not changed: the tracker, its track heads, the scoring, and the other scenarios.

## Capabilities

### New Capabilities

- `adsb-benchmarks`: what the ADS-B benchmark scenarios compare, which flights they use and what their gates must catch.

### Modified Capabilities

- `adsb-ingest`: "Extract ground truth trajectories" states the order of the trajectories and the units of their positions.

## Impact

- Code: `crates/thresh-data` (`benchmark.rs`, `adsb.rs`, new `adsb_fixtures.rs` and `gen_adsb_fixtures.rs`), behind the `adsb` feature.
- Scenarios: both `adsb-*` manifests and JSON files. Earlier scores of these scenarios are not comparable with new ones.
- CI: the ADS-B gate can now fail on a bad score. No new dependency and no new job.
- Docs: `CHANGELOG.md`.
