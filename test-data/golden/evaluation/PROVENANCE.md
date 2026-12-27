# Evaluation Golden Fixture Provenance

Reference values for IDF1, AMOTA and AMOTP (`fix-identity-and-amota-metrics`,
design Decision 6). `crates/thresh-eval/tests/identity_amota_reference.rs`
reads them under default features, without Python and without a network.

## Generation record

- Generator: `python/scripts/gen_identity_amota_fixtures.py` (manual-only, never CI)
- Regeneration command (from the repository root, then commit the output):

```sh
uv run python/scripts/gen_identity_amota_fixtures.py
```

- Generated 2026-12-26 with Python 3.10, NumPy 1.26.4 and SciPy 1.13.1.
  Repeated runs are bit-identical.

## Authorities

| Values | Computed by |
|---|---|
| `identity` (IDTP, IDFN, IDFP, IDF1) | TrackEval `12c8791b303e0a0b50f753af204249e622d0281a`, `trackeval/metrics/identity.py` (MIT) |
| `nuscenes` (AMOTA, AMOTP, points and thresholds) | nuscenes-devkit 1.2.0, `TrackingEvaluation` in `eval/tracking/algo.py` (Apache-2.0), with motmetrics 1.4.0 |

The generator repeats two things that the devkit does only with its dataset
loaded: it replaces points that are not reached by the worst value and takes
the mean, and it passes one mean score per track.

## Contents

24 made-up sequences: 12 written by hand, whose values can be derived on paper,
and 12 random scenes of five targets that wander among each other, with ID
swaps, new tracks, misses and false tracks. The file contains no code or data
of TrackEval or nuScenes.

Positions are in metres. Pairs match below 2 m, for IDF1 in three dimensions
and for AMOTA in the ground plane.
