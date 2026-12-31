# automotive-evaluation Specification

## Purpose
Define automotive evaluation: per-class MOT metrics via filter-then-evaluate
(`thresh-eval::per_class`, the nuScenes convention) alongside class-blind
aggregates, and the nuScenes-benchmarked driver (`eval-nuscenes`) that runs
the automotive tracker over dataset scenes without ever requiring the dataset
in CI.

## Requirements

### Requirement: Per-class MOT metrics

`thresh-eval` MUST report MOT metrics aggregated per `TargetClass` in addition to
the existing aggregate metrics.

#### Scenario: Metrics are broken down by class

- **WHEN** an evaluation is run over frames containing multiple automotive classes
- **THEN** MOTA, IDF1 and HOTA are reported per class as well as in aggregate
- **AND** the aggregate MOTA, MOTP, IDF1 and HOTA SHALL equal those of the same frames without class tags

### Requirement: nuScenes-benchmarked evaluation driver

There MUST be an evaluation driver that runs the automotive tracker over a
nuScenes split through `NuScenesBridge` and reports per-class MOTA and AMOTA.
AMOTA and AMOTP SHALL use the ground-plane distance, as nuScenes does. While the
detections come from the annotations, every track has the score 1.0, and the
output SHALL say that the scores are uniform.

#### Scenario: Tracker is evaluated on a nuScenes split

- **WHEN** the automotive eval driver is run over a held-out nuScenes split
  (e.g. the `mini` split)
- **THEN** it ingests frames via `NuScenesBridge`, tracks them with the automotive
  tracker, and emits per-class MOTA plus AMOTA
- **AND** the output states that all tracks have the same score, so that AMOTA is not comparable with published detector-fed results

#### Scenario: Heavy data stays out of CI

- **WHEN** the default CI build runs
- **THEN** it does not require the nuScenes dataset to be present; the nuScenes
  evaluation is run on demand, with acquisition documented separately.
