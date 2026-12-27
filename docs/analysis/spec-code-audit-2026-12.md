# Spec-versus-code audit, December 2026

Scope: all 50 live specs under `openspec/specs/`, compared with the code at
`develop` `7cd853f`. The audit was done by reading code and tests; nothing was
built or run.

Two kinds of mismatch were found:

1. **Stale spec text** — the spec described names, values, or behaviour the code
   has since changed on purpose. These were corrected in the same PR as this
   file (24 specs) and are not repeated here.
2. **Open gaps** — the spec requires something the code does not do, or the code
   does something different and it is not obvious which side is right. The specs
   were left as written. They are listed below so each can be decided: implement
   it, or narrow the requirement through an OpenSpec change.

Items marked **(checked)** were re-read against the cited code after the first
pass. The rest are single-pass findings and should be confirmed before acting.

## Likely code defects

Status at `develop` `0c791fb`: the synthetic ADS-B, SBS timestamp and UAV track
head rows were fixed by #179; the other rows are open.

| Area | Finding | Evidence |
|---|---|---|
| Synthetic radar | `clutter_rate` is set but never read by any generator, so the `low-pd` benchmark's "clutter" does nothing **(checked)** | `crates/thresh-synth/src/measurement_gen.rs`, `crates/thresh-data/src/benchmark.rs:1198-1208` |
| Synthetic ADS-B | Local ENU metres are written into the `lat`/`lon`/`alt` fields, which `Measurement::AdsB` documents as degrees **(checked)** | `crates/thresh-synth/src/measurement_gen.rs:424-427` |
| ADS-B ingest (SBS) | The parsed timestamp is discarded; every SBS measurement gets `time = 0.0` **(checked)** | `crates/thresh-data/src/adsb.rs:585-586` |
| JSBSim bridge | Geocentric latitude (`lat-gc-deg`) is read and written but then treated as geodetic in the ENU conversion; mean-sea-level height is used as ellipsoid height. Not run, so unconfirmed **(checked that the properties are used)** | `crates/thresh-synth/src/jsbsim.rs:254,315` |
| Track heads | `TrackHead::uav()` declares a 5D state with the 6D constant-velocity model; a UAV-classed birth would mismatch dimensions on the next predict. No test births a UAV track **(checked)** | `crates/thresh-tracker/src/heads.rs:139-149` |
| Native detector | `MultiHeadAttention::from_weights` hardcodes 8 heads (or 1), ignoring `NativeDetectorConfig.n_heads` **(checked)** | `crates/thresh-inference/src/native_detector.rs:179` |
| Native detector | `from_safetensors` checks tensor presence only; shapes are never validated and `_input_dim` is unused | `crates/thresh-inference/src/native_detector.rs:511-515` |
| Association | `fused_cost_matrix` indexes the appearance matrix unconditionally, so the spec's motion-only fallback (alpha = 1.0, no appearance) panics | `crates/thresh-association/src/cost.rs:22` |
| Association | `motion_cost_matrix` takes the gate dimension from the first detection only, so mixed-dimension scans share one threshold | `crates/thresh-association/src/cost.rs:36` |
| OTHR | Doppler sign is documented as "positive = approaching" in `thresh-core` and the great-circle tracker, but the generator and the Cartesian Jacobian use positive = receding | `crates/thresh-core/src/measurement.rs:56`, `crates/thresh-synth/src/othr_generator.rs:148-156` |
| Radar equation | Two different system-temperature formulas (`radar_equation.rs:144` and `measurement_gen.rs:71`), neither matching the spec's | `crates/thresh-synth/src/` |

## Metrics that are not what their name says

| Spec | Requirement | What the code does |
|---|---|---|
| evaluation-metrics | IDF1 is a global trajectory-level identity metric and penalises fragmentation | Per-frame match counts, same as MOTA; a ground-truth path covered by three successive tracks scores 1.0 **(checked)** (`crates/thresh-eval/src/metrics.rs:73-78`, `builder.rs:130-131`). **Resolved after this audit** by `fix-identity-and-amota-metrics` |
| evaluation-metrics, automotive-evaluation | AMOTA averaged over recall thresholds; AMOTP | `compute_amota` returns plain MOTA and ignores the thresholds; no AMOTP exists **(checked)** (`metrics.rs:89-100`). **Resolved after this audit** by `fix-identity-and-amota-metrics` |
| evaluation-metrics | Report carries per-class MOTA, IDF1, HOTA, AMOTA and per-threshold HOTA | The report builder uses one HOTA threshold. (`ClassReport` had MOTA, HOTA and count only; `fix-identity-and-amota-metrics` added IDF1, AMOTA and AMOTP) |
| gospa-metric | Report contains per-frame GOSPA | Report carries the sequence summary only; nothing outside tests fills `EvalReport.gospa` |
| jpda-association | Probabilities from enumerating feasible joint events | Per-track normalisation (PDA-style); no joint enumeration or exclusivity **(checked)** (`crates/thresh-association/src/jpda.rs:48-49`) |
| track-management | M hits out of N consecutive frames | Cumulative hit count with deletion at age > N; the geodetic and stereographic trackers have no N **(checked)** (`crates/thresh-tracker/src/lifecycle.rs:30-35`) |
| radar-equation | Albersheim and Shnidman detection probability | A logistic approximation and fixed dB offsets; the spec's own Albersheim formula is also garbled. The 13.2 dB scenario expects 0.5; the code gives about 0.79 |
| radar-equation | ITU-R P.676 attenuation | A hand-written piecewise curve that gives roughly 92 dB two-way for the spec's X-band scenario (spec: 4–20 dB) |
| swerling-rcs | Fighter broadside at least 10 dB above nose-on | Table gives 8 dB **(checked)** (`crates/thresh-synth/src/swerling.rs:229-231`) |

## Specified but not implemented

- **data-association**: configurable gate significance level (fixed 99% table);
  `1 − IoU` cost matrix builder; appearance embedding / cosine distance;
  multi-stage cascade with different cost functions (two fixed stages exist).
- **mht-tracking**: new-track and false-alarm options on expansion, N-scan
  pruning, hypothesis-owned track states. **Resolved after this audit** by
  `rebuild-native-mht-hypothesis-history` (#181, #185): the tracker now runs
  the rebuilt hypothesis tree.
- **track-management**: multi-sensor corroborated track birth.
- **sensor-fusion**: determinant criterion for covariance intersection (trace
  only, on a 0.01–0.99 grid); multi-sensor alignment validation.
- **othr-coordinate-registration**: altitude estimated from propagation geometry
  (the helper clamps to a 15 km ceiling and has no callers; altitude is
  caller-supplied).
- **othr-synthetic-data**: propagation through the ionospheric path and skip
  zone (flat geometry with configured range limits is used); dual-path returns.
- **othr-tracker-integration**: forward observation model on the Cartesian
  state; OTHR-specific gating; OTHR-plus-radar fusion (the test drives the
  "fused" tracker with radar detections only).
- **state-estimation**: control input `u` in the EKF transition; filter-level
  motion-model switching with state augmentation. The UKF second-order accuracy
  scenario and the EKF leg of the NIS diagnostics scenario have no test.
- **filter-consistency-metrics**: `nees`/`nis` return a bare score; degrees of
  freedom are supplied by the caller to the accumulator.
- **cubature-kalman-filter**: no test isolates "predict adds process noise".
- **astro-time**: public TAI and GPS constructors/accessors (only UTC and TT are
  public).
- **adaptive-orbit-propagation**: `thresh_synth::orbital::propagate_high_fidelity`
  takes and returns untagged states with a raw Julian date; only the
  `thresh-core` entry point is frame- and epoch-disciplined.
- **gauss-variational-equations**: the title says "over the integrator seam" but
  the code uses a private RK4; the Cartesian-born equivalence direction is
  tested for LEO only.
- **equinoctial-filter-model**: no test exercises a sigma-point measurement
  update on element states.
- **orbital-ballistic-benchmarks**: the orbital determinism test is behind the
  `orbital` feature and no CI job runs it.
- **eoir-physics**: Mach/altitude skin heating and plume band emission;
  wavelength-, visibility- and altitude-dependent transmission; spectral
  response curve and f-number on `IrSensorConfig`; `SNR = ΔT / NETD`;
  detection-range solver, clutter, configurable false-alarm probability.
- **radar-equation**: frequency, beamwidth and PRF parameters; threshold-voltage
  function; false-alarm range validation. The returned SNR includes the
  pulse-integration gain, which the spec's single-pulse formula does not say.
- **radar-scene-sim**: clutter (raises not-implemented), jamming, beam
  scheduling, timestamp and beam id on detections, SNR-derived covariance.
  Scene types are not feature-gated; only the Python bridge is.
- **rcs-computation**: exported JSON is not loadable by the runtime lookup table
  and carries no metadata; mesh validation.
- **swerling-rcs**: aspect tables for archetypes other than the fighter; JSON
  load path; the Kolmogorov–Smirnov tests.
- **synthetic-data**: range rate, Rayleigh range noise and clutter in radar
  generation; signature-dependent EO/IR detection in the basic generator;
  ADS-B identification, quantisation and rate; multi-sensor scenario runner.
- **jsbsim-trajectories**: missile models and string model names; trim, Mach and
  flight-path-angle initial conditions; geographic waypoints and guidance;
  angular rates, airspeed, Mach, angle of attack, load factor in the state.
- **adsb-ingest**: time-range and ICAO24 filters on the state query; time range
  on the track query.
- **ionospheric-propagation**: the sounder model returns its inputs unchanged.
- **native-inference**: the `native-detector` feature flag does not exist
  **(checked)**; the detector takes a point cloud and returns filtered 7-DoF
  detections, not object queries and raw logits with a 4-element box; learned
  query embeddings, not sinusoidal positional encoding.
- **transformer-inference**: execution-provider selection and fallback; modular
  multi-session pipeline; dynamic shapes (fixed 1000 points, 100 boxes);
  pipeline orchestration; throughput and mixed-precision monitoring.
- **weight-loading**: `WeightLoader::load_tensor`, memory-mapped reads
  **(checked: whole-file read)**, JSON manifest with dtypes, `load_weights`
  hot swap.
- **track-dashboard**: serialisable `TrackSnapshot` with full covariance,
  status, associations; snapshot recording on `MultiObjectTracker`; metrics that
  follow the playback position; lost-track count and merge events; detections,
  ground truth and association lines in live mode; a menu entry for screenshots.

## Spec-internal problems left open

- **radar-equation**: the X-band attenuation scenario's per-kilometre range and
  total-loss range disagree with each other (0.02–0.1 dB/km over 200 km two-way
  is 8–40 dB, not 4–20 dB).
- **eoir-physics**: "proportionally larger in the LWIR band" for a 350 K target
  on a 250 K background is true only in absolute terms.
- **Calibrated benchmarks are bitwise unchanged** (three specs): a one-off
  before/after verification with nothing in the tree that re-runs it.
- **cognitive-complexity**: the Hungarian scenario cites a 10,000-matrix
  comparison harness that does not exist.
