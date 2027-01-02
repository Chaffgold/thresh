# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Work in progress toward 0.3.0. Develop carries `version = "0.3.0-dev"`. The dated `[0.3.0]` section will be filled in at release-prep time.

JPDA and MHT data association, SafeTensors weight loading, Rust-native DETR detection (no ONNX Runtime required), `thresh-viz` track visualization GUI (v1 + v2 desktop-app milestone), and a comprehensive cognitive complexity refactor.

### Added

#### AMOTA and AMOTP (`fix-identity-and-amota-metrics`)
- `thresh_eval::compute_amota` computes AMOTA and AMOTP as the nuScenes devkit does, from one confidence score per track (`mean_track_scores` averages the scores of single observations). A track without a finite score is an error, and a sequence without ground truth has no value. In this definition rare ID switches count little; use IDF1 to judge identities.
- `build_classed_report_with_scores` adds AMOTA and AMOTP per class and as class means. `ClassReport` also gains IDF1. `eval-nuscenes` reports all of them and says that its track scores are uniform, so its AMOTA is not comparable with published results.
- `MotMetricsBuilder::ingest` takes in a frame without computing the metrics, and `update_all` takes in several and computes them once. The dashboard uses the latter, so loading a recording computes them once.
- `crates/thresh-eval/tests/identity_amota_reference.rs` compares IDF1 with TrackEval and AMOTA/AMOTP with the nuScenes devkit on 26 made-up sequences.

#### MHT for many targets (`cluster-native-mht-hypotheses`)
- `AssociationStrategy::Mht` is no longer limited to about ten simultaneous targets; see **Changed** below.
- `thresh_association::mht::MhtForest`: MHT with one ranked list of hypotheses for each independent cluster of tracks and detections (`MhtCluster`). Clusters merge when a detection lies in the gates of tracks of both, and separate when no remaining hypothesis links them. Without a hypothesis limit, the hypotheses, scores and committed decisions are those of `MhtTree`, which keeps one list for the scene and serves as the reference. `TrackRecord` has the new public field `score`, what the track's event added to the score.
- `mht_conformance` compares `MhtForest` with the exhaustive reference after every scan, and with `MhtTree` on 600 generated scenes. The reference gains three fixtures: separate groups, groups that meet, and a birth that joins a group.
- `mht_tracker` gains 50 targets that appear together, 20 targets among 8 false alarms per scan, and two formations that pass each other. The native reference gate now requires 207 tests across 6 targets.
- `crates/thresh-tracker/benches/tracker_step.rs` gains 50 aircraft among 20 false alarms per scan. A scan took a median of 3.4 ms in three runs on an Apple A18 Pro.

#### Native MHT (`rebuild-native-mht-hypothesis-history`)
- `thresh_association::mht::MhtTree`: a hypothesis-oriented MHT tree in which every hypothesis carries its own track states, so an assignment is scored under the history that led to it. It offers new-track and false-alarm branches, a gate on the squared Mahalanobis distance, N-scan commitment after every scan, and exact k-best pruning across all hypotheses by ranked assignment. It is generic over the track model: `TrackModel`, with `Innovation`, `MhtTreeConfig`, `TrackKey`, `TrackEvent`, `TrackRecord`, `DetectionLabel`, `ScanRecord` and `Leaf`.
- The tracker runs the clustered form of this tree under `AssociationStrategy::Mht`; see **Changed** below.
- `crates/thresh-association/tests/mht_conformance.rs`: compares the new tree with the exhaustive MHT reference after every scan. The native reference gate protects it. The reference gains the N-scan commit rule, a five-scan fixture and a planar crossing fixture.
- `crates/thresh-association/benches/mht.rs`: time per scan for ten closely spaced targets, with about 20, 50 and 100 detections per scan.
- `MhtTree::step` handles dense scans quickly. It stores only the feasible pairs of a track and a detection, and an upper bound on the score rules out most candidate sets before they are solved. Ten targets with 100 hypotheses take a median of about 2 ms per scan at 50 detections and 4 ms at 100 on an Apple A18 Pro. The bound only skips work: the kept hypotheses, their order and their scores are the same.
- `AssociationStrategy::validate()` checks the parameters of `AssociationStrategy::Mht` and names the first invalid one with its value. `MultiObjectTracker::association_strategy()` reads the strategy of a tracker.
- `crates/thresh-tracker/tests/mht_tracker.rs`: 14 tests of the tracker under `AssociationStrategy::Mht` through its public API, against the tracker scenarios of `mht-tracking` and `track-management`. The native reference gate protects them. Two of the 14 are characterisation, not requirements: ten simultaneous targets, and crossing targets in clutter. With 9 false alarms per scan, MHT kept both IDs in 6 of 10 seeds and Hungarian association in none; with 1 per scan, in 7 and 3.
- `crates/thresh-tracker/benches/tracker_step.rs` gains an MHT case: ten targets 20 m apart among ten false alarms per scan, with 100 hypotheses and a window of 3 scans. A tracker scan took a median of 1.0 to 1.6 ms in three runs on an Apple A18 Pro that was also running other work, and 1.1 ms in three runs on a quieter machine since the tracker keeps a list per cluster.

#### Native IMM corrections (`correct-native-imm-mode-policies`)
- `thresh_filter::models::vertical_cv::VerticalCv<M>`: a constant-velocity vertical channel `[z, vz]` appended to any planar motion model.
- `imm::CtrvVerticalMapping` and `imm::CtVerticalMapping`: mappings for the 7-D turn modes that carry their own altitude and climb rate.
- `StateMapping::from_common_with_prior` (provided method): rebuilds a mode's state from new common-state moments, keeping its own components outside the common state. Every library mapping overrides it.
- `imm::analytic_mode_posterior` and `imm::innovation_log_likelihood`: the pure functions behind the bank's exact mode-probability posterior and Cholesky log-likelihood.
- `crates/thresh-filter/tests/imm_maneuvering_criterion.rs`: the preregistered maneuvering criterion, run with its values unchanged and its measured verdicts pinned as characterisation. 6 of 12 configurations pass.

#### Track Visualization v2 (Desktop App Milestone)
- **Live streaming integration** in `thresh-viz`: new `streaming::SnapshotBridge` consumes `tokio::sync::broadcast::Receiver<TrackSnapshot>` from `StreamingTracker::subscribe()` on a dedicated tokio runtime, drains into a bounded deque, and surfaces `ConnectionStatus::{Connected, Lagging, Disconnected}` for the dashboard sidebar.
- **Per-frame MOT metrics** via new `thresh_eval::MotMetricsBuilder` (incremental MOTA / MOTP / IDF1 / ID switches; taking in a frame costs one matching of its tracks and targets, and reading IDF1 costs one over the identities seen so far). Re-exported as `thresh_eval::{MotMetrics, MotMetricsBuilder}`.
- **Track lifecycle events** derived from snapshot diffs: `events::diff_snapshots(prev, next) -> Vec<LifecycleEvent>` emits `Born` / `Died` / `IdSwitched` / `Merged` (last reserved). New `LifecycleEvent` enum on `VizFrame.events`.
- **Plot enhancements**: 2σ covariance ellipses (toggleable, hotkey `E`) via `geom::ellipse_axes` + `geom::ellipse_polyline`; association lines (toggleable, hotkey `A`) drawn from each measurement to its assigned track using new `VizFrame.associations`.
- **UI polish**: centralized `KeyBindings`, scrolling lifecycle event log panel (toggleable, hotkey `L`), live connection status indicator, PNG screenshot export with timestamped filenames (hotkey `S`, `--screenshot-dir <PATH>` flag), keyboard shortcuts help overlay (hotkey `?`, also dismissed by `Esc`).
- **CLI flags** on the `thresh-viz` binary: `--recording`, `--stream` (reserved), `--max-buffered-snapshots`, `--screenshot-dir`, `-h`/`--help`.
- **Cross-platform GUI build CI**: new `viz-build` job in `.github/workflows/ci.yml` runs `cargo build -p thresh-viz --features gui` on Ubuntu, macOS, and Windows runners with `fail-fast: false`. The Linux job also runs the headless GUI tests.
- **Headless integration tests** using `egui_kittest`: 5 tests drive simulated keyboard input against a real `ThreshVizApp` and assert state transitions (help overlay open/close, ellipse / association / event-log toggles).

#### JPDA and MHT Data Association
- `jpda` module in `thresh-association` implementing Joint Probabilistic Data Association with soft assignment probabilities across all track-detection pairs (validation gating, joint event enumeration, marginal association probabilities). Integrates into the tracker via `AssociationStrategy::Jpda`.
- `mht` module implementing Multi-Hypothesis Tracking with a hypothesis tree, deferred hard decisions, N-scan pruning, and clutter-rejection via track-quality scoring. Integrates via `AssociationStrategy::Mht`. *Amended:* in this first implementation N-scan pruning was not wired into the tracker, and the native MHT path was not a working MHT; see **Corrections** below. `rebuild-native-mht-hypothesis-history` has since rebuilt it; see **Changed**.
- `MultiObjectTracker` now accepts `AssociationStrategy` (Hungarian | JPDA | MHT) — selectable at construction.
- Crossing-tracks integration test demonstrates JPDA produces better MOTA than Hungarian on tightly-spaced targets; dense-clutter test (`mht_dense_clutter_maintains_track`) runs the MHT strategy with 10 false alarms per frame. *Amended:* that test was not MHT robustness evidence; see **Corrections** below. It has been replaced by `clutter_target_keeps_one_confirmed_id`.

#### SafeTensors Weight Loading
- `WeightLoader` trait + `SafeTensorsLoader` implementation in `thresh-core::weights` and `thresh-inference::weights` mapping named tensors to `nalgebra` matrices with shape validation on load.
- `WeightSet` API for organized access to detector weight collections.
- `OnnxDetector` reload-with-weights stub returns a structured error (full hot-swap deferred to future ONNX Runtime work).
- `scripts/generate_test_weights.py` produces `test-data/models/test_weights.safetensors` for CI and integration tests.

#### Rust-Native DETR Detector
- `NativeDetector` in `thresh-inference::native_detector` — a pure-Rust simplified DETR decoder (6 transformer layers, 256-dim embeddings, 8 attention heads) implementing the `DetectionPipeline` trait. Removes the ONNX Runtime dependency for the default detection path.
- Building blocks: `relu`, `softmax_rows`, `layer_norm`, multi-head attention, FFN, decoder layer, detection head (class + bbox).
- `NativeDetector::from_safetensors()` constructor wiring the SafeTensors loader to architecture weights.
- 11 unit tests covering forward-pass shapes; CPU-only inference latency benchmark.

#### Track Visualization (`thresh-viz`)
- New `crates/thresh-viz` crate with a native `egui` + `eframe` desktop GUI for real-time and recorded track visualization.
- 2D bird's-eye-view plot rendering color-coded track trails, measurement scatter, and association lines at ≥30 FPS.
- Real-time metric sidebar (MOTA, MOTP, track count, confirmed/tentative/lost breakdown).
- JSON recording format (`Recording`, `RecordingFrame`) with `--recording <file.json>` CLI flag for offline playback.
- Sample recording at `crates/thresh-viz/test-data/sample_recording.json` for manual exploration.

### Changed
- **IDF1 measures identities** (`fix-identity-and-amota-metrics`). `compute_idf1` and `MotMetricsBuilder` counted the matches of each frame, so a target covered by several tracks in turn scored 1.0. They now match every target to at most one track over the whole sequence. Values usually fall when a target changes its track: from 0.866 to 0.843 for `scenarios/synth-low-pd.toml`, for example. They can rise in dense scenes, because every close pair now counts. All benchmark scenarios that CI runs keep their values. IDF1 values from earlier versions are not comparable.
- **BREAKING: `compute_amota`** returned plain MOTA and ignored its recall thresholds. It now needs track scores; see **Migration** below.
- **OpenSpec toolchain 2.4.1 → 2.4.2** (contributor tooling; no code behaviour change). Pin bumped in CI and `CONTRIBUTING.md`; `openspec update` regenerated the `openspec-explore` skill, which now keeps its change-creation and project-recovery guidance in two reference files. Strict validation is unchanged (52 live items, 32 archived).
- **OpenSpec live specs corrected against the code** (spec-versus-code audit of all 50 live specs): stale statements in 24 specs now describe what the code does — for example the CKF is an IMM leaf through `LeafFilter`, HOTA sweeps position-distance thresholds (not IoU), ego-motion is compensated at the measurement boundary, the Stone Soup bridge is a bounded JPDA/GM-PHD reference (not an operational fallback), and the radar-equation worked example is 14.5 dB (not 18.4 dB). No code changed. Requirements the code does not implement were left as written and are listed in `docs/analysis/spec-code-audit-2026-12.md`.
- `ExtendedKalmanFilter` computes its gain and NIS from a Cholesky factorisation of `S` instead of an explicit inverse, whose determinant underflowed or overflowed for a very small or very large but well-conditioned `S` (a panic, or a silently zero gain). An `S` with no Cholesky factor still uses the explicit inverse. Other results change only by rounding.
- **OpenSpec toolchain 1.13.2 → 2.4.1** (contributor tooling; no code behaviour change). CI, pre-commit and the contributor docs still run plain `openspec validate --all --strict`. OpenSpec 1.15.0 turned its 500-character requirement-length note into a warning, which strict mode rejects, so the 43 requirements over that length (36 in live specs, 7 in `flight-data-training-pipeline` deltas) are split into 104 shorter requirements (61 new). Their text is carried over verbatim apart from 17 sentences reworded so each part stands alone, listed in the pull request; every existing scenario is kept and 23 scenarios are added for parts that had none. Original requirement names are retained for the first part of each split. Agent skills are regenerated: OpenSpec 2.x no longer generates the `/opsx:*` command files, and `.claude/skills/openspec*` are now symlinks to `.agents/skills/openspec*`. The unrecognised `name` and `type` keys are dropped from the two active changes' `.openspec.yaml`.
- **Licensing:** the source code is now dual licensed `MIT OR Apache-2.0` (was Apache-2.0 only), applying the license choice listed in the archived, deferred `crates-io-publishing` change. `LICENSE` is renamed `LICENSE-APACHE` and `LICENSE-MIT` is added, both also placed in every publishable crate so that published crates and wheels carry them; the workspace manifest, `thresh-py`'s `pyproject.toml`, the README, `CONTRIBUTING.md` and the `thresh-core::time` rustdoc now agree with `LICENSING.md`, which already said `MIT OR Apache-2.0`.
- **Data and trained-model licensing:** `LICENSING.md`, `TRAINING.md`, the model card and `flight-data-training-pipeline` distinguish OpenSky API terms from dataset-specific grants and require documented rights before distributing OpenSky-derived checkpoints. The API fixture is replaced with a wholly synthetic acquisition sample, the raw London holdout is removed, live captures default to ignored local `data/`, and real-data validation is reopened pending applicable access/use rights. External captures are excluded from git and release artifacts; historical commits and experiment reports remain. Synthetic-truth checkpoints carry the code license; checkpoints trained with ADS-B Exchange data are not released. No trained checkpoint ships today (`test-data/models/` holds random-weight stubs).
- All 19 SonarCloud `rust:S3776` cognitive complexity violations resolved via phase-helper decomposition (see CLAUDE.md style guide). Touched: `hungarian.rs`, `adsb.rs::extract_ground_truth`, `orbital.rs` (RK4 stages, `extract_passes`, `trajectory step`), and stereographic tracker tests. `bin_adsb_detections` argument list grouped into an `EnuRef` struct.
- Two further `rust:S3776` violations (17 → ≤ 15) resolved the same way, with no behaviour change: `jpda.rs::cluster_tracks` (union-find helpers hoisted to module level plus three phase helpers) and `thresh-viz`'s `app.rs::render_track_list` (per-row helper). `ThreshVizApp::selected_track()` accessor added for the new headless row-click test.
- `MultiObjectTracker` integration: `step_detections` now dispatches through the configured `AssociationStrategy`.
- **IMM configuration validation (BREAKING for invalid input only):** `ImmConfig::validate` now rejects non-finite or negative transition-matrix entries and initial mode probabilities, naming the offending entry. The learned-IMM tracker constructor (`MultiObjectTracker::new_imm_position_learned`) returns `Err` for them. The infallible constructors (`ImmFilter::new`, `ImmFilter::with_leaf_kind`, `MultiObjectTracker::new_imm_position`) keep refusing them with a panic, now documented under `# Panics`. Valid configurations and the presets are unaffected.

- **Native IMM behaviour (BREAKING behaviour, no source changes needed).** `correct-native-imm-mode-policies` specifies the IMM bank's mode policies in `imm-estimation` and changes every IMM preset's results:
  - each mode's acceleration, turn rate and ballistic coefficient are carried through mixing and the measurement update, instead of being reset every scan;
  - the turn modes of `ImmConfig::cv_ctrv` and `ImmConfig::cv_ca_ctrv_ct` carry their own altitude and climb rate, so they are no longer pinned at the floor above ground level and the combined altitude is no longer biased (−196 m at 10 km for the four-mode bank). Their states are now 7-D;
  - a mode with zero predicted probability is excluded exactly: it is not mixed, keeps its own estimate and gets zero posterior. The posterior is exact at any finite log-likelihood;
  - the default mode-probability floor is 0 (it was 0.01). A configured floor must satisfy 0 ≤ f < 1/N and is strict; any other value makes the update panic;
  - `mode_probabilities` holds the predicted probabilities `c = Πᵀμ` between `predict` and the update, and `predict` returns the estimate weighted by `c`. Coasted scans therefore propagate the probabilities, and an update without a preceding `predict` applies no transition;
  - a measurement with a non-finite component, or with a covariance R that is not positive definite, leaves the bank at its prediction. So does an update in which no mode with positive predicted probability is usable. Modes whose innovation covariance is not positive definite are skipped instead of regularised. With the default EKF leaf, no measurement makes an update panic. A noise-free measurement (`R = 0`) counts as not positive definite and is therefore ignored;
  - a caller-supplied `StateMapping` keeps the old reset unless it overrides `from_common_with_prior`;
  - the CTRV turn mode uses a low-speed rule for slow or hovering targets and zero-velocity births.
- **Motion models (BREAKING behaviour).**
  - CTRV's heading/turn-rate process noise becomes the discrete white-noise form `σ_ω² [[dt⁴/4, dt³/2], [dt³/2, dt²]]`; it was indefinite for `dt < 1` s.
  - The CTRV and coordinated-turn Jacobians keep their turn-rate column at zero turn rate and avoid cancellation near it.
  - The coordinated-turn Jacobian's turning `dx/dω` had the wrong sign on its `vy` terms.
  - The `omega_epsilon` fields remain for source compatibility but no longer select a branch.
- **Results:** the analytic eval baseline improves (MOTP ≈ 21 m → ≈ 7 m; maneuvering MOTA 0.890 → 0.904), and `test-data/training/imm-classifier/imm-samples.parquet` is regenerated. Any learned-IMM checkpoint trained on earlier features is invalid; none is checked in.
- **Maneuvering detection** remains unspecified. The preregistered criterion passes 6 of 12 configurations, all of them 0.15 rad/s turns, and the requirement is deferred to the preset and process-noise study. No preset is claimed to meet it.
- **Native MHT rebuilt (BREAKING).** `rebuild-native-mht-hypothesis-history` moves `AssociationStrategy::Mht` to the hypothesis tree of `thresh_association::mht::MhtTree`, since `cluster-native-mht-hypotheses` in its clustered form `MhtForest`. See **Migration** below for the source changes.
  - Every hypothesis has its own track states, so a detection is scored under the history that led to it. A scan adds `ln(P_D · N(z) / λ_FA)` for an assigned detection, `ln(1 − P_D)` for a missed track, 0 for a false alarm and `ln(λ_B / λ_FA)` for a new track. The gate acts on the squared Mahalanobis distance only. After each scan, the decisions older than `n_scan` scans are fixed to those of the best hypothesis.
  - `AssociationStrategy::Mht` has the new required field `birth_density` (`λ_B`), in the unit of `clutter_density`: per m³ for positions in metres. Neither density has a default.
  - `MultiObjectTracker::new_cv_position_with_strategy` panics on an invalid MHT configuration and names the parameter and its value. It refuses an `n_scan` or `k_best` of 0, a `detection_prob` outside (0, 1), a density or a measurement noise that is not finite and positive, a measurement noise whose square is not, and a gate that is NaN, zero or negative. An infinite gate means no gate. Hungarian and JPDA trackers are built from any arguments, as before.
  - `MultiObjectTracker::association_strategy` is private and is read through `association_strategy()`. The strategy can no longer be changed after construction, which was the only way to combine MHT with IMM tracks. JPDA on an IMM tracker is no longer reachable either: that combination was reachable only by assigning the public field, and it never updated the IMM bank, because the JPDA step writes the track but not its `ImmFilter`. An IMM tracker uses Hungarian association.
  - Under MHT, `MultiObjectTracker::tracks` is a view: the tracks of the best hypothesis, sorted by ID and rebuilt after every scan. An edit to it is lost at the next scan. `reclassify` changes the track in every hypothesis that holds it, and returns `false` only when none does. A reported track can disappear when another hypothesis becomes the best one, and can come back later with its ID. Its hit count, age and lifecycle are those of the reported hypothesis.
  - A new MHT track has the measurement-noise covariance on its measured components, where it had the class head's wider prior. `measurement_noise_sigma` must therefore be the real noise. Births under Hungarian and JPDA association do not change.
  - Under MHT, `nis_stats()` holds the updates on the association history of the best hypothesis since the last reset, so its sample count can fall from one scan to the next. A detection with a component that is not finite can only be a false alarm.
  - Track IDs under MHT are not consecutive: every detection takes a new ID in every scan.
  - The rustdoc of `AssociationStrategy::Mht` states the limits, with measured values: the condition for a track to start, the smallest `k_best`, close targets that appear together, the clutter density that a given measurement noise allows, and the time per scan. No settings have been tuned for the ballistic and orbital heads.
- **MHT keeps one hypothesis list per group of targets.** `cluster-native-mht-hypotheses` divides the scene into independent groups of tracks and detections. Users of `AssociationStrategy::Mht` need no source change. `thresh_association::mht::TrackRecord`, which is in no release yet, has a new public field `score`: code written against the development branch that builds a `TrackRecord` or destructures all its fields must add it.
  - `k_best` limits each group, not the scene, so separate targets no longer compete for it. With `k_best = 50`, 50 targets of unknown class 400 m apart that appear together were all confirmed at scans 6 to 8 in four seeds; with one list, 13 to 15 of them were confirmed after 40 scans. For 100 aircraft it was scans 4 to 6, against 30 to 35 of 100.
  - Targets of unknown class 400 m apart are linked while their tracks are young, so a long line of them takes longer: 200 were all confirmed at scans 17 to 18, and 400 at scans 28 to 32. At 1000 m, 400 were confirmed at scans 6 to 9.
  - A close group is still one list and gains little: of ten targets of unknown class 20 m apart, 4 to 6 were confirmed after 40 scans, against 3 to 6 before.
  - Results of existing MHT configurations can change where the limit is reached. Usually the best score is at least as high, but that is not guaranteed.
  - In dense clutter, more tracks on false alarms are confirmed at the same settings, because births no longer compete for the limit across groups. With one aircraft among 45 false alarms per scan in 500 × 500 × 100 m and `k_best = 50`, it was an average of 0.65 at a time, against 0.45 with one list. Lower `birth_density` if that matters: a tenth of it gave 0.13.
  - A scan takes longer, because every group has a list: a median of 5.5 ms for 100 aircraft with `k_best = 50`, against 0.8 ms with one list, and 19 ms for one target among 200 false alarms with `k_best = 250`, against 5 ms.

### Removed
- **BREAKING: Stone Soup bridge MHT and IMM wrappers.** `thresh_bridge::mht` (`MhtTracker`, `MhtConfig`) and `thresh_bridge::imm` (`ImmFilter`, `ImmConfig`) are deleted, together with the `thresh::bridge::{mht,imm}` re-export paths; no placeholders remain. Neither wrapper worked on the pinned Stone Soup 1.9.1 runtime, which has no `stonesoup.predictor.interacting` module and whose `MultiTargetMixtureTracker` cannot be built with the wrapper's arguments. The bridge now provides JPDA and GM-PHD references only. **Migration:** for IMM, use native `thresh_filter::imm::ImmFilter`, which takes native Rust state rather than Stone Soup objects. For MHT, use the tracker's `AssociationStrategy::Mht`, or `thresh_association::mht::MhtForest` with a track model of your own. Both take native Rust state, and `rebuild-native-mht-hypothesis-history` has rebuilt them (see **Changed**). Boundary diagnostics that used the wrappers as test vehicles now use JPDA and `measurement_to_detection`, and the IMM unsupported-API check survives as the library unit test `runtime::tests::pinned_stonesoup_lacks_interacting_predictor_api`, a pinned-absence regression rather than an upstream canary. The exact boundary manifest now requires 106 tests (was 109).
- **BREAKING: the first hypothesis tree.** `thresh_association::mht::HypothesisTree` and `Hypothesis` are deleted, with their 9 unit tests. The tracker was their only user and now runs `MhtForest`. The old tree applied one likelihood matrix to every parent, had no new-track branch, and its N-scan pruning had no caller. See **Migration** below.

### Corrections
- **The ADS-B benchmarks measure the tracker** (`repair-adsb-benchmarks`). `adsb-single-flight` and `adsb-tracon` scored MOTA -0.23 and -0.96 because the runner compared truth in degrees with tracks in metres, and because the fixtures moved at 1040 to 1580 m/s while stating 180 m/s. Their comments blamed confirmation lag, which costs two frames per track. Truth is now converted to ENU, and both fixtures are replaced by flights at 140 to 250 kt from the new `gen-adsb-fixtures` binary (`thresh_data::adsb_fixtures`). The scores are 0.967 and 0.978. Both scenarios now have MOTA, IDF1, ANEES and ANIS baselines, and use a gate of 50 instead of 500.
- **`extract_ground_truth` returns trajectories in ICAO24 order.** It followed the iteration order of a hash map, so target IDs differed between runs.
- **Automotive trackers keep unclassified objects apart** (`fix-automotive-unknown-head`). `MultiObjectTracker::new_automotive_enu` tracked objects of class `Unknown` (cones, barriers, debris), and all objects of the classless `step`, with the aerospace fallback head, whose process noise took effect when the heads got their own motion models. It now uses `HeadRegistry::automotive`, with the new `TrackHead::automotive_unknown`. On nuScenes mini with ideal detections, ID switches fall from 958 to 56 and MOTA rises from 0.891 to 0.938; with 0.3 m noise, from 1792 to 895 and from 0.847 to 0.893. Other trackers and all benchmark scenarios in CI are unchanged. The new fallback does not follow unclassified objects faster than about 43 m/s at 2 Hz with a gate of 16 and 0.5 m measurement noise (a wider gate raises this limit), and can lose them in hard braking or tight turns; `tracker.heads = HeadRegistry::default()` gives the old behaviour.
- **The dashboard logs track events without ground truth.** The event log stayed empty in every live session and for recordings without ground truth. Recordings whose frames hold no events, such as those made with `VizFrame::from_tracker`, now get them derived as in a live session.
- **UAV track head no longer panics.** `TrackHead::uav()` declared a 5D state while using the 6D constant-velocity model, so any UAV-classed track failed with a dimension mismatch on its first prediction. The head is now 6D `[x, vx, y, vy, z, vz]` with a matching birth covariance.
- **SBS BaseStation ADS-B messages keep their time.** `sbs_to_measurement` set every measurement's time to 0; it now converts the message's generation date and time to Unix seconds (taken as UTC, since SBS carries no zone) through the new `sbs_timestamp_to_unix`, falling back to the logged date and time when the generation pair is incomplete. Dates that do not exist and years outside 1970..=9999 are rejected. A time of 0 means unknown. Receivers that write local time (FlightAware's dump1090 does) are offset by the host's UTC offset. CI now runs the `adsb`-feature tests and Clippy, which no job compiled before.
- **Synthetic ADS-B reports are geodetic.** `generate_adsb` wrote local ENU metres into the latitude and longitude fields. It now converts the noisy ENU position to WGS84 degrees and ellipsoid height about an origin given by three new `AdsBConfig` fields (`origin_lat_deg`, `origin_lon_deg`, `origin_alt_m`; default 0). Code that builds `AdsBConfig` with a struct literal must add them. The reported velocity is rotated into the ENU axes at the reported position, as real ADS-B velocity is. The altitude is ellipsoid height, not MSL, so a consumer that adds a geoid separation must use 0.
- **Native MHT** (the `mht` bullet under *JPDA and MHT Data Association*): as first implemented, `prune_n_scan` existed in `thresh-association` but was not wired into the tracker, whose MHT step called only hypothesis expansion and k-best pruning. Expansion also applied one shared likelihood matrix to every parent, so it ignored per-hypothesis history, and with default heads the tracker's MHT path did not associate. `AssociationStrategy::Mht` was therefore not a working MHT. *Resolved:* `rebuild-native-mht-hypothesis-history` rebuilt it on per-hypothesis track states, with N-scan pruning after every scan, and checks it against an exhaustive reference (see **Added** and **Changed**).
- **`mht_dense_clutter_maintains_track`** (same subsection): the test asserted only that some alive track ended within 150 m of the target. A track born from the final detection satisfied that whether or not the MHT path associated, so the test was not MHT robustness evidence. *Resolved:* it is replaced by `clutter_target_keeps_one_confirmed_id` in `crates/thresh-tracker/tests/mht_tracker.rs`, on the same scene and seed. That test requires one confirmed ID to follow the target from its first confirmation to scan 40, with at least 36 hits and a final position error below 15 m. It fails on the old path, where no track was ever confirmed.
- **`[0.1.0]` bridge entry:** the 0.1.0 notes described `thresh-bridge` as bridging Stone Soup's MHT and IMM algorithms as well as JPDA. Neither of those two wrappers ever worked on the pinned Stone Soup 1.9.1 runtime, and both are now removed (see **Removed**). The released text is kept as history.
- **IMM trackers accept ballistic-classified detections** (`fix-imm-tracker-class-births`). A tracker built with `MultiObjectTracker::new_imm_position` or `new_imm_position_learned` panicked with a matrix shape error when such a detection started a track, because the ballistic head's 7D reentry state was handed to the IMM bank, which works in the 6D common state `[x, vx, y, vy, z, vz]`. A new track in an IMM tracker now takes its class head's birth state and covariance restricted to those six components, whatever the class; 6D heads are unaffected. The track does not carry the ballistic coefficient, and no stock bank models drag: through reentry a stock bank lags the target by hundreds of metres and its reported covariance does not cover that error. To run reentry dynamics in an IMM tracker, give the bank a reentry mode through `Reentry7Mapping`. A head with fewer than six state components is refused at birth with a panic that names the class. `track-management` gains the requirement "IMM tracker class births", and "Ballistic and orbital track heads" now says that a tracker with an IMM bank does not run a head's motion model.
- **A gated assignment keeps its good pairs.** `hungarian_assignment` and `HungarianSolver` let pairs beyond the gate enter the optimisation with their full cost, so a missed target and a false track far away from each other could remove a correct match elsewhere. Such pairs now count as the gate. This affects the per-frame matching of MOTA, MOTP, HOTA and position ANEES, `t2t_association`, and direct callers with ungated costs. The trackers limit their costs themselves and are not affected. No synthetic, ballistic, orbital or ADS-B scenario changes; on nuScenes mini with 0.3 m noise the class-averaged MOTA of `eval-nuscenes` rises from 0.762 to 0.777. With an infinite gate, non-square matrices now get the optimal assignment too.

### Security
- **`thrift` 0.17.0 removed** (GHSA-2f9f-gq7v-9h6m / CVE-2026-43868, excessive memory allocation): `arrow` and `parquet` bumped 53 → 59 in the umbrella `thresh` crate's optional `training-export` feature. Every `parquet` release up to 58.4.0 requires `thrift ^0.17`; 59.0.0 is the first that no longer depends on the `thrift` crate, so a major bump was the only fix. The bump also moves `chrono` 0.4.39 → 0.4.45 (required by `arrow-array` 59), which `thresh-data` picks up via `sgp4`. No source changes were needed, and the Parquet written by 59.3.0 reads back in `pyarrow` identical to the checked-in `imm-samples.parquet` written by 53.4.1. The vulnerable allocation was reachable only by pointing `gen-imm-dataset` / `gen-detector-dataset --trajectories` at a crafted local file.
- **Python training tree** (`python/uv.lock`): `anyio` 4.13.0 → 4.15.1 (GHSA-82r6-8w77-94w6, rated critical, and GHSA-5p39-cfhj-2xmp; transitive via `httpx`) and `setuptools` 81.0.0 → 84.0.0 (GHSA-h35f-9h28-mq5c; transitive via `torch` in the `training` extra). `typing-extensions` 4.15.0 → 4.16.0 follows because `anyio` 4.15.1 requires it.
- **RustSec advisories not flagged by Dependabot**, cleared with semver-compatible `Cargo.lock` updates: `crossbeam-epoch` 0.9.21 (RUSTSEC-2026-0204), `h2` 0.4.19 (RUSTSEC-2026-0258), `rustls` 0.23.45 with `rustls-webpki` 0.103.15 (RUSTSEC-2026-0285), `webbrowser` 1.2.4 (RUSTSEC-2026-0257), `event-listener` 5.4.2 (RUSTSEC-2026-0221, unsound), `wayland-scanner` 0.31.11 (moves its `quick-xml` 0.39.4 → 0.41.0: RUSTSEC-2026-0194, RUSTSEC-2026-0195), and the yanked `der` 0.8.0 and `num-bigint` 0.4.7.
- **Still open** (no compatible fix): `quick-xml` 0.30.0 (RUSTSEC-2026-0194, RUSTSEC-2026-0195) via `zbus_xml` 4.0.0 under `eframe` 0.31's Linux accessibility stack — `thresh-viz --features gui` on Linux only, where it parses XML bundled with the `atspi` crate at compile time; clearing it means moving `egui`/`eframe` off 0.31. Unmaintained, not vulnerable: `paste` (RUSTSEC-2024-0436, via `simba` 0.9 under `nalgebra` 0.33; gone in `nalgebra` 0.35) and `ttf-parser` (RUSTSEC-2026-0192, via `egui`'s `ab_glyph`; no upstream replacement yet).

### Notes
- `thresh-viz` is a workspace member but is **not** in `default-members` — build it explicitly with `cargo build -p thresh-viz` or `cargo run -p thresh-viz`.

### Migration
- **`compute_amota(frames, threshold, recall_thresholds)`** becomes `compute_amota(frames, &track_scores, &AmotaParams::nuscenes())` in `thresh_eval::amota` and returns `Result<Option<Amota>, AmotaError>`. For the old value, call `compute_mot_metrics`. Struct literals of `ClassReport` need `idf1`, `amota` and `amotp`, those of `EvalReport` need `amota` and `amotp`. JSON reports written before still load.
- **Stone Soup bridge MHT and IMM wrappers removed**: see **Removed** above for the native migration targets.
- **Native MHT rebuilt** (see **Changed** and **Removed** above):

  | Before | After |
  |---|---|
  | `AssociationStrategy::Mht { n_scan, k_best, detection_prob, clutter_density }` | add `birth_density`, per m³ |
  | `tracker.association_strategy` | `tracker.association_strategy()`; choose the strategy at construction |
  | `HypothesisTree::expand` with a likelihood matrix | implement `TrackModel` and call `MhtForest::step`, or `MhtTree::step` for one list |
  | `prune_k_best`, `prune_n_scan` | done inside `step`, which returns the committed `ScanRecord`; set `MhtTreeConfig::k_best` and `n_scan` |
  | `consistent_track_assignments`, `best_hypothesis` | `leaves()[0]` of every cluster (of the tree with one list): `tracks()` and `window()` |
  | `hypothesis_count` | `leaves().len()` |
  | `marginal_probabilities` | removed; it had no caller, and its result ignored history |
- **`VizFrame` gained two new fields**: `associations: Vec<(usize, u64)>` and `events: Vec<LifecycleEvent>`. Both are `#[serde(default)]` so existing JSON recordings load unchanged. Code that constructs `VizFrame` via struct literals must add `associations: Vec::new(), events: Vec::new()` (or use `VizFrame::from_raw` / `from_tracker`).
- **New incremental metrics API**: `thresh_eval::MotMetricsBuilder` is the recommended way to compute MOTA / MOTP / IDF1 in live tracking sessions. The one-shot `compute_mot_metrics` works unchanged. `compute_idf1` keeps its signature but has a new definition; see **Changed** above.
- **`thresh-viz` `gui` feature now also activates `thresh-tracker/streaming`** transitively (needed for the live `SnapshotBridge`). No action needed unless you depended on the old, narrower feature graph.

## [0.2.0] - 2026-04-12

Major feature release: IMM adaptive filtering, streaming tracker, track-to-track fusion, detection pipeline, Python bindings, and performance optimizations.

### Added

#### Interacting Multiple Model (IMM) Filter
- `ImmFilter` in `thresh-filter` combining N motion models (CV, CA, CTRV, CT) with Markov-switching transition probabilities. Full 5-step cycle: interaction → model-conditioned predict → update → mode probability update (log-space likelihoods) → state/covariance combination.
- `StateMapping` trait for cross-model state projection (6D common representation).
- `ImmConfig` with factory methods: `cv_ca()`, `cv_ctrv()`, `cv_ca_ctrv_ct()`.
- `MultiObjectTracker::new_imm_position()` constructor for IMM-based tracking with automatic mode switching.

#### Real-Time Streaming Tracker
- `StreamingTracker` in `thresh-tracker` (feature-gated: `streaming`) wrapping `MultiObjectTracker` with tokio mpsc/broadcast channels.
- `TemporalBinner` for frame accumulation with configurable `frame_duration_s` and `max_latency_s`.
- `StreamingConfig` with `DropPolicy::DropOldest | Block` and latency management (predict-only frames when tracker falls behind).
- `TrackSnapshot` / `TrackState` broadcast output with track positions, velocities, and confirmation status.

#### Track-to-Track Fusion
- `TrackExchange` wire format, `t2t_association()` via augmented-state Mahalanobis distance + Hungarian assignment.
- Three fusion modes: `Naive` (inverse-covariance-weighted), `CovarianceIntersection` (safe for unknown cross-covariances), `OptimalWithCrossCovariance` (Bar-Shalom formula with P12 bookkeeping).
- `FederatedFusionManager` with stateful track management, temporal extrapolation (`extrapolate_track`, `align_to_common_time`), track birth/timeout, and `get_fused_tracks()` common operating picture.

#### Transformer-Based Detection Pipeline
- `Detection3D` type in `thresh-core` with position, dimensions, yaw, class_id, confidence.
- `DetectionPipeline` trait, `SensorInput`, `SensorInputType` enum (PointCloud, ImageTensor).
- 3D non-maximum suppression (`nms_3d`) and confidence filtering (`filter_by_confidence`).
- `OnnxDetector` (feature-gated: `onnx`) with placeholder inference; `MockDetector` for testing.
- `OnnxDetectorConfig` with voxel size and confidence threshold configuration.
- Point cloud voxelization and image normalization preprocessing in `thresh-inference::preprocess`.
- `MultiObjectTracker::step_detections(&[Detection3D], dt)` bridging detection output to tracker input.
- Synthetic ONNX test model (`test-data/models/test_detector.onnx`) for CI validation.

#### Python Bindings (`thresh-py`)
- New `crates/thresh-py` crate with PyO3 `#[pymodule]` exposing:
  - `PyMultiObjectTracker` — step with list-of-lists detections, get confirmed tracks.
  - `PyKalmanFilter` — predict/update with list-based matrix I/O.
  - `compute_mot_metrics_py` — MOTA/MOTP/ID-switches from Python lists.
  - `ThreshError` custom exception, `run_scenario` placeholder.
- `pyproject.toml` for maturin wheel builds.
- Conversion helpers: `lists_to_dvectors`, `dmatrix_to_lists`, `lists_to_dmatrix`.
- pytest suite (`tests/python/`) for tracker, filter, and metrics.
- CI: `python-tests` job (maturin develop + pytest) and cross-platform wheel build matrix.

#### Performance Optimization
- `HungarianSolver` with pre-allocated flat buffers — avoids per-call Vec allocation for repeated assignment problems. `hungarian_assignment()` remains as a convenience wrapper.
- `rayon` parallelism (feature-gated: `parallel`) for `predict_all` (≥32 tracks) and `build_track_cost_matrix` (per-row parallel computation).
- Criterion micro-benchmark suite: Hungarian (10/100/500), KF predict/update, Mahalanobis 6D, tracker step (10/50/200 targets).
- CI benchmark job with artifact upload; profiling documentation in `docs/reference/`.

#### Scenario Variants
- Three new synthetic benchmark scenarios: `synth-maneuvering` (CV/CTRV/CA mode switches), `synth-heterogeneous` (UAV/aircraft/missile mixed dynamics), `synth-low-pd` (P_d=0.7 + clutter).
- `scenario_type` field on `ScenarioParameters` with dispatcher pattern.
- `radar_config_for_scenario()` for scenario-specific detection parameters.

### Changed
- `ScenarioSource::AdsB` and `ScenarioSource::Orbital` extended with additional configuration fields (all backward-compatible via serde defaults).
- `FederatedFusionManager` is now stateful — maintains fused tracks across `fuse()` calls.
- SonarCloud CPD exclusion for IMM trait-impl files (false-positive duplication on `StateMapping` method signatures).

## [0.1.0] - 2026-04-12

Initial public release. Multi-sensor fusion multi-object tracking framework in Rust.

### Added

#### Core Framework
- **thresh-core**: State vectors, measurements (Radar, ADS-B, EO/IR, OTHR), covariance matrices, coordinate transforms (WGS84, ECEF, ENU, ECI, TEME), sensor models, track lifecycle types, and time utilities.
- **thresh-filter**: Kalman filter family (KF, EKF, UKF) with pluggable motion models (Constant Velocity, Constant Acceleration, Coordinated Turn Rate and Velocity, Coordinated Turn).
- **thresh-association**: Hungarian (Kuhn-Munkres) algorithm for optimal linear assignment with bipartite augmenting-path matching, Mahalanobis gating, 2D/3D IoU, and cascaded multi-stage association.
- **thresh-fusion**: Centralized fusion, information filter, and covariance intersection for multi-sensor track fusion.
- **thresh-tracker**: Multi-object tracker with M-of-N track confirmation, class-specific tracking heads, and four long-range tracking frame variants (Cartesian ENU, ECEF, great-circle geodetic, local stereographic projection) plus automatic variant selection.
- **thresh-eval**: MOT evaluation metrics — MOTA, MOTP, IDF1, HOTA, AMOTA — with ground-truth-to-track matching via Hungarian assignment.

#### Sensor Simulation (thresh-synth)
- Synthetic trajectory generation with CV, CA, CTRV, and coordinated-turn segment types.
- Three-level radar measurement fidelity: Level 0 (fixed P_d), Level 1 (radar equation + Swerling I–IV RCS fluctuation + ITU-R P.676 atmospheric loss), Level 2 (RadarSimPy full-wave simulation via PyO3 bridge, feature-gated).
- Swerling RCS models (cases 0–IV) with chi-squared distribution sampling, RCS lookup tables with bilinear interpolation, and preset profiles (fighter, airliner, cruise missile, UAV, satellite).
- Radar equation: monostatic SNR, Albersheim/Shnidman P_d, system noise temperature, atmospheric attenuation, range-dependent measurement noise.
- EO/IR physics: Planck blackbody radiance, MWIR/LWIR band integration, Beer-Lambert atmospheric transmission, IR detection probability, preset sensor configs and target IR signatures.
- OTHR sensor model: Chapman-layer ionospheric propagation, MUF/skip-zone computation, Vincenty coordinate registration, multi-path disambiguation, Doppler-based detection, diurnal coverage variation, preset ROTHR/JORN configs.
- Orbital propagation: RK4 integrator with J2 perturbation and atmospheric drag, Keplerian initialization, impulsive maneuvers, ground-station visibility and slant-range computation.
- RCS computation bridge (`thresh-rcs-compute` CLI) to PyPOFacets via PyO3 (feature-gated: `rcs-compute`).
- Radar scene simulation bridge to RadarSimPy via PyO3 (feature-gated: `radar-scene`).
- JSBSim trajectory bridge via PyO3 (feature-gated: `jsbsim`).

#### Data Pipeline (thresh-data)
- ADS-B ingestion: OpenSky REST client with rate limiting and exponential backoff, SBS BaseStation CSV parser, state-vector-to-measurement conversion, ground-truth trajectory extraction with 1-second grid interpolation, content-hash download caching.
- Orbital ingestion: TLE two-line/three-line parser, GP JSON parser, SGP4 propagation via the `sgp4` crate, TEME→ECEF→ENU coordinate chain, pass prediction, ground-station radar measurement generation.
- Space-Track REST client with session-cookie authentication and CelesTrak public GP fetcher (feature-gated: `orbital`).
- nuScenes ingestion: PyO3 bridge to nuScenes devkit, scene/sample iteration, 3D annotation parsing, instance-level tracking, LiDAR/radar point cloud loading, sensor calibration (feature-gated: `nuscenes`).
- Dataset abstraction: `Dataset` trait, `SyntheticDataset` adapter, `MixedDataset` k-way merge with temporal bucketing.
- Benchmark scenario runner (`thresh-data` CLI): `list` / `run` / `help` subcommands with per-source-type runners (synthetic, ADS-B, orbital, nuScenes), TOML manifest format with regression baselines, deterministic seeded RNG for reproducibility.
- Six scenario manifests: `synth-cv-clean`, `adsb-single-flight`, `adsb-tracon`, `orbital-iss`, `orbital-starlink-train`, `nuscenes-mini`.

#### Optional Bridges (feature-gated, require Python)
- `thresh-bridge`: PyO3 bridge to Stone Soup for JPDA, MHT, and IMM algorithms (feature: `stonesoup`).
- `thresh-inference`: ONNX Runtime pipeline orchestration (feature: `onnx`).

#### CI and Quality
- GitHub Actions CI: Rustfmt, Clippy (warnings-as-errors), workspace tests, doc build, OpenSpec validation, CodeQL, SonarCloud analysis, Codecov.
- Synthetic / orbital / ADS-B benchmark-gate CI jobs with offline cached fixtures.
- Nightly network canary for Space-Track, CelesTrak, and OpenSky HTTP endpoints.
- SonarCloud cognitive-complexity enforcement (≤15 per function via `rust:S3776`).
- Pre-commit hooks: fmt, clippy, cargo check, openspec validate (on commit); cargo test (on push).

#### Documentation
- `CLAUDE.md` with build commands, architecture overview, OpenSpec workflow, gitflow strategy, worktree conventions, and phase-helper decomposition style guide.
- `README.md` with workspace overview, quick-start example, sensor fidelity levels table, and feature-gate documentation.
- Mathematical reference documents in `docs/reference/`.
- 22 validated OpenSpec capability specifications across 8 domains.

[0.2.0]: https://github.com/Chaffgold/thresh/releases/tag/v0.2.0
[0.1.0]: https://github.com/Chaffgold/thresh/releases/tag/v0.1.0
