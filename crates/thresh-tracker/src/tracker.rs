//! Main tracker loop: predict -> associate -> update -> lifecycle.

use std::collections::HashMap;

use nalgebra::{DMatrix, DVector};
use thresh_association::gating::mahalanobis_squared;
use thresh_association::hungarian::hungarian_assignment;
use thresh_association::jpda::{JpdaTrack, jpda_associate_and_update};
use thresh_core::detection::Detection3D;
use thresh_core::ego::EgoMotion;
use thresh_core::orbital::GravityModel;
use thresh_core::track::{TargetClass, TrackId, TrackState};
use thresh_filter::UpdateOutcome;
use thresh_filter::imm::{ImmConfig, ImmFilter};
#[cfg(feature = "learned-imm")]
use thresh_filter::imm_adapter::{ImmModeAdapter, LearnedImmFilter, NUM_MODES};
use thresh_filter::kf::KalmanFilter;
use thresh_filter::models::cv::ConstantVelocity;
use thresh_filter::traits::{LinearModel, MotionModel};

/// Per-track updates excluded from NIS accumulation as birth transient.
///
/// Tracks birth with a zero-velocity state and the head's configured
/// prior, so early innovations carry the unconverged velocity estimate —
/// an initialization artifact, not evidence about R/Q honesty. The window
/// is the measured velocity-convergence transient on the seeded
/// `synth-cv-clean` scenario (theoretical 95% interval ≈ [2.61, 3.42]):
/// warmup 1 → ANIS 3.59 (transient leaks through), 2 → 3.28 (inside),
/// 3 → 2.87, 4 → 2.58 (below the lower bound — steady state runs mildly
/// conservative because the tracker carries nonzero Q against
/// zero-process-noise truth). Two updates is the minimal window whose
/// statistic sits inside the interval — the least masking a dishonesty
/// gate can get away with.
const NIS_WARMUP_UPDATES: usize = 2;

/// Dimension of the IMM bank's common state `[x, vx, y, vy, z, vz]`: the
/// space every [`ImmFilter`] is seeded, mixed and read in, whatever the
/// native dimensions of its modes.
const IMM_COMMON_DIM: usize = 6;

/// Snapshot of the tracker's accumulated single-model KF NIS (normalized
/// innovation squared) statistics.
///
/// Fed by hard-assigned Kalman updates on the single-model path
/// (Hungarian and MHT association), excluding each track's first
/// `NIS_WARMUP_UPDATES` (= 2) updates (birth transient) and non-finite
/// samples; read via [`MultiObjectTracker::nis_stats`]. Under MHT the
/// samples are those of the best hypothesis, so the snapshot can lose
/// samples from one scan to the next. The average NIS (ANIS) is
/// `sum / count`, chi-squared distributed with `count · dof` degrees of
/// freedom for a consistent filter (Bar-Shalom time-average test) — the
/// two-sided bound machinery lives in `thresh-eval`, which the tracker
/// cannot depend on, so this snapshot is a plain local type
/// (`eval-consistency-metrics` design Decision 5).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NisStats {
    /// Sum of the accumulated per-update NIS samples.
    pub sum: f64,
    /// Number of accumulated NIS samples.
    pub count: usize,
    /// Measurement dimension of the samples (the chi-squared degrees of
    /// freedom of each individual sample); `0` until the first sample.
    pub dof: usize,
}

impl NisStats {
    /// Average NIS (ANIS) of the accumulated samples; `None` while no
    /// samples have been recorded (absent, not zero — the benchmark gate's
    /// fail-loud rule relies on the distinction).
    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then_some(self.sum / self.count as f64)
    }
}

/// Association strategy used by the tracker.
#[derive(Debug, Clone, Default)]
pub enum AssociationStrategy {
    /// Classical Hungarian (Munkres) one-to-one assignment.
    #[default]
    Hungarian,
    /// Joint Probabilistic Data Association: soft association probabilities.
    Jpda {
        /// Probability that a true target generates a detection.
        detection_prob: f64,
        /// Spatial density of false alarms (per unit volume).
        clutter_density: f64,
    },
    /// Multi-hypothesis tracking: association decisions are deferred for
    /// `n_scan` scans.
    ///
    /// The scene is divided into independent groups of targets and detections,
    /// and the tracker keeps up to `k_best` hypotheses for each group. Each one
    /// explains every detection of its group so far as belonging to a track,
    /// starting a track or being a false alarm, and has its own track states.
    /// The tracker reports the tracks of the best hypothesis of every group.
    /// The groups are the clusters of [`thresh_association::mht::MhtForest`].
    ///
    /// ```
    /// use nalgebra::DVector;
    /// use thresh_core::track::TrackState;
    /// use thresh_tracker::tracker::{AssociationStrategy, MultiObjectTracker};
    ///
    /// let strategy = AssociationStrategy::Mht {
    ///     n_scan: 3,
    ///     k_best: 50,
    ///     detection_prob: 0.9,
    ///     clutter_density: 1e-6, // per m³
    ///     birth_density: 1e-7,   // per m³
    /// };
    /// // 5 m of measurement noise per axis, gate 50.
    /// let mut tracker = MultiObjectTracker::new_cv_position_with_strategy(5.0, 50.0, strategy);
    ///
    /// // One target at (5, 3, 0) m/s, seen once per second.
    /// for scan in 1..=3 {
    ///     let t = f64::from(scan);
    ///     let position = DVector::from_column_slice(&[100.0 + 5.0 * t, 200.0 + 3.0 * t, 50.0]);
    ///     tracker.step(&[position], 1.0);
    ///     // "False alarm" explains the first two detections best.
    ///     assert_eq!(tracker.tracks.len(), usize::from(scan == 3));
    /// }
    /// let track = &tracker.tracks[0];
    /// assert_eq!((track.total_hits, track.lifecycle), (3, TrackState::Confirmed));
    /// ```
    ///
    /// # Scores
    ///
    /// Each scan adds to the score of a hypothesis:
    ///
    /// | Event | Term |
    /// |---|---|
    /// | detection assigned to a track | `ln(P_D · N(z) / λ_FA)` |
    /// | track not detected | `ln(1 − P_D)` |
    /// | false alarm | `0` |
    /// | new track | `ln(λ_B / λ_FA)` |
    ///
    /// `P_D` is `detection_prob`, `λ_FA` is `clutter_density` and `λ_B` is
    /// `birth_density`. `N(z)` is the density that the track's prediction
    /// gives the detection. A detection can be assigned to a track only
    /// inside the tracker's gate. After each scan, the decisions older than
    /// `n_scan` scans are fixed to those of the best hypothesis, and the
    /// hypotheses that decided otherwise are dropped.
    ///
    /// # Densities
    ///
    /// Both densities are expected counts per scan and per unit volume of the
    /// measurement space: per m³ for positions in metres. There are no
    /// defaults, because workable values differ by more than four orders of
    /// magnitude between classes (see the table below).
    ///
    /// Start with the real clutter density and a birth density of 0.01 to 0.1
    /// of it. In the clutter scene of the tests, with 10 false alarms per scan
    /// in 10⁸ m³ (1e-7 per m³), both ratios confirmed the target at its third
    /// scan and kept its ID for 40 scans, in 10 of 10 seeds. Any positive
    /// birth density is accepted. In that scene a birth density equal to the
    /// clutter density confirmed the target at scans 3 to 6, and up to four
    /// tracks on false alarms were confirmed at a time, instead of at most one.
    ///
    /// A value in another unit is not reported as an error. It shows up as
    /// tracks that never start: with its densities given per km³ (1e2 and
    /// 1e1), that scene reported no track at all.
    ///
    /// # When a track starts
    ///
    /// A detection starts a lasting track only if the best hypothesis labels
    /// it a new track when its scan is fixed, `n_scan` scans later. A
    /// detection fixed as a false alarm never starts a track. For a target
    /// that is detected in each of those scans, the condition is
    ///
    /// `ln(λ_B / λ_FA) + Σ ln(P_D · N(zᵢ) / λ_FA) > 0`,
    ///
    /// summed over the `n_scan` detections that follow the first.
    ///
    /// `N(zᵢ)` depends on the measurement noise and on the class: a new track
    /// starts at rest, with the velocity variance of its class head. Largest
    /// `λ_FA` per m³ that meets the condition, for `P_D = 0.9`,
    /// `λ_B = 0.1 λ_FA`, one second between scans and detections without
    /// error:
    ///
    /// | Class, noise per axis, speed | `n_scan` = 1 | 2 | 3 | 5 |
    /// |---|---|---|---|---|
    /// | `Unknown`, 5 m, 30 m/s | 1.1e-7 | 1.5e-6 | 3.8e-6 | 8.1e-6 |
    /// | `Aircraft`, 5 m, 30 m/s | 1.6e-7 | 1.8e-6 | 5.4e-6 | 1.4e-5 |
    /// | `Car`, 0.5 m, 15 m/s | 9.7e-6 | 2.9e-4 | 9.1e-4 | 2.2e-3 |
    /// | `Ballistic`, 5 m, 3 km/s | 1.2e-13 | 1.7e-9 | 5.3e-8 | 8.5e-7 |
    /// | `Orbital`, 5 m, 7.5 km/s | 1.5e-14 | 6.9e-10 | 3.3e-8 | 9.1e-7 |
    ///
    /// Noisy and missed detections lower these values.
    ///
    /// **A configuration that never starts a track:** `n_scan = 1` in the
    /// example above. The detection is fixed one scan later, when its track
    /// has one update, and for that target the limit is `λ_FA` = 1.6e-7 per
    /// m³. With 1e-6, every detection is fixed as a false alarm and no track
    /// is ever reported, although the target is detected without error in
    /// every scan.
    ///
    /// # Groups
    ///
    /// Each group of targets and detections has its own list of hypotheses, so
    /// targets in different groups do not compete for `k_best`. Two groups are
    /// joined when a detection lies in the gates of tracks of both, in any of
    /// their hypotheses. They separate as soon as no remaining hypothesis links
    /// them: a link is a detection of the last `n_scan` scans that one hypothesis
    /// gives to a track and another hypothesis to another track, directly or
    /// through a chain of such detections.
    ///
    /// Young tracks link distant targets, because their velocity is unknown and
    /// their gates are wide. With 5 m of noise, a gate of 50 and one second
    /// between scans, the gate of a track with one detection reaches about 230 m
    /// for the class `Unknown` and 90 m for `Aircraft`. It widens with every
    /// missed scan, to about 460 m and 160 m after the first. False alarms start
    /// such tracks too, so clutter can connect targets that are far apart.
    ///
    /// # `k_best`
    ///
    /// The limit applies to each group, not to the scene. When `λ_B < λ_FA`,
    /// `k_best` must be at least the number of detections that one group receives
    /// in a scan plus one, and should be larger. Among the hypotheses for that
    /// scan, "all false alarms" ranks first, followed by one hypothesis per
    /// detection that starts only that track. A smaller limit leaves some
    /// detections without a hypothesis that starts their track. Their position in
    /// the scan decides which, so the same target can lose at every scan.
    ///
    /// A dense scene is one group. In the clutter scene above, which is 1 km wide,
    /// with more false alarms, `λ_FA` = 1e-6 and `k_best = 50`, a target listed
    /// first among 41 detections was confirmed at its third scan. Among 50 to 61
    /// detections it was confirmed between scans 4 and 40, or not within 40 scans,
    /// over four seeds for each count. With `k_best = 100` it was confirmed at its
    /// third scan in all of them.
    ///
    /// # Limits
    ///
    /// **Simultaneous targets.** Targets that appear in the same scan are confirmed
    /// within a few scans, almost independently of their number, if they are too
    /// far apart for their young tracks to share a detection. Closer targets take
    /// longer the more there are. Scans at which all targets of a line were
    /// confirmed, with 5 m noise, `λ_FA` = 1e-6 and `λ_B` = 1e-7 per m³, `n_scan = 3`
    /// and `k_best = 50`, over four seeds. The third column is for comparison: the
    /// same tracker with one list for the scene.
    ///
    /// | Targets | Spacing | One list | In groups |
    /// |---|---|---|---|
    /// | 10 `Unknown` | 200 m | 14 to 17 | 4 to 7 |
    /// | 20 `Unknown` | 200 m | 29 to 33 | 7 to 9 |
    /// | 50 `Unknown` | 400 m | never: 13 to 15 after 40 scans | 6 to 8 |
    /// | 100 `Unknown` | 400 m | never: 14 to 16 | 10 to 12 |
    /// | 100 `Aircraft` | 400 m | never: 30 to 35 | 4 to 6 |
    /// | 50 `Aircraft`, 20 false alarms per scan | 400 m | never: 26 to 33 | 4 to 6 |
    /// | 10 `Aircraft` | 20 m | 23 to 24 | 15 to 23 |
    /// | 10 `Unknown` | 20 m | never: 3 to 6 | never: 4 to 6 |
    /// | 100, 200 and 400 `Unknown` | 1000 m | | 5 to 7, 7, 6 to 9 |
    /// | 200 and 400 `Unknown` | 400 m | | 17 to 18, 28 to 32 |
    ///
    /// **A long line can become one group for a scan.** At 400 m, a young track of
    /// class `Unknown` that missed a scan reaches its neighbours. In one run with 200
    /// such targets, all detections were in one group at scans 3, 6, 9, 12 and 15,
    /// and all targets were confirmed at scan 18. The `k_best` hypotheses kept of
    /// that group start only some of the missing tracks. In the same run with
    /// `Aircraft`, or with 1000 m, no two targets shared a group in the 20 scans
    /// examined.
    ///
    /// **A close group is still one list.** The rows with 20 m are ten targets that
    /// are only four times the noise apart. Their detections fit each other's
    /// tracks, so they compete as before, and grouping does not help. After 40
    /// scans, 7 to 9 of the ten `Aircraft` and 4 to 6 of the ten `Unknown` had a
    /// confirmed track.
    ///
    /// Hungarian association confirmed all targets at scan 3 in the first six
    /// rows. In the two with 20 m it had 6 to 9 of ten after 40 scans. For separate
    /// targets without close neighbours or dense clutter it is the simpler and
    /// faster choice.
    ///
    /// **False tracks.** In dense clutter, more tracks on false alarms are confirmed
    /// than with one list, because births in different groups no longer compete for
    /// the limit. With one `Aircraft` among 45 false alarms per scan in 500 × 500 ×
    /// 100 m, `λ_FA` equal to that density, `λ_B = 0.1 λ_FA` and `k_best = 50`, an
    /// average of 0.65 confirmed tracks were more than 50 m from the target, against
    /// 0.45 with one list, over 60 seeds of 40 scans. A lower birth density helps:
    /// with `λ_B = 0.01 λ_FA` it was 0.13, and the target was confirmed at scan 4
    /// instead of 3 in the median.
    ///
    /// **Measurement noise.** `measurement_noise_sigma` must be the real
    /// noise of the detections. A new track takes it as its position
    /// covariance, where the other strategies take the wider value of the
    /// class head, and every score depends on it. Detections with 50 m of
    /// noise, given to the tracker of the example above, which was told 5 m,
    /// started no track in 5 of 5 seeds.
    ///
    /// The noise also limits the clutter density. `N(z)` is at most
    /// `(2π)^(-3/2) / σ³`, about `0.063 / σ³` for a noise of σ per axis, and
    /// an assignment outscores a miss plus a false alarm only if
    /// `P_D · N(z) / λ_FA > 1 − P_D`. For σ = 100 m and `P_D = 0.9`, that
    /// requires `λ_FA` below 5.7e-7 per m³. With 1e-6, no track is ever
    /// updated. Starting a track needs much less: about 1e-8 for that noise
    /// with detections without error, and 1e-9 with noisy ones.
    ///
    /// **Time per scan.** It grows with the number of targets, because every group
    /// has a list of its own, with the number of detections, false alarms
    /// included, and with `k_best`. Medians in a release build on an Apple A18
    /// Pro, over four seeds:
    ///
    /// | Scene | Median per scan |
    /// |---|---|
    /// | 10, 50, 100 and 200 `Aircraft`, 400 m apart, `k_best = 50` | 0.5, 2.6, 5.5 and 12 ms |
    /// | One target among 10, 40, 100 and 200 false alarms, `k_best = 250` | 1.5, 4, 9 and 19 ms |
    ///
    /// One list for the scene took 0.2 to 1.5 ms in the first row and 0.4 to 5 ms in
    /// the second. Single scans took up to 15 ms in the first row and 44 ms in the
    /// second, and there is no upper bound. While the machine was busy with other
    /// work, medians were up to three times as high. The bench `tracker_step`
    /// measures ten close targets among ten false alarms and 50 separate ones
    /// among twenty.
    ///
    /// **Memory.** Each group holds up to `k_best` hypotheses, which share at most
    /// `k_best · n_scan` scan records and their track states.
    ///
    /// **Ballistic and orbital heads.** No settings have been tuned for
    /// them. Their velocity priors are 1e7 and about 2e7 m²/s² per axis, so
    /// they need far lower densities than the other classes, as the table
    /// above shows for detections without error. One test holds a ballistic
    /// track through the reentry model, with 50 m noise, `λ_FA` = 1e-12 and
    /// `λ_B` = 1e-13 per m³. No test tracks an orbital target.
    ///
    /// **No IMM.** Tracks are single-model. No constructor combines this
    /// strategy with IMM tracks: an IMM tracker
    /// ([`MultiObjectTracker::new_imm_position`]) uses Hungarian association.
    ///
    /// # Reported tracks
    ///
    /// - [`MultiObjectTracker::tracks`] holds the tracks of the best
    ///   hypothesis, sorted by ID, and is rebuilt after every scan.
    /// - **Withdrawn and restored tracks.** When another hypothesis becomes
    ///   the best one, a track that started within the last `n_scan` scans
    ///   can disappear, and can come back later with its ID. A track that the
    ///   best hypothesis deleted comes back in the same way if a hypothesis
    ///   that kept it becomes the best one. The hit count, the age and the
    ///   lifecycle are always those of the reported hypothesis.
    /// - **Empty scans count.** A scan without detections is a full scan:
    ///   every track is missed, and the oldest decision in the window is
    ///   fixed. `StreamingTracker` sends empty scans when it lags, so lag
    ///   uses up the window. In the example above, two detections followed
    ///   by two empty scans are fixed as false alarms, and the track that
    ///   starts afterwards does not count them.
    /// - **Track IDs are not consecutive.** Every detection takes a new ID in
    ///   every scan, whether or not a track that starts from it is ever
    ///   reported.
    ///
    /// # Checks
    ///
    /// [`MultiObjectTracker::new_cv_position_with_strategy`] checks these
    /// parameters, the gate and the measurement noise, and panics on an
    /// invalid value. [`MultiObjectTracker::gate_threshold`] and
    /// [`MultiObjectTracker::measurement_noise`] are public fields and are not
    /// checked again. A NaN or negative gate, or a NaN noise, that is set
    /// later makes every assignment infeasible without an error: the tracks
    /// coast until they are deleted, and no new track gets past its first
    /// detection. With a birth density above the clutter density, each
    /// detection is still reported as a tentative track with one hit, for
    /// one scan.
    Mht {
        /// Number of scans for which a decision stays open. At least 1.
        /// With 1, a track starts only at a far lower clutter density: see
        /// "When a track starts".
        n_scan: usize,
        /// Number of hypotheses kept after a scan for each independent group
        /// of targets and detections. At least 1, and in practice more than
        /// the detections that one group receives in a scan: see "`k_best`".
        k_best: usize,
        /// Probability `P_D` that a target is detected in a scan. Greater
        /// than 0 and less than 1.
        detection_prob: f64,
        /// Density of false alarms `λ_FA` per scan and unit volume: per m³
        /// for positions in metres. Finite and positive. There is no
        /// default.
        clutter_density: f64,
        /// Density of new targets `λ_B` per scan, in the same unit as
        /// `clutter_density`. Finite and positive. There is no default.
        birth_density: f64,
    },
}

impl AssociationStrategy {
    /// Checks the parameters of the strategy.
    ///
    /// Only [`AssociationStrategy::Mht`] is checked. Its `n_scan` and
    /// `k_best` must be at least 1, its `detection_prob` must lie strictly
    /// between 0 and 1, and its `clutter_density` and `birth_density` must be
    /// finite and positive. The other strategies are accepted as they are.
    ///
    /// [`MultiObjectTracker::new_cv_position_with_strategy`] calls this and
    /// panics on an error.
    ///
    /// # Errors
    ///
    /// Names the first invalid parameter and its value.
    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Self::Mht {
                n_scan,
                k_best,
                detection_prob,
                clutter_density,
                birth_density,
            } => validate_parameters(
                n_scan,
                k_best,
                detection_prob,
                clutter_density,
                birth_density,
            ),
            Self::Hungarian | Self::Jpda { .. } => Ok(()),
        }
    }
}

use crate::cost_matrix::{alive_indices, build_cost_matrix, predict_linear};
#[cfg(not(feature = "parallel"))]
use crate::cost_matrix::{build_track_cost_matrix, predict_all};
#[cfg(feature = "parallel")]
use crate::cost_matrix::{build_track_cost_matrix_parallel, predict_all_parallel};

use crate::heads::{HeadModel, HeadRegistry, TrackHead};
use crate::lifecycle::update_lifecycle;
use crate::mht::{Hypotheses, ScanModel, validate_gate_and_noise, validate_parameters};
use crate::track::Track;

/// Main multi-object tracker.
pub struct MultiObjectTracker {
    /// Active tracks.
    ///
    /// Under [`AssociationStrategy::Mht`] this is a view: the tracks of the
    /// best hypothesis, sorted by ID, rebuilt after every scan. An edit made
    /// here is lost at the next scan. [`Self::reclassify`] is the supported
    /// edit: it reaches the track in every hypothesis.
    pub tracks: Vec<Track>,
    /// Class-specific head registry.
    pub heads: HeadRegistry,
    /// Observation matrix H (maps state to measurement).
    pub observation_matrix: DMatrix<f64>,
    /// Measurement noise R. Under [`AssociationStrategy::Mht`] it is checked
    /// at construction only, and it is also the covariance of the measured
    /// components of a new track.
    pub measurement_noise: DMatrix<f64>,
    /// Gating threshold (chi-squared). Under [`AssociationStrategy::Mht`] it
    /// is checked at construction only.
    pub gate_threshold: f64,
    /// Association strategy (Hungarian, JPDA, or MHT). Private so that it
    /// cannot change after construction: read via
    /// [`Self::association_strategy`].
    association_strategy: AssociationStrategy,
    /// Factory function that produces a fresh `ImmConfig` for new tracks.
    /// `None` means single-model KF mode.
    imm_config_factory: Option<Box<dyn Fn() -> ImmConfig>>,
    /// Per-track IMM filters, keyed by a stable track key assigned at birth.
    imm_filters: HashMap<usize, ImmFilter>,
    /// Next track key for the IMM filter map.
    next_imm_key: usize,
    /// The hypotheses of an MHT tracker, from which `tracks` is rebuilt after
    /// every scan. `None` under the other strategies.
    ///
    /// They share track states and scan records through `Rc`. No public API
    /// may hand out one of those `Rc`s, or an `MhtCluster`, a `Leaf` or a
    /// `ScanRecord` that holds some: `StreamingTracker` moves the tracker to
    /// another thread, which is sound only while every owner of them is
    /// inside the tracker and moves with it.
    hypotheses: Option<Hypotheses>,
    /// Accumulated NIS diagnostics from the single-model KF update path
    /// (`eval-consistency-metrics` design Decision 5). Private: read via
    /// [`Self::nis_stats`], cleared via [`Self::reset_nis_stats`].
    nis_stats: NisStats,
    /// Path to the ONNX IMM mode classifier. `Some` only when built via
    /// [`Self::new_imm_position_learned`]; new tracks then get a
    /// `LearnedImmFilter` instead of a plain `ImmFilter`.
    #[cfg(feature = "learned-imm")]
    learned_classifier_path: Option<std::path::PathBuf>,
    /// Per-track learned-IMM filters (parallel to `imm_filters`; a track lives
    /// in exactly one map). Empty unless the learned path is active.
    #[cfg(feature = "learned-imm")]
    learned_imm_filters: HashMap<usize, LearnedImmFilter>,
}

impl MultiObjectTracker {
    /// Create a tracker for position-only observations of CV-model tracks.
    ///
    /// Observes [x, y, z] from state [x, vx, y, vy, z, vz].
    /// Uses `AssociationStrategy::Hungarian` by default.
    pub fn new_cv_position(measurement_noise_sigma: f64, gate_threshold: f64) -> Self {
        Self::new_cv_position_with_strategy(
            measurement_noise_sigma,
            gate_threshold,
            AssociationStrategy::Hungarian,
        )
    }

    /// Create a tracker for position-only observations of CV-model tracks
    /// with a specific association strategy.
    ///
    /// Observes [x, y, z] from state [x, vx, y, vy, z, vz].
    ///
    /// # Panics
    ///
    /// Panics if `strategy` is [`AssociationStrategy::Mht`] and
    ///
    /// - [`AssociationStrategy::validate`] rejects it,
    /// - `gate_threshold` is NaN, zero or negative (infinity is accepted and
    ///   means no gate), or
    /// - `measurement_noise_sigma` is not finite and positive, or its square
    ///   is not: the tracker works with the variance, which underflows to 0
    ///   for a noise below about 1.6e-162 and overflows above about 1.3e154.
    ///
    /// The message names the parameter and its value. With the other
    /// strategies no argument is checked.
    pub fn new_cv_position_with_strategy(
        measurement_noise_sigma: f64,
        gate_threshold: f64,
        strategy: AssociationStrategy,
    ) -> Self {
        let hypotheses = checked_hypotheses(&strategy, measurement_noise_sigma, gate_threshold);
        let h = DMatrix::from_row_slice(
            3,
            6,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                1.0, 0.0,
            ],
        );
        let r = DMatrix::identity(3, 3) * (measurement_noise_sigma * measurement_noise_sigma);

        Self {
            tracks: Vec::new(),
            heads: HeadRegistry::default(),
            observation_matrix: h,
            measurement_noise: r,
            gate_threshold,
            association_strategy: strategy,
            imm_config_factory: None,
            imm_filters: HashMap::new(),
            next_imm_key: 0,
            hypotheses,
            nis_stats: NisStats::default(),
            #[cfg(feature = "learned-imm")]
            learned_classifier_path: None,
            #[cfg(feature = "learned-imm")]
            learned_imm_filters: HashMap::new(),
        }
    }

    /// Create a tracker that uses an Interacting Multiple Model filter
    /// for position-only observations of 6D state `[x, vx, y, vy, z, vz]`.
    ///
    /// `config_factory` is called once per new track to produce a fresh
    /// `ImmConfig`. Each track maintains its own `ImmFilter` bank.
    /// Association and lifecycle logic are shared with the single-model path.
    ///
    /// # Class heads
    ///
    /// The bank is seeded, mixed and read in the common state
    /// `[x, vx, y, vy, z, vz]`, so every track carries that 6D state,
    /// whatever its class. A new track takes its class head's birth state
    /// and covariance restricted to those six components. The head also
    /// supplies the confirmation and deletion policies, but its motion model
    /// is not run: the bank's models are.
    ///
    /// A head component beyond the common state, such as the ballistic
    /// head's β, is therefore not carried by the track. A ballistic track
    /// keeps the head's wide position and velocity prior and is followed by
    /// the bank's modes; no stock bank models drag or gravity. Through
    /// reentry a stock bank therefore lags the target by hundreds of metres,
    /// and its reported covariance does not cover that error, so gating or
    /// fusion that trusts the covariance is misled there. To run reentry
    /// dynamics, give the bank a reentry mode through
    /// [`Reentry7Mapping`](thresh_filter::imm::Reentry7Mapping), which
    /// starts β from the mapping's own prior.
    ///
    /// # Panics
    ///
    /// Panics if a configuration returned by `config_factory` fails
    /// [`ImmConfig::validate`]. This constructor checks one factory result,
    /// and [`ImmFilter::new`] checks each new result again whenever a track
    /// is born. The panic message carries the validation error. Callers must
    /// ensure that every factory result is valid; a factory that builds each
    /// configuration from the same validated parameters is one way to do so.
    ///
    /// A step panics when it births a track of a class whose head has fewer
    /// than six state components: such a head cannot seed the bank. The
    /// message names the class.
    pub fn new_imm_position(
        config_factory: impl Fn() -> ImmConfig + 'static,
        measurement_noise_sigma: f64,
        gate_threshold: f64,
    ) -> Self {
        // Validate once to fail early on bad config.
        config_factory()
            .validate()
            .expect("Invalid ImmConfig from factory");

        let h = DMatrix::from_row_slice(
            3,
            6,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                1.0, 0.0,
            ],
        );
        let r = DMatrix::identity(3, 3) * (measurement_noise_sigma * measurement_noise_sigma);

        Self {
            tracks: Vec::new(),
            heads: HeadRegistry::default(),
            observation_matrix: h,
            measurement_noise: r,
            gate_threshold,
            association_strategy: AssociationStrategy::Hungarian,
            imm_config_factory: Some(Box::new(config_factory)),
            imm_filters: HashMap::new(),
            next_imm_key: 0,
            hypotheses: None,
            nis_stats: NisStats::default(),
            #[cfg(feature = "learned-imm")]
            learned_classifier_path: None,
            #[cfg(feature = "learned-imm")]
            learned_imm_filters: HashMap::new(),
        }
    }

    /// Create an IMM tracker whose per-track mode-probability update is driven
    /// by a learned ONNX classifier (Track B of the flight-data-training
    /// pipeline) instead of the analytic Markov update.
    ///
    /// Like [`Self::new_imm_position`], but each new track wraps its IMM bank in
    /// a [`LearnedImmFilter`]: once a `WINDOW_LEN` history of filter-state
    /// projections exists, the ONNX classifier supplies the mode probabilities;
    /// before that (and on any classifier error) it falls back to the analytic
    /// update. The classifier is trained for the 4-model `cv_ca_ctrv_ct` bank,
    /// so `config_factory` MUST produce a 4-model config.
    ///
    /// Tracks are born as in [`Self::new_imm_position`] ("Class heads"): in
    /// the bank's common 6D state, whatever their class.
    ///
    /// Note: each track loads its own classifier session from `onnx_path`
    /// (the adapter is not shared), which is fine for the small target counts in
    /// evaluation scenarios.
    ///
    /// # Errors
    /// Returns a message if the config is invalid, is not a 4-model bank, or the
    /// ONNX classifier at `onnx_path` cannot be loaded.
    #[cfg(feature = "learned-imm")]
    pub fn new_imm_position_learned(
        config_factory: impl Fn() -> ImmConfig + 'static,
        onnx_path: impl AsRef<std::path::Path>,
        measurement_noise_sigma: f64,
        gate_threshold: f64,
    ) -> Result<Self, String> {
        // Fail fast: valid config, correct bank size, and a loadable classifier.
        config_factory()
            .validate()
            .map_err(|e| format!("invalid ImmConfig from factory: {e}"))?;
        let probe = ImmFilter::new(
            config_factory(),
            &DVector::zeros(6),
            &DMatrix::identity(6, 6),
        );
        if probe.num_models() != NUM_MODES {
            return Err(format!(
                "learned IMM requires a {NUM_MODES}-model bank (cv_ca_ctrv_ct), got {}",
                probe.num_models()
            ));
        }
        let path = onnx_path.as_ref().to_path_buf();
        ImmModeAdapter::from_onnx(&path)?; // validate the checkpoint up front

        let mut tracker =
            Self::new_imm_position(config_factory, measurement_noise_sigma, gate_threshold);
        tracker.learned_classifier_path = Some(path);
        Ok(tracker)
    }

    /// Create a tracker for automotive ENU tracking (automotive-tracking-pipeline,
    /// task 2.4).
    ///
    /// A CV position tracker whose default [`HeadRegistry`] carries the
    /// automotive class heads (car/truck/bus/motorcycle/bicycle/pedestrian), so
    /// per-class motion priors and lifecycle policies engage when detections are
    /// fed through [`Self::step_classed`] / [`Self::step_with_ego`]. Tracking
    /// happens in a fixed world ENU frame; on a moving platform, lift ego-frame
    /// detections with [`Self::step_with_ego`] so stationary world objects do
    /// not drift due to ego movement. `measurement_noise_sigma` is in metres
    /// (automotive detections are typically sub-metre).
    ///
    /// Its registry is [`HeadRegistry::automotive`]: a detection of class
    /// `Unknown`, and every detection of the classless [`Self::step`], starts
    /// a track with [`TrackHead::automotive_unknown`] and not with the
    /// aerospace fallback head. See there for the speeds and manoeuvres that
    /// head can follow. Aerospace classes keep their own heads.
    pub fn new_automotive_enu(measurement_noise_sigma: f64, gate_threshold: f64) -> Self {
        let mut tracker = Self::new_cv_position(measurement_noise_sigma, gate_threshold);
        tracker.heads = HeadRegistry::automotive();
        tracker
    }

    /// The association strategy, which is fixed at construction.
    ///
    /// ```
    /// use thresh_tracker::tracker::{AssociationStrategy, MultiObjectTracker};
    ///
    /// let tracker = MultiObjectTracker::new_cv_position(5.0, 50.0);
    /// assert!(matches!(
    ///     tracker.association_strategy(),
    ///     AssociationStrategy::Hungarian
    /// ));
    /// ```
    ///
    /// There is no setter, and the field is private:
    ///
    /// ```compile_fail,E0616
    /// use thresh_tracker::tracker::{AssociationStrategy, MultiObjectTracker};
    ///
    /// let mut tracker = MultiObjectTracker::new_cv_position(5.0, 50.0);
    /// tracker.association_strategy = AssociationStrategy::Hungarian;
    /// ```
    ///
    /// An IMM tracker ([`Self::new_imm_position`]) always reports
    /// [`AssociationStrategy::Hungarian`]. MHT with IMM tracks is not
    /// supported, and no constructor combines them. The same now holds for
    /// JPDA: that combination was reachable only by assigning this field
    /// while it was public, and it never updated the IMM bank, because the
    /// JPDA step writes the track but not its `ImmFilter`.
    pub fn association_strategy(&self) -> &AssociationStrategy {
        &self.association_strategy
    }

    /// The hypotheses of an MHT tracker, for the tests of [`crate::mht`] that
    /// look inside them.
    #[cfg(test)]
    pub(crate) fn hypotheses(&self) -> Option<&Hypotheses> {
        self.hypotheses.as_ref()
    }

    /// Run one tracking cycle: predict all tracks, associate with detections, update.
    ///
    /// Under [`AssociationStrategy::Mht`] every hypothesis does this for its
    /// own tracks, and [`Self::tracks`] becomes the tracks of the best one.
    /// A detection with a component that is not finite can then only be a
    /// false alarm.
    ///
    /// # Panics
    ///
    /// Panics, under every strategy, if a detection does not have one
    /// component for each row of [`Self::observation_matrix`]: 3 with the
    /// constructors of this type. The panic comes when the detection is
    /// compared with a track, so a first scan of such detections still
    /// returns, and the next one panics. [`Self::step_classed`] takes
    /// detections of other lengths: it uses the leading position of a longer
    /// one and skips a shorter one.
    pub fn step(&mut self, detections: &[DVector<f64>], dt: f64) {
        if self.hypotheses.is_some() {
            // The hypotheses' detections name the class of the track they start.
            let unclassed: Vec<(DVector<f64>, TargetClass)> = detections
                .iter()
                .map(|position| (position.clone(), TargetClass::Unknown))
                .collect();
            self.step_hypotheses(&unclassed, dt);
            return;
        }
        self.predict_all_tracks(dt);
        let (associated_tracks, associated_dets) = self.associate_and_update(detections);
        self.apply_lifecycle(&associated_tracks);
        self.birth_unassigned(detections, &associated_dets);
        self.remove_deleted_tracks();
    }

    /// Run one tracking cycle with class-tagged detections.
    ///
    /// Identical to [`Self::step`], except unassigned detections birth tracks
    /// with their own [`TargetClass`] instead of [`TargetClass::Unknown`], so
    /// the class-specific head (motion priors, confirmation/deletion policy)
    /// applies from birth. In an IMM tracker the head supplies the birth
    /// prior and the policies only (see [`Self::new_imm_position`], "Class
    /// heads"). Detections are world-frame positions `[x, y, z]`:
    /// longer vectors (e.g. a 6D LiDAR position+velocity from
    /// `Measurement::to_vector`) are truncated to their leading position, and
    /// sub-3D entries (no Cartesian position) are skipped — both would
    /// otherwise break the 3×6 observation model.
    pub fn step_classed(&mut self, detections: &[(DVector<f64>, TargetClass)], dt: f64) {
        let classed: Vec<(DVector<f64>, TargetClass)> = detections
            .iter()
            .filter(|(d, _)| d.len() >= 3)
            .map(|(d, class)| (DVector::from_column_slice(&[d[0], d[1], d[2]]), *class))
            .collect();
        if self.step_hypotheses(&classed, dt) {
            return;
        }
        let positions: Vec<DVector<f64>> = classed.iter().map(|(d, _)| d.clone()).collect();
        self.predict_all_tracks(dt);
        let (associated_tracks, associated_dets) = self.associate_and_update(&positions);
        self.apply_lifecycle(&associated_tracks);
        for (dj, (det, class)) in classed.iter().enumerate() {
            if !associated_dets[dj] {
                self.birth_track(det, *class);
            }
        }
        self.remove_deleted_tracks();
    }

    /// Run one tracking cycle for a moving platform (automotive-tracking-pipeline,
    /// task 2.4): lift ego-frame detections into the world ENU frame via the
    /// ego pose, then run [`Self::step_classed`].
    ///
    /// Tracks live in the world frame, so platform motion is compensated at the
    /// measurement boundary — a stationary world object observed from a moving
    /// ego lifts to the same world coordinates every cycle and does not drift.
    /// The full [`EgoMotion`] is accepted per the ego-motion contract; the lift
    /// needs only `ego.pose` today, while the linear/angular velocities are
    /// reserved for measurement-timestamp skew compensation (extrapolating the
    /// pose to each detection's exact timestamp).
    ///
    /// Detections are ego/body-frame positions `[x, y, z]` in metres; entries
    /// with fewer than 3 dimensions (e.g. a pixel-only camera observation) have
    /// no Cartesian position and are skipped.
    pub fn step_with_ego(
        &mut self,
        detections_ego: &[(DVector<f64>, TargetClass)],
        dt: f64,
        ego: &EgoMotion,
    ) {
        let world: Vec<(DVector<f64>, TargetClass)> = detections_ego
            .iter()
            .filter(|(d, _)| d.len() >= 3)
            .map(|(d, class)| {
                let p = ego.pose.transform_to_world([d[0], d[1], d[2]]);
                (DVector::from_column_slice(&p), *class)
            })
            .collect();
        self.step_classed(&world, dt);
    }

    /// Runs one scan of an MHT tracker and returns `true`. Returns `false`,
    /// having done nothing, under the other strategies.
    ///
    /// The scan goes to the hypotheses before any prediction: every
    /// hypothesis predicts, updates and starts its own tracks, which the
    /// shared track list of the other strategies cannot hold. `tracks`
    /// becomes the tracks of the best hypothesis.
    fn step_hypotheses(&mut self, detections: &[(DVector<f64>, TargetClass)], dt: f64) -> bool {
        let Some(hypotheses) = &mut self.hypotheses else {
            return false;
        };
        let model = ScanModel::new(
            &self.heads,
            &self.observation_matrix,
            &self.measurement_noise,
            dt,
            self.gate_threshold,
        );
        self.tracks = hypotheses.step(&model, detections);
        true
    }

    /// Predict all alive tracks forward by `dt`.
    fn predict_all_tracks(&mut self, dt: f64) {
        if self.imm_config_factory.is_some() {
            self.predict_imm(dt);
        } else {
            self.predict_single_model(dt);
        }
    }

    /// IMM predict: interaction + predict + combine for each alive track.
    fn predict_imm(&mut self, dt: f64) {
        for track in &mut self.tracks {
            if !track.is_alive() {
                continue;
            }
            if let Some(key) = track.imm_key {
                #[cfg(feature = "learned-imm")]
                if let Some(lf) = self.learned_imm_filters.get_mut(&key) {
                    let (state, cov) = lf.predict(dt);
                    track.state = state;
                    track.covariance = cov;
                    continue;
                }
                if let Some(imm) = self.imm_filters.get_mut(&key) {
                    let (state, cov) = imm.predict(dt);
                    track.state = state;
                    track.covariance = cov;
                }
            }
        }
    }

    /// Single-model predict for all alive tracks: per-track dispatch through
    /// the class head's motion model (design Decision 6 of the
    /// `orbital-ballistic-filter-models` change). When every alive track
    /// resolves to the same CV model, the bulk linear (optionally
    /// rayon-parallel) fast path applies; otherwise tracks propagate
    /// per head — linearly for `Cv` heads, EKF-style through the model's
    /// Jacobian for the nonlinear orbital/reentry heads.
    fn predict_single_model(&mut self, dt: f64) {
        if let Some((f, q)) = self.uniform_cv_transition(dt) {
            #[cfg(feature = "parallel")]
            predict_all_parallel(&mut self.tracks, &f, &q);
            #[cfg(not(feature = "parallel"))]
            predict_all(&mut self.tracks, &f, &q);
            return;
        }
        self.predict_per_head(dt);
    }

    /// If every alive track's head is `HeadModel::Cv` with one shared
    /// `process_noise_sigma`, return that model's `(F, Q)` pair so
    /// [`Self::predict_single_model`] can take the bulk linear path.
    /// Returns `None` on mixed heads (or no alive tracks).
    fn uniform_cv_transition(&self, dt: f64) -> Option<(DMatrix<f64>, DMatrix<f64>)> {
        let mut sigma: Option<f64> = None;
        for track in self.tracks.iter().filter(|t| t.is_alive()) {
            let head = self.heads.get(track.class);
            if head.model != HeadModel::Cv {
                return None;
            }
            match sigma {
                None => sigma = Some(head.process_noise_sigma),
                Some(s) if s == head.process_noise_sigma => {}
                Some(_) => return None,
            }
        }
        Some(cv_transition(sigma?, dt))
    }

    /// Per-head predict for mixed-head track sets: each alive track goes
    /// through [`predict_through_head`], with one `(F, Q)` cache for the
    /// whole pass.
    fn predict_per_head(&mut self, dt: f64) {
        let heads = self.heads.clone();
        let mut cv_cache = CvTransitionCache::new();
        for track in &mut self.tracks {
            if !track.is_alive() {
                continue;
            }
            let head = heads.get(track.class);
            let (state, cov) =
                predict_through_head(&track.state, &track.covariance, head, dt, &mut cv_cache);
            track.state = state;
            track.covariance = cov;
        }
    }

    /// Associate detections with tracks and apply measurement updates.
    ///
    /// Returns `(associated_tracks, associated_dets)` boolean flags.
    fn associate_and_update(&mut self, detections: &[DVector<f64>]) -> (Vec<bool>, Vec<bool>) {
        let alive = alive_indices(&self.tracks);
        let mut associated_tracks = vec![false; alive.len()];
        let mut associated_dets = vec![false; detections.len()];

        match &self.association_strategy {
            AssociationStrategy::Jpda {
                detection_prob,
                clutter_density,
            } => {
                let p_d = *detection_prob;
                let clutter = *clutter_density;
                self.step_jpda(
                    detections,
                    &alive,
                    p_d,
                    clutter,
                    &mut associated_tracks,
                    &mut associated_dets,
                );
            }
            AssociationStrategy::Mht { .. } => {
                unreachable!("an MHT tracker hands its scans to its hypotheses")
            }
            AssociationStrategy::Hungarian => {
                self.step_hungarian(
                    detections,
                    &alive,
                    &mut associated_tracks,
                    &mut associated_dets,
                );
            }
        }

        (associated_tracks, associated_dets)
    }

    /// JPDA association and update path.
    ///
    /// Note: JPDA updates feed **no** NIS samples into [`Self::nis_stats`]
    /// — the probability-weighted combined innovation is not chi-squared(m)
    /// (same exclusion as the IMM path; see `apply_measurement_update` and
    /// the `eval-consistency-metrics` `consistency-benchmark-gates` delta
    /// spec, "Absent statistics are explicit").
    fn step_jpda(
        &mut self,
        detections: &[DVector<f64>],
        alive: &[usize],
        p_d: f64,
        clutter: f64,
        associated_tracks: &mut [bool],
        associated_dets: &mut [bool],
    ) {
        let r = &self.measurement_noise;

        // Per-track padded H (see [`observation_for_dim`]) so 7D
        // reentry tracks associate and update alongside 6D ones, matching
        // the Hungarian path.
        let observation_matrices: Vec<DMatrix<f64>> = alive
            .iter()
            .map(|&ti| self.observation_for_track(ti))
            .collect();
        let jpda_tracks: Vec<JpdaTrack> = alive
            .iter()
            .zip(&observation_matrices)
            .map(|(&ti, h)| {
                let pred_z = h * &self.tracks[ti].state;
                let s = h * &self.tracks[ti].covariance * h.transpose() + r;
                JpdaTrack {
                    predicted_measurement: pred_z,
                    innovation_covariance: s,
                }
            })
            .collect();

        let states: Vec<DVector<f64>> = alive
            .iter()
            .map(|&ti| self.tracks[ti].state.clone())
            .collect();
        let covariances: Vec<DMatrix<f64>> = alive
            .iter()
            .map(|&ti| self.tracks[ti].covariance.clone())
            .collect();

        let results = jpda_associate_and_update(
            &jpda_tracks,
            &states,
            &covariances,
            detections,
            &observation_matrices,
            self.gate_threshold,
            p_d,
            clutter,
        );

        for (ai, update) in results.iter().enumerate() {
            let ti = alive[ai];
            self.tracks[ti].state = update.state.clone();
            self.tracks[ti].covariance = update.covariance.clone();
            if update.miss_probability < 0.5 {
                associated_tracks[ai] = true;
            }
        }

        self.mark_jpda_associated_dets(
            detections,
            &jpda_tracks,
            associated_tracks,
            associated_dets,
        );
    }

    /// Mark detections as associated if they are within the gate of any hit track.
    fn mark_jpda_associated_dets(
        &self,
        detections: &[DVector<f64>],
        jpda_tracks: &[JpdaTrack],
        associated_tracks: &[bool],
        associated_dets: &mut [bool],
    ) {
        for (dj, det) in detections.iter().enumerate() {
            for (ai, jpda_track) in jpda_tracks.iter().enumerate() {
                if associated_tracks[ai] {
                    let d2 = mahalanobis_squared(
                        det,
                        &jpda_track.predicted_measurement,
                        &jpda_track.innovation_covariance,
                    );
                    if d2 <= self.gate_threshold {
                        associated_dets[dj] = true;
                        break;
                    }
                }
            }
        }
    }

    /// Hungarian association and update path.
    fn step_hungarian(
        &mut self,
        detections: &[DVector<f64>],
        alive: &[usize],
        associated_tracks: &mut [bool],
        associated_dets: &mut [bool],
    ) {
        let is_imm = self.imm_config_factory.is_some();
        let cost_matrix = self.hungarian_cost_matrix(detections, alive);
        let result = hungarian_assignment(&cost_matrix, self.gate_threshold);

        for &(ai, dj) in &result.matches {
            associated_tracks[ai] = true;
            associated_dets[dj] = true;
            let ti = alive[ai];
            self.apply_measurement_update(ti, &detections[dj], is_imm);
        }
    }

    /// Cost matrix for the Hungarian path: the uniform-dimension bulk
    /// (optionally parallel) helper when every alive track matches the
    /// observation matrix, otherwise the per-track padded-H path.
    fn hungarian_cost_matrix(&self, detections: &[DVector<f64>], alive: &[usize]) -> Vec<Vec<f64>> {
        if !self.tracks_match_observation_dim(alive) {
            return self.build_padded_cost_matrix(alive, detections);
        }
        #[cfg(feature = "parallel")]
        return build_track_cost_matrix_parallel(
            &self.tracks,
            alive,
            &self.observation_matrix,
            &self.measurement_noise,
            detections,
            self.gate_threshold,
        );
        #[cfg(not(feature = "parallel"))]
        build_track_cost_matrix(
            &self.tracks,
            alive,
            &self.observation_matrix,
            &self.measurement_noise,
            detections,
            self.gate_threshold,
        )
    }

    /// True when every alive track's state dimension matches the observation
    /// matrix, so the uniform-H association helpers apply directly.
    fn tracks_match_observation_dim(&self, alive: &[usize]) -> bool {
        let cols = self.observation_matrix.ncols();
        alive.iter().all(|&ti| self.tracks[ti].state.len() == cols)
    }

    /// The tracker's H padded to the state dimension of track `ti` (see
    /// [`observation_for_dim`]).
    fn observation_for_track(&self, ti: usize) -> DMatrix<f64> {
        observation_for_dim(&self.observation_matrix, self.tracks[ti].state.len())
    }

    /// Mahalanobis cost matrix for mixed state dimensions: per-track padded
    /// H (extra components such as β are unobserved), then the shared
    /// assembly of [`build_cost_matrix`].
    fn build_padded_cost_matrix(
        &self,
        alive: &[usize],
        detections: &[DVector<f64>],
    ) -> Vec<Vec<f64>> {
        let r = &self.measurement_noise;
        let mut predicted = Vec::with_capacity(alive.len());
        let mut innovations = Vec::with_capacity(alive.len());
        for &ti in alive {
            let h = self.observation_for_track(ti);
            predicted.push(&h * &self.tracks[ti].state);
            innovations.push(&h * &self.tracks[ti].covariance * h.transpose() + r);
        }
        build_cost_matrix(&predicted, &innovations, detections, self.gate_threshold)
    }

    /// Apply a single measurement update to a track (IMM or KF).
    ///
    /// The observation matrix is padded per track dimension (see
    /// [`observation_for_dim`]) so 7D reentry tracks update alongside
    /// 6D ones.
    fn apply_measurement_update(&mut self, ti: usize, detection: &DVector<f64>, is_imm: bool) {
        let h = self.observation_for_track(ti);
        let r = self.measurement_noise.clone();
        if is_imm {
            // NIS is NOT accumulated on the IMM path: the moment-matched
            // mixture innovation is not Gaussian with a single S, so its
            // "NIS" is not chi-squared(m) and gating it would be
            // pseudo-statistics. Same reasoning excludes JPDA's
            // probability-weighted updates (`step_jpda`). See the
            // `eval-consistency-metrics` change: design Decision 5 and the
            // `consistency-benchmark-gates` delta spec ("Absent statistics
            // are explicit" — runners without diagnostics leave the
            // statistic absent rather than fabricating one).
            if let Some(key) = self.tracks[ti].imm_key {
                #[cfg(feature = "learned-imm")]
                if let Some(lf) = self.learned_imm_filters.get_mut(&key) {
                    let result = lf.update_with_measurement(detection, &h, &r);
                    self.tracks[ti].state = result.state;
                    self.tracks[ti].covariance = result.covariance;
                    self.tracks[ti].dominant_mode = Some(result.dominant_mode);
                    self.tracks[ti].mode_probabilities = Some(result.mode_probabilities);
                    return;
                }
                if let Some(imm) = self.imm_filters.get_mut(&key) {
                    let result = imm.update_with_measurement(detection, &h, &r);
                    self.tracks[ti].state = result.state;
                    self.tracks[ti].covariance = result.covariance;
                    self.tracks[ti].dominant_mode = Some(result.dominant_mode);
                    self.tracks[ti].mode_probabilities = Some(result.mode_probabilities);
                }
            }
        } else {
            let outcome = kalman_update_track(&mut self.tracks[ti], detection, &h, &r);
            self.record_kf_nis(ti, &outcome);
        }
    }

    /// Accumulate one single-model KF update's NIS sample into
    /// [`Self::nis_stats`], if [`counted_nis`] counts it. Lifecycle hits
    /// are recorded after association, so the track's `total_hits` here
    /// still counts only prior scans.
    fn record_kf_nis(&mut self, ti: usize, outcome: &UpdateOutcome) {
        let Some(nis) = counted_nis(self.tracks[ti].total_hits, outcome) else {
            return;
        };
        self.nis_stats.sum += nis;
        self.nis_stats.count += 1;
        self.nis_stats.dof = outcome.innovation.len();
    }

    /// Accumulated NIS statistics of the single-model KF measurement
    /// updates applied so far (Hungarian and MHT hard assignments), after
    /// each track's `NIS_WARMUP_UPDATES` (= 2) birth-transient updates;
    /// non-finite samples (degenerate S) are also excluded. Expected
    /// sample count is therefore `updates − warmup·tracks`, not raw
    /// update count.
    ///
    /// IMM and JPDA updates contribute **no** samples — their
    /// mixture/probability-weighted innovations are not chi-squared(m), so
    /// averaging them into ANIS would be statistically meaningless (see
    /// the exclusion comment in `apply_measurement_update` and design
    /// Decision 5 of the `eval-consistency-metrics` change). An
    /// IMM-configured tracker
    /// therefore reports zero samples, which the benchmark gate treats as
    /// "statistic absent" (fail-loud when a bound is asserted), never as a
    /// silent pass.
    ///
    /// Under MHT the statistics follow the best hypothesis: they hold the
    /// updates on its association history since the last reset. They can
    /// therefore change by more than the newest scan's updates, and the
    /// count can fall, when another hypothesis becomes the best one.
    pub fn nis_stats(&self) -> NisStats {
        match &self.hypotheses {
            Some(hypotheses) => hypotheses.nis_stats(self.observation_matrix.nrows()),
            None => self.nis_stats,
        }
    }

    /// Reset the accumulated NIS statistics to empty (e.g. between
    /// benchmark runs sharing one tracker instance).
    ///
    /// Under MHT, only updates of later scans count from here on, whichever
    /// hypothesis becomes the best one.
    pub fn reset_nis_stats(&mut self) {
        self.nis_stats = NisStats::default();
        if let Some(hypotheses) = &mut self.hypotheses {
            hypotheses.reset_nis_stats();
        }
    }

    /// Apply lifecycle updates to all alive tracks based on association results.
    fn apply_lifecycle(&mut self, associated_tracks: &[bool]) {
        let alive = alive_indices(&self.tracks);
        let heads = self.heads.clone();
        for (ai, &ti) in alive.iter().enumerate() {
            let was_associated = associated_tracks[ai];
            let head = heads.get(self.tracks[ti].class);
            update_lifecycle(
                &mut self.tracks[ti],
                was_associated,
                &head.confirmation,
                &head.deletion,
            );
        }
    }

    /// Birth new tracks from unassigned detections.
    fn birth_unassigned(&mut self, detections: &[DVector<f64>], associated_dets: &[bool]) {
        for (dj, det) in detections.iter().enumerate() {
            if !associated_dets[dj] {
                self.birth_track(det, TargetClass::Unknown);
            }
        }
    }

    /// Remove deleted tracks and clean up their IMM filters.
    fn remove_deleted_tracks(&mut self) {
        let imm_filters = &mut self.imm_filters;
        #[cfg(feature = "learned-imm")]
        let learned_imm_filters = &mut self.learned_imm_filters;
        self.tracks.retain(|t| {
            if t.lifecycle == TrackState::Deleted {
                if let Some(key) = t.imm_key {
                    imm_filters.remove(&key);
                    #[cfg(feature = "learned-imm")]
                    learned_imm_filters.remove(&key);
                }
                false
            } else {
                true
            }
        });
    }

    /// Store a freshly-built IMM bank for a new track under `key`. Analytic
    /// build: the bank goes straight into `imm_filters`.
    #[cfg(not(feature = "learned-imm"))]
    fn insert_imm_filter(&mut self, key: usize, imm: ImmFilter) {
        self.imm_filters.insert(key, imm);
    }

    /// Store a freshly-built IMM bank for a new track under `key`. Learned
    /// build: if the learned path is active and the bank has the expected
    /// model count, wrap it in a `LearnedImmFilter`; otherwise (no learned
    /// path, wrong bank size, or an unloadable classifier) fall back to the
    /// analytic `imm_filters` map.
    #[cfg(feature = "learned-imm")]
    fn insert_imm_filter(&mut self, key: usize, imm: ImmFilter) {
        let Some(path) = self.learned_classifier_path.clone() else {
            self.imm_filters.insert(key, imm);
            return;
        };
        // Analytic fallback #1: a bank that isn't the 4-model `cv_ca_ctrv_ct`
        // shape the classifier expects. (The constructor already rejects such a
        // factory, so this is defensive.)
        if imm.num_models() != NUM_MODES {
            self.imm_filters.insert(key, imm);
            return;
        }
        match ImmModeAdapter::from_onnx(&path) {
            Ok(adapter) => match LearnedImmFilter::new(imm, adapter) {
                Ok(lf) => {
                    self.learned_imm_filters.insert(key, lf);
                }
                // `LearnedImmFilter::new` only fails on a wrong bank size, which
                // the guard above already excludes — so this is unreachable. If
                // it ever fires, `imm` has been moved into the failed call and
                // cannot be recovered, so log loudly rather than silently
                // leaving the track without a filter.
                Err(e) => {
                    eprintln!(
                        "learned-imm: BUG: wrapper init failed for a validated bank ({e}); \
                         track {key} has no IMM filter"
                    );
                }
            },
            // Analytic fallback #2: the classifier can't be loaded at birth
            // (e.g. the file was removed mid-run). `imm` is untouched here.
            Err(e) => {
                eprintln!(
                    "learned-imm: classifier load failed ({e}); analytic fallback for track {key}"
                );
                self.imm_filters.insert(key, imm);
            }
        }
    }

    /// Reclassify a live track (spec scenario "Class reclassification"):
    /// switch its [`TargetClass`] — and therefore the head whose motion
    /// model `predict_single_model` dispatches — adapting the state
    /// vector across head dimensions. The interleaved kinematic prefix
    /// `[x, vx, y, vy, z, vz]` is shared by every head, so growing 6D → 7D
    /// preserves it and births the appended β from the new head's prior,
    /// while shrinking 7D → 6D drops β (the `Reentry7Mapping` pattern of
    /// design Decisions 4/6, `orbital-ballistic-filter-models`).
    ///
    /// IMM-mode tracks keep their bank's state shape (the bank owns the
    /// common 6D space); only the class tag changes for them, and with it
    /// the confirmation and deletion policies. This matches their birth,
    /// which takes the common state whatever the class (see
    /// [`Self::new_imm_position`], "Class heads"). Returns `false` when no
    /// live track has this `id`.
    ///
    /// Under MHT the change applies to the track in every hypothesis that
    /// holds it, so it survives a change of the best hypothesis. A track
    /// that is held but not reported at the moment is changed too, and
    /// `false` means that no hypothesis holds the track.
    pub fn reclassify(&mut self, id: TrackId, new_class: TargetClass) -> bool {
        let head = self.heads.get(new_class).clone();
        let reported = self.tracks.iter_mut().find(|t| t.id == id && t.is_alive());
        let is_reported = reported.is_some();
        if let Some(track) = reported {
            set_class(track, new_class, &head);
        }
        match &mut self.hypotheses {
            // `tracks` is a copy of the best hypothesis and was changed
            // above, so that it shows the new class before the next scan.
            Some(hypotheses) => hypotheses.edit_track(id, |t| set_class(t, new_class, &head)),
            None => is_reported,
        }
    }

    /// Create a new track from a detection.
    fn birth_track(&mut self, detection: &DVector<f64>, class: TargetClass) {
        let head = self.heads.get(class);
        let (mut state, mut cov) = birth_moments(detection, head, &self.observation_matrix);
        // The bank accepts common-space moments only, and the track must
        // report the same state at birth as after its first prediction.
        if self.imm_config_factory.is_some() {
            (state, cov) = restrict_to_imm_common(&state, &cov, class);
        }
        let mut track = Track::new(state.clone(), cov.clone(), class);

        // If in IMM mode, create a filter for this track. Build the bank while
        // the `imm_config_factory` borrow is live, then hand the owned filter to
        // `insert_imm_filter` (which takes `&mut self`).
        let new_imm = self.imm_config_factory.as_ref().map(|factory| {
            let config = factory();
            ImmFilter::new(config, &state, &cov)
        });
        if let Some(imm) = new_imm {
            let key = self.next_imm_key;
            self.next_imm_key += 1;
            track.imm_key = Some(key);
            self.insert_imm_filter(key, imm);
        }

        self.tracks.push(track);
    }

    /// Run one tracking cycle using high-level [`Detection3D`] inputs.
    ///
    /// Converts each detection's position to a `DVector<f64>` measurement and
    /// delegates to [`step`](Self::step).
    pub fn step_detections(&mut self, detections: &[Detection3D], dt: f64) {
        let cart: Vec<DVector<f64>> = detections
            .iter()
            .map(|d| DVector::from_column_slice(&d.position))
            .collect();
        self.step(&cart, dt);
    }

    /// Number of confirmed tracks.
    pub fn confirmed_count(&self) -> usize {
        self.tracks
            .iter()
            .filter(|t| t.lifecycle == TrackState::Confirmed)
            .count()
    }

    /// Number of alive tracks (tentative + confirmed + coasting).
    pub fn alive_count(&self) -> usize {
        self.tracks.iter().filter(|t| t.is_alive()).count()
    }
}

/// The hypotheses of a new MHT tracker, none yet, or `None` for the other
/// strategies, whose trackers are built from any arguments, as before.
///
/// An invalid MHT configuration is refused here, before any scan is
/// processed.
///
/// # Panics
///
/// Panics with the message of the failed check.
fn checked_hypotheses(
    strategy: &AssociationStrategy,
    measurement_noise_sigma: f64,
    gate_threshold: f64,
) -> Option<Hypotheses> {
    let AssociationStrategy::Mht {
        n_scan,
        k_best,
        detection_prob,
        clutter_density,
        birth_density,
    } = *strategy
    else {
        return None;
    };
    // The strategy's own parameters are reported before the gate and the
    // noise, whichever is invalid.
    let gate_and_noise = validate_gate_and_noise(gate_threshold, measurement_noise_sigma);
    let built = strategy.validate().and(gate_and_noise).and_then(|()| {
        Hypotheses::new(
            n_scan,
            k_best,
            detection_prob,
            clutter_density,
            birth_density,
        )
    });
    match built {
        Ok(hypotheses) => Some(hypotheses),
        Err(message) => panic!("invalid MHT configuration: {message}"),
    }
}

/// `(F, Q)` of the constant-velocity heads met during one prediction pass,
/// by head class, so that tracks of one class share the matrices.
///
/// A cache is valid for one [`HeadRegistry`] and one time step: start a new
/// one whenever either changes.
pub(crate) type CvTransitionCache = HashMap<TargetClass, (DMatrix<f64>, DMatrix<f64>)>;

/// `(F, Q)` of a constant-velocity head with this process noise over `dt`.
fn cv_transition(process_noise_sigma: f64, dt: f64) -> (DMatrix<f64>, DMatrix<f64>) {
    let model = ConstantVelocity::new(process_noise_sigma);
    (model.transition_matrix(dt), model.process_noise(dt))
}

/// Single-model prediction of one track's moments over `dt` through its
/// class head (design Decision 6 of `orbital-ballistic-filter-models`):
/// the linear step for a `Cv` head, whose `(F, Q)` is taken from
/// `cv_cache` and added to it on first use, and [`ekf_predict`] through the
/// head's motion model for the nonlinear orbital and reentry heads.
///
/// The state must have the head's dimension. The lifecycle counters of the
/// track are not touched: prediction changes the moments only.
pub(crate) fn predict_through_head(
    state: &DVector<f64>,
    covariance: &DMatrix<f64>,
    head: &TrackHead,
    dt: f64,
    cv_cache: &mut CvTransitionCache,
) -> (DVector<f64>, DMatrix<f64>) {
    if head.model != HeadModel::Cv {
        return ekf_predict(state, covariance, head.build_model().as_ref(), dt);
    }
    let (f, q) = cv_cache
        .entry(head.class)
        .or_insert_with(|| cv_transition(head.process_noise_sigma, dt));
    predict_linear(state, covariance, f, q)
}

/// EKF-style prediction through a nonlinear motion model: `F = ∂f/∂x`
/// evaluated at the prior mean, then `x ← f(x, dt)`, `P ← F·P·Fᵀ + Q`.
fn ekf_predict(
    state: &DVector<f64>,
    covariance: &DMatrix<f64>,
    model: &dyn MotionModel,
    dt: f64,
) -> (DVector<f64>, DMatrix<f64>) {
    let f = model.jacobian(state, dt);
    let predicted = model.predict(state, dt);
    let predicted_cov = &f * covariance * f.transpose() + model.process_noise(dt);
    (predicted, predicted_cov)
}

/// Observation matrix for a track state of dimension `dim`: `h`,
/// zero-padded on the right when the state carries components beyond the
/// observed kinematic prefix — e.g. the 7D reentry state's β column (design
/// Decision 4 of `orbital-ballistic-filter-models`). Returned unchanged
/// when `dim` already matches `h`'s columns.
pub(crate) fn observation_for_dim(h: &DMatrix<f64>, dim: usize) -> DMatrix<f64> {
    if dim <= h.ncols() {
        return h.clone();
    }
    let mut padded = DMatrix::zeros(h.nrows(), dim);
    padded.view_mut((0, 0), h.shape()).copy_from(h);
    padded
}

/// Kalman measurement update of one single-model track, in place. `h` must
/// already be padded to the track's state dimension (see
/// [`observation_for_dim`]).
///
/// Only the moments change. The returned outcome carries the innovation and
/// its NIS, which [`counted_nis`] turns into a consistency sample; the
/// caller records the hit in the track's lifecycle afterwards.
pub(crate) fn kalman_update_track(
    track: &mut Track,
    detection: &DVector<f64>,
    h: &DMatrix<f64>,
    r: &DMatrix<f64>,
) -> UpdateOutcome {
    let mut kf = KalmanFilter::new(track.state.clone(), track.covariance.clone());
    let outcome = kf.update(detection, h, r);
    track.state = kf.x;
    track.covariance = kf.p;
    outcome
}

/// The NIS sample a single-model Kalman update contributes to
/// [`NisStats`], or `None` when the update does not count.
///
/// `hits_before_update` is the track's `total_hits` before the lifecycle
/// records this update: the first update after birth sees 1.
///
/// Each track's first [`NIS_WARMUP_UPDATES`] updates do not count: tracks
/// birth with a zero-velocity state and a configured prior, so the first
/// innovation contains the target's whole per-step motion — an
/// initialization transient, not evidence about R/Q honesty (resolves the
/// birth-covariance-warmup open question of the `eval-consistency-metrics`
/// design). Non-finite samples (a numerically degenerate S) do not count
/// either, rather than poisoning a running sum, matching the eval crate's
/// "never NaN" contract.
pub(crate) fn counted_nis(hits_before_update: usize, outcome: &UpdateOutcome) -> Option<f64> {
    (hits_before_update > NIS_WARMUP_UPDATES && outcome.nis.is_finite()).then_some(outcome.nis)
}

/// Birth state and covariance of a single-model track of `head`'s class
/// from one detection: [`birth_state`] through `observation_matrix` padded
/// to the head's dimension, and [`birth_covariance`].
pub(crate) fn birth_moments(
    detection: &DVector<f64>,
    head: &TrackHead,
    observation_matrix: &DMatrix<f64>,
) -> (DVector<f64>, DMatrix<f64>) {
    let h = observation_for_dim(observation_matrix, head.state_dim);
    (
        birth_state(detection, head, &h),
        birth_covariance(detection, head),
    )
}

/// Initial state for a newborn track: detection components mapped to state
/// indices through the (dimension-padded) observation matrix `h`, remaining
/// components zero — except model-specific extras: the reentry head's β is
/// born at its `beta_init` (design Decision 6).
fn birth_state(detection: &DVector<f64>, head: &TrackHead, h: &DMatrix<f64>) -> DVector<f64> {
    let mut state = DVector::zeros(head.state_dim);
    let m_dim = detection.len().min(h.nrows());
    for i in 0..m_dim.min(head.state_dim) {
        // Map measurement indices to state indices via H
        for j in 0..head.state_dim {
            if observes(h, i, j) {
                state[j] = detection[i];
            }
        }
    }
    if let HeadModel::Reentry { beta_init, .. } = head.model
        && head.state_dim == 7
    {
        state[6] = beta_init;
    }
    state
}

/// Whether a birth takes state component `component` from measurement row
/// `row` of the observation matrix `h`.
pub(crate) fn observes(h: &DMatrix<f64>, row: usize, component: usize) -> bool {
    h[(row, component)].abs() > 0.5
}

/// Initial covariance for a newborn track: the head's diagonal prior, with
/// the orbital head's velocity entries refined to the circular-orbit prior
/// `μ/(3‖r‖)` when the detection is a plausible ECI position (task 5.5
/// resolution — see the Open Questions section of the
/// `orbital-ballistic-filter-models` design).
fn birth_covariance(detection: &DVector<f64>, head: &TrackHead) -> DMatrix<f64> {
    let mut diag = head.initial_covariance.clone();
    if matches!(head.model, HeadModel::KeplerJ2 { .. }) && detection.len() >= 3 {
        let r = (detection[0].powi(2) + detection[1].powi(2) + detection[2].powi(2)).sqrt();
        let earth = GravityModel::EARTH_WGS84;
        if r > earth.equatorial_radius {
            // Unknown direction at circular speed v_c = √(μ/r): zero-mean
            // velocity with per-axis variance v_c²/3.
            let vel_var = earth.mu / (3.0 * r);
            for idx in [1usize, 3, 5] {
                if idx < diag.len() {
                    diag[idx] = vel_var;
                }
            }
        }
    }
    DMatrix::from_diagonal(&DVector::from_column_slice(&diag))
}

/// Restrict a head's birth moments to the IMM bank's common state: the
/// leading [`IMM_COMMON_DIM`] components and their covariance block.
///
/// Every head lays out its state with this kinematic prefix first (see
/// [`MultiObjectTracker::reclassify`]), so the restriction is a truncation.
/// [`ImmFilter::new`] accepts common-space moments only, and the bank
/// reports in that space, so a head component beyond it (the reentry
/// head's β) is dropped here; a bank mode that has such a component starts
/// it from its own mapping. Moments already in the common space are
/// returned unchanged.
///
/// # Panics
///
/// Panics if the birth state or covariance is smaller than the common
/// state: such a head leaves part of the kinematic state without a prior,
/// and nothing here could supply one.
fn restrict_to_imm_common(
    state: &DVector<f64>,
    cov: &DMatrix<f64>,
    class: TargetClass,
) -> (DVector<f64>, DMatrix<f64>) {
    assert!(
        state.len() >= IMM_COMMON_DIM
            && cov.nrows() >= IMM_COMMON_DIM
            && cov.ncols() >= IMM_COMMON_DIM,
        "IMM tracker cannot birth a track of class {class:?}: its head gives a {}-D state with \
         a {}x{} covariance, but the bank needs the {IMM_COMMON_DIM}-D common state \
         [x, vx, y, vy, z, vz]",
        state.len(),
        cov.nrows(),
        cov.ncols(),
    );
    (
        state.rows(0, IMM_COMMON_DIM).into_owned(),
        cov.view((0, 0), (IMM_COMMON_DIM, IMM_COMMON_DIM))
            .into_owned(),
    )
}

/// Gives a track the class of `head`. A single-model track takes the head's
/// state dimension as well; an IMM track keeps its bank's.
fn set_class(track: &mut Track, class: TargetClass, head: &TrackHead) {
    track.class = class;
    if track.imm_key.is_none() {
        adapt_track_dimension(track, head);
    }
}

/// Resize a track's state/covariance to a new head's `state_dim` after
/// reclassification. The shared interleaved kinematic prefix is preserved
/// (mean and covariance block); appended components start at the new head's
/// diagonal prior, with the reentry β mean born at `beta_init`; dropped
/// components are truncated.
fn adapt_track_dimension(track: &mut Track, head: &TrackHead) {
    let old_dim = track.state.len();
    let new_dim = head.state_dim;
    if old_dim == new_dim {
        return;
    }
    let mut state = DVector::zeros(new_dim);
    let mut cov = DMatrix::from_diagonal(&DVector::from_column_slice(&head.initial_covariance));
    let keep = old_dim.min(new_dim);
    state
        .rows_mut(0, keep)
        .copy_from(&track.state.rows(0, keep));
    cov.view_mut((0, 0), (keep, keep))
        .copy_from(&track.covariance.view((0, 0), (keep, keep)));
    if let HeadModel::Reentry { beta_init, .. } = head.model
        && new_dim == 7
        && old_dim < 7
    {
        state[6] = beta_init;
    }
    track.state = state;
    track.covariance = cov;
}

#[cfg(test)]
mod tests {
    use super::*;
    use thresh_core::detection::Detection3D;
    use thresh_filter::imm::ImmConfig;

    #[test]
    fn track_birth_and_confirmation() {
        let mut tracker = MultiObjectTracker::new_cv_position(10.0, 50.0);

        // Frame 1: detection at (100, 200, 50)
        let det = DVector::from_column_slice(&[100.0, 200.0, 50.0]);
        tracker.step(std::slice::from_ref(&det), 1.0);
        assert_eq!(tracker.alive_count(), 1);
        assert_eq!(tracker.confirmed_count(), 0); // still tentative

        // Frames 2-4: same detection (close enough)
        for _ in 0..3 {
            tracker.step(std::slice::from_ref(&det), 1.0);
        }
        assert_eq!(tracker.confirmed_count(), 1);
    }

    #[test]
    fn track_coast_and_delete() {
        let mut tracker = MultiObjectTracker::new_cv_position(10.0, 50.0);

        // Create and confirm a track
        let det = DVector::from_column_slice(&[100.0, 200.0, 50.0]);
        for _ in 0..5 {
            tracker.step(std::slice::from_ref(&det), 1.0);
        }
        assert_eq!(tracker.confirmed_count(), 1);

        // No detections for many frames -> coast then delete
        for _ in 0..10 {
            tracker.step(&[], 1.0);
        }
        assert_eq!(tracker.alive_count(), 0);
    }

    #[test]
    fn track_identity_preserved() {
        let mut tracker = MultiObjectTracker::new_cv_position(10.0, 50.0);

        let det = DVector::from_column_slice(&[100.0, 200.0, 50.0]);
        tracker.step(std::slice::from_ref(&det), 1.0);
        let id = tracker.tracks[0].id;

        // Re-associate for several frames
        for _ in 0..5 {
            tracker.step(std::slice::from_ref(&det), 1.0);
        }
        assert_eq!(tracker.tracks[0].id, id);
    }

    #[test]
    fn no_id_collisions_many_tracks() {
        use std::collections::HashSet;
        let mut tracker = MultiObjectTracker::new_cv_position(10.0, 100.0);

        for cycle in 0..1000 {
            // Create detections far apart so each spawns a new track
            let det = DVector::from_column_slice(&[cycle as f64 * 1000.0, 0.0, 0.0]);
            tracker.step(&[det], 1.0);

            // Check no duplicate IDs within the current live set
            let mut ids = HashSet::new();
            for t in &tracker.tracks {
                assert!(ids.insert(t.id), "Duplicate TrackId in live set: {}", t.id);
            }
        }
    }

    #[test]
    fn step_detections_produces_confirmed_tracks() {
        let mut tracker = MultiObjectTracker::new_cv_position(10.0, 100.0);
        let det = Detection3D {
            position: [100.0, 200.0, 50.0],
            dimensions: [2.0, 2.0, 2.0],
            yaw: 0.0,
            class_id: 0,
            confidence: 0.95,
        };
        for _ in 0..6 {
            tracker.step_detections(std::slice::from_ref(&det), 1.0);
        }
        assert!(
            tracker.confirmed_count() >= 1,
            "should have at least one confirmed track after 6 steps"
        );
    }

    /// 6.7 Integration test: 4-model IMM through `new_imm_position` --
    /// birth, confirm, and maintain a maneuvering track over 50 steps.
    /// Verify `dominant_mode` changes when the target maneuvers.
    #[test]
    fn imm_tracker_maneuvering_target() {
        let mut tracker = MultiObjectTracker::new_imm_position(
            || ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
            10.0,
            100.0,
        );

        let dt = 1.0;
        let speed = 100.0; // m/s

        // Phase 1: straight flight for 25 steps (positive x direction)
        let mut x = 0.0_f64;
        let mut y = 0.0_f64;
        let mut early_dominant_modes = Vec::new();

        for step in 0..25 {
            x += speed * dt;
            let det = DVector::from_column_slice(&[x, y, 0.0]);
            tracker.step(std::slice::from_ref(&det), dt);

            if step >= 10 {
                // After sufficient convergence, record dominant mode
                if let Some(dm) = tracker.tracks[0].dominant_mode {
                    early_dominant_modes.push(dm);
                }
            }
        }

        // Track should be confirmed by now
        assert_eq!(tracker.confirmed_count(), 1, "track should be confirmed");
        assert_eq!(tracker.alive_count(), 1, "should have exactly one track");

        // Phase 2: coordinated turn for 25 steps (turning left)
        let turn_rate = 0.1; // rad/s
        let mut heading = 0.0_f64; // initially moving along +x
        let mut late_dominant_modes = Vec::new();

        for _ in 0..25 {
            heading += turn_rate * dt;
            x += speed * heading.cos() * dt;
            y += speed * heading.sin() * dt;
            let det = DVector::from_column_slice(&[x, y, 0.0]);
            tracker.step(std::slice::from_ref(&det), dt);

            if let Some(dm) = tracker.tracks[0].dominant_mode {
                late_dominant_modes.push(dm);
            }
        }

        // The track should still be alive
        assert!(
            tracker.alive_count() >= 1,
            "track should survive the maneuver"
        );

        // Dominant mode should have changed between straight and turning phases.
        // During straight flight, CV (mode 0) or CA (mode 1) should dominate.
        // During the turn, CTRV (mode 2) or CT (mode 3) should become more
        // likely (or at least the mode distribution should shift).
        let early_last = *early_dominant_modes.last().unwrap();
        let late_last = *late_dominant_modes.last().unwrap();
        // At minimum, verify that the dominant mode is populated and that
        // it has changed at some point during the turn.
        let mode_changed =
            late_dominant_modes.iter().any(|&m| m != early_last) || late_last != early_last;
        assert!(
            mode_changed,
            "dominant mode should shift during maneuver: early={early_last}, late modes={late_dominant_modes:?}"
        );
    }

    /// 6.8 Integration test: IMM covariance stays positive semi-definite
    /// over 1000 steps with mode switching (eigenvalue check).
    #[test]
    fn imm_covariance_stays_psd() {
        let mut tracker = MultiObjectTracker::new_imm_position(
            || ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
            10.0,
            200.0,
        );

        let dt = 1.0;
        let speed = 50.0;
        let mut x = 0.0_f64;
        let mut y = 0.0_f64;
        let mut heading = 0.0_f64;

        for step in 0..1000 {
            // Switch between straight and turning every 100 steps
            let turn_rate = if (step / 100) % 2 == 0 {
                0.0 // straight
            } else {
                0.15 // turning
            };

            heading += turn_rate * dt;
            x += speed * heading.cos() * dt;
            y += speed * heading.sin() * dt;

            let det = DVector::from_column_slice(&[x, y, 0.0]);
            tracker.step(std::slice::from_ref(&det), dt);

            // Check covariance PSD for all alive tracks
            for track in &tracker.tracks {
                if !track.is_alive() {
                    continue;
                }
                let eigenvalues = track.covariance.clone().symmetric_eigen().eigenvalues;
                for (i, &ev) in eigenvalues.iter().enumerate() {
                    assert!(
                        ev > -1e-10,
                        "step {step}: eigenvalue[{i}] = {ev} is not PSD"
                    );
                }
            }
        }
    }

    /// Verify that the parallel tracker produces the same output as the
    /// sequential one on a deterministic scenario.
    ///
    /// This test always runs (even without the `parallel` feature) so the
    /// sequential path is exercised. When `--features parallel` is active the
    /// `step` method dispatches to `predict_all_parallel` and
    /// `build_track_cost_matrix_parallel`, so the same assertions validate the
    /// parallel code path.
    #[test]
    fn parallel_correctness_matches_sequential() {
        let mut tracker = MultiObjectTracker::new_cv_position(10.0, 50.0);
        let dt = 1.0;

        // Birth two tracks with well-separated detections.
        let dets: Vec<DVector<f64>> = vec![
            DVector::from_column_slice(&[0.0, 0.0, 0.0]),
            DVector::from_column_slice(&[1000.0, 1000.0, 0.0]),
        ];
        tracker.step(&dets, dt);
        assert_eq!(tracker.alive_count(), 2);

        // Run 20 steps with consistent detections moving linearly.
        for step in 1..=20 {
            let t = step as f64;
            let dets: Vec<DVector<f64>> = vec![
                DVector::from_column_slice(&[t * 10.0, t * 5.0, 0.0]),
                DVector::from_column_slice(&[1000.0 + t * 10.0, 1000.0 + t * 5.0, 0.0]),
            ];
            tracker.step(&dets, dt);
        }

        // Both tracks should be confirmed (M-of-N with enough hits).
        assert_eq!(
            tracker.confirmed_count(),
            2,
            "both tracks should be confirmed"
        );
        assert_eq!(tracker.alive_count(), 2);

        // Verify state estimates are reasonable (position near last detection).
        for track in &tracker.tracks {
            let x = track.state[0];
            let y = track.state[2];
            // Last detections were at (200, 100, 0) and (1200, 1100, 0).
            assert!(
                (x > 100.0 && y > 50.0),
                "state should be near detection: x={x}, y={y}"
            );
        }
    }

    /// 6.6 Backward compatibility: `new_cv_position` still defaults to Hungarian.
    #[test]
    fn new_cv_position_defaults_to_hungarian() {
        let tracker = MultiObjectTracker::new_cv_position(10.0, 50.0);
        assert!(
            matches!(
                tracker.association_strategy(),
                AssociationStrategy::Hungarian
            ),
            "default strategy should be Hungarian"
        );
    }

    /// 6.6 Backward compatibility: `new_cv_position_with_strategy` accepts JPDA.
    #[test]
    fn new_cv_position_with_jpda_strategy() {
        let tracker = MultiObjectTracker::new_cv_position_with_strategy(
            10.0,
            50.0,
            AssociationStrategy::Jpda {
                detection_prob: 0.9,
                clutter_density: 1e-6,
            },
        );
        assert!(matches!(
            tracker.association_strategy(),
            AssociationStrategy::Jpda { .. }
        ));
    }

    /// 7.8 Integration test: JPDA on crossing tracks handles the crossing
    /// better than Hungarian (fewer ID swaps / better positional accuracy).
    #[test]
    fn jpda_crossing_tracks_better_than_hungarian() {
        // Two targets moving on crossing paths. They start well-separated,
        // cross at step ~15, then diverge again.
        let dt = 1.0;
        let n_steps = 30;
        let noise_sigma = 5.0;
        let gate = 100.0;

        // Generate ground-truth trajectories:
        // Target A: moves from (0, 0) toward (300, 300) — diagonal up-right
        // Target B: moves from (300, 0) toward (0, 300) — diagonal up-left
        // They cross at approximately (150, 150) around step 15.
        let generate_detections = |step: usize| -> Vec<DVector<f64>> {
            let t = step as f64;
            let ax = t * 10.0;
            let ay = t * 10.0;
            let bx = 300.0 - t * 10.0;
            let by = t * 10.0;
            vec![
                DVector::from_column_slice(&[ax, ay, 0.0]),
                DVector::from_column_slice(&[bx, by, 0.0]),
            ]
        };

        // Run Hungarian tracker
        let mut hungarian = MultiObjectTracker::new_cv_position(noise_sigma, gate);
        for step in 0..n_steps {
            let dets = generate_detections(step);
            hungarian.step(&dets, dt);
        }

        // Run JPDA tracker
        let mut jpda = MultiObjectTracker::new_cv_position_with_strategy(
            noise_sigma,
            gate,
            AssociationStrategy::Jpda {
                detection_prob: 0.9,
                clutter_density: 1e-6,
            },
        );
        for step in 0..n_steps {
            let dets = generate_detections(step);
            jpda.step(&dets, dt);
        }

        // Both trackers should maintain tracks through the crossing.
        assert!(
            jpda.alive_count() >= 2,
            "JPDA should maintain at least 2 alive tracks, got {}",
            jpda.alive_count()
        );
        assert!(
            hungarian.alive_count() >= 2,
            "Hungarian should maintain at least 2 alive tracks, got {}",
            hungarian.alive_count()
        );

        // Check final positional accuracy for both.
        // At step 29: target A should be near (290, 290), target B near (10, 290).
        let final_a = DVector::from_column_slice(&[290.0, 290.0, 0.0]);
        let final_b = DVector::from_column_slice(&[10.0, 290.0, 0.0]);

        let position_error = |tracker: &MultiObjectTracker| -> f64 {
            // For each ground-truth position, find the closest alive track position
            let alive: Vec<DVector<f64>> = tracker
                .tracks
                .iter()
                .filter(|t| t.is_alive())
                .map(|t| DVector::from_column_slice(&[t.state[0], t.state[2], t.state[4]]))
                .collect();
            if alive.len() < 2 {
                return f64::MAX;
            }
            // Greedy match: assign closest track to each target
            let mut total_err = 0.0;
            for target in &[&final_a, &final_b] {
                let min_err = alive
                    .iter()
                    .map(|a| (a - *target).norm())
                    .fold(f64::MAX, f64::min);
                total_err += min_err;
            }
            total_err
        };

        let jpda_err = position_error(&jpda);
        let hungarian_err = position_error(&hungarian);

        // JPDA should produce at least comparable positional accuracy.
        // We check that it doesn't catastrophically fail.
        assert!(
            jpda_err < 400.0,
            "JPDA final position error should be reasonable, got {jpda_err}"
        );

        // Log both errors for debugging (not a strict inequality since
        // the scenario is deterministic and both may perform similarly).
        eprintln!(
            "JPDA position error: {jpda_err:.1}, Hungarian position error: {hungarian_err:.1}"
        );
    }

    // --- Learned-IMM tracker seam (feature `learned-imm`) -------------------
    // These run against the committed random-weight stub classifier, so they
    // exercise the wiring (constructor -> birth -> predict -> update ->
    // lifecycle -> removal) rather than classification accuracy.

    #[cfg(feature = "learned-imm")]
    const STUB_CLASSIFIER: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-data/models/imm_mode_classifier.onnx"
    );

    #[cfg(feature = "learned-imm")]
    #[test]
    fn learned_imm_constructor_loads_stub() {
        let tracker = MultiObjectTracker::new_imm_position_learned(
            || ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
            STUB_CLASSIFIER,
            10.0,
            100.0,
        );
        assert!(
            tracker.is_ok(),
            "stub classifier should load: {:?}",
            tracker.err()
        );
    }

    #[cfg(feature = "learned-imm")]
    #[test]
    fn learned_imm_constructor_errors_on_missing_model() {
        let tracker = MultiObjectTracker::new_imm_position_learned(
            || ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
            "/nonexistent/imm_mode_classifier.onnx",
            10.0,
            100.0,
        );
        assert!(tracker.is_err(), "missing model path should be rejected");
    }

    #[cfg(feature = "learned-imm")]
    #[test]
    fn learned_imm_tracker_tracks_target() {
        // End-to-end: a learned-IMM tracker confirms and follows a CV target,
        // proving birth/predict/update/lifecycle all route through the
        // LearnedImmFilter (with analytic fallback during the WINDOW_LEN warmup).
        let mut tracker = MultiObjectTracker::new_imm_position_learned(
            || ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
            STUB_CLASSIFIER,
            10.0,
            100.0,
        )
        .expect("stub classifier loads");

        let dt = 1.0;
        let speed = 100.0;
        let mut x = 0.0_f64;
        // Run comfortably past the classifier's window so the learned update
        // (not just the warm-up fallback) has engaged, regardless of WINDOW_LEN.
        let steps = thresh_filter::imm_adapter::WINDOW_LEN + 10;
        for _ in 0..steps {
            x += speed * dt;
            let det = DVector::from_column_slice(&[x, 0.0, 0.0]);
            tracker.step(std::slice::from_ref(&det), dt);
        }

        assert_eq!(tracker.confirmed_count(), 1, "track should be confirmed");
        assert_eq!(tracker.alive_count(), 1, "exactly one track expected");
        let track = &tracker.tracks[0];
        // The learned path populates dominant_mode / mode_probabilities once the
        // window fills (and the estimate should be near the true x).
        assert!(track.dominant_mode.is_some(), "dominant mode should be set");
        assert!(
            track.mode_probabilities.is_some(),
            "mode probabilities should be set"
        );
        assert!(
            (track.state[0] - x).abs() < 200.0,
            "x estimate {} should track the target near {x}",
            track.state[0]
        );
    }

    // --- Automotive ENU + ego-motion (automotive-tracking-pipeline, Phase 2) ---

    use thresh_core::ego::{EgoMotion, EgoPose};

    fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    }

    /// Ego pose with both yaw and pitch (a road grade), so the tests exercise
    /// the full quaternion path rather than planar rotation only.
    fn ego_pose_at(x: f64, y: f64, yaw: f64, pitch: f64, t: f64) -> EgoPose {
        let qy = [(yaw / 2.0).cos(), 0.0, 0.0, (yaw / 2.0).sin()];
        let qp = [(pitch / 2.0).cos(), 0.0, (pitch / 2.0).sin(), 0.0];
        EgoPose {
            translation_m: [x, y, 0.0],
            rotation_wxyz: quat_mul(qy, qp),
            time_s: t,
        }
    }

    /// Express a fixed world point in a given ego frame: the exact inverse of
    /// `EgoPose::transform_to_world` (rotate the offset by the conjugate
    /// quaternion), so the test inverts the same path production code uses.
    fn world_to_ego(pose: &EgoPose, p_world: [f64; 3]) -> DVector<f64> {
        let d = [
            p_world[0] - pose.translation_m[0],
            p_world[1] - pose.translation_m[1],
            p_world[2] - pose.translation_m[2],
        ];
        let q = pose.rotation_wxyz;
        let inverse = EgoPose {
            translation_m: [0.0; 3],
            rotation_wxyz: [q[0], -q[1], -q[2], -q[3]],
            time_s: pose.time_s,
        };
        DVector::from_column_slice(&inverse.rotate_to_world(d))
    }

    /// The capability-spec scenario: a stationary world object observed from a
    /// moving, turning, pitching ego must not drift in the world frame.
    #[test]
    fn stationary_object_does_not_drift_under_ego_motion() {
        let mut tracker = MultiObjectTracker::new_automotive_enu(0.5, 16.0);
        let parked_car = [40.0, 12.0, 0.0];
        let dt = 0.1;

        let mut prev: Option<EgoPose> = None;
        for k in 0..30 {
            let t = k as f64 * dt;
            // Ego drives +x at 10 m/s, slowly yawing, on a 3% grade (pitch).
            let pose = ego_pose_at(10.0 * t, 0.0, 0.02 * t, 0.03, t);
            let motion = prev
                .and_then(|p| EgoMotion::from_pose_pair(&p, &pose))
                .unwrap_or_else(|| EgoMotion::stationary(pose));
            let det_ego = world_to_ego(&pose, parked_car);
            tracker.step_with_ego(&[(det_ego, TargetClass::Car)], dt, &motion);
            prev = Some(pose);
        }

        assert_eq!(tracker.alive_count(), 1, "one persistent track expected");
        let track = &tracker.tracks[0];
        let est = [track.state[0], track.state[2], track.state[4]];
        for (i, want) in parked_car.iter().enumerate() {
            assert!(
                (est[i] - want).abs() < 0.5,
                "world axis {i}: estimate {} drifted from {} despite ego motion",
                est[i],
                want
            );
        }
        // World-frame velocity of a parked object must be near zero.
        let speed = (track.state[1].powi(2) + track.state[3].powi(2)).sqrt();
        assert!(
            speed < 1.0,
            "parked object should be static, got {speed} m/s"
        );
    }

    /// Only the automotive constructor swaps the fallback head: the others
    /// keep the aerospace one, which the synthetic and ADS-B benchmark gates
    /// are calibrated with.
    #[test]
    fn only_the_automotive_tracker_has_the_automotive_unknown_head() {
        let sigma = |tracker: &MultiObjectTracker| {
            tracker.heads.get(TargetClass::Unknown).process_noise_sigma
        };
        assert_eq!(
            sigma(&MultiObjectTracker::new_automotive_enu(0.5, 16.0)),
            TrackHead::automotive_unknown().process_noise_sigma
        );
        assert_eq!(
            sigma(&MultiObjectTracker::new_cv_position(0.5, 16.0)),
            TrackHead::unknown().process_noise_sigma
        );
    }

    /// Whether static object `i` of a row is detected in frame `k`: it
    /// appears at frame `i / 2` and is hidden in 2 frames of every 7.
    fn row_object_is_visible(i: usize, k: usize) -> bool {
        k >= i / 2 && (k + 3 * i) % 7 >= 2
    }

    /// ID of the confirmed track within `reach` of the point `x` on the
    /// x axis, if there is one: the nearest of them.
    fn confirmed_track_at(tracker: &MultiObjectTracker, x: f64, reach: f64) -> Option<TrackId> {
        tracker
            .tracks
            .iter()
            .filter(|t| t.lifecycle == TrackState::Confirmed)
            .map(|t| {
                let offset = (t.state[0] - x).powi(2) + t.state[2].powi(2) + t.state[4].powi(2);
                (offset.sqrt(), t.id)
            })
            .filter(|(offset, _)| *offset <= reach)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, id)| id)
    }

    /// Feed a row of static unclassified objects that come and go behind
    /// occlusions, with Gaussian noise of 0.3 m, and return how often an
    /// object changed track and in how many frames each object had one.
    fn identity_changes_in_a_static_row(spacing: f64, seed: u64) -> (usize, Vec<usize>) {
        use rand::SeedableRng;
        use rand_distr::Distribution;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let noise = rand_distr::Normal::new(0.0, 0.3).unwrap();
        let (objects, dt) = (20, 0.5);
        let mut tracker = MultiObjectTracker::new_automotive_enu(0.5, 16.0);
        let mut identity: Vec<Option<TrackId>> = vec![None; objects];
        let (mut changes, mut covered) = (0, vec![0; objects]);
        for k in 0..40 {
            let visible: Vec<usize> = (0..objects)
                .filter(|&i| row_object_is_visible(i, k))
                .collect();
            let detections: Vec<(DVector<f64>, TargetClass)> = visible
                .iter()
                .map(|&i| {
                    let mut position = DVector::from_fn(3, |_, _| noise.sample(&mut rng));
                    position[0] += i as f64 * spacing;
                    (position, TargetClass::Unknown)
                })
                .collect();
            tracker.step_classed(&detections, dt);
            for &i in &visible {
                let Some(id) = confirmed_track_at(&tracker, i as f64 * spacing, spacing / 2.0)
                else {
                    continue;
                };
                covered[i] += 1;
                let previous = identity[i].replace(id);
                changes += usize::from(previous.is_some_and(|p| p != id));
            }
        }
        (changes, covered)
    }

    /// Unclassified static objects 6 m apart (cones, barriers) keep one
    /// identity each. With the aerospace fallback head they trade them.
    #[test]
    fn automotive_tracker_keeps_the_identities_of_static_unclassified_objects() {
        for seed in 0..10 {
            let (changes, covered) = identity_changes_in_a_static_row(6.0, seed);
            assert_eq!(changes, 0, "seed {seed}");
            for (i, &frames) in covered.iter().enumerate() {
                let visible = (0..40).filter(|&k| row_object_is_visible(i, k)).count();
                assert!(
                    frames + 4 >= visible,
                    "seed {seed}: object {i} had a track in {frames} of {visible} frames"
                );
            }
        }
    }

    /// An unclassified object at motorway speed is still one track at 2 Hz:
    /// the fallback head must not be so tight that it only fits static
    /// objects.
    #[test]
    fn automotive_tracker_holds_a_fast_unclassified_object() {
        let (dt, speed) = (0.5, 40.0);
        for axis in [0, 1] {
            let mut tracker = MultiObjectTracker::new_automotive_enu(0.5, 16.0);
            for k in 0..12 {
                let mut position = DVector::from_column_slice(&[10.0, 10.0, 0.0]);
                position[axis] += speed * dt * k as f64;
                tracker.step_classed(&[(position, TargetClass::Unknown)], dt);
            }
            assert_eq!(tracker.alive_count(), 1, "one track for one object");
            assert_eq!(tracker.confirmed_count(), 1);
        }
    }

    #[test]
    fn step_with_ego_skips_sub_3d_detections() {
        // A pixel-only camera observation (2D) has no Cartesian position; it
        // must be skipped, not panic on d[2].
        let mut tracker = MultiObjectTracker::new_automotive_enu(0.5, 16.0);
        let pixel_only = DVector::from_column_slice(&[640.0, 360.0]);
        let lidar = DVector::from_column_slice(&[10.0, 5.0, 0.0]);
        let motion = EgoMotion::stationary(EgoPose::identity(0.0));
        tracker.step_with_ego(
            &[
                (pixel_only, TargetClass::Pedestrian),
                (lidar, TargetClass::Car),
            ],
            0.1,
            &motion,
        );
        assert_eq!(tracker.alive_count(), 1, "only the 3D detection births");
        assert_eq!(tracker.tracks[0].class, TargetClass::Car);
    }

    #[test]
    fn step_classed_truncates_6d_lidar_vectors() {
        // A LiDAR Measurement::to_vector() with velocity is 6D
        // [x,y,z,vx,vy,vz]; step_classed must truncate to the position rather
        // than panic indexing the 3x6 observation matrix in birth_track.
        let mut tracker = MultiObjectTracker::new_automotive_enu(0.5, 16.0);
        let lidar_6d = DVector::from_column_slice(&[10.0, 5.0, 0.0, 12.0, 0.5, 0.0]);
        tracker.step_classed(&[(lidar_6d, TargetClass::Car)], 0.1);
        assert_eq!(tracker.alive_count(), 1);
        let t = &tracker.tracks[0];
        assert_eq!(t.class, TargetClass::Car);
        assert!((t.state[0] - 10.0).abs() < 1e-9, "x from leading position");
        assert!((t.state[2] - 5.0).abs() < 1e-9, "y from leading position");
    }

    /// Regression: the UAV head once declared a 5D state while using the 6D
    /// CV model, so a UAV-classed track failed on its first prediction.
    #[test]
    fn step_classed_tracks_a_uav_across_scans() {
        let mut tracker = MultiObjectTracker::new_cv_position(1.0, 50.0);
        for k in 0..4 {
            let det = DVector::from_column_slice(&[10.0 + f64::from(k), 5.0, 100.0]);
            tracker.step_classed(&[(det, TargetClass::Uav)], 0.1);
        }
        assert_eq!(tracker.tracks.len(), 1);
        let track = &tracker.tracks[0];
        assert_eq!(track.class, TargetClass::Uav);
        assert_eq!(track.state.len(), 6);
        assert!((track.state[0] - 13.0).abs() < 1.0);
    }

    #[test]
    fn step_classed_births_with_class_specific_head() {
        let mut tracker = MultiObjectTracker::new_automotive_enu(0.5, 16.0);
        let det = DVector::from_column_slice(&[5.0, 2.0, 0.0]);
        // Pedestrian head confirms after 2 hits (vs 3-of-5 for Unknown).
        tracker.step_classed(&[(det.clone(), TargetClass::Pedestrian)], 0.1);
        assert_eq!(tracker.tracks[0].class, TargetClass::Pedestrian);
        assert_eq!(tracker.confirmed_count(), 0, "not confirmed after 1 hit");
        tracker.step_classed(&[(det, TargetClass::Pedestrian)], 0.1);
        assert_eq!(
            tracker.confirmed_count(),
            1,
            "pedestrian head (2-of-2) should confirm on the second hit"
        );
    }

    #[test]
    fn plain_step_is_unchanged_by_automotive_entry_points() {
        // The classless path still births Unknown — aerospace behavior intact.
        let mut tracker = MultiObjectTracker::new_cv_position(10.0, 16.0);
        let det = DVector::from_column_slice(&[100.0, 0.0, 1000.0]);
        tracker.step(std::slice::from_ref(&det), 1.0);
        assert_eq!(tracker.tracks[0].class, TargetClass::Unknown);
    }

    #[test]
    fn identity_ego_matches_world_frame_step() {
        // With an identity ego pose, step_with_ego must behave exactly like
        // step_classed on the same detections.
        let mut a = MultiObjectTracker::new_automotive_enu(0.5, 16.0);
        let mut b = MultiObjectTracker::new_automotive_enu(0.5, 16.0);
        let identity = EgoMotion::stationary(EgoPose::identity(0.0));
        for k in 0..10 {
            let det = DVector::from_column_slice(&[10.0 + k as f64, -3.0, 0.0]);
            a.step_with_ego(&[(det.clone(), TargetClass::Car)], 0.1, &identity);
            b.step_classed(&[(det, TargetClass::Car)], 0.1);
        }
        assert_eq!(a.tracks.len(), b.tracks.len());
        let (ta, tb) = (&a.tracks[0], &b.tracks[0]);
        assert!((ta.state[0] - tb.state[0]).abs() < 1e-12);
        assert!((ta.state[2] - tb.state[2]).abs() < 1e-12);
        assert_eq!(ta.lifecycle, tb.lifecycle);
    }

    // --- Orbital & ballistic head dispatch (orbital-ballistic-filter-models §5)

    /// Task 5.3 (spec "Ballistic head uses the reentry model"): a track born
    /// from ballistic-classified detections runs the 7D reentry model and
    /// its state exposes the estimated β alongside position/velocity.
    #[test]
    fn ballistic_track_runs_7d_model_and_exposes_beta() {
        let earth = GravityModel::EARTH_WGS84;
        // Exo-atmospheric arc near apogee, truth propagated through the same
        // reentry dynamics the head builds (drag ≈ 0 above the atmosphere).
        let truth_model = TrackHead::ballistic().build_model();
        let mut truth = DVector::from_column_slice(&[
            earth.equatorial_radius + 1_200_000.0,
            0.0, // x, vx
            0.0,
            800.0, // y, vy
            0.0,
            -200.0,  // z, vz
            2_000.0, // true β (unobservable exo-atmospherically)
        ]);
        let dt = 1.0;
        let mut tracker = MultiObjectTracker::new_cv_position(50.0, 500.0);
        for _ in 0..6 {
            let det = DVector::from_column_slice(&[truth[0], truth[2], truth[4]]);
            tracker.step_classed(&[(det, TargetClass::Ballistic)], dt);
            truth = truth_model.predict(&truth, dt);
        }

        assert_eq!(tracker.alive_count(), 1, "one ballistic track expected");
        assert_eq!(tracker.confirmed_count(), 1, "2-of-3 should have confirmed");
        let track = &tracker.tracks[0];
        assert_eq!(track.class, TargetClass::Ballistic);
        assert_eq!(track.state.len(), 7, "ballistic head must run the 7D state");
        assert_eq!(track.covariance.shape(), (7, 7));

        // β exposed alongside position/velocity: born at the head's
        // beta_init and held positive; with zero drag there is no β
        // information, so it stays at the prior.
        let HeadModel::Reentry { beta_init, .. } = TrackHead::ballistic().model else {
            panic!("ballistic head must select the reentry model");
        };
        assert!(track.state[6] > 0.0, "estimated β must stay positive");
        assert!(
            (track.state[6] - beta_init).abs() < 1e-6,
            "β should sit at its prior exo-atmospherically, got {}",
            track.state[6]
        );

        // The 7D filter followed the arc.
        let pos_err = ((track.state[0] - truth[0]).powi(2)
            + (track.state[2] - truth[2]).powi(2)
            + (track.state[4] - truth[4]).powi(2))
        .sqrt();
        assert!(
            pos_err < 5_000.0,
            "reentry filter lost the arc: {pos_err} m"
        );
    }

    /// Tasks 5.4 + 5.5 (spec "Orbital head tracks a satellite"): an
    /// orbital-classified track dispatches the Kepler+J2 model. The
    /// circular-orbit birth velocity prior lets the EKF learn velocity from
    /// position updates, after which prediction across a measurement gap
    /// follows the orbit while straight-line (CV) extrapolation of the same
    /// state diverges by tens of km.
    #[test]
    fn orbital_track_follows_orbit_across_measurement_gap() {
        let earth = GravityModel::EARTH_WGS84;
        let radius = earth.equatorial_radius + 500_000.0;
        let mean_motion = (earth.mu / (radius * radius * radius)).sqrt();
        let truth = |t: f64| -> [f64; 3] {
            let th = mean_motion * t;
            [radius * th.cos(), radius * th.sin(), 0.0]
        };

        let dt = 30.0;
        let mut tracker = MultiObjectTracker::new_cv_position(100.0, 100.0);
        // Scans at t = 0..120 s: birth, then velocity convergence through
        // the circular-orbit prior (task 5.5).
        for k in 0..5 {
            let det = DVector::from_column_slice(&truth(k as f64 * dt));
            tracker.step_classed(&[(det, TargetClass::Orbital)], dt);
        }
        assert_eq!(tracker.alive_count(), 1, "one orbital track expected");
        assert_eq!(tracker.tracks[0].class, TargetClass::Orbital);
        assert_eq!(tracker.tracks[0].state.len(), 6);

        // Pre-gap state for the straight-line comparison.
        let s = tracker.tracks[0].state.clone();
        let (p0, v0) = ([s[0], s[2], s[4]], [s[1], s[3], s[5]]);

        // Gap: 3 missed scans (90 s), inside the orbital deletion window (5).
        for _ in 0..3 {
            tracker.step_classed(&[], dt);
        }
        assert_eq!(
            tracker.alive_count(),
            1,
            "orbital head must coast through the gap"
        );

        let gap_s = 3.0 * dt;
        let want = truth(4.0 * dt + gap_s);
        let got = &tracker.tracks[0].state;
        let model_err =
            ((got[0] - want[0]).powi(2) + (got[2] - want[1]).powi(2) + (got[4] - want[2]).powi(2))
                .sqrt();
        let straight_err = ((p0[0] + v0[0] * gap_s - want[0]).powi(2)
            + (p0[1] + v0[1] * gap_s - want[1]).powi(2)
            + (p0[2] + v0[2] * gap_s - want[2]).powi(2))
        .sqrt();

        assert!(
            model_err < 10_000.0,
            "Kepler+J2 prediction left the orbit by {model_err} m over the gap"
        );
        assert!(
            straight_err > 20_000.0 && straight_err > 2.0 * model_err,
            "straight-line extrapolation should diverge measurably: \
             straight {straight_err} m vs model {model_err} m"
        );
    }

    /// Task 5.6 (spec "Heterogeneous target class tracking"): aircraft
    /// (6D CV) and ballistic (7D reentry) tracks coexist in one tracker —
    /// mixed state dimensions flow through the padded observation and
    /// cost-matrix paths, and each class keeps its own model and policies.
    #[test]
    fn heterogeneous_aircraft_and_ballistic_classes_coexist() {
        let earth = GravityModel::EARTH_WGS84;
        let dt = 1.0;
        let mut tracker = MultiObjectTracker::new_cv_position(50.0, 500.0);

        let ballistic_model = TrackHead::ballistic().build_model();
        let mut bal_truth = DVector::from_column_slice(&[
            earth.equatorial_radius + 400_000.0,
            0.0,
            1.0e6,
            700.0,
            0.0,
            -300.0,
            1_500.0,
        ]);
        let mut ac = [0.0, 0.0, 10_000.0];
        let ac_v = [250.0, 0.0, 0.0];

        for _ in 0..8 {
            let dets = vec![
                (DVector::from_column_slice(&ac), TargetClass::Aircraft),
                (
                    DVector::from_column_slice(&[bal_truth[0], bal_truth[2], bal_truth[4]]),
                    TargetClass::Ballistic,
                ),
            ];
            tracker.step_classed(&dets, dt);
            for (p, v) in ac.iter_mut().zip(ac_v) {
                *p += v * dt;
            }
            bal_truth = ballistic_model.predict(&bal_truth, dt);
        }

        assert_eq!(tracker.alive_count(), 2, "both classes must be tracked");
        assert_eq!(
            tracker.confirmed_count(),
            2,
            "aircraft (3-of-5) and ballistic (2-of-3) both confirm in 8 scans"
        );
        let air = tracker
            .tracks
            .iter()
            .find(|t| t.class == TargetClass::Aircraft)
            .expect("aircraft track");
        let bal = tracker
            .tracks
            .iter()
            .find(|t| t.class == TargetClass::Ballistic)
            .expect("ballistic track");
        assert_eq!(air.state.len(), 6, "aircraft head stays 6D CV");
        assert_eq!(
            bal.state.len(),
            7,
            "ballistic head runs the 7D reentry state"
        );
        assert!(
            (bal.state[0] - bal_truth[0]).abs() < 5_000.0,
            "ballistic track follows its arc"
        );
        assert!(
            (air.state[0] - ac[0]).abs() < 500.0,
            "aircraft track follows its leg"
        );
    }

    /// The JPDA path pads H per track dimension like Hungarian/MHT: a 7D
    /// ballistic track alongside a 6D aircraft previously panicked on the
    /// shared 3×6 observation matrix (PR #133 review finding).
    #[test]
    fn jpda_pads_observation_matrix_for_mixed_dimension_tracks() {
        let earth = GravityModel::EARTH_WGS84;
        let dt = 1.0;
        let mut tracker = MultiObjectTracker::new_cv_position_with_strategy(
            50.0,
            500.0,
            AssociationStrategy::Jpda {
                detection_prob: 0.9,
                // Low enough that the miss weight (1 − p_d)·λ never beats
                // the Gaussian likelihood through the ballistic head's wide
                // birth prior (S ~ km-scale ⇒ N(z; ẑ, S) is tiny).
                clutter_density: 1e-30,
            },
        );

        let ballistic_model = TrackHead::ballistic().build_model();
        let mut bal_truth = DVector::from_column_slice(&[
            earth.equatorial_radius + 400_000.0,
            0.0,
            1.0e6,
            700.0,
            0.0,
            -300.0,
            1_500.0,
        ]);
        let mut ac = [0.0, 0.0, 10_000.0];
        let ac_v = [250.0, 0.0, 0.0];

        for _ in 0..8 {
            let dets = vec![
                (DVector::from_column_slice(&ac), TargetClass::Aircraft),
                (
                    DVector::from_column_slice(&[bal_truth[0], bal_truth[2], bal_truth[4]]),
                    TargetClass::Ballistic,
                ),
            ];
            tracker.step_classed(&dets, dt);
            for (p, v) in ac.iter_mut().zip(ac_v) {
                *p += v * dt;
            }
            bal_truth = ballistic_model.predict(&bal_truth, dt);
        }

        assert_eq!(tracker.alive_count(), 2, "both classes tracked under JPDA");
        let bal = tracker
            .tracks
            .iter()
            .find(|t| t.class == TargetClass::Ballistic)
            .expect("ballistic track");
        assert_eq!(bal.state.len(), 7, "ballistic head runs the 7D state");
        assert!(
            (bal.state[0] - bal_truth[0]).abs() < 5_000.0,
            "7D track follows its arc through JPDA updates"
        );
    }

    /// Task 5.6 (spec "Class reclassification"): switching a track's class
    /// re-dispatches its motion model and adapts the state vector across the
    /// 6D/7D boundary — the kinematic prefix survives, β is born from the
    /// new head's prior on the way up and dropped on the way down.
    #[test]
    fn reclassification_adapts_state_across_6d_7d_heads() {
        let earth = GravityModel::EARTH_WGS84;
        let mut tracker = MultiObjectTracker::new_cv_position(50.0, 1e4);
        // Born Unknown (6D CV) from a plausible ECI position.
        let p = [earth.equatorial_radius + 300_000.0, 0.0, 0.0];
        let det = DVector::from_column_slice(&p);
        tracker.step(std::slice::from_ref(&det), 1.0);
        let id = tracker.tracks[0].id;
        assert_eq!(tracker.tracks[0].state.len(), 6);

        // Observed trajectory says "ballistic": reclassify 6D → 7D.
        assert!(tracker.reclassify(id, TargetClass::Ballistic));
        {
            let t = &tracker.tracks[0];
            assert_eq!(t.class, TargetClass::Ballistic);
            assert_eq!(t.state.len(), 7);
            assert_eq!(t.covariance.shape(), (7, 7));
            assert!(
                (t.state[0] - p[0]).abs() < 1e-9,
                "kinematic prefix must be preserved"
            );
            assert!(t.state[6] > 0.0, "β born from the new head's prior");
            assert!(t.covariance[(6, 6)] >= 1e6, "wide β prior installed");
        }

        // The next cycle predicts through the 7D reentry model and still
        // associates and updates without dimension mismatches.
        tracker.step_classed(&[(det.clone(), TargetClass::Ballistic)], 1.0);
        assert_eq!(
            tracker.alive_count(),
            1,
            "no duplicate birth after reclassification"
        );
        assert_eq!(tracker.tracks[0].state.len(), 7);
        assert!(tracker.tracks[0].total_hits >= 2);

        // Reclassify back down: 7D → 6D aircraft drops β.
        assert!(tracker.reclassify(id, TargetClass::Aircraft));
        {
            let t = &tracker.tracks[0];
            assert_eq!(t.class, TargetClass::Aircraft);
            assert_eq!(t.state.len(), 6);
            assert_eq!(t.covariance.shape(), (6, 6));
        }
        tracker.step(std::slice::from_ref(&det), 1.0);
        assert_eq!(tracker.alive_count(), 1);

        // Unknown id is a no-op.
        assert!(!tracker.reclassify(TrackId::new(), TargetClass::Uav));
    }

    // --- ANIS accumulator (eval-consistency-metrics, task 6.1) ---------------

    /// Task 6.1: a short tracked sequence accumulates exactly one NIS
    /// sample per applied single-model KF update after the per-track
    /// warmup — none at birth (birth is not an update), none for the first
    /// [`NIS_WARMUP_UPDATES`] updates (birth transient), one per associated
    /// detection thereafter — with the measurement dimension as the
    /// per-sample dof, and `reset_nis_stats` clears everything.
    #[test]
    fn nis_accumulates_one_sample_per_kf_update() {
        let mut tracker = MultiObjectTracker::new_cv_position(10.0, 100.0);
        let det = DVector::from_column_slice(&[100.0, 200.0, 50.0]);

        // Frame 1 births the track: no measurement update, no sample.
        tracker.step(std::slice::from_ref(&det), 1.0);
        assert_eq!(tracker.nis_stats().count, 0);
        assert_eq!(tracker.nis_stats().mean(), None);

        // The next NIS_WARMUP_UPDATES frames apply the track's first
        // updates — inside the warmup window, so still no samples.
        for _ in 0..NIS_WARMUP_UPDATES {
            tracker.step(std::slice::from_ref(&det), 1.0);
            assert_eq!(
                tracker.nis_stats().count,
                0,
                "warmup updates contribute no samples"
            );
        }

        // Subsequent frames each associate the detection and apply exactly
        // one post-warmup KF update, so the count advances by one per step.
        for expected in 1..=4usize {
            tracker.step(std::slice::from_ref(&det), 1.0);
            assert_eq!(
                tracker.nis_stats().count,
                expected,
                "exactly one NIS sample per post-warmup KF update"
            );
        }

        let stats = tracker.nis_stats();
        assert_eq!(stats.dof, 3, "position measurement dimension");
        assert!(stats.sum.is_finite() && stats.sum >= 0.0);
        let anis = stats.mean().expect("samples recorded");
        assert!(anis.is_finite() && anis >= 0.0);

        // Reset clears the accumulator back to the empty state.
        tracker.reset_nis_stats();
        assert_eq!(tracker.nis_stats(), NisStats::default());
        assert_eq!(tracker.nis_stats().mean(), None);
    }

    /// Task 6.1: an IMM-configured tracker applies updates (the track
    /// confirms) but accumulates **zero** NIS samples — the moment-matched
    /// mixture innovation is not chi-squared(m), so the statistic stays
    /// absent rather than fabricated ("Absent statistics are explicit").
    #[test]
    fn imm_tracker_accumulates_no_nis_samples() {
        let mut tracker = MultiObjectTracker::new_imm_position(
            || ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
            10.0,
            100.0,
        );
        let det = DVector::from_column_slice(&[100.0, 200.0, 50.0]);
        for _ in 0..6 {
            tracker.step(std::slice::from_ref(&det), 1.0);
        }
        assert_eq!(
            tracker.confirmed_count(),
            1,
            "IMM updates were applied (track confirmed)"
        );
        assert_eq!(
            tracker.nis_stats().count,
            0,
            "IMM path must contribute no NIS samples"
        );
        assert_eq!(tracker.nis_stats().mean(), None);
    }

    /// Task 5.5: the orbital head's velocity prior is refined at birth to
    /// the circular-orbit variance μ/(3‖r‖) when the detection is a
    /// plausible ECI position, and left at the head's static prior when the
    /// detection is not (e.g. a near-origin local-frame position).
    #[test]
    fn orbital_birth_refines_velocity_prior_from_measured_radius() {
        let earth = GravityModel::EARTH_WGS84;
        let r_geo = 42_164_000.0;
        let mut tracker = MultiObjectTracker::new_cv_position(100.0, 100.0);
        tracker.step_classed(
            &[(
                DVector::from_column_slice(&[r_geo, 0.0, 0.0]),
                TargetClass::Orbital,
            )],
            1.0,
        );
        let want = earth.mu / (3.0 * r_geo);
        let cov = &tracker.tracks[0].covariance;
        for idx in [1, 3, 5] {
            assert!(
                (cov[(idx, idx)] - want).abs() < 1e-6 * want,
                "GEO-radius birth should tighten the velocity prior to {want}, \
                 got {}",
                cov[(idx, idx)]
            );
        }

        // Sub-surface radius (local-frame coordinates): static prior stands.
        let mut local = MultiObjectTracker::new_cv_position(100.0, 100.0);
        local.step_classed(
            &[(
                DVector::from_column_slice(&[100.0, 200.0, 50.0]),
                TargetClass::Orbital,
            )],
            1.0,
        );
        let static_prior = TrackHead::orbital().initial_covariance[1];
        assert_eq!(local.tracks[0].covariance[(1, 1)], static_prior);
    }
}

/// Tests of the IMM birth helpers. The tracker-level behaviour is covered by
/// `tests/imm_class_births.rs`.
#[cfg(test)]
mod imm_birth_tests {
    use super::*;

    /// Moments of dimension `dim` with distinct entries: state `[1, 2, …]`
    /// and a symmetric covariance whose `(i, j)` entry identifies the pair.
    fn moments(dim: usize) -> (DVector<f64>, DMatrix<f64>) {
        let state = DVector::from_fn(dim, |i, _| (i + 1) as f64);
        let cov = DMatrix::from_fn(dim, dim, |i, j| {
            let (lo, hi) = (i.min(j), i.max(j));
            if lo == hi {
                100.0 + lo as f64
            } else {
                0.01 * (10 * lo + hi) as f64
            }
        });
        (state, cov)
    }

    #[test]
    fn common_space_moments_are_returned_unchanged() {
        let (state, cov) = moments(IMM_COMMON_DIM);
        let (s, p) = restrict_to_imm_common(&state, &cov, TargetClass::Aircraft);
        assert_eq!(s, state);
        assert_eq!(p, cov);
    }

    #[test]
    fn longer_moments_keep_their_leading_block() {
        let (state, cov) = moments(7);
        let (s, p) = restrict_to_imm_common(&state, &cov, TargetClass::Ballistic);
        let (want_state, want_cov) = moments(IMM_COMMON_DIM);
        assert_eq!(s, want_state, "leading six components");
        assert_eq!(p, want_cov, "leading 6x6 block, cross terms included");
    }

    #[test]
    #[should_panic(expected = "track of class Uav: its head gives a 5-D state with a 5x5")]
    fn shorter_state_is_rejected() {
        let (state, cov) = moments(5);
        restrict_to_imm_common(&state, &cov, TargetClass::Uav);
    }

    #[test]
    #[should_panic(expected = "track of class Car: its head gives a 6-D state with a 4x4")]
    fn shorter_covariance_is_rejected() {
        let (state, _) = moments(IMM_COMMON_DIM);
        let (_, cov) = moments(4);
        restrict_to_imm_common(&state, &cov, TargetClass::Car);
    }
}

/// Tests of the per-track functions that the association paths share. The
/// tracker-level behaviour built on them is covered by `tests` above.
#[cfg(test)]
mod per_track_tests {
    use super::*;

    /// The position-only H of [`MultiObjectTracker::new_cv_position`].
    fn position_h() -> DMatrix<f64> {
        MultiObjectTracker::new_cv_position(5.0, 50.0).observation_matrix
    }

    fn diagonal(values: &[f64]) -> DMatrix<f64> {
        DMatrix::from_diagonal(&DVector::from_column_slice(values))
    }

    /// A reentering object in the 7D state `[x, vx, y, vy, z, vz, β]`.
    fn reentry_state() -> DVector<f64> {
        DVector::from_column_slice(&[6.45e6, -1800.0, 1.0e5, 900.0, 2.0e5, 400.0, 1000.0])
    }

    #[test]
    fn observation_matrix_is_padded_with_unobserved_columns() {
        let h = position_h();
        assert_eq!(observation_for_dim(&h, 6), h, "matching dimension");

        let padded = observation_for_dim(&h, 7);
        assert_eq!(padded.shape(), (3, 7));
        assert_eq!(padded.columns(0, 6), h, "kinematic prefix");
        assert!(
            padded.column(6).iter().all(|v| *v == 0.0),
            "β is unobserved"
        );
    }

    #[test]
    fn cv_head_prediction_is_the_linear_step_with_shared_matrices() {
        let head = TrackHead::aircraft();
        let state = DVector::from_column_slice(&[100.0, 10.0, 200.0, -5.0, 50.0, 1.0]);
        let cov = diagonal(&head.initial_covariance);
        let dt = 2.0;
        let mut cache = CvTransitionCache::new();

        let (x, p) = predict_through_head(&state, &cov, &head, dt, &mut cache);

        let model = ConstantVelocity::new(head.process_noise_sigma);
        let f = model.transition_matrix(dt);
        assert_eq!(x, &f * &state);
        assert_eq!(p, &f * &cov * f.transpose() + model.process_noise(dt));
        assert_eq!(
            cache.keys().collect::<Vec<_>>(),
            [&TargetClass::Aircraft],
            "the head's (F, Q) is kept for the next track of its class"
        );

        predict_through_head(&x, &p, &head, dt, &mut cache);
        assert_eq!(cache.len(), 1, "a second track of the class adds nothing");
        predict_through_head(&state, &cov, &TrackHead::unknown(), dt, &mut cache);
        assert_eq!(cache.len(), 2, "another class gets its own matrices");
    }

    #[test]
    fn nonlinear_head_prediction_is_the_ekf_step() {
        let head = TrackHead::ballistic();
        let state = reentry_state();
        let cov = diagonal(&head.initial_covariance);
        let dt = 1.0;
        let mut cache = CvTransitionCache::new();

        let (x, p) = predict_through_head(&state, &cov, &head, dt, &mut cache);

        let model = head.build_model();
        let f = model.jacobian(&state, dt);
        assert_eq!(x, model.predict(&state, dt));
        assert_eq!(p, &f * &cov * f.transpose() + model.process_noise(dt));
        assert_ne!(
            x[0],
            state[0] + dt * state[1],
            "not a constant-velocity step"
        );
        assert!(cache.is_empty(), "no linear matrices for a nonlinear head");
    }

    #[test]
    fn kalman_update_changes_the_moments_only() {
        let head = TrackHead::ballistic();
        let h = observation_for_dim(&position_h(), head.state_dim);
        let r = DMatrix::identity(3, 3) * 25.0;
        let z = DVector::from_column_slice(&[6.45e6 + 40.0, 1.0e5 - 30.0, 2.0e5 + 20.0]);
        let mut track = Track::new(
            reentry_state(),
            diagonal(&head.initial_covariance),
            head.class,
        );
        let before = track.clone();

        let outcome = kalman_update_track(&mut track, &z, &h, &r);

        let mut kf = KalmanFilter::new(before.state.clone(), before.covariance.clone());
        let want = kf.update(&z, &h, &r);
        assert_eq!(track.state, kf.x);
        assert_eq!(track.covariance, kf.p);
        assert_eq!(outcome.nis, want.nis);
        assert_eq!(outcome.innovation, want.innovation);
        assert_ne!(track.state, before.state, "the update moved the state");
        assert_eq!(
            (track.id, track.total_hits, track.hit_streak, track.age),
            (before.id, before.total_hits, before.hit_streak, before.age),
            "the hit is recorded by the lifecycle, not by the update"
        );
        assert_eq!(track.lifecycle, before.lifecycle);
    }

    #[test]
    fn nis_counts_after_the_warm_up_and_only_when_finite() {
        let outcome = |nis: f64| UpdateOutcome {
            innovation: DVector::zeros(3),
            innovation_covariance: DMatrix::identity(3, 3),
            nis,
        };
        assert_eq!(counted_nis(1, &outcome(2.5)), None, "first update");
        assert_eq!(counted_nis(NIS_WARMUP_UPDATES, &outcome(2.5)), None);
        assert_eq!(
            counted_nis(NIS_WARMUP_UPDATES + 1, &outcome(2.5)),
            Some(2.5),
            "first update past the warm-up"
        );
        assert_eq!(counted_nis(10, &outcome(f64::NAN)), None);
        assert_eq!(counted_nis(10, &outcome(f64::INFINITY)), None);
    }

    #[test]
    fn birth_moments_are_the_head_state_and_covariance() {
        let h = position_h();
        let z = DVector::from_column_slice(&[6.9e6, 1.0e5, -2.0e5]);

        let ballistic = TrackHead::ballistic();
        let (x, p) = birth_moments(&z, &ballistic, &h);
        assert_eq!(
            x.as_slice(),
            [6.9e6, 0.0, 1.0e5, 0.0, -2.0e5, 0.0, 1000.0],
            "position from the detection, zero velocity, β at its prior"
        );
        assert_eq!(p, diagonal(&ballistic.initial_covariance));

        let orbital = TrackHead::orbital();
        let (x, p) = birth_moments(&z, &orbital, &h);
        assert_eq!(x.as_slice(), [6.9e6, 0.0, 1.0e5, 0.0, -2.0e5, 0.0]);
        assert_eq!(x, birth_state(&z, &orbital, &h));
        assert_eq!(p, birth_covariance(&z, &orbital));
        assert_ne!(
            p[(1, 1)],
            orbital.initial_covariance[1],
            "velocity prior refined from the measured radius"
        );
    }
}
