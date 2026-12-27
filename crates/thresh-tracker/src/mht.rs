//! The tracker's side of multi-hypothesis tracking.
//!
//! [`MhtForest`] is generic over the tracks. [`ScanModel`] gives it the
//! tracker's own: prediction through the class heads, the Kalman update,
//! births and the lifecycle policies, all through the functions that Hungarian
//! association uses. A track therefore behaves the same under both
//! strategies, except for the position covariance it is born with (see
//! [`ScanModel::birth`]).
//!
//! [`Hypotheses`] owns the clusters of hypotheses of an MHT tracker together
//! with what the tracker reports from them: the tracks of the best hypothesis,
//! their histories and the innovation statistics.
//!
//! The checks of the MHT configuration are here as well.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::num::NonZeroUsize;
use std::rc::Rc;

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
use thresh_association::mht::{
    Innovation, Leaf, MhtCluster, MhtForest, MhtTreeConfig, ScanRecord, TrackKey, TrackModel,
};
use thresh_core::track::{TargetClass, TrackId, TrackState};

use crate::heads::HeadRegistry;
use crate::lifecycle::update_lifecycle;
use crate::track::Track;
use crate::tracker::{
    CvTransitionCache, NisStats, birth_moments, counted_nis, kalman_update_track,
    observation_for_dim, observes, predict_through_head,
};

/// One track of one hypothesis after a scan: the state type of the forest.
#[derive(Debug, Clone)]
pub(crate) struct MhtTrack {
    /// The track, with an empty [`Track::history`]. Hypotheses that share a
    /// track's past share this value, so a history in it would be copied at
    /// every scan. The tracker keeps the reported history per ID instead.
    pub(crate) track: Track,
    /// NIS of the update that produced this state, if it is a sample for
    /// [`NisStats`]. `None` after a birth, after a miss, and after an update
    /// that [`counted_nis`] excludes.
    pub(crate) counted_nis: Option<f64>,
}

/// A track predicted to the time of the scan, with what every detection
/// compared with it needs.
pub(crate) struct PredictedTrack {
    /// The track with predicted moments. Its lifecycle counters are still
    /// those before the scan.
    track: Track,
    /// The tracker's H padded to the track's state dimension.
    observation: DMatrix<f64>,
    predicted_measurement: DVector<f64>,
    /// `None` if the innovation covariance is not positive definite, or
    /// cannot be inverted by the Kalman update. No detection can then be
    /// assigned to the track.
    likelihood: Option<InnovationLikelihood>,
}

/// The Gaussian of a predicted measurement, factored once per prediction.
struct InnovationLikelihood {
    /// Cholesky factor of the innovation covariance S.
    factor: Cholesky<f64, Dyn>,
    /// `−½ (m ln 2π + ln det S)`, the log density at a zero residual.
    log_peak: f64,
    /// For each component of the residual, a square above which the detection
    /// is outside the gate whatever the other components are.
    largest_squares: DVector<f64>,
}

/// Widens the test of single components, so that rounding cannot make it
/// reject a detection that the full distance would place on the gate.
const COMPONENT_GATE_MARGIN: f64 = 1.0 + 1e-9;

impl InnovationLikelihood {
    /// `None` if `innovation_covariance` has no Cholesky factor, or if the
    /// Kalman update could not invert it.
    ///
    /// The two can disagree. The update takes S⁻¹ with `try_inverse`, which
    /// for a 3×3 matrix tests the determinant. With variances of about
    /// 1e-108 and below, that product underflows to 0 although the factor
    /// still exists.
    /// The update forms S by the same expression from the same values, so the
    /// test here gives the answer it will get, and a track that the update
    /// would panic on is unassignable instead.
    fn new(innovation_covariance: DMatrix<f64>, gate: f64) -> Option<Self> {
        let dim = innovation_covariance.nrows() as f64;
        let largest_squares = innovation_covariance
            .diagonal()
            .map(|variance| gate * COMPONENT_GATE_MARGIN * variance);
        innovation_covariance.clone().try_inverse()?;
        let factor = Cholesky::new(innovation_covariance)?;
        let log_peak = -0.5 * (dim * (2.0 * PI).ln() + factor.ln_determinant());
        Some(Self {
            factor,
            log_peak,
            largest_squares,
        })
    }

    /// Whether one component of the residual alone places the detection
    /// outside the gate. That holds if `rᵢ² > gate · Sᵢᵢ`, because
    /// `rᵀS⁻¹r ≥ rᵢ² / Sᵢᵢ`.
    ///
    /// In a large scene nearly every pair of a track and a detection is far
    /// apart, and this decides it without an allocation or a solve. `false`
    /// decides nothing. It is the answer for a NaN, for an infinite gate and
    /// for a detection of another length than the prediction.
    fn component_exceeds_gate(&self, position: &DVector<f64>, predicted: &DVector<f64>) -> bool {
        let residuals = position.iter().zip(predicted).map(|(z, p)| z - p);
        position.len() == predicted.len()
            && residuals
                .zip(&self.largest_squares)
                .any(|(residual, largest)| residual * residual > *largest)
    }

    fn evaluate(&self, residual: &DVector<f64>) -> Innovation {
        let d2 = residual.dot(&self.factor.solve(residual));
        Innovation {
            d2,
            log_density: self.log_peak - 0.5 * d2,
        }
    }
}

/// The tracker's tracks as the hypotheses see them during one scan.
///
/// A model is valid for one scan only: it fixes the time step and the gate, and
/// it caches transition matrices that depend on the step and on the registry.
pub(crate) struct ScanModel<'a> {
    heads: &'a HeadRegistry,
    observation_matrix: &'a DMatrix<f64>,
    measurement_noise: &'a DMatrix<f64>,
    dt: f64,
    gate: f64,
    /// The forest predicts through a shared reference.
    cv_cache: RefCell<CvTransitionCache>,
}

impl<'a> ScanModel<'a> {
    /// A model for one scan, `dt` after the previous one. `gate` is the largest
    /// squared Mahalanobis distance of an assignment.
    pub(crate) fn new(
        heads: &'a HeadRegistry,
        observation_matrix: &'a DMatrix<f64>,
        measurement_noise: &'a DMatrix<f64>,
        dt: f64,
        gate: f64,
    ) -> Self {
        Self {
            heads,
            observation_matrix,
            measurement_noise,
            dt,
            gate,
            cv_cache: RefCell::new(CvTransitionCache::new()),
        }
    }

    /// Applies the lifecycle policies of the track's class to one scan and
    /// wraps the result as the state of a hypothesis.
    fn close_scan(&self, mut track: Track, detected: bool, counted_nis: Option<f64>) -> MhtTrack {
        let head = self.heads.get(track.class);
        update_lifecycle(&mut track, detected, &head.confirmation, &head.deletion);
        // The lifecycle step has just pushed the state. Setting `max_history`
        // to 0 instead would make the next step remove from an empty list.
        track.history.clear();
        MhtTrack { track, counted_nis }
    }
}

impl TrackModel for ScanModel<'_> {
    type State = MhtTrack;
    type Prediction = PredictedTrack;
    /// A position and the class of the track it would start.
    type Detection = (DVector<f64>, TargetClass);

    fn predict(&self, state: &MhtTrack) -> PredictedTrack {
        let head = self.heads.get(state.track.class);
        let (predicted_state, predicted_covariance) = predict_through_head(
            &state.track.state,
            &state.track.covariance,
            head,
            self.dt,
            &mut self.cv_cache.borrow_mut(),
        );
        let observation = observation_for_dim(self.observation_matrix, predicted_state.len());
        let predicted_measurement = &observation * &predicted_state;
        let innovation_covariance =
            &observation * &predicted_covariance * observation.transpose() + self.measurement_noise;
        let mut track = state.track.clone();
        track.state = predicted_state;
        track.covariance = predicted_covariance;
        PredictedTrack {
            track,
            observation,
            predicted_measurement,
            likelihood: InnovationLikelihood::new(innovation_covariance, self.gate),
        }
    }

    /// Also `None` for some detections outside the gate, see
    /// [`InnovationLikelihood::component_exceeds_gate`]. The forest applies the
    /// gate to the others.
    fn innovation(
        &self,
        prediction: &PredictedTrack,
        (position, _): &Self::Detection,
    ) -> Option<Innovation> {
        let likelihood = prediction.likelihood.as_ref()?;
        let predicted = &prediction.predicted_measurement;
        if likelihood.component_exceeds_gate(position, predicted) {
            return None;
        }
        Some(likelihood.evaluate(&(position - predicted)))
    }

    /// The forest asks for this only after [`Self::innovation`] returned a
    /// value, and [`InnovationLikelihood::new`] gives none unless the inverse
    /// of S that the update takes exists.
    fn update(&self, prediction: &PredictedTrack, (position, _): &Self::Detection) -> MhtTrack {
        let mut track = prediction.track.clone();
        let outcome = kalman_update_track(
            &mut track,
            position,
            &prediction.observation,
            self.measurement_noise,
        );
        // Before the lifecycle counts this hit, as the warm-up rule expects.
        let nis = counted_nis(track.total_hits, &outcome);
        self.close_scan(track, true, nis)
    }

    fn miss(&self, prediction: &PredictedTrack) -> MhtTrack {
        self.close_scan(prediction.track.clone(), false, None)
    }

    /// A new track of the detection's class, or `None` if a component of the
    /// position is not finite.
    ///
    /// The state and the covariance are those of a Hungarian birth, except
    /// that the measured components get the measurement-noise covariance
    /// instead of the head's prior. The birth density is uniform over
    /// position, and one measurement under a uniform prior leaves exactly the
    /// measurement noise. The head's wider value would lower the score of the
    /// track's second detection so far that the window commits the first as a
    /// false alarm.
    ///
    /// Every call issues a new [`TrackId`]. The forest calls this once per
    /// detection and scan and shares the result, so all hypotheses that start
    /// a track from one detection report one ID.
    fn birth(&self, (position, class): &Self::Detection) -> Option<MhtTrack> {
        if !position.iter().all(|component| component.is_finite()) {
            return None;
        }
        let head = self.heads.get(*class);
        let (state, mut covariance) = birth_moments(position, head, self.observation_matrix);
        let observation = observation_for_dim(self.observation_matrix, head.state_dim);
        let measured = measured_components(&observation, position.len(), head.state_dim);
        set_measured_covariance(&mut covariance, &measured, self.measurement_noise);
        Some(MhtTrack {
            track: Track::new(state, covariance, *class),
            counted_nis: None,
        })
    }

    fn is_retired(&self, state: &MhtTrack) -> bool {
        state.track.lifecycle == TrackState::Deleted
    }
}

/// The hypotheses of an MHT tracker, and what the tracker keeps beside them
/// between scans.
///
/// The forest holds one ranked list of hypotheses, each with its own track
/// states, for every independent cluster of tracks and detections. The best
/// hypothesis for the scene is the first of every cluster, and the tracker
/// reports its tracks. What cannot be read from the current hypotheses is kept
/// here: the history of each reported track, and the innovation statistics of
/// the scans that have left the window.
pub(crate) struct Hypotheses {
    forest: MhtForest<MhtTrack>,
    /// States reported for each track that a hypothesis still holds, oldest
    /// first. The forest's states carry no history, see [`MhtTrack::track`].
    /// Only looked up by ID, so the map's order never reaches the output.
    histories: HashMap<TrackId, Vec<DVector<f64>>>,
    /// Samples of the committed scans since the last reset. Its `dof` is not
    /// used: [`Self::nis_stats`] sets it.
    committed_nis: NisStats,
    /// Number of the scan at which the statistics were last reset. Records up
    /// to it are not counted.
    nis_reset_scan: usize,
}

impl Hypotheses {
    /// No tracks and no scans yet, with these parameters of
    /// [`AssociationStrategy::Mht`](crate::tracker::AssociationStrategy::Mht).
    ///
    /// # Errors
    ///
    /// If [`validate_parameters`] rejects them.
    pub(crate) fn new(
        n_scan: usize,
        k_best: usize,
        detection_prob: f64,
        clutter_density: f64,
        birth_density: f64,
    ) -> Result<Self, String> {
        // Checked first: in the forest's configuration a depth or a limit of 0
        // would mean "none", and a birth density of 0 "no births".
        validate_parameters(
            n_scan,
            k_best,
            detection_prob,
            clutter_density,
            birth_density,
        )?;
        let config = MhtTreeConfig {
            detection_prob,
            false_alarm_density: clutter_density,
            birth_density,
            n_scan: NonZeroUsize::new(n_scan),
            k_best: NonZeroUsize::new(k_best),
        };
        Ok(Self {
            forest: MhtForest::new(config, Vec::new())?,
            histories: HashMap::new(),
            committed_nis: NisStats::default(),
            nis_reset_scan: 0,
        })
    }

    /// Processes one scan and returns the tracks to report: those of the
    /// best hypothesis, sorted by ID, each with its history.
    pub(crate) fn step(
        &mut self,
        model: &ScanModel<'_>,
        detections: &[(DVector<f64>, TargetClass)],
    ) -> Vec<Track> {
        let committed = self.forest.step(model, detections, Some(model.gate));
        if let Some(record) = committed.filter(|record| record.scan > self.nis_reset_scan) {
            add_nis_samples(&mut self.committed_nis, &record);
        }
        let tracks = self.publish();
        self.drop_histories_of_ended_tracks();
        tracks
    }

    /// The tracks of the best hypothesis, sorted by ID. Each takes its
    /// history from the states reported for its ID so far, this one included.
    fn publish(&mut self) -> Vec<Track> {
        let best = self.best().flat_map(Leaf::tracks);
        let mut tracks: Vec<Track> = best.map(|(_, state)| state.track.clone()).collect();
        tracks.sort_by_key(|track| track.id.0);
        for track in &mut tracks {
            let history = self.histories.entry(track.id).or_default();
            extend_history(history, track);
            track.history.clone_from(history);
        }
        tracks
    }

    /// Forgets the history of every ID that no hypothesis of any cluster holds.
    /// Such a track cannot return: a hypothesis takes its tracks from its
    /// parents.
    fn drop_histories_of_ended_tracks(&mut self) {
        if self.histories.is_empty() {
            return;
        }
        let held: HashSet<TrackId> = self.held_tracks().map(|(_, s)| s.track.id).collect();
        self.histories.retain(|id, _| held.contains(id));
    }

    /// Applies `edit` to track `id` in every hypothesis that holds it, and
    /// returns whether any does.
    ///
    /// The records of past scans keep the states they had, so the innovation
    /// statistics do not change.
    pub(crate) fn edit_track(&mut self, id: TrackId, mut edit: impl FnMut(&mut Track)) -> bool {
        let holder = self.held_tracks().find(|(_, state)| state.track.id == id);
        let Some(&(key, _)) = holder else {
            return false;
        };
        self.forest.edit_track(key, |state| {
            let mut edited = state.clone();
            edit(&mut edited.track);
            edited
        })
    }

    /// The updates on the association history of the best hypothesis since
    /// the last reset: those of the committed scans, plus those in the windows
    /// of its parts, one from each cluster.
    ///
    /// Both parts are read from the scan records. An update therefore counts
    /// from the scan at which its history becomes the best one, even if that
    /// is later than the update, and it still counts after its track ended.
    /// Adding the newest update of the best hypothesis at each scan would
    /// miss the former.
    ///
    /// `measurement_dim` is reported as the degrees of freedom of a sample.
    pub(crate) fn nis_stats(&self, measurement_dim: usize) -> NisStats {
        let mut stats = self.committed_nis;
        for record in self.best().flat_map(Leaf::window) {
            if record.scan > self.nis_reset_scan {
                add_nis_samples(&mut stats, record);
            }
        }
        stats.dof = if stats.count > 0 { measurement_dim } else { 0 };
        stats
    }

    /// Empties the statistics. Only updates of later scans count from here
    /// on, also those of a hypothesis that becomes the best one later.
    pub(crate) fn reset_nis_stats(&mut self) {
        self.committed_nis = NisStats::default();
        // Not the newest record of a window: a scene without tracks and
        // detections has no cluster, and so no window.
        self.nis_reset_scan = self.forest.scan();
    }

    /// The highest-scoring hypothesis for the scene, in parts: the first
    /// hypothesis of every cluster.
    fn best(&self) -> impl Iterator<Item = &Leaf<MhtTrack>> {
        let clusters = self.forest.clusters().iter();
        clusters.filter_map(|cluster| cluster.leaves().first())
    }

    /// Every kept hypothesis of every cluster.
    fn leaves(&self) -> impl Iterator<Item = &Leaf<MhtTrack>> {
        self.forest.clusters().iter().flat_map(MhtCluster::leaves)
    }

    /// Every track of every hypothesis. A track that several hypotheses hold
    /// appears once for each.
    fn held_tracks(&self) -> impl Iterator<Item = &(TrackKey, Rc<MhtTrack>)> {
        self.leaves().flat_map(Leaf::tracks)
    }
}

/// Appends the reported state of `track` to the history of its ID and
/// shortens the history to the track's limit.
///
/// A birth is no entry, as under the other strategies, where
/// [`Track::advance`] records the state after each later scan.
fn extend_history(history: &mut Vec<DVector<f64>>, track: &Track) {
    if track.age > 1 {
        history.push(track.state.clone());
    }
    let excess = history.len().saturating_sub(track.max_history);
    history.drain(..excess);
}

/// Adds the samples of one scan of one hypothesis: the counted updates of
/// the tracks that existed before the scan.
fn add_nis_samples(stats: &mut NisStats, record: &ScanRecord<MhtTrack>) {
    for nis in record.tracks.iter().filter_map(|t| t.state.counted_nis) {
        stats.sum += nis;
        stats.count += 1;
    }
}

/// Pairs of a measurement row and the state component that a birth takes
/// from it, for a detection with `detection_len` components and a state with
/// `state_dim`.
fn measured_components(
    observation: &DMatrix<f64>,
    detection_len: usize,
    state_dim: usize,
) -> Vec<(usize, usize)> {
    let rows = detection_len.min(observation.nrows());
    let components = state_dim.min(observation.ncols());
    (0..rows)
        .flat_map(|row| (0..components).map(move |component| (row, component)))
        .filter(|&(row, component)| observes(observation, row, component))
        .collect()
}

/// Replaces the covariance block of the measured components with the
/// measurement noise of their rows. The other entries keep the head's prior,
/// which has no correlation between the two groups.
fn set_measured_covariance(
    covariance: &mut DMatrix<f64>,
    measured: &[(usize, usize)],
    measurement_noise: &DMatrix<f64>,
) {
    for &(row_a, component_a) in measured {
        for &(row_b, component_b) in measured {
            covariance[(component_a, component_b)] = measurement_noise[(row_a, row_b)];
        }
    }
}

/// Checks the parameters of
/// [`AssociationStrategy::Mht`](crate::tracker::AssociationStrategy::Mht).
///
/// The birth density must be positive although the forest accepts 0: an MHT
/// tracker has no other way to start a track.
pub(crate) fn validate_parameters(
    n_scan: usize,
    k_best: usize,
    detection_prob: f64,
    clutter_density: f64,
    birth_density: f64,
) -> Result<(), String> {
    if n_scan == 0 {
        return Err(format!("n_scan must be at least 1, got {n_scan}"));
    }
    if k_best == 0 {
        return Err(format!("k_best must be at least 1, got {k_best}"));
    }
    if !(detection_prob > 0.0 && detection_prob < 1.0) {
        return Err(format!(
            "detection_prob must be greater than 0 and less than 1, got {detection_prob}"
        ));
    }
    require_finite_positive("clutter_density", clutter_density)?;
    require_finite_positive("birth_density", birth_density)
}

/// Checks the two constructor arguments that an MHT tracker depends on and
/// that the strategy value does not contain.
///
/// A NaN or negative gate would make every assignment infeasible, and a NaN
/// noise would do the same through the innovation covariance: no track and
/// no error. A noise of 0 would give births a singular covariance.
///
/// The tracker works with the square of the noise, the variance. A finite
/// and positive noise whose square underflows to 0 or overflows to infinity
/// would have those same effects, so it is refused as well.
pub(crate) fn validate_gate_and_noise(
    gate_threshold: f64,
    measurement_noise_sigma: f64,
) -> Result<(), String> {
    if gate_threshold.is_nan() || gate_threshold <= 0.0 {
        return Err(format!(
            "gate_threshold must be positive (infinity means no gate), got {gate_threshold}"
        ));
    }
    require_finite_positive("measurement_noise_sigma", measurement_noise_sigma)?;
    let variance = measurement_noise_sigma * measurement_noise_sigma;
    if variance.is_finite() && variance > 0.0 {
        return Ok(());
    }
    Err(format!(
        "measurement_noise_sigma must have a finite and positive square, got \
         {measurement_noise_sigma:e}"
    ))
}

fn require_finite_positive(name: &str, value: f64) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        return Ok(());
    }
    Err(format!("{name} must be finite and positive, got {value}"))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use thresh_association::mht::{DetectionLabel, MhtTree, TrackEvent};
    use thresh_filter::imm::ImmConfig;
    use thresh_filter::models::cv::ConstantVelocity;
    use thresh_filter::traits::{LinearModel, MotionModel};

    use super::*;
    use crate::heads::{HeadModel, TrackHead};
    use crate::tracker::{AssociationStrategy, MultiObjectTracker};

    type Detection = (DVector<f64>, TargetClass);

    /// What a tracker lends to its model: the registry, H and R.
    struct Fixture {
        heads: HeadRegistry,
        h: DMatrix<f64>,
        r: DMatrix<f64>,
    }

    impl Fixture {
        /// Position measurements `[x, y, z]` with `sigma` metres of noise.
        fn new(sigma: f64) -> Self {
            let mut h = DMatrix::zeros(3, 6);
            for row in 0..3 {
                h[(row, 2 * row)] = 1.0;
            }
            Self {
                heads: HeadRegistry::default(),
                h,
                r: DMatrix::identity(3, 3) * (sigma * sigma),
            }
        }

        /// A model without a gate.
        fn model(&self, dt: f64) -> ScanModel<'_> {
            self.gated_model(dt, f64::INFINITY)
        }

        fn gated_model(&self, dt: f64, gate: f64) -> ScanModel<'_> {
            ScanModel::new(&self.heads, &self.h, &self.r, dt, gate)
        }
    }

    fn detection(position: [f64; 3], class: TargetClass) -> Detection {
        (DVector::from_column_slice(&position), class)
    }

    /// The settings of the spec's clean target.
    fn clean_target_config() -> MhtTreeConfig {
        MhtTreeConfig {
            detection_prob: 0.9,
            false_alarm_density: 1e-6,
            birth_density: 1e-7,
            n_scan: NonZeroUsize::new(3),
            k_best: NonZeroUsize::new(50),
        }
    }

    const POSITION_COMPONENTS: [usize; 3] = [0, 2, 4];

    /// Spec "Birth state under multi-hypothesis tracking": the measured
    /// components get R, and everything else is the Hungarian birth. Covers
    /// the 7-D ballistic head, whose β is born at its own prior, and the
    /// orbital head, whose velocity variance depends on the measured radius.
    #[test]
    fn birth_has_measurement_noise_on_the_measured_components() {
        let fixture = Fixture::new(5.0);
        let model = fixture.model(1.0);
        let cases = [
            (TargetClass::Unknown, [100.0, 200.0, 50.0]),
            (TargetClass::Ballistic, [3.0e5, -2.0e5, 8.0e4]),
            (TargetClass::Orbital, [7.0e6, 1.0e5, -2.0e5]),
        ];
        for (class, position) in cases {
            let head = fixture.heads.get(class);
            let z = detection(position, class);
            let (hungarian_state, hungarian_cov) = birth_moments(&z.0, head, &fixture.h);

            let born = model.birth(&z).expect("a finite detection starts a track");

            assert_eq!(born.track.class, class);
            assert_eq!(born.track.state, hungarian_state, "{class:?} state");
            assert_eq!(born.counted_nis, None, "{class:?}: a birth is no update");
            assert_eq!(born.track.total_hits, 1, "{class:?}");
            let mut expected = hungarian_cov;
            for row in POSITION_COMPONENTS {
                for column in POSITION_COMPONENTS {
                    expected[(row, column)] = if row == column { 25.0 } else { 0.0 };
                }
            }
            assert_eq!(born.track.covariance, expected, "{class:?} covariance");
        }
    }

    /// The parts of the births above that the loop cannot tell from a head
    /// default: β and its variance, and the radius-dependent orbital velocity
    /// variance.
    #[test]
    fn birth_keeps_the_head_specific_unmeasured_components() {
        let fixture = Fixture::new(5.0);
        let model = fixture.model(1.0);

        let ballistic = model
            .birth(&detection([3.0e5, -2.0e5, 8.0e4], TargetClass::Ballistic))
            .expect("birth")
            .track;
        assert_eq!(ballistic.state.len(), 7);
        assert_eq!(ballistic.state[6], 1000.0, "β starts at the head's value");
        assert_eq!(ballistic.covariance[(6, 6)], 1.0e7);
        assert_eq!(ballistic.covariance[(1, 1)], 1.0e7, "velocity prior");

        let orbital = model
            .birth(&detection([7.0e6, 0.0, 0.0], TargetClass::Orbital))
            .expect("birth")
            .track;
        let static_prior = TrackHead::orbital().initial_covariance[1];
        let refined = orbital.covariance[(1, 1)];
        assert!(
            refined != static_prior && (refined - 1.9e7).abs() < 1.0e6,
            "μ/(3r) at 7,000 km is about 1.9e7 m²/s², got {refined}"
        );
    }

    /// Spec "Unknown-class birth", second half, for the same three heads:
    /// Hungarian births keep the head's position variance.
    #[test]
    fn hungarian_births_keep_the_head_covariance() {
        let cases = [
            (TargetClass::Unknown, [100.0, 200.0, 50.0], 1.0e4),
            (TargetClass::Ballistic, [3.0e5, -2.0e5, 8.0e4], 1.0e6),
            (TargetClass::Orbital, [7.0e6, 1.0e5, -2.0e5], 1.0e6),
        ];
        for (class, position, position_variance) in cases {
            let mut tracker = MultiObjectTracker::new_cv_position(5.0, 50.0);
            let z = detection(position, class);
            tracker.step_classed(std::slice::from_ref(&z), 1.0);

            let track = &tracker.tracks[0];
            let head = tracker.heads.get(class);
            let (_, expected) = birth_moments(&z.0, head, &tracker.observation_matrix);
            assert_eq!(track.covariance, expected, "{class:?}");
            for component in POSITION_COMPONENTS {
                assert_eq!(
                    track.covariance[(component, component)],
                    position_variance,
                    "{class:?} position variance"
                );
            }
        }
    }

    #[test]
    fn measured_components_follow_the_padded_observation_matrix() {
        let fixture = Fixture::new(5.0);
        let padded = observation_for_dim(&fixture.h, 7);

        assert_eq!(measured_components(&padded, 3, 7), [(0, 0), (1, 2), (2, 4)]);
        assert_eq!(
            measured_components(&fixture.h, 2, 6),
            [(0, 0), (1, 2)],
            "a shorter detection measures fewer components"
        );
        assert_eq!(
            measured_components(&fixture.h, 3, 4),
            [(0, 0), (1, 2)],
            "a component beyond the state is not measured"
        );
    }

    #[test]
    fn measured_block_takes_correlated_noise_and_leaves_the_rest() {
        let noise = DMatrix::from_row_slice(2, 2, &[4.0, 1.5, 1.5, 9.0]);
        let mut covariance =
            DMatrix::from_diagonal(&DVector::from_column_slice(&[100.0, 7.0, 100.0, 8.0]));

        set_measured_covariance(&mut covariance, &[(0, 0), (1, 2)], &noise);

        let expected = DMatrix::from_row_slice(
            4,
            4,
            &[
                4.0, 0.0, 1.5, 0.0, //
                0.0, 7.0, 0.0, 0.0, //
                1.5, 0.0, 9.0, 0.0, //
                0.0, 0.0, 0.0, 8.0,
            ],
        );
        assert_eq!(covariance, expected);
    }

    /// Spec "Non-finite detection": such a detection starts no track, is
    /// assigned to none, and leaves the scores of the scan as they would be
    /// without it.
    #[test]
    fn non_finite_detection_gives_no_birth_and_no_assignment() {
        let fixture = Fixture::new(5.0);
        let model = fixture.model(1.0);
        let valid = detection([100.0, 200.0, 50.0], TargetClass::Unknown);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let unusable = detection([100.0, bad, 50.0], TargetClass::Unknown);
            assert!(model.birth(&unusable).is_none(), "{bad}");
        }

        let prior = model.birth(&valid).expect("birth");
        let unusable = detection([f64::NAN, 200.0, 50.0], TargetClass::Unknown);
        let mut with_nan = MhtTree::new(clean_target_config(), vec![prior.clone()]).expect("tree");
        let mut without = MhtTree::new(clean_target_config(), vec![prior]).expect("tree");
        with_nan.step(&model, &[valid.clone(), unusable], None);
        without.step(&model, &[valid], None);

        for leaf in with_nan.leaves() {
            let record = leaf.window().last().expect("the scan's record");
            assert_ne!(record.tracks[0].event, TrackEvent::Detected(1));
            assert!(
                !record
                    .unassigned
                    .iter()
                    .any(|&(index, label)| index == 1 && label != DetectionLabel::FalseAlarm),
                "the unusable detection can only be a false alarm"
            );
        }
        let scores = |tree: &MhtTree<MhtTrack>| -> Vec<f64> {
            tree.leaves().iter().map(|leaf| leaf.score()).collect()
        };
        assert_eq!(scores(&with_nan), scores(&without));
        assert!(
            scores(&with_nan).len() > 1,
            "the valid detection has rivals"
        );
    }

    /// Spec "Finite hypothesis scores": an innovation covariance without a
    /// Cholesky factor makes the track unassignable. Neither the comparison
    /// nor the scan may reach the inverse that the Kalman update takes.
    #[test]
    fn indefinite_innovation_covariance_is_infeasible_without_panic() {
        let fixture = Fixture::new(5.0);
        let model = fixture.model(1.0);
        let at_track = detection([100.0, 200.0, 50.0], TargetClass::Unknown);
        let broken = [
            DMatrix::identity(6, 6) * -1.0e6,
            DMatrix::from_element(6, 6, f64::NAN),
            DMatrix::zeros(6, 6).add_scalar(f64::INFINITY),
        ];
        for covariance in broken {
            let mut prior = model.birth(&at_track).expect("birth");
            prior.track.covariance = covariance;

            let predicted = model.predict(&prior);
            assert!(model.innovation(&predicted, &at_track).is_none());

            let mut tree = MhtTree::new(clean_target_config(), vec![prior]).expect("tree");
            tree.step(&model, std::slice::from_ref(&at_track), None);
            for leaf in tree.leaves() {
                let record = leaf.window().last().expect("the scan's record");
                assert_eq!(record.tracks[0].key, TrackKey::Prior(0));
                assert_eq!(record.tracks[0].event, TrackEvent::Missed);
                assert!(leaf.score().is_finite());
            }
        }
    }

    /// An innovation covariance that has a Cholesky factor but that the
    /// Kalman update cannot invert: with a noise of 1e-60 m and no time
    /// between the scans, S = 2R = 2e-120 · I, and its determinant underflows
    /// to 0. The track is unassignable, so the scan never reaches the update,
    /// which panics on such an S.
    #[test]
    fn innovation_covariance_the_update_cannot_invert_is_infeasible_without_panic() {
        let fixture = Fixture::new(1e-60);
        let model = fixture.model(0.0);
        let at_track = detection([100.0, 200.0, 50.0], TargetClass::Unknown);
        let prior = model.birth(&at_track).expect("birth");
        let s = &fixture.h * &prior.track.covariance * fixture.h.transpose() + &fixture.r;
        assert_eq!(s, DMatrix::identity(3, 3) * 2e-120);
        assert!(Cholesky::new(s.clone()).is_some(), "S has a factor");
        assert!(s.try_inverse().is_none(), "the update's inverse fails");

        let predicted = model.predict(&prior);
        assert!(model.innovation(&predicted, &at_track).is_none());

        let mut tree = MhtTree::new(clean_target_config(), vec![prior]).expect("tree");
        tree.step(&model, std::slice::from_ref(&at_track), None);
        for leaf in tree.leaves() {
            let record = leaf.window().last().expect("the scan's record");
            assert_eq!(record.tracks[0].event, TrackEvent::Missed);
            assert!(leaf.score().is_finite());
        }

        // The same through the tracker: the first scan starts a track at once,
        // because births are likelier than false alarms here.
        let mut tracker = MultiObjectTracker::new_cv_position_with_strategy(
            1e-60,
            50.0,
            mht(|settings| {
                settings.clutter_density = 1e-8;
                settings.birth_density = 2e-8;
            }),
        );
        tracker.step(std::slice::from_ref(&at_track.0), 1.0);
        assert_eq!(tracker.tracks.len(), 1);
        tracker.step(std::slice::from_ref(&at_track.0), 0.0);
        assert!(!some_hypothesis_assigned_the_detection(&tracker));
    }

    /// The distance and the density are those of N(z; Hx, S) with
    /// S = H(FPFᵀ + Q)Hᵀ + R, here computed through an inverse and a
    /// determinant instead of the Cholesky factor.
    #[test]
    fn innovation_is_the_gaussian_of_the_predicted_measurement() {
        let fixture = Fixture::new(5.0);
        let dt = 2.0;
        let model = fixture.model(dt);
        let mut prior = model
            .birth(&detection([100.0, 200.0, 50.0], TargetClass::Unknown))
            .expect("birth");
        prior.track.state[1] = 4.0;
        let z = detection([112.0, 195.0, 53.0], TargetClass::Unknown);

        let innovation = model
            .innovation(&model.predict(&prior), &z)
            .expect("S is positive definite");

        let cv = ConstantVelocity::new(TrackHead::unknown().process_noise_sigma);
        let f = cv.transition_matrix(dt);
        let p = &f * &prior.track.covariance * f.transpose() + cv.process_noise(dt);
        let s = &fixture.h * p * fixture.h.transpose() + &fixture.r;
        let residual = &z.0 - &fixture.h * (&f * &prior.track.state);
        let d2 = residual.dot(&(s.clone().try_inverse().expect("inverse") * &residual));
        let log_density = -0.5 * (3.0 * (2.0 * PI).ln() + s.determinant().ln() + d2);
        assert!(
            (innovation.d2 - d2).abs() < 1e-12 * d2,
            "{innovation:?} {d2}"
        );
        assert!(
            (innovation.log_density - log_density).abs() < 1e-12 * log_density.abs(),
            "{innovation:?} {log_density}"
        );
    }

    /// The test of single components skips detections outside the gate only.
    /// The residuals point in many directions and end just inside, on and just
    /// outside the gate, under a noise whose axes are strongly correlated.
    #[test]
    fn the_component_test_does_not_change_which_detections_are_gated() {
        const GATE: f64 = 9.0;
        let mut fixture = Fixture::new(5.0);
        let correlated = [100.0, 95.0, 0.0, 95.0, 100.0, -5.0, 0.0, -5.0, 1.0];
        for noise in [
            fixture.r.clone(),
            DMatrix::from_row_slice(3, 3, &correlated),
        ] {
            fixture.r = noise;
            let (open, gated) = (fixture.model(0.1), fixture.gated_model(0.1, GATE));
            let centre = [100.0, 200.0, 50.0];
            let prior = open.birth(&detection(centre, TargetClass::Unknown));
            let prior = prior.expect("birth");
            let (free, limited) = (open.predict(&prior), gated.predict(&prior));

            let (mut inside, mut skipped) = (0, 0);
            for direction in directions() {
                let at = |scale: f64| {
                    let seen = std::array::from_fn(|axis| centre[axis] + scale * direction[axis]);
                    detection(seen, TargetClass::Unknown)
                };
                let unit = open.innovation(&free, &at(1.0)).expect("S is valid").d2;
                for relative in [0.5, 1.0 - 1e-12, 1.0, 1.0 + 1e-12, 1.01, 2.0, 1e3] {
                    let z = at((relative * GATE / unit).sqrt());
                    let full = open.innovation(&free, &z).expect("S is valid");
                    let tested = gated.innovation(&limited, &z);
                    if tested.is_none() {
                        assert!(full.d2 > GATE, "{direction:?} at {relative}: {full:?}");
                        skipped += 1;
                        continue;
                    }
                    assert_eq!(tested, Some(full), "{direction:?} at {relative}");
                    inside += usize::from(full.d2 <= GATE);
                }
            }
            println!("{inside} inside the gate, {skipped} outside skipped");
            assert!(
                inside > 26 && skipped > 26,
                "{inside} inside, {skipped} skipped"
            );
        }
    }

    /// The 26 directions to the faces, edges and corners of a cube.
    fn directions() -> impl Iterator<Item = [f64; 3]> {
        let signs = [-1.0, 0.0, 1.0];
        let all = (0..27).map(move |i| [signs[i / 9], signs[i / 3 % 3], signs[i % 3]]);
        all.filter(|direction| *direction != [0.0; 3])
    }

    /// Updates and misses go through the class's own policies: the Unknown
    /// head confirms at 3 hits and deletes after 5 scans of coasting. Only a
    /// deleted track is retired, and no tree state carries a history.
    #[test]
    fn update_and_miss_run_the_class_lifecycle() {
        let fixture = Fixture::new(5.0);
        let model = fixture.model(1.0);
        let z = detection([100.0, 200.0, 50.0], TargetClass::Unknown);
        let mut state = model.birth(&z).expect("birth");
        assert_eq!(state.track.lifecycle, TrackState::Tentative);

        state = model.update(&model.predict(&state), &z);
        assert_eq!(
            (
                state.track.total_hits,
                state.track.age,
                state.track.lifecycle
            ),
            (2, 2, TrackState::Tentative)
        );
        state = model.update(&model.predict(&state), &z);
        assert_eq!(
            (
                state.track.total_hits,
                state.track.age,
                state.track.lifecycle
            ),
            (3, 3, TrackState::Confirmed)
        );

        for coast in 1..=4 {
            state = model.miss(&model.predict(&state));
            assert_eq!(state.track.lifecycle, TrackState::Coasting, "miss {coast}");
            assert_eq!(state.track.coast_count, coast);
            assert!(!model.is_retired(&state), "miss {coast}");
            assert!(state.track.history.is_empty(), "miss {coast}");
        }
        state = model.miss(&model.predict(&state));
        assert_eq!(state.track.lifecycle, TrackState::Deleted);
        assert!(model.is_retired(&state));
        assert_eq!((state.track.total_hits, state.track.age), (3, 8));
    }

    /// The first two updates of a track are its warm-up and carry no sample.
    /// A later update carries its NIS, and a miss carries none.
    #[test]
    fn state_carries_the_nis_of_a_counted_update_only() {
        let fixture = Fixture::new(5.0);
        let model = fixture.model(1.0);
        let z = detection([100.0, 200.0, 50.0], TargetClass::Unknown);
        let mut state = model.birth(&z).expect("birth");

        for update in 1..=2 {
            state = model.update(&model.predict(&state), &z);
            assert_eq!(state.counted_nis, None, "warm-up update {update}");
            assert!(state.track.history.is_empty());
        }

        let moved = detection([104.0, 197.0, 51.0], TargetClass::Unknown);
        let predicted = model.predict(&state);
        let d2 = model.innovation(&predicted, &moved).expect("innovation").d2;
        state = model.update(&predicted, &moved);
        let nis = state.counted_nis.expect("the third update counts");
        assert!(d2 > 0.1 && (nis - d2).abs() < 1e-9 * d2, "{nis} {d2}");
        assert_eq!(state.track.total_hits, 4);

        state = model.miss(&model.predict(&state));
        assert_eq!(state.counted_nis, None, "a miss is no sample");
    }

    /// The model inside the tree, on the spec's clean target ("Track
    /// initiation within the N-scan window"): "all false alarms" ranks first
    /// for two scans, and the third brings the track of the scan-1 detection
    /// to the front with all three hits.
    #[test]
    fn tree_starts_the_clean_target_at_scan_three() {
        let fixture = Fixture::new(5.0);
        let model = fixture.model(1.0);
        let mut tree = MhtTree::new(clean_target_config(), Vec::new()).expect("tree");
        let mut reported = Vec::new();

        for scan in 1..=20 {
            let t = f64::from(scan);
            let z = detection(
                [100.0 + 5.0 * t, 200.0 + 3.0 * t, 50.0],
                TargetClass::Unknown,
            );
            tree.step(&model, &[z], Some(50.0));
            let best: Vec<Track> = tree.leaves()[0]
                .tracks()
                .iter()
                .map(|(_, state)| state.track.clone())
                .collect();
            reported.push(best);
        }

        assert!(reported[0].is_empty() && reported[1].is_empty());
        let [third] = reported[2].as_slice() else {
            panic!("one track after scan 3, got {}", reported[2].len());
        };
        assert_eq!(
            (third.total_hits, third.age, third.lifecycle),
            (3, 3, TrackState::Confirmed)
        );
        for (index, tracks) in reported.iter().enumerate().skip(2) {
            let [track] = tracks.as_slice() else {
                panic!("one track after scan {}, got {}", index + 1, tracks.len());
            };
            assert_eq!(track.id, third.id, "scan {}", index + 1);
        }
        assert_eq!(reported[19][0].total_hits, 20);
    }

    /// The clean target's valid MHT strategy after `change`.
    fn mht(change: impl FnOnce(&mut MhtSettings)) -> AssociationStrategy {
        let mut settings = MhtSettings {
            n_scan: 3,
            k_best: 50,
            detection_prob: 0.9,
            clutter_density: 1e-6,
            birth_density: 1e-7,
        };
        change(&mut settings);
        AssociationStrategy::Mht {
            n_scan: settings.n_scan,
            k_best: settings.k_best,
            detection_prob: settings.detection_prob,
            clutter_density: settings.clutter_density,
            birth_density: settings.birth_density,
        }
    }

    /// The fields of `AssociationStrategy::Mht`, so that a test can change
    /// one of a valid set.
    struct MhtSettings {
        n_scan: usize,
        k_best: usize,
        detection_prob: f64,
        clutter_density: f64,
        birth_density: f64,
    }

    /// Every invalid strategy value of the spec's "Invalid configuration",
    /// with the text its refusal must contain.
    fn invalid_strategies() -> Vec<(AssociationStrategy, &'static str)> {
        vec![
            (mht(|s| s.n_scan = 0), "n_scan must be at least 1, got 0"),
            (mht(|s| s.k_best = 0), "k_best must be at least 1, got 0"),
            (
                mht(|s| s.detection_prob = 1.0),
                "detection_prob must be greater than 0 and less than 1, got 1",
            ),
            (
                mht(|s| s.detection_prob = 0.0),
                "detection_prob must be greater than 0 and less than 1, got 0",
            ),
            (
                mht(|s| s.detection_prob = f64::NAN),
                "detection_prob must be greater than 0 and less than 1, got NaN",
            ),
            (
                mht(|s| s.clutter_density = 0.0),
                "clutter_density must be finite and positive, got 0",
            ),
            (
                mht(|s| s.clutter_density = f64::INFINITY),
                "clutter_density must be finite and positive, got inf",
            ),
            (
                mht(|s| s.birth_density = f64::NAN),
                "birth_density must be finite and positive, got NaN",
            ),
            (
                mht(|s| s.birth_density = 0.0),
                "birth_density must be finite and positive, got 0",
            ),
            (
                mht(|s| s.birth_density = -1e-7),
                "birth_density must be finite and positive, got -0.0000001",
            ),
        ]
    }

    /// Invalid gates and noise values, each with the text of its refusal.
    const INVALID_GATES: [(f64, &str); 3] = [
        (
            f64::NAN,
            "gate_threshold must be positive (infinity means no gate), got NaN",
        ),
        (
            -1.0,
            "gate_threshold must be positive (infinity means no gate), got -1",
        ),
        (
            0.0,
            "gate_threshold must be positive (infinity means no gate), got 0",
        ),
    ];
    const INVALID_NOISE: [(f64, &str); 6] = [
        (
            0.0,
            "measurement_noise_sigma must be finite and positive, got 0",
        ),
        (
            f64::NAN,
            "measurement_noise_sigma must be finite and positive, got NaN",
        ),
        (
            -5.0,
            "measurement_noise_sigma must be finite and positive, got -5",
        ),
        (
            f64::INFINITY,
            "measurement_noise_sigma must be finite and positive, got inf",
        ),
        // Finite and positive, but the variance is 0 or infinite.
        (
            1e-170,
            "measurement_noise_sigma must have a finite and positive square, got 1e-170",
        ),
        (
            1e160,
            "measurement_noise_sigma must have a finite and positive square, got 1e160",
        ),
    ];

    /// The panic message of a refused construction.
    fn refusal(noise_sigma: f64, gate: f64, strategy: AssociationStrategy) -> String {
        let built = std::panic::catch_unwind(|| {
            MultiObjectTracker::new_cv_position_with_strategy(noise_sigma, gate, strategy)
        });
        let payload = built.err().expect("construction must be refused");
        payload
            .downcast_ref::<String>()
            .expect("a formatted message")
            .clone()
    }

    #[test]
    fn validate_names_each_invalid_strategy_parameter() {
        assert_eq!(mht(|_| ()).validate(), Ok(()));
        for (strategy, message) in invalid_strategies() {
            assert_eq!(strategy.validate(), Err(message.to_string()));
        }
    }

    #[test]
    fn validate_accepts_the_other_strategies_unchecked() {
        assert_eq!(AssociationStrategy::Hungarian.validate(), Ok(()));
        let jpda = AssociationStrategy::Jpda {
            detection_prob: f64::NAN,
            clutter_density: 0.0,
        };
        assert_eq!(jpda.validate(), Ok(()));
    }

    /// Spec "Invalid configuration": construction is refused, before any
    /// scan, with a message that names the parameter and its value.
    #[test]
    fn construction_refuses_each_invalid_mht_value() {
        for (strategy, message) in invalid_strategies() {
            assert_eq!(
                refusal(5.0, 50.0, strategy),
                format!("invalid MHT configuration: {message}")
            );
        }
        for (gate, message) in INVALID_GATES {
            assert_eq!(
                refusal(5.0, gate, mht(|_| ())),
                format!("invalid MHT configuration: {message}")
            );
        }
        for (noise_sigma, message) in INVALID_NOISE {
            assert_eq!(
                refusal(noise_sigma, 50.0, mht(|_| ())),
                format!("invalid MHT configuration: {message}")
            );
        }
    }

    /// Spec "Infinite gate".
    #[test]
    fn infinite_gate_is_accepted() {
        assert_eq!(validate_gate_and_noise(f64::INFINITY, 5.0), Ok(()));
        let tracker =
            MultiObjectTracker::new_cv_position_with_strategy(5.0, f64::INFINITY, mht(|_| ()));
        assert!(matches!(
            tracker.association_strategy(),
            AssociationStrategy::Mht { .. }
        ));
        assert_eq!(tracker.gate_threshold, f64::INFINITY);
    }

    /// The noise is judged by its variance, not by a limit on its own value:
    /// the smallest and largest noise whose squares are still numbers pass.
    #[test]
    fn noise_with_a_finite_positive_variance_is_accepted() {
        for noise_sigma in [1e-150, 1e150] {
            assert_eq!(validate_gate_and_noise(50.0, noise_sigma), Ok(()));
        }
    }

    /// The gate and noise checks belong to MHT alone: Hungarian and JPDA
    /// trackers are still built from every value that MHT refuses.
    #[test]
    fn other_strategies_accept_every_gate_and_noise() {
        let jpda = AssociationStrategy::Jpda {
            detection_prob: 0.9,
            clutter_density: 1e-6,
        };
        for strategy in [AssociationStrategy::Hungarian, jpda] {
            for (gate, _) in INVALID_GATES {
                let tracker =
                    MultiObjectTracker::new_cv_position_with_strategy(5.0, gate, strategy.clone());
                assert!(tracker.tracks.is_empty());
            }
            for (noise_sigma, _) in INVALID_NOISE {
                let tracker = MultiObjectTracker::new_cv_position_with_strategy(
                    noise_sigma,
                    50.0,
                    strategy.clone(),
                );
                assert!(tracker.tracks.is_empty());
            }
        }
        for (gate, _) in INVALID_GATES {
            assert!(
                MultiObjectTracker::new_cv_position(5.0, gate)
                    .tracks
                    .is_empty()
            );
        }
    }

    /// Spec "Interacting-multiple-model tracker": no constructor combines
    /// IMM tracks with MHT.
    #[test]
    fn imm_tracker_reports_hungarian() {
        let tracker =
            MultiObjectTracker::new_imm_position(|| ImmConfig::cv_ca(1.0, 1.0), 5.0, 50.0);
        assert!(matches!(
            tracker.association_strategy(),
            AssociationStrategy::Hungarian
        ));
    }

    fn clean_target_tracker(change: impl FnOnce(&mut MhtSettings)) -> MultiObjectTracker {
        MultiObjectTracker::new_cv_position_with_strategy(5.0, 50.0, mht(change))
    }

    /// The spec's clean target, detected without error. The first scan is 1.
    fn clean_target_position(scan: usize) -> DVector<f64> {
        let t = scan as f64;
        DVector::from_column_slice(&[100.0 + 5.0 * t, 200.0 + 3.0 * t, 50.0])
    }

    /// Runs the clean target from scan `first` to scan `last`.
    fn track_clean_target(tracker: &mut MultiObjectTracker, first: usize, last: usize) {
        for scan in first..=last {
            tracker.step(&[clean_target_position(scan)], 1.0);
        }
    }

    fn hypotheses_of(tracker: &MultiObjectTracker) -> &Hypotheses {
        tracker.hypotheses().expect("an MHT tracker")
    }

    /// Spec "Clean-target sample count": the track of the scan-1 detection is
    /// updated 19 times, and the first two updates are its warm-up.
    #[test]
    fn nis_counts_the_updates_of_the_clean_target() {
        let mut tracker = clean_target_tracker(|_| ());
        let mut counts = Vec::new();
        for scan in 1..=20 {
            track_clean_target(&mut tracker, scan, scan);
            counts.push(tracker.nis_stats().count);
        }

        let expected: Vec<usize> = (1..=20_usize).map(|scan| scan.saturating_sub(3)).collect();
        assert_eq!(counts, expected, "samples after each scan");
        let stats = tracker.nis_stats();
        assert_eq!((stats.count, stats.dof), (17, 3));
        assert!(stats.sum.is_finite() && stats.sum >= 0.0, "{stats:?}");
        assert!(
            stats.sum < 1e-3,
            "exact detections of a straight path leave next to no innovation, got {stats:?}"
        );
    }

    /// Spec "Updates made before the history became the best one".
    ///
    /// With these densities and a window of five scans, the track is first
    /// reported at scan 5, with five hits. Its updates at scans 4 and 5 are
    /// past the warm-up and count from then on, although "all false alarms"
    /// was the best hypothesis when the one at scan 4 was made. Counting the
    /// newest update of the best hypothesis at each scan would end at 16.
    #[test]
    fn nis_counts_updates_made_before_their_history_was_the_best() {
        let mut tracker = clean_target_tracker(|settings| {
            settings.clutter_density = 5e-6;
            settings.birth_density = 5e-7;
            settings.n_scan = 5;
        });
        for scan in 1..=4 {
            track_clean_target(&mut tracker, scan, scan);
            assert!(tracker.tracks.is_empty(), "a track after scan {scan}");
            assert_eq!(tracker.nis_stats(), NisStats::default(), "scan {scan}");
        }

        track_clean_target(&mut tracker, 5, 5);
        assert_eq!(tracker.tracks.len(), 1);
        assert_eq!(tracker.tracks[0].total_hits, 5);
        assert_eq!(tracker.nis_stats().count, 2);

        track_clean_target(&mut tracker, 6, 20);
        assert_eq!(tracker.nis_stats().count, 17);
        assert_eq!(tracker.tracks[0].total_hits, 20);
    }

    /// A reset empties the statistics although the window still holds
    /// counted updates of scans before it, and only updates of later scans
    /// are added afterwards, whether they are read from the window or from a
    /// committed scan.
    #[test]
    fn nis_reset_counts_only_updates_of_later_scans() {
        let mut tracker = clean_target_tracker(|_| ());
        track_clean_target(&mut tracker, 1, 10);
        assert_eq!(tracker.nis_stats().count, 7);

        tracker.reset_nis_stats();
        assert_eq!(tracker.nis_stats(), NisStats::default());

        let mut counts = Vec::new();
        for scan in 11..=18 {
            track_clean_target(&mut tracker, scan, scan);
            counts.push(tracker.nis_stats().count);
        }
        assert_eq!(counts, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(tracker.nis_stats().dof, 3);
    }

    /// The same when the reset comes before the history is reported: the
    /// track of the five-scan window appears at scan 5 with counted updates
    /// at scans 4 and 5, and a reset after scan 4 leaves only the second.
    #[test]
    fn nis_reset_excludes_earlier_updates_of_a_later_best_history() {
        let mut tracker = clean_target_tracker(|settings| {
            settings.clutter_density = 5e-6;
            settings.birth_density = 5e-7;
            settings.n_scan = 5;
        });
        track_clean_target(&mut tracker, 1, 4);
        tracker.reset_nis_stats();

        track_clean_target(&mut tracker, 5, 5);
        assert_eq!(tracker.tracks[0].total_hits, 5);
        assert_eq!(tracker.nis_stats().count, 1);

        track_clean_target(&mut tracker, 6, 20);
        assert_eq!(tracker.nis_stats().count, 16);
    }

    /// Whether any kept hypothesis assigned the only detection of the last
    /// scan to a track.
    fn some_hypothesis_assigned_the_detection(tracker: &MultiObjectTracker) -> bool {
        let leaves = hypotheses_of(tracker).leaves();
        let newest = leaves.filter_map(|leaf| leaf.window().last());
        newest
            .flat_map(|record| &record.tracks)
            .any(|track| track.event == TrackEvent::Detected(0))
    }

    /// Spec "Gating within the hypothesis tree" and "Infinite gate", for the
    /// tracker's `gate_threshold`: a detection is assignable exactly when its
    /// squared distance is at most the gate. The gate is read at every scan.
    ///
    /// The second scan is used because only one track state exists before
    /// it, the birth of scan 1, so the distance in question is unambiguous.
    #[test]
    fn gate_threshold_decides_which_assignments_exist() {
        let fixture = Fixture::new(5.0);
        let model = fixture.model(1.0);
        let mut offset = clean_target_position(2);
        offset[2] += 100.0;
        let distance_to_the_birth = |tracker: &MultiObjectTracker| {
            let held: Vec<_> = hypotheses_of(tracker).held_tracks().collect();
            let [(_, birth)] = held.as_slice() else {
                panic!("one hypothesis holds one track, got {}", held.len());
            };
            let z = (offset.clone(), TargetClass::Unknown);
            let innovation = model.innovation(&model.predict(birth), &z);
            innovation.expect("S is positive definite").d2
        };

        for (relative_gate, assignable) in [(1.001, true), (0.999, false)] {
            let mut tracker = clean_target_tracker(|_| ());
            track_clean_target(&mut tracker, 1, 1);
            let d2 = distance_to_the_birth(&tracker);
            assert!(d2 > 4.0 && d2 < 25.0, "outside the scene's intent: {d2}");
            tracker.gate_threshold = relative_gate * d2;
            tracker.step(std::slice::from_ref(&offset), 1.0);
            assert_eq!(
                some_hypothesis_assigned_the_detection(&tracker),
                assignable,
                "gate at {relative_gate} of the squared distance {d2}"
            );
        }

        let mut far = clean_target_position(2);
        far[2] += 50_000.0;
        for (gate, assignable) in [(f64::INFINITY, true), (1.0e3, false)] {
            let mut tracker =
                MultiObjectTracker::new_cv_position_with_strategy(5.0, gate, mht(|_| ()));
            track_clean_target(&mut tracker, 1, 1);
            tracker.step(std::slice::from_ref(&far), 1.0);
            assert_eq!(
                some_hypothesis_assigned_the_detection(&tracker),
                assignable,
                "gate {gate}"
            );
        }
    }

    /// Position of an object in free fall at 1,200 km altitude, `dy` metres
    /// off its path. The first scan is 1.
    fn falling_object_detection(model: &dyn MotionModel, scan: usize, dy: f64) -> DVector<f64> {
        let mut truth = DVector::from_column_slice(&[
            6_378_137.0 + 1_200_000.0,
            0.0,
            0.0,
            20.0,
            0.0,
            -5.0,
            2_000.0,
        ]);
        for _ in 1..scan {
            truth = model.predict(&truth, 1.0);
        }
        DVector::from_column_slice(&[truth[0], truth[2] + dy, truth[4]])
    }

    /// The detection that the best hypothesis assigned its only track at
    /// `scan`, which must still be in the window.
    fn assigned_at(tracker: &MultiObjectTracker, scan: usize) -> TrackEvent {
        let best = hypotheses_of(tracker).best();
        let records = best.flat_map(Leaf::window);
        let records = records.filter(|record| record.scan == scan);
        let tracks: Vec<_> = records.flat_map(|record| &record.tracks).collect();
        let [track] = tracks.as_slice() else {
            panic!(
                "one track at scan {scan} in the window, got {}",
                tracks.len()
            );
        };
        track.event
    }

    /// Spec "Reclassification survives a change of hypothesis".
    ///
    /// Scan 6 has a second detection, 15 m beside the track. The best
    /// hypothesis assigns the nearer one. The track is then reclassified
    /// from the 6-D Unknown head to the 7-D ballistic head. Scan 7 continues
    /// the path of the other detection, so the hypothesis that assigned that
    /// one takes over. Its track must be the reclassified one as well, and
    /// the reentry model must have predicted it.
    #[test]
    fn reclassification_survives_a_change_of_best_hypothesis() {
        let head = TrackHead::ballistic();
        let model = head.build_model();
        let detection = |scan, dy| falling_object_detection(model.as_ref(), scan, dy);
        let mut tracker = clean_target_tracker(|_| ());
        for scan in 1..=5 {
            tracker.step(&[detection(scan, 0.0)], 1.0);
        }
        tracker.step(&[detection(6, 0.0), detection(6, 15.0)], 1.0);
        assert_eq!(assigned_at(&tracker, 6), TrackEvent::Detected(0));
        let id = tracker.tracks[0].id;
        assert_eq!(
            (tracker.tracks[0].class, tracker.tracks[0].state.len()),
            (TargetClass::Unknown, 6)
        );

        assert!(tracker.reclassify(id, TargetClass::Ballistic));

        assert_eq!(
            (tracker.tracks[0].class, tracker.tracks[0].state.len()),
            (TargetClass::Ballistic, 7),
            "the report shows the new class before the next scan"
        );
        let holders = hypotheses_of(&tracker)
            .held_tracks()
            .filter(|(_, state)| state.track.id == id)
            .map(|(_, state)| (state.track.class, state.track.state.len()))
            .collect::<Vec<_>>();
        assert!(holders.len() > 1, "rival hypotheses hold the track");
        assert!(
            holders
                .iter()
                .all(|&held| held == (TargetClass::Ballistic, 7)),
            "{holders:?}"
        );

        tracker.step(&[detection(7, 30.0)], 1.0);

        assert_eq!(
            assigned_at(&tracker, 6),
            TrackEvent::Detected(1),
            "the best hypothesis must now be the one that assigned the other detection"
        );
        let [track] = tracker.tracks.as_slice() else {
            panic!("one track, got {}", tracker.tracks.len());
        };
        assert_eq!(track.id, id);
        assert_eq!(track.class, TargetClass::Ballistic);
        assert_eq!((track.state.len(), track.covariance.shape()), (7, (7, 7)));
        assert_eq!(track.total_hits, 7);
        let HeadModel::Reentry { beta_init, .. } = head.model else {
            panic!("the ballistic head runs the reentry model");
        };
        assert!(
            (track.state[6] - beta_init).abs() < 1.0,
            "β stays near the prior of the new head above the atmosphere, got {}",
            track.state[6]
        );
        let truth = detection(7, 30.0);
        let error = (&tracker.observation_matrix * track.state.rows(0, 6) - truth).norm();
        assert!(error < 15.0, "{error} m from the detection of scan 7");
    }

    /// A track that a hypothesis holds but the best one does not report can
    /// be reclassified, and returns with the new class. An ID that no
    /// hypothesis holds is refused.
    #[test]
    fn reclassification_reaches_a_held_track_that_is_not_reported() {
        let mut tracker = clean_target_tracker(|settings| {
            settings.clutter_density = 1e-8;
            settings.birth_density = 2e-8;
        });
        track_clean_target(&mut tracker, 1, 1);
        let id = tracker.tracks[0].id;
        tracker.step(&[], 1.0);
        assert!(
            tracker.tracks.is_empty(),
            "the birth is withdrawn at scan 2"
        );

        assert!(tracker.reclassify(id, TargetClass::Aircraft));
        assert!(!tracker.reclassify(TrackId::new(), TargetClass::Aircraft));

        track_clean_target(&mut tracker, 3, 4);
        let [track] = tracker.tracks.as_slice() else {
            panic!("one track, got {}", tracker.tracks.len());
        };
        assert_eq!((track.id, track.class), (id, TargetClass::Aircraft));
        assert_eq!(track.total_hits, 3);
    }

    /// The reported history of a track is the sequence of its reported
    /// states. It is kept for one ID only, although every scan computes a
    /// birth, and it is dropped when no hypothesis holds the track any more.
    #[test]
    fn history_follows_the_reported_states_and_ends_with_the_track() {
        let mut tracker = clean_target_tracker(|_| ());
        let mut reported = Vec::new();
        for scan in 1..=8 {
            track_clean_target(&mut tracker, scan, scan);
            reported.extend(tracker.tracks.iter().map(|track| track.state.clone()));
            let history = tracker.tracks.first().map(|track| track.history.clone());
            assert_eq!(history.unwrap_or_default(), reported, "scan {scan}");
        }
        assert_eq!(reported.len(), 6, "reported from scan 3");
        let id = tracker.tracks[0].id;
        assert_eq!(
            hypotheses_of(&tracker).histories.keys().collect::<Vec<_>>(),
            [&id]
        );

        for missed in 1..=4 {
            tracker.step(&[], 1.0);
            assert_eq!(tracker.tracks[0].history.len(), 6 + missed);
        }
        tracker.step(&[], 1.0);
        assert!(tracker.tracks.is_empty(), "deleted at the fifth miss");
        assert!(hypotheses_of(&tracker).histories.is_empty());
    }

    // -- two separate targets ------------------------------------------------

    /// Detections of the clean target and of a second one 10 km beside it,
    /// each displaced by up to 3 m, so that updates have an innovation.
    /// `seen` says which of the two are detected.
    fn separate_targets(scan: usize, seen: [bool; 2]) -> Vec<DVector<f64>> {
        let mut near = clean_target_position(scan);
        near[0] += 3.0 * (scan as f64).sin();
        let mut far = clean_target_position(scan);
        far[1] += 10_000.0 + 3.0 * (2.0 * scan as f64).cos();
        let both = [near, far].into_iter().zip(seen);
        both.filter(|&(_, seen)| seen).map(|(z, _)| z).collect()
    }

    /// Two targets that pass 30 m from each other at scan 20 are in one cluster
    /// while a detection of one can be the other's, and in two before and after.
    #[test]
    fn passing_targets_share_a_cluster_only_while_they_are_close() {
        let mut tracker = clean_target_tracker(|_| ());
        let mut ids = None;
        let mut together = Vec::new();
        for scan in 1..=40 {
            let x = 10.0 * (scan as f64 - 20.0);
            let positions = [[x, 0.0, 50.0], [-x, 30.0, 50.0]];
            let detections = positions.map(|z| DVector::from_column_slice(&z));
            tracker.step(&detections, 1.0);
            if scan < 10 {
                continue;
            }
            let [first, second] = tracker.tracks.as_slice() else {
                panic!("scan {scan}: {} tracks", tracker.tracks.len());
            };
            let pair = [first.id, second.id];
            assert_eq!(*ids.get_or_insert(pair), pair, "scan {scan}");
            let clusters = hypotheses_of(&tracker).forest.clusters();
            let shared = clusters.iter().any(|cluster| {
                let tracks = cluster.leaves().iter().flat_map(Leaf::tracks);
                let held: HashSet<_> = tracks.map(|(_, state)| state.track.id).collect();
                pair.iter().all(|id| held.contains(id))
            });
            if shared {
                together.push(scan);
            }
        }
        println!("in one cluster after scans {together:?}");
        assert!(together.contains(&20));
        assert!(together.first() > Some(&14) && together.last() < Some(&30));
    }

    /// The statistics cover all clusters, committed scans and open ones, and
    /// so does a reset.
    #[test]
    fn nis_of_separate_targets_is_the_sum_over_both() {
        let sightings = [[true, true], [true, false], [false, true]];
        let mut trackers = sightings.map(|_| clean_target_tracker(|_| ()));
        for scan in 1..=20 {
            for (tracker, seen) in trackers.iter_mut().zip(sightings) {
                tracker.step(&separate_targets(scan, seen), 1.0);
                if scan == 12 {
                    tracker.reset_nis_stats();
                    assert_eq!(tracker.nis_stats(), NisStats::default());
                }
            }

            let [both, near, far] = trackers.each_ref().map(MultiObjectTracker::nis_stats);
            // The first count is at scan 4, see `nis_counts_the_updates_of_the_clean_target`.
            let counted = scan - if scan < 12 { scan.min(3) } else { 12 };
            assert_eq!([near.count, far.count], [counted; 2], "scan {scan}");
            assert_eq!(both.count, near.count + far.count, "scan {scan}");
            let sum = near.sum + far.sum;
            assert!((both.sum - sum).abs() <= 1e-9 * sum, "{both:?} {sum}");
            assert_eq!(sum > 0.0, counted > 0, "scan {scan}: {sum}");
        }
        let clusters = hypotheses_of(&trackers[0]).forest.clusters();
        assert!(clusters.len() >= 2, "the targets must be separate");
    }

    /// The second track continues bit for bit as in a tracker whose first
    /// track was not reclassified.
    #[test]
    fn reclassification_leaves_a_separate_target_unchanged() {
        let mut trackers = [(); 2].map(|()| clean_target_tracker(|_| ()));
        for scan in 1..=12 {
            for tracker in &mut trackers {
                tracker.step(&separate_targets(scan, [true, true]), 1.0);
            }
            if scan == 6 {
                let id = trackers[0].tracks[0].id;
                assert!(trackers[0].reclassify(id, TargetClass::Aircraft));
                let held: HashSet<_> = hypotheses_of(&trackers[0])
                    .held_tracks()
                    .map(|(_, state)| (state.track.id == id, state.track.class))
                    .collect();
                let expected = [(true, TargetClass::Aircraft), (false, TargetClass::Unknown)];
                assert_eq!(held, HashSet::from(expected));
            }
        }

        let [edited, unedited] = trackers.each_ref().map(|t| t.tracks.as_slice());
        assert_eq!((edited.len(), unedited.len()), (2, 2));
        assert_eq!(edited[0].class, TargetClass::Aircraft);
        assert_eq!(edited[0].total_hits, 12);
        assert_eq!(edited[1].class, TargetClass::Unknown);
        assert_eq!(edited[1].state, unedited[1].state);
        assert_eq!(edited[1].covariance, unedited[1].covariance);
        assert_eq!(edited[1].history, unedited[1].history);
    }

    /// An ID ends when no hypothesis of any cluster holds it, whatever the
    /// other clusters do.
    #[test]
    fn a_track_that_ended_is_forgotten_while_a_separate_one_continues() {
        let mut tracker = clean_target_tracker(|_| ());
        for scan in 1..=8 {
            tracker.step(&separate_targets(scan, [true, true]), 1.0);
        }
        let [ended, other] = [0, 1].map(|index| tracker.tracks[index].id);
        assert_eq!(hypotheses_of(&tracker).histories.len(), 2);

        for scan in 9..=13 {
            tracker.step(&separate_targets(scan, [false, true]), 1.0);
            let held = scan < 13;
            let hypotheses = hypotheses_of(&tracker);
            assert_eq!(hypotheses.histories.contains_key(&ended), held, "{scan}");
            assert!(hypotheses.histories.contains_key(&other), "scan {scan}");
        }
        assert!(!tracker.reclassify(ended, TargetClass::Aircraft));
        let [track] = tracker.tracks.as_slice() else {
            panic!("one track, got {}", tracker.tracks.len());
        };
        assert_eq!((track.id, track.total_hits), (other, 13));
        assert_eq!(track.history.len(), 11, "reported from scan 3");
    }

    /// Once the last track has ended and its records are committed, there is
    /// no cluster. The samples remain, a reset removes them, and every later
    /// update counts.
    #[test]
    fn nis_survives_a_scene_without_clusters_and_can_be_reset_in_it() {
        let mut tracker = clean_target_tracker(|_| ());
        track_clean_target(&mut tracker, 1, 10);
        for _ in 0..8 {
            tracker.step(&[], 1.0);
        }
        assert!(hypotheses_of(&tracker).forest.clusters().is_empty());
        assert!(tracker.tracks.is_empty());
        assert_eq!(tracker.nis_stats().count, 7);

        tracker.reset_nis_stats();
        assert_eq!(tracker.nis_stats(), NisStats::default());
        track_clean_target(&mut tracker, 19, 38);
        assert_eq!(tracker.nis_stats().count, 17);
    }

    #[test]
    fn history_skips_the_birth_and_keeps_the_newest_states() {
        let state = |x: f64| DVector::from_column_slice(&[x]);
        let mut track = Track::new(state(0.0), DMatrix::identity(1, 1), TargetClass::Unknown);
        track.max_history = 3;
        let mut history = Vec::new();

        extend_history(&mut history, &track);
        assert!(history.is_empty(), "a birth is no entry");

        for x in 1..=5 {
            track.age += 1;
            track.state = state(f64::from(x));
            extend_history(&mut history, &track);
        }
        assert_eq!(history, [state(3.0), state(4.0), state(5.0)]);

        track.max_history = 0;
        extend_history(&mut history, &track);
        assert!(history.is_empty(), "a limit of 0 keeps nothing");
    }

    /// Invalid parameters are refused before the forest is configured, where a
    /// depth or a limit of 0 would silently mean "none".
    #[test]
    fn hypotheses_refuse_invalid_parameters() {
        let refused = |n_scan, k_best, birth_density| {
            Hypotheses::new(n_scan, k_best, 0.9, 1e-6, birth_density)
                .err()
                .expect("refused")
        };
        assert_eq!(refused(0, 50, 1e-7), "n_scan must be at least 1, got 0");
        assert_eq!(refused(3, 0, 1e-7), "k_best must be at least 1, got 0");
        assert_eq!(
            refused(3, 50, 0.0),
            "birth_density must be finite and positive, got 0"
        );
        assert!(Hypotheses::new(3, 50, 0.9, 1e-6, 1e-7).is_ok());
    }
}
