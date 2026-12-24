//! The tracker's side of multi-hypothesis tracking.
//!
//! [`MhtTree`](thresh_association::mht::MhtTree) is generic over the tracks.
//! [`ScanModel`] gives it the tracker's own: prediction through the class
//! heads, the Kalman update, births and the lifecycle policies, all through
//! the functions that Hungarian association uses. A track therefore behaves
//! the same under both strategies, except for the position covariance it is
//! born with (see [`ScanModel::birth`]).
//!
//! The checks of the MHT configuration are here as well.

use std::cell::RefCell;
use std::f64::consts::PI;

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
use thresh_association::mht::{Innovation, TrackModel};
use thresh_core::track::{TargetClass, TrackState};

use crate::heads::HeadRegistry;
use crate::lifecycle::update_lifecycle;
use crate::track::Track;
use crate::tracker::{
    CvTransitionCache, birth_moments, counted_nis, kalman_update_track, observation_for_dim,
    observes, predict_through_head,
};

/// One track of one hypothesis after a scan: the state type of the tree.
#[derive(Debug, Clone)]
pub(crate) struct MhtTrack {
    /// The track, with an empty [`Track::history`]. Hypotheses that share a
    /// track's past share this value, so a history in it would be copied at
    /// every scan. The tracker keeps the reported history per ID instead.
    pub(crate) track: Track,
    /// NIS of the update that produced this state, if it is a sample for
    /// [`NisStats`](crate::tracker::NisStats). `None` after a birth, after a
    /// miss, and after an update that [`counted_nis`] excludes.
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
    /// `None` if the innovation covariance is not positive definite. No
    /// detection can then be assigned to the track.
    likelihood: Option<InnovationLikelihood>,
}

/// The Gaussian of a predicted measurement, factored once per prediction.
struct InnovationLikelihood {
    /// Cholesky factor of the innovation covariance S.
    factor: Cholesky<f64, Dyn>,
    /// `−½ (m ln 2π + ln det S)`, the log density at a zero residual.
    log_peak: f64,
}

impl InnovationLikelihood {
    /// `None` if `innovation_covariance` has no Cholesky factor.
    fn new(innovation_covariance: DMatrix<f64>) -> Option<Self> {
        let dim = innovation_covariance.nrows() as f64;
        let factor = Cholesky::new(innovation_covariance)?;
        let log_peak = -0.5 * (dim * (2.0 * PI).ln() + factor.ln_determinant());
        Some(Self { factor, log_peak })
    }

    fn evaluate(&self, residual: &DVector<f64>) -> Innovation {
        let d2 = residual.dot(&self.factor.solve(residual));
        Innovation {
            d2,
            log_density: self.log_peak - 0.5 * d2,
        }
    }
}

/// The tracker's tracks as the hypothesis tree sees them during one scan.
///
/// A model is valid for one scan only: it fixes the time step, and it caches
/// transition matrices that depend on the step and on the registry.
pub(crate) struct ScanModel<'a> {
    heads: &'a HeadRegistry,
    observation_matrix: &'a DMatrix<f64>,
    measurement_noise: &'a DMatrix<f64>,
    dt: f64,
    /// The tree predicts through a shared reference.
    cv_cache: RefCell<CvTransitionCache>,
}

impl<'a> ScanModel<'a> {
    /// A model for one scan, `dt` after the previous one.
    pub(crate) fn new(
        heads: &'a HeadRegistry,
        observation_matrix: &'a DMatrix<f64>,
        measurement_noise: &'a DMatrix<f64>,
        dt: f64,
    ) -> Self {
        Self {
            heads,
            observation_matrix,
            measurement_noise,
            dt,
            cv_cache: RefCell::new(CvTransitionCache::new()),
        }
    }

    /// Applies the lifecycle policies of the track's class to one scan and
    /// wraps the result as a tree state.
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
            likelihood: InnovationLikelihood::new(innovation_covariance),
        }
    }

    fn innovation(
        &self,
        prediction: &PredictedTrack,
        (position, _): &Self::Detection,
    ) -> Option<Innovation> {
        let likelihood = prediction.likelihood.as_ref()?;
        Some(likelihood.evaluate(&(position - &prediction.predicted_measurement)))
    }

    /// The tree asks for this only after [`Self::innovation`] found a
    /// Cholesky factor of S, so the inverse that the update takes exists.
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
    /// Every call issues a new [`TrackId`](thresh_core::track::TrackId). The
    /// tree calls this once per detection and scan and shares the result, so
    /// all hypotheses that start a track from one detection report one ID.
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
/// The birth density must be positive although the tree accepts 0: an MHT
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
pub(crate) fn validate_gate_and_noise(
    gate_threshold: f64,
    measurement_noise_sigma: f64,
) -> Result<(), String> {
    if gate_threshold.is_nan() || gate_threshold <= 0.0 {
        return Err(format!(
            "gate_threshold must be positive (infinity means no gate), got {gate_threshold}"
        ));
    }
    require_finite_positive("measurement_noise_sigma", measurement_noise_sigma)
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

    use thresh_association::mht::{DetectionLabel, MhtTree, MhtTreeConfig, TrackEvent, TrackKey};
    use thresh_filter::imm::ImmConfig;
    use thresh_filter::models::cv::ConstantVelocity;
    use thresh_filter::traits::{LinearModel, MotionModel};

    use super::*;
    use crate::heads::TrackHead;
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

        fn model(&self, dt: f64) -> ScanModel<'_> {
            ScanModel::new(&self.heads, &self.h, &self.r, dt)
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
    const INVALID_NOISE: [(f64, &str); 4] = [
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
}
