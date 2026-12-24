//! Hypothesis-oriented MHT tree with one set of track states per hypothesis.
//!
//! [`MhtTree::step`] processes one scan in these phases:
//!
//! 1. Predict every distinct track state and evaluate its gated detections.
//! 2. Describe the children of each hypothesis as an assignment problem.
//! 3. Find the best child of each hypothesis.
//! 4. Commit the oldest open decisions of the best child overall, and drop the
//!    hypotheses that decided differently (N-scan pruning).
//! 5. Rank the k best children of the remaining hypotheses (k-best pruning).
//! 6. Compute the tracks and the scan record of those children.
//!
//! Committing before ranking costs nothing. A parent already carries the
//! decisions being committed, because the window is at least one scan long, so
//! the best child overall is known once each parent's best child is.
//!
//! # References
//!
//! Reid, D. (1979). An algorithm for tracking multiple targets. *IEEE Trans.
//! on Automatic Control*, 24(6), 843-854.
//!
//! Cox, I. J. and Hingorani, S. L. (1996). An efficient implementation of
//! Reid's multiple hypothesis tracking algorithm and its evaluation for the
//! purpose of visual tracking. *IEEE Trans. on Pattern Analysis and Machine
//! Intelligence*, 18(2), 138-150.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::rc::Rc;

use super::kbest::{
    AssignmentProblem, AssignmentSolver, Child, Choice, Subset, best_children, k_best_children,
};

/// State estimation for the tracks of an [`MhtTree`].
///
/// The model is passed to every [`MhtTree::step`], so it can depend on the
/// time since the last scan. All methods must be deterministic: the tree calls
/// each of them once per scan for each distinct input and shares the result
/// between hypotheses.
pub trait TrackModel {
    /// Estimate of one track after a scan.
    ///
    /// Hypotheses and the records of past scans share states by reference, so a
    /// state must not change through a shared reference, for example through a
    /// `Cell`. Such a change would also rewrite the records.
    type State;
    /// A state predicted to the time of the current scan, with anything worth
    /// computing only once per prediction, such as the factor of the
    /// innovation covariance.
    type Prediction;
    /// One detection.
    type Detection;

    /// Predicts a state to the time of the current scan.
    fn predict(&self, state: &Self::State) -> Self::Prediction;

    /// Compares a detection with a prediction. `None` if the innovation
    /// covariance is not positive definite, which makes the assignment
    /// infeasible.
    fn innovation(
        &self,
        prediction: &Self::Prediction,
        detection: &Self::Detection,
    ) -> Option<Innovation>;

    /// State after the track was assigned a detection.
    fn update(&self, prediction: &Self::Prediction, detection: &Self::Detection) -> Self::State;

    /// State after the track was missed.
    fn miss(&self, prediction: &Self::Prediction) -> Self::State;

    /// State of a track that starts from a detection.
    ///
    /// `None` if the detection is unusable, for example because a component is
    /// not finite. It can then only be a false alarm: it neither starts a track
    /// nor updates one. The tree asks this for every detection, also when the
    /// configuration disables births.
    fn birth(&self, detection: &Self::Detection) -> Option<Self::State>;

    /// Whether a track in this state has ended.
    ///
    /// Checked on every state that a scan produces. A retired track leaves the
    /// hypothesis and adds no score to its later scans.
    fn is_retired(&self, _state: &Self::State) -> bool {
        false
    }
}

/// Comparison of one detection with one predicted track.
///
/// An assignment with a value that is not finite is infeasible. So is a set of
/// assignments whose log densities add up to minus infinity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Innovation {
    /// Squared Mahalanobis distance.
    pub d2: f64,
    /// Natural logarithm of the predicted measurement density at the
    /// detection, per unit volume of the measurement space.
    ///
    /// It must be the logarithm of an actual density. That can be a very large
    /// negative number but never a very large positive one: densities up to
    /// `f64::MAX` have logarithms below 710. The tree relies on this. With
    /// values so large that their sum overflows to plus infinity, it loses
    /// valid hypotheses and can be left with none.
    pub log_density: f64,
}

/// Parameters of an [`MhtTree`].
///
/// # Scores
///
/// A child hypothesis scores its parent's score plus, for the scan:
///
/// | Event | Term |
/// |---|---|
/// | track assigned a detection | `ln(P_D * density / λ_FA)` |
/// | track missed | `ln(1 - P_D)` |
/// | false alarm | `0` |
/// | new track | `ln(λ_B / λ_FA)` |
///
/// This is the log-likelihood ratio against "every detection is a false
/// alarm". `P_D` is [`detection_prob`](Self::detection_prob), `λ_FA` is
/// [`false_alarm_density`](Self::false_alarm_density) and `λ_B` is
/// [`birth_density`](Self::birth_density).
///
/// # Units
///
/// Both densities are expected counts per scan and per unit volume of the
/// measurement space, in the units of the detections: per m³ for positions in
/// metres. A density in other units is not detected as an error. It usually
/// shows up as tracks that never start.
///
/// # When a track can start
///
/// A detection starts a lasting track only if the best hypothesis still says so
/// when the detection's scan is committed, `n_scan` scans later. With
/// `λ_B < λ_FA`, the updates inside the window must therefore outweigh the
/// birth term. The hypothesis limit matters too, see [`k_best`](Self::k_best).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhtTreeConfig {
    /// Probability that a track is detected in a scan, in (0, 1).
    pub detection_prob: f64,
    /// Density of false alarms `λ_FA`. Finite and positive.
    pub false_alarm_density: f64,
    /// Density of new tracks `λ_B`. Finite; 0 disables births.
    pub birth_density: f64,
    /// N-scan depth: after scan t, the decisions of scans 1 to t − N are
    /// committed. `None` never commits, so records accumulate without bound.
    pub n_scan: Option<NonZeroUsize>,
    /// Number of hypotheses kept after a scan. `None` keeps all of them, which
    /// is only feasible for very small scenes.
    ///
    /// When `λ_B < λ_FA`, use at least the number of detections per scan plus
    /// one, with a margin. In a first scan, "all false alarms" ranks first,
    /// followed by one hypothesis per detection that starts only that track,
    /// all with the same score. A smaller limit leaves some detections without
    /// a hypothesis that starts their track.
    ///
    /// The time per scan grows with this limit, see [`MhtTree`].
    pub k_best: Option<NonZeroUsize>,
}

impl MhtTreeConfig {
    /// Checks that every parameter is in its range.
    ///
    /// # Errors
    ///
    /// Names the first invalid parameter and its value.
    pub fn validate(&self) -> Result<(), String> {
        let Self {
            detection_prob,
            false_alarm_density,
            birth_density,
            ..
        } = *self;
        if !(detection_prob > 0.0 && detection_prob < 1.0) {
            return Err(format!(
                "detection_prob must be greater than 0 and less than 1, got {detection_prob}"
            ));
        }
        if !(false_alarm_density.is_finite() && false_alarm_density > 0.0) {
            return Err(format!(
                "false_alarm_density must be finite and positive, got {false_alarm_density}"
            ));
        }
        if !(birth_density.is_finite() && birth_density >= 0.0) {
            return Err(format!(
                "birth_density must be finite and not negative, got {birth_density}"
            ));
        }
        Ok(())
    }
}

/// Identity of a track. It is the same in every hypothesis that contains the
/// track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TrackKey {
    /// A track the tree was created with, by its position in that list.
    Prior(usize),
    /// A track started by a detection.
    Born {
        /// Scan of the detection. The first scan is 1.
        scan: usize,
        /// Index of the detection in that scan.
        detection: usize,
    },
}

/// What one scan did to an existing track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrackEvent {
    /// No detection was assigned to the track.
    Missed,
    /// The detection with this index was assigned to the track.
    Detected(usize),
}

/// Label of a detection that no existing track was assigned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetectionLabel {
    /// The detection is a false alarm.
    FalseAlarm,
    /// The detection started this track.
    NewTrack(TrackKey),
}

/// One scan of a track that existed before the scan.
#[derive(Debug)]
pub struct TrackRecord<S> {
    /// The track.
    pub key: TrackKey,
    /// What the scan did to it.
    pub event: TrackEvent,
    /// Its state after the scan, also if the track retired in that state.
    pub state: Rc<S>,
}

/// One scan of one hypothesis.
#[derive(Debug)]
pub struct ScanRecord<S> {
    /// Number of the scan. The first scan is 1.
    pub scan: usize,
    /// Every track that existed before the scan, in the order of
    /// [`Leaf::tracks`].
    pub tracks: Vec<TrackRecord<S>>,
    /// Index and label of every detection that no existing track was assigned,
    /// by index.
    pub unassigned: Vec<(usize, DetectionLabel)>,
}

impl<S> ScanRecord<S> {
    /// Whether two hypotheses decided a scan the same way. States are not
    /// compared: they follow from the decisions.
    fn decides_like(&self, other: &Self) -> bool {
        let decision = |track: &TrackRecord<S>| (track.key, track.event);
        self.scan == other.scan
            && self.unassigned == other.unassigned
            && (self.tracks.iter().map(decision)).eq(other.tracks.iter().map(decision))
    }
}

/// A global hypothesis: one complete explanation of all detections so far.
#[derive(Debug)]
pub struct Leaf<S> {
    score: f64,
    tracks: Vec<(TrackKey, Rc<S>)>,
    window: Vec<Rc<ScanRecord<S>>>,
}

impl<S> Leaf<S> {
    /// Cumulative score, see [`MhtTreeConfig`]. Always finite.
    pub fn score(&self) -> f64 {
        self.score
    }

    /// Current tracks: prior tracks first, then by birth scan and detection.
    pub fn tracks(&self) -> &[(TrackKey, Rc<S>)] {
        &self.tracks
    }

    /// Records of the scans that are not committed yet, oldest first.
    pub fn window(&self) -> &[Rc<ScanRecord<S>>] {
        &self.window
    }
}

/// Multi-hypothesis tracking over whole-scene hypotheses.
///
/// # Ranking and ties
///
/// One ranking, by descending score, decides the best hypothesis, what is
/// committed and what is kept. Processing the same scans again gives the same
/// hypotheses in the same order. The order among scores that are equal up to
/// rounding is repeatable but arbitrary, and when such a group straddles the
/// hypothesis limit, any of its members may be kept.
///
/// # Storage
///
/// Between scans, the tree holds the current track states of the kept
/// hypotheses and one record for each of their uncommitted scans: at most
/// `k_best * n_scan` records. Hypotheses with the same history for a track
/// share its states. Everything else is released when `step` returns,
/// including the committed scan once the caller drops it.
///
/// # Limits
///
/// One list of hypotheses covers the whole scene. The ambiguities of unrelated
/// tracks multiply and compete for the same `k_best` places.
///
/// A scan with M detections solves one assignment problem per hypothesis and up
/// to `k_best * M` more. A bound on the score usually rules out most of the
/// latter, but that is not guaranteed. The time to solve a problem grows with
/// M, with the number of tracks and with the number of pairs of a track and a
/// detection inside the gate. The memory used during a scan grows with `k_best`
/// times the sum of these three.
///
/// Detections far from every track are cheap, but they still count towards the
/// limit: when `λ_B < λ_FA`, it has to grow with M, see
/// [`k_best`](MhtTreeConfig::k_best).
#[derive(Debug)]
pub struct MhtTree<S> {
    config: MhtTreeConfig,
    /// Number of scans processed.
    scan: usize,
    /// Ranked best first. Never empty, because the child that misses every
    /// track and starts none always has a finite score.
    leaves: Vec<Leaf<S>>,
    solver: AssignmentSolver,
}

impl<S> MhtTree<S> {
    /// Creates a tree with one hypothesis, which holds the `initial` tracks as
    /// [`TrackKey::Prior`] 0, 1 and so on.
    ///
    /// # Errors
    ///
    /// If [`MhtTreeConfig::validate`] rejects the configuration.
    pub fn new(config: MhtTreeConfig, initial: Vec<S>) -> Result<Self, String> {
        config.validate()?;
        let tracks = initial
            .into_iter()
            .enumerate()
            .map(|(index, state)| (TrackKey::Prior(index), Rc::new(state)))
            .collect();
        Ok(Self {
            config,
            scan: 0,
            leaves: vec![Leaf {
                score: 0.0,
                tracks,
                window: Vec::new(),
            }],
            solver: AssignmentSolver::default(),
        })
    }

    /// Processes one scan. Returns the scan it committed, if any.
    ///
    /// A detection can be assigned to a track only if its squared distance is
    /// at most `gate`. The gate does not depend on the densities or on the
    /// score of the assignment. `None` and infinity exclude nothing, while a
    /// NaN or negative gate excludes every assignment.
    ///
    /// A scan without detections is a full scan: every track is missed, and the
    /// window moves on.
    pub fn step<M: TrackModel<State = S>>(
        &mut self,
        model: &M,
        detections: &[M::Detection],
        gate: Option<f64>,
    ) -> Option<Rc<ScanRecord<S>>> {
        self.scan += 1;
        let mut work = ScanWork::new(model, detections, self.scan, &self.leaves);
        let births = work.birth_values(&self.config);
        let problems = work.assignment_problems(&self.leaves, &self.config, gate, &births);
        let mut best = best_children(&problems, &mut self.solver);
        let committed = self.decide_commitment(&best);
        if let Some(record) = &committed {
            best.retain(|(child, _)| self.leaves[child.parent].agrees_with(record));
        }
        let kept = k_best_children(&problems, best, self.config.k_best, &mut self.solver);
        let committed_scans = usize::from(committed.is_some());
        self.leaves = kept
            .iter()
            .map(|child| work.build_leaf(&self.leaves[child.parent], child, committed_scans))
            .collect();
        committed
    }

    /// Hypotheses kept after the last scan, best first. Before the first scan
    /// it holds the initial hypothesis. Never empty, provided the model keeps to
    /// the range of [`Innovation::log_density`].
    pub fn leaves(&self) -> &[Leaf<S>] {
        &self.leaves
    }

    /// Replaces the current state of a track in every hypothesis that holds it.
    ///
    /// `f` runs once per distinct state. Records of past scans keep the states
    /// they had. Returns whether any hypothesis holds the track.
    pub fn edit_track(&mut self, key: TrackKey, mut f: impl FnMut(&S) -> S) -> bool {
        // Holding on to the old states keeps their addresses unique.
        let mut edited: HashMap<*const S, (Rc<S>, Rc<S>)> = HashMap::new();
        let states = self
            .leaves
            .iter_mut()
            .filter_map(|leaf| leaf.tracks.iter_mut().find(|(k, _)| *k == key))
            .map(|(_, state)| state);
        for state in states {
            let (_, new) = edited
                .entry(Rc::as_ptr(state))
                .or_insert_with(|| (Rc::clone(state), Rc::new(f(state))));
            *state = Rc::clone(new);
        }
        !edited.is_empty()
    }

    /// The scan that leaves the window, as decided by the parent of the best
    /// child. `None` while the window is still filling.
    fn decide_commitment(&self, best: &[(Child, Subset)]) -> Option<Rc<ScanRecord<S>>> {
        let depth = self.config.n_scan?.get();
        if self.scan <= depth {
            return None;
        }
        let parent = &self.leaves[best.iter().map(|(child, _)| child).max()?.parent];
        parent.window.first().map(Rc::clone)
    }
}

impl<S> Leaf<S> {
    /// Whether the oldest open decisions are those of `record`. Older ones were
    /// committed, so every kept hypothesis already shares them.
    fn agrees_with(&self, record: &ScanRecord<S>) -> bool {
        let oldest = self.window.first();
        oldest.is_some_and(|oldest| oldest.decides_like(record))
    }
}

/// A state produced by the current scan.
struct Outcome<S> {
    state: Rc<S>,
    retired: bool,
}

impl<S> Outcome<S> {
    fn new<M: TrackModel<State = S>>(model: &M, state: S) -> Self {
        Self {
            retired: model.is_retired(&state),
            state: Rc::new(state),
        }
    }

    /// The track as it enters the next scan, unless it retired.
    fn survivor(&self, key: TrackKey) -> Option<(TrackKey, Rc<S>)> {
        (!self.retired).then(|| (key, Rc::clone(&self.state)))
    }
}

/// Everything that one scan computes once and shares between hypotheses.
struct ScanWork<'a, M: TrackModel> {
    model: &'a M,
    detections: &'a [M::Detection],
    scan: usize,
    /// One per detection. `None` marks an unusable detection.
    births: Vec<Option<Outcome<M::State>>>,
    /// One per distinct track state.
    predictions: Vec<M::Prediction>,
    /// For each track of each hypothesis, the index of its prediction.
    prediction_of: Vec<Vec<usize>>,
    /// States after the scan, by prediction and event.
    outcomes: HashMap<(usize, TrackEvent), Outcome<M::State>>,
}

impl<'a, M: TrackModel> ScanWork<'a, M> {
    fn new(
        model: &'a M,
        detections: &'a [M::Detection],
        scan: usize,
        leaves: &[Leaf<M::State>],
    ) -> Self {
        let births = detections
            .iter()
            .map(|z| model.birth(z).map(|state| Outcome::new(model, state)))
            .collect();
        let mut work = Self {
            model,
            detections,
            scan,
            births,
            predictions: Vec::new(),
            prediction_of: Vec::new(),
            outcomes: HashMap::new(),
        };
        work.predict_tracks(leaves);
        work
    }

    /// Predicts every distinct state once. Hypotheses share a state exactly
    /// when they hold the same allocation.
    fn predict_tracks(&mut self, leaves: &[Leaf<M::State>]) {
        let mut index_of: HashMap<*const M::State, usize> = HashMap::new();
        for leaf in leaves {
            let mut indices = Vec::with_capacity(leaf.tracks.len());
            for (_, state) in &leaf.tracks {
                let index = *index_of.entry(Rc::as_ptr(state)).or_insert_with(|| {
                    self.predictions.push(self.model.predict(state));
                    self.predictions.len() - 1
                });
                indices.push(index);
            }
            self.prediction_of.push(indices);
        }
    }

    /// One problem per hypothesis. An option's value is relative to missing
    /// the track, which makes the misses a constant of the problem.
    fn assignment_problems<'b>(
        &self,
        leaves: &[Leaf<M::State>],
        config: &MhtTreeConfig,
        gate: Option<f64>,
        births: &'b [Option<f64>],
    ) -> Vec<AssignmentProblem<'b>> {
        let miss = (-config.detection_prob).ln_1p();
        let detected = config.detection_prob.ln() - config.false_alarm_density.ln();
        let gated: Vec<Vec<(usize, f64)>> = self
            .predictions
            .iter()
            .map(|prediction| self.gated_detections(prediction, gate, detected - miss))
            .collect();
        leaves
            .iter()
            .zip(&self.prediction_of)
            .map(|(leaf, prediction_of)| AssignmentProblem {
                base_score: leaf.score + miss * leaf.tracks.len() as f64,
                track_count: leaf.tracks.len(),
                births,
                tracks: tracks_by_detection(births.len(), &gated, prediction_of),
            })
            .collect()
    }

    /// Detections that the predicted track can be assigned, with the value
    /// `offset + log_density` of each assignment.
    fn gated_detections(
        &self,
        prediction: &M::Prediction,
        gate: Option<f64>,
        offset: f64,
    ) -> Vec<(usize, f64)> {
        let gate = gate.unwrap_or(f64::INFINITY);
        let usable = self
            .detections
            .iter()
            .enumerate()
            .filter(|&(detection, _)| self.births[detection].is_some());
        usable
            .filter_map(|(detection, z)| {
                let Innovation { d2, log_density } = self.model.innovation(prediction, z)?;
                let value = offset + log_density;
                (d2.is_finite() && d2 <= gate && value.is_finite()).then_some((detection, value))
            })
            .collect()
    }

    /// For each detection, the value of starting a track. `None` if it cannot.
    fn birth_values(&self, config: &MhtTreeConfig) -> Vec<Option<f64>> {
        let value = (config.birth_density > 0.0)
            .then(|| log_density_ratio(config.birth_density, config.false_alarm_density));
        self.births
            .iter()
            .map(|born| value.filter(|_| born.is_some()))
            .collect()
    }

    /// Computes the tracks and the record of a kept child. The first
    /// `committed_scans` records of the parent are left behind.
    fn build_leaf(
        &mut self,
        parent: &Leaf<M::State>,
        child: &Child,
        committed_scans: usize,
    ) -> Leaf<M::State> {
        let mut events = vec![TrackEvent::Missed; parent.tracks.len()];
        let mut unassigned = Vec::new();
        let mut born = Vec::new();
        for (detection, &choice) in child.choices.iter().enumerate() {
            match choice {
                Choice::Track(track) => events[track] = TrackEvent::Detected(detection),
                Choice::FalseAlarm => unassigned.push((detection, DetectionLabel::FalseAlarm)),
                Choice::NewTrack => {
                    let scan = self.scan;
                    let key = TrackKey::Born { scan, detection };
                    unassigned.push((detection, DetectionLabel::NewTrack(key)));
                    let outcome = self.births[detection].as_ref();
                    born.extend(outcome.and_then(|outcome| outcome.survivor(key)));
                }
            }
        }

        let mut tracks = Vec::with_capacity(events.len() + born.len());
        let mut records = Vec::with_capacity(events.len());
        for (index, (&(key, _), event)) in parent.tracks.iter().zip(events).enumerate() {
            let prediction = self.prediction_of[child.parent][index];
            let outcome = self.outcome(prediction, event);
            let state = Rc::clone(&outcome.state);
            tracks.extend(outcome.survivor(key));
            records.push(TrackRecord { key, event, state });
        }
        tracks.extend(born);

        let mut window = parent.window[committed_scans..].to_vec();
        window.push(Rc::new(ScanRecord {
            scan: self.scan,
            tracks: records,
            unassigned,
        }));
        Leaf {
            score: child.score,
            tracks,
            window,
        }
    }

    fn outcome(&mut self, prediction: usize, event: TrackEvent) -> &Outcome<M::State> {
        self.outcomes.entry((prediction, event)).or_insert_with(|| {
            let predicted = &self.predictions[prediction];
            let state = match event {
                TrackEvent::Missed => self.model.miss(predicted),
                TrackEvent::Detected(detection) => {
                    self.model.update(predicted, &self.detections[detection])
                }
            };
            Outcome::new(self.model, state)
        })
    }
}

/// `ln(density / reference)` of two positive densities.
///
/// Within a factor of two the difference of the densities is exact, so nearly
/// equal ones keep a ratio other than zero. Beyond that, separate logarithms
/// avoid an overflow of the ratio.
fn log_density_ratio(density: f64, reference: f64) -> f64 {
    if density <= 2.0 * reference && reference <= 2.0 * density {
        ((density - reference) / reference).ln_1p()
    } else {
        density.ln() - reference.ln()
    }
}

/// For each detection, the tracks of one hypothesis that can be assigned it.
fn tracks_by_detection(
    detections: usize,
    gated: &[Vec<(usize, f64)>],
    prediction_of: &[usize],
) -> Vec<Vec<(usize, f64)>> {
    let mut tracks = vec![Vec::new(); detections];
    for (track, &prediction) in prediction_of.iter().enumerate() {
        for &(detection, value) in &gated[prediction] {
            tracks[detection].push((track, value));
        }
    }
    tracks
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::HashSet;
    use std::f64::consts::PI;

    /// Counts its live instances through a shared counter.
    #[derive(Debug)]
    struct LiveToken(Rc<Cell<usize>>);

    impl LiveToken {
        fn new(counter: &Rc<Cell<usize>>) -> Self {
            counter.set(counter.get() + 1);
            Self(Rc::clone(counter))
        }
    }

    impl Drop for LiveToken {
        fn drop(&mut self) {
            self.0.set(self.0.get() - 1);
        }
    }

    #[derive(Debug)]
    struct Scalar {
        mean: f64,
        variance: f64,
        /// Misses since the last detection.
        coasted: usize,
        _live: LiveToken,
    }

    impl Scalar {
        fn values(&self) -> (f64, f64, usize) {
            (self.mean, self.variance, self.coasted)
        }
    }

    /// Scalar random walk that counts the calls the tree makes.
    struct Walk {
        process_variance: f64,
        measurement_variance: f64,
        /// Misses in a row that end a track.
        max_coasted: usize,
        /// A detection that `birth` rejects although it is finite.
        unusable: Option<f64>,
        live: Rc<Cell<usize>>,
        predictions: Cell<usize>,
        updates: Cell<usize>,
        misses: Cell<usize>,
        births: Cell<usize>,
    }

    impl Default for Walk {
        fn default() -> Self {
            Self {
                process_variance: 0.5,
                measurement_variance: 0.5,
                max_coasted: usize::MAX,
                unusable: None,
                live: Rc::default(),
                predictions: Cell::new(0),
                updates: Cell::new(0),
                misses: Cell::new(0),
                births: Cell::new(0),
            }
        }
    }

    impl Walk {
        fn state(&self, mean: f64, variance: f64, coasted: usize) -> Scalar {
            Scalar {
                mean,
                variance,
                coasted,
                _live: LiveToken::new(&self.live),
            }
        }

        fn priors(&self, estimates: &[(f64, f64)]) -> Vec<Scalar> {
            let states = estimates.iter();
            states.map(|&(m, p)| self.state(m, p, 0)).collect()
        }
    }

    fn increment(counter: &Cell<usize>) {
        counter.set(counter.get() + 1);
    }

    impl TrackModel for Walk {
        type State = Scalar;
        type Prediction = (f64, f64, usize);
        type Detection = f64;

        fn predict(&self, state: &Scalar) -> Self::Prediction {
            increment(&self.predictions);
            let variance = state.variance + self.process_variance;
            (state.mean, variance, state.coasted)
        }

        fn innovation(&self, &(mean, p, _): &Self::Prediction, z: &f64) -> Option<Innovation> {
            let s = p + self.measurement_variance;
            (s > 0.0).then(|| {
                let d2 = (z - mean).powi(2) / s;
                Innovation {
                    d2,
                    log_density: -0.5 * (d2 + (2.0 * PI * s).ln()),
                }
            })
        }

        fn update(&self, &(mean, p, _): &Self::Prediction, z: &f64) -> Scalar {
            increment(&self.updates);
            let gain = p / (p + self.measurement_variance);
            self.state(mean + gain * (z - mean), (1.0 - gain) * p, 0)
        }

        fn miss(&self, &(mean, p, coasted): &Self::Prediction) -> Scalar {
            increment(&self.misses);
            self.state(mean, p, coasted + 1)
        }

        fn birth(&self, z: &f64) -> Option<Scalar> {
            increment(&self.births);
            let usable = z.is_finite() && self.unusable != Some(*z);
            usable.then(|| self.state(*z, self.measurement_variance, 0))
        }

        fn is_retired(&self, state: &Scalar) -> bool {
            state.coasted >= self.max_coasted
        }
    }

    /// Gives every pair of a track and a detection the same comparison.
    struct Constant(Innovation);

    impl TrackModel for Constant {
        type State = ();
        type Prediction = ();
        type Detection = ();

        fn predict(&self, _: &()) {}

        fn innovation(&self, _: &(), _: &()) -> Option<Innovation> {
            Some(self.0)
        }

        fn update(&self, _: &(), _: &()) {}

        fn miss(&self, _: &()) {}

        fn birth(&self, _: &()) -> Option<()> {
            Some(())
        }
    }

    /// No births and no pruning.
    const BASE: MhtTreeConfig = MhtTreeConfig {
        detection_prob: 0.9,
        false_alarm_density: 0.05,
        birth_density: 0.0,
        n_scan: None,
        k_best: None,
    };

    /// Means and variances of two tracks that compete for detections near 2.
    const TWO_TRACKS: [(f64, f64); 2] = [(0.0, 1.0), (4.0, 1.0)];

    /// `base` with both limits. Zero means no limit.
    fn pruned(n_scan: usize, k_best: usize, base: MhtTreeConfig) -> MhtTreeConfig {
        MhtTreeConfig {
            n_scan: NonZeroUsize::new(n_scan),
            k_best: NonZeroUsize::new(k_best),
            ..base
        }
    }

    fn tree<S>(config: MhtTreeConfig, initial: Vec<S>) -> MhtTree<S> {
        MhtTree::new(config, initial).expect("valid configuration")
    }

    fn scores<S>(tree: &MhtTree<S>) -> Vec<f64> {
        tree.leaves().iter().map(Leaf::score).collect()
    }

    fn holds(leaf: &Leaf<Scalar>, key: TrackKey) -> bool {
        leaf.tracks().iter().any(|(k, _)| *k == key)
    }

    fn assert_near(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-10 + 1e-9 * expected.abs(),
            "actual {actual:?}, expected {expected:?}"
        );
    }

    #[test]
    fn configuration_rejects_each_invalid_parameter_by_name() {
        type Field = fn(&mut MhtTreeConfig) -> &mut f64;
        let cases: [(&str, &[f64], Field); 3] = [
            (
                "detection_prob",
                &[0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY],
                |c| &mut c.detection_prob,
            ),
            (
                "false_alarm_density",
                &[0.0, -1.0, f64::NAN, f64::INFINITY],
                |c| &mut c.false_alarm_density,
            ),
            ("birth_density", &[-1.0, f64::NAN, f64::INFINITY], |c| {
                &mut c.birth_density
            }),
        ];
        for (name, values, field) in cases {
            for &value in values {
                let mut config = BASE;
                *field(&mut config) = value;
                let error = config.validate().expect_err(name);
                assert!(error.contains(name), "{error}");
                assert!(error.ends_with(&value.to_string()), "{error}");
                assert_eq!(MhtTree::<Scalar>::new(config, vec![]).unwrap_err(), error);
            }
        }
    }

    #[test]
    fn configuration_accepts_a_birth_density_of_zero() {
        assert_eq!(BASE.validate(), Ok(()));
        let model = Walk::default();
        let mut tree = tree(BASE, vec![]);
        tree.step(&model, &[1.0, 2.0], None);
        assert_eq!(scores(&tree), [0.0]);
        assert!(tree.leaves()[0].tracks().is_empty());
    }

    #[test]
    fn extreme_densities_give_finite_scores() {
        let config = MhtTreeConfig {
            false_alarm_density: 1e300,
            birth_density: 1e-300,
            ..BASE
        };
        let model = Walk::default();
        let mut tree = tree(config, model.priors(&TWO_TRACKS));
        tree.step(&model, &[2.1], None);
        assert_eq!(tree.leaves().len(), 4);
        assert!(scores(&tree).iter().all(|score| score.is_finite()));
    }

    /// Scores after two scans when each scan also has the detections `extra`.
    fn scores_with(model: &Walk, birth_density: f64, extra: &[f64]) -> Vec<f64> {
        let config = MhtTreeConfig {
            birth_density,
            ..BASE
        };
        let mut tree = tree(config, model.priors(&TWO_TRACKS));
        for z in [2.1, 3.0] {
            tree.step(model, &[extra, &[z]].concat(), None);
        }
        scores(&tree)
    }

    /// `mht-tracking` scenario "Non-finite detection".
    #[test]
    fn an_unusable_detection_scores_the_same_as_its_absence() {
        let model = Walk {
            unusable: Some(2.0),
            ..Walk::default()
        };
        for birth_density in [0.0, 0.02] {
            let expected = scores_with(&model, birth_density, &[]);
            for extra in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 2.0] {
                let actual = scores_with(&model, birth_density, &[extra]);
                assert_eq!(actual, expected, "extra detection {extra}");
            }
        }
    }

    #[test]
    fn a_distance_that_overflows_is_infeasible_without_a_gate() {
        let model = Walk::default();
        for gate in [None, Some(f64::INFINITY)] {
            let mut tree = tree(BASE, model.priors(&TWO_TRACKS));
            // Finite, but its squared distance is not.
            tree.step(&model, &[1e200], gate);
            assert_eq!(tree.leaves().len(), 1);
            assert_near(tree.leaves()[0].score(), 2.0 * 0.1_f64.ln());
        }
    }

    #[test]
    fn an_assignment_with_a_value_that_is_not_finite_is_infeasible() {
        for (d2, log_density) in [
            (f64::INFINITY, 0.0),
            (f64::NAN, 0.0),
            (1.0, f64::INFINITY),
            (1.0, f64::NAN),
            (1.0, f64::NEG_INFINITY),
        ] {
            for gate in [None, Some(f64::INFINITY)] {
                let mut tree = tree(BASE, vec![()]);
                tree.step(&Constant(Innovation { d2, log_density }), &[()], gate);
                let scores = scores(&tree);
                assert_eq!(scores.len(), 1, "{d2} {log_density}: {scores:?}");
                assert_near(scores[0], 0.1_f64.ln());
            }
        }
    }

    #[test]
    fn assignments_whose_sum_overflows_are_infeasible_together() {
        // Each squared distance is about 1.7e308, so that two of the three
        // assignments have a finite sum and all three do not. Of the 34
        // children, 6 assign all three.
        for gate in [None, Some(f64::INFINITY)] {
            for k_best in [0, 50] {
                let model = Walk::default();
                let mut tree = tree(pruned(3, k_best, BASE), model.priors(&[(0.0, 0.0); 3]));
                tree.step(&model, &[1.3e154; 3], gate);
                let scores = scores(&tree);
                assert_eq!(scores.len(), 28, "{scores:?}");
                assert!(scores.iter().all(|score| score.is_finite()), "{scores:?}");
            }
        }
    }

    #[test]
    fn scores_that_overflow_over_several_scans_are_discarded() {
        let model = Constant(Innovation {
            d2: 1.0,
            log_density: -8.45e307,
        });
        let mut tree = tree(BASE, vec![(); 3]);
        // Histories with at most two assignments over all scans. In each scan
        // there are 9 ways to make one assignment and 18 to make two.
        for expected in [1 + 9 + 18, 1 + 2 * (9 + 18) + 81, 1 + 3 * (9 + 18) + 3 * 81] {
            tree.step(&model, &[(); 3], None);
            let scores = scores(&tree);
            assert_eq!(scores.len(), expected);
            assert!(scores.iter().all(|score| score.is_finite()), "{scores:?}");
        }
    }

    #[test]
    fn an_innovation_covariance_that_is_not_positive_definite_is_infeasible() {
        let model = Walk::default();
        // The first track has S = -2.0 + 0.5 + 0.5.
        let mut tree = tree(BASE, model.priors(&[(2.0, -2.0), (4.0, 1.0)]));
        tree.step(&model, &[2.1], None);
        let events: Vec<_> = tree
            .leaves()
            .iter()
            .map(|leaf| leaf.window()[0].tracks[0].event)
            .collect();
        assert_eq!(events, [TrackEvent::Missed; 2]);
    }

    /// `mht-tracking` scenario "Broad prior with a small residual".
    #[test]
    fn a_gated_assignment_that_scores_below_a_miss_is_still_generated() {
        let model = Walk::default();
        let mut tree = tree(BASE, model.priors(&[(0.0, 1e8)]));
        tree.step(&model, &[10.0], Some(9.0));
        let [missed, assigned] = tree.leaves() else {
            panic!("expected 2 hypotheses, got {}", tree.leaves().len());
        };
        assert_eq!(missed.window()[0].tracks[0].event, TrackEvent::Missed);
        let event = assigned.window()[0].tracks[0].event;
        assert_eq!(event, TrackEvent::Detected(0));
        assert!(assigned.score() < missed.score() - 1.0);
    }

    #[test]
    fn the_gate_includes_its_boundary_and_ignores_the_densities() {
        // S = 2 and d2 = 4.5 for the first track, 12.5 for the second.
        for false_alarm_density in [1e-6, 0.05, 1e6] {
            let config = MhtTreeConfig {
                false_alarm_density,
                ..BASE
            };
            for (gate, hypotheses) in [
                (4.4, 1),
                (4.5, 2),
                (12.4, 2),
                (12.5, 3),
                (f64::NAN, 1),
                (-9.0, 1),
            ] {
                let model = Walk::default();
                let mut tree = tree(config, model.priors(&[(0.0, 1.0), (8.0, 1.0)]));
                tree.step(&model, &[3.0], Some(gate));
                assert_eq!(tree.leaves().len(), hypotheses, "gate {gate}");
            }
        }
    }

    #[test]
    fn scores_follow_the_history_of_the_parent() {
        let model = Walk::default();
        let mut tree = tree(BASE, model.priors(&TWO_TRACKS));
        for z in [2.1, 3.0, 5.0] {
            tree.step(&model, &[z], None);
        }
        assert_eq!(tree.leaves().len(), 27);
        // Both tracks' events at scans 1 and 2, and the score of giving the
        // detection of scan 3 to track B.
        let (hit, miss) = (TrackEvent::Detected(0), TrackEvent::Missed);
        for (history, expected) in [
            ([[hit, miss], [hit, miss]], -1.0471246793032758),
            ([[miss, hit], [miss, hit]], -2.230062255676194),
        ] {
            let score = |last: [TrackEvent; 2]| {
                let path = [history[0], history[1], last];
                let leaf = tree.leaves().iter().find(|leaf| {
                    let scans = leaf.window().iter();
                    scans
                        .map(|scan| [scan.tracks[0].event, scan.tracks[1].event])
                        .eq(path)
                });
                leaf.expect("history is kept").score()
            };
            let both_missed = 2.0 * 0.1_f64.ln();
            assert_near(
                score([miss, hit]) - score([miss, miss]) + both_missed,
                expected,
            );
        }
    }

    #[test]
    fn n_scan_pruning_commits_the_decisions_of_the_best_hypothesis() {
        let assigned_track = |record: &ScanRecord<Scalar>| {
            let mut tracks = record.tracks.iter();
            tracks.position(|track| track.event != TrackEvent::Missed)
        };
        let unpruned = (0, [3, 9, 27, 81, 243], vec![], -5.8862025153065165);
        let depth_3 = (
            3,
            [3, 9, 27, 27, 27],
            vec![Some(0), Some(1)],
            -6.039152683541779,
        );
        for (n_scan, kept, committed, best) in [unpruned, depth_3] {
            let model = Walk::default();
            let mut tree = tree(pruned(n_scan, 0, BASE), model.priors(&TWO_TRACKS));
            let mut counts = Vec::new();
            let mut commits = Vec::new();
            for (index, z) in [2.1, 3.0, 5.0, 4.4, 0.3].into_iter().enumerate() {
                if let Some(record) = tree.step(&model, &[z], None) {
                    assert_eq!(record.scan + n_scan, index + 1);
                    commits.push(assigned_track(&record));
                }
                counts.push(tree.leaves().len());
            }
            assert_eq!(counts, kept);
            assert_eq!(commits, committed);
            assert_near(tree.leaves()[0].score(), best);
        }
    }

    /// `mht-tracking` scenario "Deleted track stops scoring", with a miss count
    /// in place of a class's deletion condition.
    #[test]
    fn a_retired_track_adds_no_more_miss_scores() {
        let miss = 0.1_f64.ln();
        for (max_coasted, expected) in [(2, [1.0, 2.0, 2.0, 2.0]), (9, [1.0, 2.0, 3.0, 4.0])] {
            let model = Walk {
                max_coasted,
                ..Walk::default()
            };
            let mut tree = tree(pruned(1, 0, BASE), model.priors(&[(0.0, 1.0)]));
            for misses in expected {
                tree.step(&model, &[], None);
                assert_near(tree.leaves()[0].score(), misses * miss);
            }
            assert_eq!(tree.leaves()[0].tracks().is_empty(), max_coasted == 2);
        }
    }

    #[test]
    fn a_track_that_is_retired_at_birth_never_enters_a_hypothesis() {
        let model = Walk {
            max_coasted: 0,
            ..Walk::default()
        };
        let config = MhtTreeConfig {
            birth_density: 0.02,
            ..BASE
        };
        let mut tree = tree(config, vec![]);
        tree.step(&model, &[1.0], None);
        let key = TrackKey::Born {
            scan: 1,
            detection: 0,
        };
        let labels = tree.leaves().iter().map(|leaf| {
            assert!(leaf.tracks().is_empty());
            leaf.window()[0].unassigned[0].1
        });
        assert_eq!(
            labels.collect::<Vec<_>>(),
            [DetectionLabel::FalseAlarm, DetectionLabel::NewTrack(key)]
        );
    }

    #[test]
    fn hypotheses_share_the_state_of_a_birth() {
        let config = MhtTreeConfig {
            birth_density: 0.02,
            ..BASE
        };
        let mut tree = tree(config, vec![]);
        tree.step(&Walk::default(), &[0.0, 50.0], None);
        for detection in 0..2 {
            let key = TrackKey::Born { scan: 1, detection };
            let tracks = tree.leaves().iter().flat_map(Leaf::tracks);
            let states: Vec<_> = tracks.filter(|(k, _)| *k == key).collect();
            assert_eq!(states.len(), 2, "with and without the other birth");
            assert!(Rc::ptr_eq(&states[0].1, &states[1].1), "{key:?}");
        }
    }

    /// Recomputes every state of one history from its decisions alone and
    /// compares the records with it. Returns the states the history ends with.
    fn replay(
        model: &Walk,
        scans: &[Vec<f64>],
        history: &[Rc<ScanRecord<Scalar>>],
        prior: (f64, f64),
    ) -> Vec<(TrackKey, (f64, f64, usize))> {
        let mut tracks = vec![(TrackKey::Prior(0), model.state(prior.0, prior.1, 0))];
        for (record, detections) in history.iter().zip(scans) {
            let keys = tracks.iter().map(|(key, _)| *key);
            assert!(keys.eq(record.tracks.iter().map(|track| track.key)));
            for ((_, state), track) in tracks.iter_mut().zip(&record.tracks) {
                let prediction = model.predict(state);
                *state = match track.event {
                    TrackEvent::Missed => model.miss(&prediction),
                    TrackEvent::Detected(j) => model.update(&prediction, &detections[j]),
                };
                assert_eq!(track.state.values(), state.values());
            }
            tracks.retain(|(_, state)| !model.is_retired(state));
            let labels = record.unassigned.iter();
            tracks.extend(labels.filter_map(|&(j, label)| match label {
                DetectionLabel::FalseAlarm => None,
                DetectionLabel::NewTrack(key) => Some((key, model.birth(&detections[j])?)),
            }));
        }
        let ends = tracks.iter().map(|(key, state)| (*key, state.values()));
        ends.collect()
    }

    #[test]
    fn records_give_the_state_after_the_scan_of_every_track() {
        let model = Walk {
            max_coasted: 1,
            ..Walk::default()
        };
        let config = MhtTreeConfig {
            birth_density: 0.04,
            ..pruned(2, 40, BASE)
        };
        let prior = (0.0, 1.0);
        let mut tree = tree(config, model.priors(&[prior]));
        let scans = [vec![0.2, 5.0], vec![0.1, 5.1], vec![5.2], vec![5.0, 0.4]];
        let mut committed = Vec::new();
        let mut retired_after_an_update = 0;
        for scan in &scans {
            committed.extend(tree.step(&model, scan, None));
            for leaf in tree.leaves() {
                let history = [&committed[..], leaf.window()].concat();
                let expected = replay(&model, &scans, &history, prior);
                let states = leaf.tracks().iter().map(|(k, s)| (*k, s.values()));
                assert_eq!(states.collect::<Vec<_>>(), expected);
                retired_after_an_update += leaf.window().iter().fold(0, |count, record| {
                    let updated = |track: &&TrackRecord<Scalar>| {
                        track.event != TrackEvent::Missed && !holds(leaf, track.key)
                    };
                    count + record.tracks.iter().filter(updated).count()
                });
            }
        }
        assert_eq!(committed.len(), 2);
        assert!(retired_after_an_update > 0, "the case must occur");
    }

    /// `mht-tracking` scenario "The hypothesis limit covers every first-scan birth".
    #[test]
    fn a_limit_of_one_more_than_the_detections_keeps_every_first_scan_birth() {
        let detections: Vec<f64> = (0..49).map(|j| f64::from(j) * 100.0).collect();
        let config = MhtTreeConfig {
            birth_density: 0.005,
            ..pruned(3, 50, BASE)
        };
        let mut tree = tree(config, vec![]);
        tree.step(&Walk::default(), &detections, Some(9.0));
        assert_eq!(tree.leaves().len(), 50);
        for detection in 0..detections.len() {
            let key = TrackKey::Born { scan: 1, detection };
            let single_birth = |leaf: &Leaf<Scalar>| leaf.tracks().len() == 1 && holds(leaf, key);
            assert!(tree.leaves().iter().any(single_birth), "{key:?}");
        }
    }

    /// The two logarithms round to the same number here. A new track must still
    /// score below a false alarm, or ties could crowd out some of the births.
    #[test]
    fn births_stay_below_false_alarms_when_the_densities_almost_agree() {
        let false_alarm_density: f64 = 1e-6;
        let birth_density = false_alarm_density.next_down();
        assert_eq!(birth_density.ln(), false_alarm_density.ln());
        let detections: Vec<f64> = (0..49).map(|j| f64::from(j) * 100.0).collect();
        let config = MhtTreeConfig {
            false_alarm_density,
            birth_density,
            ..pruned(3, 50, BASE)
        };
        let mut tree = tree(config, vec![]);
        tree.step(&Walk::default(), &detections, Some(9.0));
        assert!(tree.leaves()[0].tracks().is_empty());
        for detection in 0..detections.len() {
            let key = TrackKey::Born { scan: 1, detection };
            let single_birth = |leaf: &Leaf<Scalar>| leaf.tracks().len() == 1 && holds(leaf, key);
            assert!(tree.leaves().iter().any(single_birth), "{key:?}");
        }
    }

    #[test]
    fn log_density_ratio_is_accurate_near_one_and_finite_at_the_extremes() {
        assert_eq!(log_density_ratio(3.0, 3.0), 0.0);
        let next = log_density_ratio(1.0 + f64::EPSILON, 1.0);
        assert!((next / f64::EPSILON - 1.0).abs() < 1e-14);
        for (birth, false_alarm) in [(0.02, 0.01), (0.021, 0.01), (0.005, 0.01), (1e-7, 1e-6)] {
            let expected = f64::ln(birth / false_alarm);
            let ratio = log_density_ratio(birth, false_alarm);
            assert!((ratio - expected).abs() < 1e-14, "{birth} / {false_alarm}");
        }
        assert!(log_density_ratio(f64::MAX, f64::MIN_POSITIVE).is_finite());
        assert!(log_density_ratio(f64::MIN_POSITIVE, f64::MAX).is_finite());
    }

    #[test]
    fn edit_track_changes_the_track_in_every_leaf() {
        let model = Walk::default();
        let mut tree = tree(BASE, model.priors(&TWO_TRACKS));
        tree.step(&model, &[2.1], None);
        tree.step(&model, &[3.0], None);
        let states = |tree: &MhtTree<Scalar>, track: usize| -> Vec<(f64, f64, usize)> {
            let leaves = tree.leaves().iter();
            leaves.map(|leaf| leaf.tracks()[track].1.values()).collect()
        };
        let recorded = |tree: &MhtTree<Scalar>| -> Vec<f64> {
            let leaves = tree.leaves().iter();
            leaves
                .map(|leaf| leaf.window()[1].tracks[1].state.mean)
                .collect()
        };
        let before = (states(&tree, 0), states(&tree, 1), recorded(&tree));

        let mut edits = 0;
        let edited = tree.edit_track(TrackKey::Prior(1), |state| {
            edits += 1;
            model.state(state.mean + 100.0, state.variance, state.coasted)
        });

        assert!(edited);
        assert_eq!(edits, 4, "one per distinct state: hit or missed, twice");
        assert_eq!(states(&tree, 0), before.0, "the other track is unchanged");
        assert_eq!(recorded(&tree), before.2, "past records are unchanged");
        let shifted = before.1.iter().map(|&(m, p, c)| (m + 100.0, p, c));
        assert_eq!(states(&tree, 1), shifted.collect::<Vec<_>>());
        let unknown = TrackKey::Born {
            scan: 1,
            detection: 0,
        };
        assert!(!tree.edit_track(unknown, |_| unreachable!("no leaf holds it")));
    }

    /// The decisions of one scan, without the states.
    fn decisions(record: &ScanRecord<Scalar>) -> String {
        let tracks = record.tracks.iter().map(|track| (track.key, track.event));
        format!("{:?} {:?}", tracks.collect::<Vec<_>>(), record.unassigned)
    }

    #[test]
    fn repeated_runs_agree_when_scores_are_tied() {
        let run = || {
            let model = Walk::default();
            let config = MhtTreeConfig {
                birth_density: 0.02,
                ..pruned(2, 7, BASE)
            };
            let mut tree = tree(config, vec![]);
            let mut log = Vec::new();
            for scan in [&[0.0, 50.0, 100.0][..], &[0.0, 50.0], &[100.0, 0.0], &[]] {
                let committed = tree.step(&model, scan, Some(9.0));
                let kept = tree.leaves().iter().map(|leaf| {
                    let window = leaf.window().iter().map(|record| decisions(record));
                    (leaf.score().to_bits(), window.collect::<Vec<_>>())
                });
                let committed = committed.map(|record| decisions(&record));
                log.push((committed, kept.collect::<Vec<_>>()));
            }
            log
        };
        let first = run();
        let scores: Vec<u64> = first[0].1.iter().map(|(score, _)| *score).collect();
        let distinct: HashSet<u64> = scores.iter().copied().collect();
        assert!(distinct.len() < scores.len(), "the case must contain ties");
        assert_eq!(first, run());
    }

    /// Addresses of the distinct current states of all leaves.
    fn current_states(tree: &MhtTree<Scalar>) -> HashSet<*const Scalar> {
        let tracks = tree.leaves().iter().flat_map(Leaf::tracks);
        tracks.map(|(_, state)| Rc::as_ptr(state)).collect()
    }

    /// Addresses of the distinct states of all leaves and their records.
    fn stored_states(tree: &MhtTree<Scalar>) -> HashSet<*const Scalar> {
        let records = tree.leaves().iter().flat_map(Leaf::window);
        let recorded = records.flat_map(|record| &record.tracks);
        let mut states = current_states(tree);
        states.extend(recorded.map(|track| Rc::as_ptr(&track.state)));
        states
    }

    fn stored_records(tree: &MhtTree<Scalar>) -> usize {
        let records = tree.leaves().iter().flat_map(Leaf::window);
        records.map(Rc::as_ptr).collect::<HashSet<_>>().len()
    }

    /// Scans with 3 detections each that repeat every 4 scans.
    fn long_run() -> impl Iterator<Item = [f64; 3]> {
        let cycle = [
            [0.1, 4.2, 2.0],
            [2.2, -0.3, 3.8],
            [1.8, 2.1, 9.0],
            [0.4, 3.9, -5.0],
        ];
        cycle.into_iter().cycle().take(200)
    }

    /// `mht-tracking` scenario "Storage does not grow with time".
    #[test]
    fn storage_does_not_grow_with_time() {
        const N: usize = 3;
        const K: usize = 20;
        let model = Walk::default();
        let mut tree = tree(pruned(N, K, BASE), model.priors(&TWO_TRACKS));
        let mut live = Vec::new();
        for detections in long_run() {
            tree.step(&model, &detections, None);
            assert!(stored_records(&tree) <= K * N);
            // Nothing outlives the leaves and records that can be reached.
            assert_eq!(model.live.get(), stored_states(&tree).len());
            live.push(model.live.get());
        }
        // Once the window is full, the later scans never need more than the
        // earlier ones did.
        let (early, late) = live.split_at(live.len() / 2);
        assert!(late.iter().max() <= early.iter().max(), "{live:?}");
        drop(tree);
        assert_eq!(model.live.get(), 0);
    }

    #[test]
    fn storage_is_released_when_tracks_are_born_and_retired() {
        const N: usize = 2;
        const K: usize = 15;
        let model = Walk {
            max_coasted: 2,
            ..Walk::default()
        };
        let config = MhtTreeConfig {
            birth_density: 0.04,
            ..pruned(N, K, BASE)
        };
        let mut tree = tree(config, vec![]);
        for detections in long_run() {
            let committed = tree.step(&model, &detections, Some(9.0));
            drop(committed);
            assert!(stored_records(&tree) <= K * N);
            assert_eq!(model.live.get(), stored_states(&tree).len());
        }
    }

    #[test]
    fn cost_per_scan_is_bounded() {
        const K: usize = 20;
        let model = Walk {
            max_coasted: 3,
            ..Walk::default()
        };
        let config = MhtTreeConfig {
            birth_density: 0.01,
            ..pruned(3, K, BASE)
        };
        let mut tree = tree(config, model.priors(&TWO_TRACKS));
        for detections in long_run() {
            let states = current_states(&tree).len();
            let hypotheses = tree.leaves().len();
            let solved = tree.solver.solutions();
            for counter in [
                &model.predictions,
                &model.updates,
                &model.misses,
                &model.births,
            ] {
                counter.set(0);
            }

            tree.step(&model, &detections, Some(9.0));

            assert_eq!(model.predictions.get(), states);
            assert!(model.updates.get() <= states * detections.len());
            assert!(model.misses.get() <= states);
            assert_eq!(model.births.get(), detections.len());
            let solved = tree.solver.solutions() - solved;
            assert!(solved <= hypotheses + K * detections.len(), "{solved}");
        }
    }
}
