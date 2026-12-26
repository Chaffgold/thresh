//! One scan of multi-hypothesis tracking, for any number of hypothesis lists.
//!
//! [`ScanWork`] computes once what several hypotheses need: the prediction and
//! the gated detections of every distinct track state, the birth state of every
//! detection, and the state after every event. [`ScanWork::advance`] then takes
//! one list through the scan in these phases:
//!
//! 1. Describe the children of each hypothesis as an assignment problem.
//! 2. Find the best child of each hypothesis.
//! 3. Commit the oldest open decisions of the best child overall, and drop the
//!    hypotheses that decided differently (N-scan pruning).
//! 4. Rank the k best children of the remaining hypotheses (k-best pruning).
//! 5. Compute the tracks and the scan record of those children.
//!
//! Committing before ranking costs nothing. A parent already carries the
//! decisions being committed, because the window is at least one scan long, so
//! the best child overall is known once each parent's best child is.

use std::collections::HashMap;
use std::ops::Range;
use std::rc::Rc;

use super::kbest::{
    AssignmentProblem, AssignmentSolver, Child, Choice, Subset, best_children, k_best_children,
};
use super::tree::{
    DetectionLabel, Innovation, Leaf, MhtTreeConfig, ScanRecord, TrackEvent, TrackKey, TrackModel,
    TrackRecord,
};

/// Children kept of one list, best first, and the scan that the list commits.
pub(super) type Advanced<S> = (Vec<Leaf<S>>, Option<Rc<ScanRecord<S>>>);

/// A current track of a hypothesis.
type Track<S> = (TrackKey, Rc<S>);

/// A state produced by the current scan.
struct Outcome<S> {
    state: Rc<S>,
    retired: bool,
    /// What the event that led to the state adds to a hypothesis.
    score: f64,
}

impl<S> Outcome<S> {
    fn new<M: TrackModel<State = S>>(model: &M, state: S, score: f64) -> Self {
        Self {
            retired: model.is_retired(&state),
            state: Rc::new(state),
            score,
        }
    }

    /// The track as it enters the next scan, unless it retired.
    fn survivor(&self, key: TrackKey) -> Option<Track<S>> {
        (!self.retired).then(|| (key, Rc::clone(&self.state)))
    }
}

/// A predicted track state and the detections it can be assigned.
struct Predicted<P> {
    prediction: P,
    /// Detections inside the gate, by index, and the value of each assignment
    /// relative to missing the track.
    gated: Vec<(usize, f64)>,
}

/// Everything that one scan computes once and shares between hypotheses.
///
/// Track states are recognised by their address. The lists given to
/// [`predict`](Self::predict) must therefore stay alive as long as this value:
/// a new state could otherwise take the address of one that was released.
pub(super) struct ScanWork<'a, M: TrackModel> {
    model: &'a M,
    detections: &'a [M::Detection],
    scan: usize,
    config: &'a MhtTreeConfig,
    gate: f64,
    /// One per detection. `None` marks an unusable detection.
    births: Vec<Option<Outcome<M::State>>>,
    /// One per distinct track state, in the order of first appearance.
    predicted: Vec<Predicted<M::Prediction>>,
    /// Position of each state in `predicted`. Hypotheses share a state exactly
    /// when they hold the same allocation.
    index_of: HashMap<*const M::State, usize>,
    /// States after the scan, by prediction and event.
    outcomes: HashMap<(usize, TrackEvent), Outcome<M::State>>,
    /// Position of each detection among those of the list being advanced.
    row_of: Vec<usize>,
}

impl<'a, M: TrackModel> ScanWork<'a, M> {
    /// Starts a scan. No gate means that no distance is too large.
    pub(super) fn new(
        model: &'a M,
        detections: &'a [M::Detection],
        scan: usize,
        config: &'a MhtTreeConfig,
        gate: Option<f64>,
    ) -> Self {
        let score = config.birth_score().unwrap_or(0.0);
        let births = detections
            .iter()
            .map(|z| {
                model
                    .birth(z)
                    .map(|state| Outcome::new(model, state, score))
            })
            .collect();
        Self {
            model,
            detections,
            scan,
            config,
            gate: gate.unwrap_or(f64::INFINITY),
            births,
            predicted: Vec::new(),
            index_of: HashMap::new(),
            outcomes: HashMap::new(),
            row_of: vec![0; detections.len()],
        }
    }

    /// Predicts every distinct state of a list once and finds the detections in
    /// its gate. Returns the positions of the new predictions, for
    /// [`gated_detections`](Self::gated_detections).
    pub(super) fn predict(&mut self, leaves: &[Leaf<M::State>]) -> Range<usize> {
        let first = self.predicted.len();
        for (_, state) in leaves.iter().flat_map(Leaf::tracks) {
            let next = self.predicted.len();
            if *self.index_of.entry(Rc::as_ptr(state)).or_insert(next) == next {
                let prediction = self.model.predict(state);
                let gated = self.gate(&prediction);
                self.predicted.push(Predicted { prediction, gated });
            }
        }
        first..self.predicted.len()
    }

    /// Detections that lie in the gate of any of the given predictions. One
    /// that lies in several gates is repeated.
    pub(super) fn gated_detections(
        &self,
        predictions: Range<usize>,
    ) -> impl Iterator<Item = usize> {
        let gated = self.predicted[predictions].iter().map(|p| &p.gated);
        gated.flatten().map(|&(detection, _)| detection)
    }

    /// Takes one list through the scan. `subset` holds the detections that it
    /// has to explain, in ascending order.
    ///
    /// The list must consist of hypotheses given to [`predict`](Self::predict)
    /// or combinations of them, and `subset` must contain every detection in
    /// the gate of one of its tracks.
    pub(super) fn advance(
        &mut self,
        leaves: &[Leaf<M::State>],
        subset: &[usize],
        solver: &mut AssignmentSolver,
    ) -> Advanced<M::State> {
        for (row, &detection) in subset.iter().enumerate() {
            self.row_of[detection] = row;
        }
        let births = self.birth_values(subset);
        let predictions: Vec<Vec<usize>> = leaves.iter().map(|l| self.indices(l)).collect();
        let problems = self.assignment_problems(leaves, &predictions, subset, &births);
        let mut best = best_children(&problems, solver);
        let committed = self.decide_commitment(leaves, &best);
        if let Some(record) = &committed {
            best.retain(|(child, _)| leaves[child.parent].agrees_with(record));
        }
        let kept = k_best_children(&problems, best, self.config.k_best, solver);
        let committed_scans = usize::from(committed.is_some());
        let children = kept.iter().map(|child| {
            let (parent, predictions) = (&leaves[child.parent], &predictions[child.parent]);
            let (tracks, record) = self.follow(&parent.tracks, predictions, child, subset);
            let mut window = parent.window[committed_scans..].to_vec();
            window.push(Rc::new(record));
            Leaf {
                score: child.score,
                tracks,
                window,
            }
        });
        (children.collect(), committed)
    }

    /// For each track of a hypothesis, the position of its prediction.
    fn indices(&self, leaf: &Leaf<M::State>) -> Vec<usize> {
        let states = leaf.tracks.iter().map(|(_, state)| Rc::as_ptr(state));
        states.map(|address| self.index_of[&address]).collect()
    }

    /// The scan that leaves the window, as decided by the parent of the best
    /// child. `None` if the list holds no decisions of the scan that is due,
    /// because the window is still filling or the list is younger.
    fn decide_commitment(
        &self,
        leaves: &[Leaf<M::State>],
        best: &[(Child, Subset)],
    ) -> Option<Rc<ScanRecord<M::State>>> {
        let due = self.config.committed_by(self.scan)?;
        let parent = &leaves[best.iter().map(|(child, _)| child).max()?.parent];
        let oldest = parent.window.first()?;
        (oldest.scan == due).then(|| Rc::clone(oldest))
    }

    /// One problem per hypothesis. An option's value is relative to missing
    /// the track, which makes the misses a constant of the problem.
    fn assignment_problems<'b>(
        &self,
        leaves: &[Leaf<M::State>],
        predictions: &[Vec<usize>],
        subset: &[usize],
        births: &'b [Option<f64>],
    ) -> Vec<AssignmentProblem<'b>> {
        let miss = self.config.miss_score();
        leaves
            .iter()
            .zip(predictions)
            .map(|(leaf, predictions)| AssignmentProblem {
                base_score: leaf.score + miss * leaf.tracks.len() as f64,
                track_count: leaf.tracks.len(),
                births,
                tracks: self.tracks_by_detection(predictions, subset),
            })
            .collect()
    }

    /// For each detection of the subset, the tracks of one hypothesis that can
    /// be assigned it, with the value of each assignment.
    fn tracks_by_detection(
        &self,
        predictions: &[usize],
        subset: &[usize],
    ) -> Vec<Vec<(usize, f64)>> {
        let mut tracks = vec![Vec::new(); subset.len()];
        for (track, &prediction) in predictions.iter().enumerate() {
            for &(detection, value) in &self.predicted[prediction].gated {
                let row = self.row_of[detection];
                debug_assert_eq!(
                    subset.get(row),
                    Some(&detection),
                    "a list must be given every detection in its gates"
                );
                tracks[row].push((track, value));
            }
        }
        tracks
    }

    /// Detections that the predicted track can be assigned, with the value of
    /// each assignment relative to a miss.
    fn gate(&self, prediction: &M::Prediction) -> Vec<(usize, f64)> {
        let offset = self.config.detected_score() - self.config.miss_score();
        let usable = self
            .detections
            .iter()
            .enumerate()
            .filter(|&(detection, _)| self.births[detection].is_some());
        usable
            .filter_map(|(detection, z)| {
                let Innovation { d2, log_density } = self.model.innovation(prediction, z)?;
                let value = offset + log_density;
                (d2.is_finite() && d2 <= self.gate && value.is_finite())
                    .then_some((detection, value))
            })
            .collect()
    }

    /// For each detection of the subset, the value of starting a track. `None`
    /// if it cannot.
    fn birth_values(&self, subset: &[usize]) -> Vec<Option<f64>> {
        let value = self.config.birth_score();
        let births = subset.iter().map(|&detection| &self.births[detection]);
        births
            .map(|born| value.filter(|_| born.is_some()))
            .collect()
    }

    /// Computes the tracks of a kept child and the record of what it decided.
    /// `parents` holds the tracks of its parent.
    fn follow(
        &mut self,
        parents: &[Track<M::State>],
        predictions: &[usize],
        child: &Child,
        subset: &[usize],
    ) -> (Vec<Track<M::State>>, ScanRecord<M::State>) {
        let scan = self.scan;
        let mut events = vec![TrackEvent::Missed; parents.len()];
        let mut unassigned = Vec::new();
        let mut born = Vec::new();
        for (&detection, &choice) in subset.iter().zip(&child.choices) {
            match choice {
                Choice::Track(track) => events[track] = TrackEvent::Detected(detection),
                Choice::FalseAlarm => unassigned.push((detection, DetectionLabel::FalseAlarm)),
                Choice::NewTrack => {
                    let key = TrackKey::Born { scan, detection };
                    unassigned.push((detection, DetectionLabel::NewTrack(key)));
                    let outcome = self.births[detection].as_ref();
                    born.extend(outcome.and_then(|outcome| outcome.survivor(key)));
                }
            }
        }

        let mut tracks = Vec::with_capacity(events.len() + born.len());
        let mut records = Vec::with_capacity(events.len());
        for ((&(key, _), &prediction), event) in parents.iter().zip(predictions).zip(events) {
            let outcome = self.outcome(prediction, event);
            tracks.extend(outcome.survivor(key));
            records.push(TrackRecord {
                key,
                event,
                state: Rc::clone(&outcome.state),
                score: outcome.score,
            });
        }
        tracks.extend(born);
        let record = ScanRecord {
            scan,
            tracks: records,
            unassigned,
        };
        (tracks, record)
    }

    fn outcome(&mut self, prediction: usize, event: TrackEvent) -> &Outcome<M::State> {
        self.outcomes.entry((prediction, event)).or_insert_with(|| {
            let Predicted { prediction, gated } = &self.predicted[prediction];
            let miss = self.config.miss_score();
            let (state, score) = match event {
                TrackEvent::Missed => (self.model.miss(prediction), miss),
                TrackEvent::Detected(detection) => {
                    let assigned = gated.iter().find(|(candidate, _)| *candidate == detection);
                    let (_, value) = assigned.expect("only gated detections are assigned");
                    let state = self.model.update(prediction, &self.detections[detection]);
                    (state, miss + value)
                }
            };
            Outcome::new(self.model, state, score)
        })
    }
}
