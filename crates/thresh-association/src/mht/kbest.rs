//! Ranked assignment for the MHT tree: the k best children of many parents.
//!
//! Each parent hypothesis defines one [`AssignmentProblem`]. A child gives
//! every detection exactly one [`Choice`], and no two detections the same
//! track. Enumerating the children is not feasible, because every unassigned
//! detection doubles their number, so they are generated best first with
//! Murty's partitioning over one queue that all parents share.
//!
//! Most parts that the partitioning produces can never be among the k best.
//! [`ScoreBounds`] shows that for nearly all of them without solving them, an
//! optimisation that Miller, Stone and Cox describe. It only skips work: the
//! children found and their order do not depend on it.
//!
//! `hungarian.rs` is not used here: it pads with a gate value and treats
//! entries near zero as zero, while this search needs forbidden cells and
//! exact comparison.
//!
//! # References
//!
//! Murty, K. G. (1968). An algorithm for ranking all the assignments in order
//! of increasing cost. *Operations Research*, 16(3), 682-687.
//!
//! Miller, M. L., Stone, H. S. and Cox, I. J. (1997). Optimizing Murty's ranked
//! assignment method. *IEEE Trans. on Aerospace and Electronic Systems*, 33(3),
//! 851-862.
//!
//! Crouse, D. F. (2016). On implementing 2D rectangular assignment algorithms.
//! *IEEE Trans. on Aerospace and Electronic Systems*, 52(4), 1679-1696.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

/// What a hypothesis does with one detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Choice {
    /// Assign it to the parent's track with this index.
    Track(usize),
    /// Label it a false alarm.
    FalseAlarm,
    /// Start a new track from it.
    NewTrack,
}

/// The children of one parent hypothesis, as an assignment problem.
///
/// Every detection can be a false alarm, which adds nothing to the score and
/// makes every problem feasible. Values must be finite, although their sum can
/// overflow.
#[derive(Debug, Clone)]
pub(super) struct AssignmentProblem<'a> {
    /// Score of the child that misses every track and starts none.
    pub(super) base_score: f64,
    /// Number of tracks the parent holds.
    pub(super) track_count: usize,
    /// What starting a track from each detection adds to `base_score`. `None`
    /// if it cannot start one. All parents of a scan share this list.
    pub(super) births: &'a [Option<f64>],
    /// For each detection, the tracks that can be assigned it and what each
    /// assignment adds to `base_score`.
    pub(super) tracks: Vec<Vec<(usize, f64)>>,
}

impl AssignmentProblem<'_> {
    /// What a choice adds to the score. Minus infinity if it is not feasible.
    fn value(&self, detection: usize, choice: Choice) -> f64 {
        match choice {
            Choice::FalseAlarm => 0.0,
            Choice::NewTrack => self.births[detection].unwrap_or(f64::NEG_INFINITY),
            Choice::Track(track) => self.tracks[detection]
                .iter()
                .find(|(candidate, _)| *candidate == track)
                .map_or(f64::NEG_INFINITY, |(_, value)| *value),
        }
    }
}

/// One child hypothesis, before its tracks are computed.
///
/// The order ranks better children as greater: by score, then by lower parent
/// index, then by the smaller choice vector. The last two make runs repeatable
/// when scores are bitwise equal. They are not a canonical order, because
/// scores that are equal on paper can differ in their last bits.
#[derive(Debug, Clone)]
pub(super) struct Child {
    pub(super) score: f64,
    /// Index of the parent's problem.
    pub(super) parent: usize,
    /// One choice per detection.
    pub(super) choices: Vec<Choice>,
}

impl Ord for Child {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.parent.cmp(&self.parent))
            .then_with(|| other.choices.cmp(&self.choices))
    }
}

impl PartialOrd for Child {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Child {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Child {}

/// A set of children of one parent, described relative to the best of them.
///
/// The set holds every child that repeats the first `fixed` choices of the best
/// one and does not give detection `fixed` a choice listed in `excluded`.
#[derive(Debug)]
pub(super) struct Subset {
    fixed: usize,
    excluded: Vec<Choice>,
    /// Price of each track in the solution that gave the best child, see
    /// [`ScoreBounds`].
    prices: Vec<f64>,
}

/// The subsets that can still contribute a child, keyed by their best one.
///
/// Subsets never share a child, so no key occurs twice. The best subset is
/// always taken next, so one that is behind as many others as there are children
/// to take is never reached: later insertions can only push it further back.
/// Such subsets are dropped.
struct Queue {
    subsets: BTreeMap<Child, Subset>,
    /// Number of children still to take.
    needed: usize,
}

impl Queue {
    fn pop_best(&mut self) -> Option<(Child, Subset)> {
        self.needed = self.needed.checked_sub(1)?;
        self.subsets.pop_last()
    }

    /// Whether a subset whose best child has this score could be reached. A tie
    /// counts, because the score alone does not settle it, and so does a NaN.
    fn admits(&self, score: f64) -> bool {
        self.subsets.len() < self.needed
            || (self.subsets.first_key_value())
                .is_some_and(|(last, _)| score.is_nan() || score >= last.score)
    }

    fn insert(&mut self, best: Child, subset: Subset) {
        self.subsets.insert(best, subset);
        if self.subsets.len() > self.needed {
            self.subsets.pop_first();
        }
    }
}

/// Best child of each parent, in parent order, each with the set of all
/// children of that parent.
pub(super) fn best_children(
    problems: &[AssignmentProblem],
    solver: &mut AssignmentSolver,
) -> Vec<(Child, Subset)> {
    problems
        .iter()
        .enumerate()
        .filter_map(|(parent, problem)| {
            let open = OpenProblem::new(problem);
            let score = solver.best_score(&open)?;
            Some(solver.best_child(&open, score, parent, &[]))
        })
        .collect()
}

/// The `limit` best children over all parents in `seeds`, best first.
///
/// `seeds` holds the best child of each parent that may have children, as
/// [`best_children`] returns them. Without a limit, every child is returned.
/// Solves at most one assignment per detection for each child returned, and
/// usually far fewer. What that costs for a scan is described under "Limits" of
/// [`MhtTree`](super::MhtTree).
pub(super) fn k_best_children(
    problems: &[AssignmentProblem],
    seeds: Vec<(Child, Subset)>,
    limit: Option<NonZeroUsize>,
    solver: &mut AssignmentSolver,
) -> Vec<Child> {
    let solved_before = solver.solutions();
    let mut queue = Queue {
        subsets: BTreeMap::new(),
        needed: limit.map_or(usize::MAX, NonZeroUsize::get),
    };
    for (best, subset) in seeds {
        queue.insert(best, subset);
    }
    let mut ranked = Vec::new();
    while let Some((best, subset)) = queue.pop_best() {
        // The last child needed is never partitioned: nothing would use it.
        if queue.needed > 0 {
            partition(&problems[best.parent], &best, subset, solver, &mut queue);
        }
        ranked.push(best);
    }
    debug_assert!(
        solver.solutions() - solved_before
            <= ranked
                .iter()
                .map(|child| child.choices.len())
                .sum::<usize>(),
        "ranking must solve at most one assignment per detection and child"
    );
    // Subsets leave the queue best first only up to rounding, so equal scores
    // that differ in their last bits can come out swapped.
    ranked.sort_by(|a, b| b.cmp(a));
    ranked
}

/// Splits what remains of a subset after its best child is taken.
///
/// Every other child first differs from the best one at exactly one detection,
/// so there is one disjoint part per detection that is not fixed. Parts that the
/// queue does not admit are dropped, most of them on their bound alone, without
/// solving them.
fn partition(
    problem: &AssignmentProblem,
    best: &Child,
    subset: Subset,
    solver: &mut AssignmentSolver,
    queue: &mut Queue,
) {
    let mut open = OpenProblem::new(problem);
    for &choice in &best.choices[..subset.fixed] {
        open.decide(choice);
    }
    open.excluded = subset.excluded;
    let bounds = ScoreBounds::new(&open, &subset.prices);
    for (detection, &choice) in best.choices.iter().enumerate().skip(subset.fixed) {
        open.excluded.push(choice);
        let score = (bounds.highest_score(&open))
            .filter(|&bound| queue.admits(bound))
            .and_then(|_| solver.best_score(&open))
            .filter(|&score| queue.admits(score));
        if let Some(score) = score {
            let decided = &best.choices[..detection];
            let (child, part) = solver.best_child(&open, score, best.parent, decided);
            queue.insert(child, part);
        }
        open.excluded.clear();
        open.decide(choice);
    }
}

/// What is left of a problem once its first detections are decided.
///
/// Rows of the assignment are the undecided detections. Columns are the tracks
/// that no decided detection has, and one private column per row for leaving
/// that detection unassigned. The false alarm and the new track share the
/// private column: no other row competes for them, so only the better of the
/// two can be in the optimum.
struct OpenProblem<'a> {
    problem: &'a AssignmentProblem<'a>,
    /// Number of decided detections, and so the first undecided one.
    decided: usize,
    /// Score of the decided detections, including the base score.
    score: f64,
    /// Whether each track belongs to a decided detection.
    is_taken: Vec<bool>,
    /// Choices that the first undecided detection may not make.
    excluded: Vec<Choice>,
}

impl<'a> OpenProblem<'a> {
    fn new(problem: &'a AssignmentProblem<'a>) -> Self {
        Self {
            problem,
            decided: 0,
            score: problem.base_score,
            is_taken: vec![false; problem.track_count],
            excluded: Vec::new(),
        }
    }

    /// Decides the first undecided detection.
    fn decide(&mut self, choice: Choice) {
        self.score += self.problem.value(self.decided, choice);
        self.decided += 1;
        if let Choice::Track(track) = choice {
            self.is_taken[track] = true;
        }
    }

    fn rows(&self) -> std::ops::Range<usize> {
        self.decided..self.problem.tracks.len()
    }

    fn excluded(&self, row: usize) -> &[Choice] {
        if row == self.decided {
            &self.excluded
        } else {
            &[]
        }
    }

    /// Tracks that a row can have, with the cost of each.
    fn track_costs(&self, row: usize) -> impl Iterator<Item = (usize, f64)> {
        let excluded = self.excluded(row);
        self.problem.tracks[row]
            .iter()
            .filter(|(track, _)| {
                !self.is_taken[*track] && !excluded.contains(&Choice::Track(*track))
            })
            .map(|&(track, value)| (track, -value))
    }

    /// The choice that the private column of a row stands for, and its value.
    fn unassigned(&self, row: usize) -> Option<(Choice, f64)> {
        let excluded = self.excluded(row);
        let is_allowed = |(choice, _): &(Choice, f64)| !excluded.contains(choice);
        let false_alarm = Some((Choice::FalseAlarm, 0.0)).filter(is_allowed);
        let new_track = self.problem.births[row]
            .map(|value| (Choice::NewTrack, value))
            .filter(is_allowed);
        // A tie goes to the false alarm, which is the smaller choice.
        match (false_alarm, new_track) {
            (Some(label), Some(birth)) if birth.1 <= label.1 => Some(label),
            (label, birth) => birth.or(label),
        }
    }

    /// The most that any choice of a row is worth after paying the price of its
    /// track. `None` if the row has no choice left.
    fn surplus(&self, row: usize, prices: &[f64]) -> Option<f64> {
        let unassigned = self.unassigned(row).map(|(_, value)| value);
        self.track_costs(row)
            .map(|(track, cost)| -cost - prices[track])
            .chain(unassigned)
            .reduce(f64::max)
    }
}

/// Upper bounds on the scores in the parts of a subset.
///
/// Charge every track a price that is not negative. A child's score is then at
/// most the decided score plus all prices plus, for each open detection, its
/// surplus: the most that one of its choices is worth after paying for the
/// track. This is weak duality, and it holds for any such prices. With those of
/// the assignment solver, the bound of a subset is the score of its best child.
/// Allowing one detection fewer choices lowers the bound by what its surplus
/// loses.
///
/// Scores and bounds are both rounded, so a margin is added. Each is a sum of
/// at most `terms` numbers. The absolute values in the bound add up to at most
/// `magnitude`. Prices and surpluses cover the positive terms of a child, so
/// that the absolute values in one that reaches its bound add up to at most five
/// times as much; a lower child has more room below the bound than it can gain
/// by rounding. Together the errors stay below
/// `4 * terms * EPSILON * magnitude`, and the margin is twice that. Sums that
/// overflow say nothing about a part, so a bound that is not finite is given as
/// plus infinity and excludes nothing.
struct ScoreBounds<'a> {
    prices: &'a [f64],
    /// Surplus of each detection from the first undecided one on.
    surplus: Vec<f64>,
    /// Detection of the first surplus.
    first: usize,
    /// Bound of the whole subset, without the margin.
    total: f64,
    terms: f64,
    magnitude: f64,
}

impl<'a> ScoreBounds<'a> {
    fn new(open: &OpenProblem, prices: &'a [f64]) -> Self {
        let surplus: Vec<f64> = open
            .rows()
            .map(|row| open.surplus(row, prices).unwrap_or(f64::NEG_INFINITY))
            .collect();
        let charged: f64 = prices.iter().sum();
        let sizes: f64 = surplus.iter().map(|surplus| surplus.abs()).sum();
        Self {
            prices,
            first: open.decided,
            total: open.score + charged + surplus.iter().sum::<f64>(),
            terms: (prices.len() + surplus.len() + 2) as f64,
            magnitude: open.score.abs() + charged + sizes,
            surplus,
        }
    }

    /// Bound on the scores of `part`, which must decide more detections than
    /// the subset, in the same way as its best child, or exclude more choices.
    /// `None` if the part has no child.
    fn highest_score(&self, part: &OpenProblem) -> Option<f64> {
        let surplus = part.surplus(part.decided, self.prices)?;
        let bound = self.total - self.surplus[part.decided - self.first] + surplus;
        let margin = 8.0 * self.terms * f64::EPSILON * (self.magnitude + surplus.abs());
        // An infinite margin usually turns an overflowed bound into a NaN,
        // which the queue admits. This does not rely on it.
        Some(if bound.is_finite() {
            bound + margin
        } else {
            f64::INFINITY
        })
    }
}

/// A column without a row, reached by a search.
#[derive(Debug, Clone, Copy)]
struct FreeColumn {
    /// The row from which the search entered the column.
    from: usize,
    /// `None` for the private column of that row.
    track: Option<usize>,
    distance: f64,
}

/// Minimum-cost assignment by shortest augmenting paths.
///
/// Rows are matched one at a time. Each row searches for the cheapest path of
/// reduced costs to a free column, and the path is then flipped. The struct
/// only keeps its working memory between calls.
///
/// Private columns need no storage. One can only be entered from its own row,
/// and once matched that row has no other column through which a search could
/// reach it. So a search that reaches a private column always finds it free,
/// and its potential stays zero. This keeps the cost of a search independent of
/// the number of detections.
#[derive(Debug, Default)]
pub(super) struct AssignmentSolver {
    solutions: usize,
    row_potential: Vec<f64>,
    /// Potential of each track.
    track_potential: Vec<f64>,
    /// Row matched to each track.
    row_of: Vec<Option<usize>>,
    /// Track matched to each row. `None` for a row that is not matched yet or
    /// has its private column.
    track_of: Vec<Option<usize>>,
    /// Cheapest known path to each track in the current search.
    distance: Vec<f64>,
    /// Row from which that path enters the track.
    entered_from: Vec<usize>,
    /// Tracks whose distance is final, in the order they were reached.
    settled: Vec<usize>,
    is_settled: Vec<bool>,
}

impl AssignmentSolver {
    /// Number of assignments this solver has solved since it was created.
    pub(super) fn solutions(&self) -> usize {
        self.solutions
    }

    /// Score of the best child that agrees with the decided detections, or
    /// `None` if there is no child or its score is not finite.
    fn best_score(&mut self, open: &OpenProblem) -> Option<f64> {
        self.solve(open)?;
        let score = self
            .choices(open)
            .zip(open.rows())
            .fold(open.score, |score, (choice, row)| {
                score + open.problem.value(row, choice)
            });
        // When the best sum overflows to minus infinity, no other child of the
        // subset scores better, so the whole subset goes.
        score.is_finite().then_some(score)
    }

    /// The best child of `open` after the choices `decided`, and the subset it
    /// stands for. The last solution must be that of `open`, with this score.
    fn best_child(
        &self,
        open: &OpenProblem,
        score: f64,
        parent: usize,
        decided: &[Choice],
    ) -> (Child, Subset) {
        let choices = decided.iter().copied().chain(self.choices(open)).collect();
        let child = Child {
            score,
            parent,
            choices,
        };
        // A price is the negative of a potential. Rounding can leave one on the
        // wrong side of zero, where the bound would not hold.
        let prices = self.track_potential.iter();
        let subset = Subset {
            fixed: open.decided,
            excluded: open.excluded.clone(),
            prices: prices.map(|potential| (-potential).max(0.0)).collect(),
        };
        (child, subset)
    }

    /// Choices of the undecided detections in the last solution, which must be
    /// that of `open`.
    fn choices<'a>(&'a self, open: &'a OpenProblem) -> impl Iterator<Item = Choice> + 'a {
        open.rows().map(|row| match self.track_of[row] {
            Some(track) => Choice::Track(track),
            None => open
                .unassigned(row)
                .map_or(Choice::FalseAlarm, |(choice, _)| choice),
        })
    }

    /// Finds the cheapest assignment of the undecided detections. `None` if
    /// there is none.
    fn solve(&mut self, open: &OpenProblem) -> Option<()> {
        self.solutions += 1;
        let tracks = open.problem.track_count;
        reset(&mut self.row_potential, open.rows().end, 0.0);
        reset(&mut self.track_potential, tracks, 0.0);
        reset(&mut self.row_of, tracks, None);
        reset(&mut self.track_of, open.rows().end, None);
        reset(&mut self.entered_from, tracks, 0);
        for row in open.rows() {
            let end = self.find_free_column(open, row)?;
            self.update_potentials(row, end.distance);
            self.flip_path(end);
        }
        Some(())
    }

    /// Dijkstra search from `row` over reduced costs. Returns the nearest
    /// column without a row. On a tie, tracks come before private columns and
    /// lower indices before higher ones.
    fn find_free_column(&mut self, open: &OpenProblem, row: usize) -> Option<FreeColumn> {
        reset(&mut self.distance, open.problem.track_count, f64::INFINITY);
        reset(&mut self.is_settled, open.problem.track_count, false);
        self.settled.clear();
        let mut from = row;
        let mut travelled = 0.0;
        let mut private: Option<FreeColumn> = None;
        loop {
            let offset = travelled - self.row_potential[from];
            self.relax(open, from, offset);
            private = nearer(private, private_column(open, from, offset));
            let limit = private.map_or(f64::INFINITY, |column| column.distance);
            let Some(track) = self.nearest_open_track(limit) else {
                return private;
            };
            travelled = self.distance[track];
            let Some(matched) = self.row_of[track] else {
                return Some(FreeColumn {
                    from: self.entered_from[track],
                    track: Some(track),
                    distance: travelled,
                });
            };
            self.is_settled[track] = true;
            self.settled.push(track);
            from = matched;
        }
    }

    /// Shortens the distance of every open track that is cheaper through `from`.
    fn relax(&mut self, open: &OpenProblem, from: usize, offset: f64) {
        for (track, cost) in open.track_costs(from) {
            let candidate = offset + cost - self.track_potential[track];
            if !self.is_settled[track] && candidate < self.distance[track] {
                self.distance[track] = candidate;
                self.entered_from[track] = from;
            }
        }
    }

    /// Open track at the smallest distance, or `None` if none is reachable or
    /// all are further than `limit`.
    fn nearest_open_track(&self, limit: f64) -> Option<usize> {
        let mut nearest = None;
        let mut smallest = f64::INFINITY;
        for (track, &distance) in self.distance.iter().enumerate() {
            if distance < smallest && !self.is_settled[track] {
                smallest = distance;
                nearest = Some(track);
            }
        }
        nearest.filter(|_| smallest <= limit)
    }

    /// Keeps the reduced costs of matched cells at zero and of all other cells
    /// at or above zero. Must run before the path is flipped, because it needs
    /// the matching that the search saw.
    fn update_potentials(&mut self, row: usize, path_length: f64) {
        self.row_potential[row] += path_length;
        for &track in &self.settled {
            let slack = path_length - self.distance[track];
            self.track_potential[track] -= slack;
            if let Some(matched) = self.row_of[track] {
                self.row_potential[matched] += slack;
            }
        }
    }

    /// Gives every column on the path to the row that enters it. This frees
    /// each such row's previous track for the next one, back to the row that
    /// had none.
    fn flip_path(&mut self, end: FreeColumn) {
        let mut row = end.from;
        let mut column = end.track;
        loop {
            if let Some(track) = column {
                self.row_of[track] = Some(row);
            }
            let Some(freed) = std::mem::replace(&mut self.track_of[row], column) else {
                return;
            };
            column = Some(freed);
            row = self.entered_from[freed];
        }
    }
}

/// The private column of a row, if it is reachable from there.
fn private_column(open: &OpenProblem, row: usize, offset: f64) -> Option<FreeColumn> {
    let (_, value) = open.unassigned(row)?;
    let distance = offset - value;
    (distance < f64::INFINITY).then_some(FreeColumn {
        from: row,
        track: None,
        distance,
    })
}

/// The nearer of two private columns. A tie goes to the lower row.
fn nearer(a: Option<FreeColumn>, b: Option<FreeColumn>) -> Option<FreeColumn> {
    match (a, b) {
        (Some(a), Some(b)) => {
            let b_is_nearer =
                b.distance < a.distance || (b.distance == a.distance && b.from < a.from);
            Some(if b_is_nearer { b } else { a })
        }
        (a, b) => a.or(b),
    }
}

/// Refills a buffer without giving up its allocation.
fn reset<T: Clone>(buffer: &mut Vec<T>, len: usize, value: T) {
    buffer.clear();
    buffer.resize(len, value);
}

#[cfg(test)]
mod reference;

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// One parent hypothesis. Owns what [`AssignmentProblem`] holds per parent.
    #[derive(Debug, Clone)]
    struct Parent {
        base_score: f64,
        track_count: usize,
        tracks: Vec<Vec<(usize, f64)>>,
    }

    /// The parents of one scan and the birth values that they share.
    #[derive(Debug, Clone)]
    struct Scan {
        births: Vec<Option<f64>>,
        parents: Vec<Parent>,
    }

    impl Scan {
        fn problems(&self) -> Vec<AssignmentProblem<'_>> {
            let parents = self.parents.iter().cloned();
            parents
                .map(|parent| AssignmentProblem {
                    base_score: parent.base_score,
                    track_count: parent.track_count,
                    births: &self.births,
                    tracks: parent.tracks,
                })
                .collect()
        }
    }

    /// Size of a random scan and the source of its scores.
    #[derive(Clone, Copy)]
    struct Shape {
        parents: usize,
        detections: usize,
        /// Largest number of tracks of a parent.
        tracks: usize,
        /// Probability that a track can be assigned a detection.
        gated: f64,
        value: fn(&mut StdRng) -> f64,
    }

    impl Shape {
        fn scan(self, rng: &mut StdRng) -> Scan {
            let births = (0..self.detections)
                .map(|_| (rng.random::<f64>() < 0.7).then(|| (self.value)(rng)))
                .collect();
            let parents = (0..self.parents).map(|_| self.parent(rng)).collect();
            Scan { births, parents }
        }

        fn parent(self, rng: &mut StdRng) -> Parent {
            let track_count = rng.random_range(0..=self.tracks);
            // About half of the detections are far from every track.
            let tracks = (0..self.detections)
                .map(|_| {
                    let reachable = if rng.random() { track_count } else { 0 };
                    (0..reachable)
                        .filter_map(|track| {
                            let gated = rng.random::<f64>() < self.gated;
                            gated.then(|| (track, (self.value)(rng)))
                        })
                        .collect()
                })
                .collect();
            Parent {
                base_score: (self.value)(rng),
                track_count,
                tracks,
            }
        }
    }

    /// Real values, so that ties do not occur.
    fn distinct(rng: &mut StdRng) -> f64 {
        rng.random_range(-4.0..8.0)
    }

    /// Small integers. Their sums are exact, and many of them are equal.
    fn tied(rng: &mut StdRng) -> f64 {
        f64::from(rng.random_range(-2_i32..=2))
    }

    /// Values whose sums overflow, or lose the smaller terms.
    fn extreme(rng: &mut StdRng) -> f64 {
        let values = [-1.7e308, -8.5e307, -1e300, -1e16, 1e16, 8e306, -1.0, 0.3];
        values[rng.random_range(0..values.len())]
    }

    fn enumerate_children(problems: &[AssignmentProblem]) -> Vec<Child> {
        let mut children = Vec::new();
        for (parent, problem) in problems.iter().enumerate() {
            let mut partial = vec![(problem.base_score, Vec::new())];
            for detection in 0..problem.tracks.len() {
                partial = partial
                    .iter()
                    .flat_map(|child| extend_child(problem, detection, child))
                    .collect();
            }
            children.extend(partial.into_iter().map(|(score, choices)| Child {
                score,
                parent,
                choices,
            }));
        }
        children.retain(|child| child.score.is_finite());
        children.sort_by(|a, b| b.cmp(a));
        children
    }

    fn extend_child(
        problem: &AssignmentProblem,
        detection: usize,
        (score, choices): &(f64, Vec<Choice>),
    ) -> Vec<(f64, Vec<Choice>)> {
        reference::options(problem, detection)
            .into_iter()
            .filter(|(choice, _)| !matches!(choice, Choice::Track(_)) || !choices.contains(choice))
            .map(|(choice, value)| (score + value, [&choices[..], &[choice]].concat()))
            .collect()
    }

    fn rank(
        problems: &[AssignmentProblem],
        limit: Option<usize>,
        solver: &mut AssignmentSolver,
    ) -> Vec<Child> {
        let seeds = best_children(problems, solver);
        assert_eq!(seeds.len(), problems.len());
        k_best_children(problems, seeds, limit.and_then(NonZeroUsize::new), solver)
    }

    /// Compares the solver with enumeration on what is left after random
    /// decisions and exclusions.
    #[test]
    fn solver_equals_brute_force_with_forbidden_cells() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut solver = AssignmentSolver::default();
        let mut infeasible = 0;
        for case in 0..2000 {
            let shape = Shape {
                parents: 1,
                detections: rng.random_range(1..=5),
                tracks: 4,
                gated: 0.6,
                value: distinct,
            };
            let scan = shape.scan(&mut rng);
            let problem = &scan.problems()[0];
            let children = enumerate_children(std::slice::from_ref(problem));
            let decided = rng.random_range(0..shape.detections);
            let prefix = &children[rng.random_range(0..children.len())].choices[..decided];
            let mut open = OpenProblem::new(problem);
            prefix.iter().for_each(|&choice| open.decide(choice));
            let options = reference::options(problem, decided);
            let choices = options.into_iter().map(|(choice, _)| choice);
            open.excluded = choices.filter(|_| rng.random::<f64>() < 0.6).collect();

            let expected = children.iter().find(|child| {
                child.choices.starts_with(prefix)
                    && !open.excluded.contains(&child.choices[decided])
            });
            let actual = solver
                .best_score(&open)
                .map(|score| solver.best_child(&open, score, 0, prefix).0);
            assert_eq!(actual.as_ref(), expected, "case {case}");
            infeasible += usize::from(expected.is_none());
        }
        assert_eq!(solver.solutions(), 2000);
        assert!((100..1900).contains(&infeasible), "{infeasible} infeasible");
    }

    #[test]
    fn solver_moves_a_matched_row_to_a_worse_track() {
        let scan = Scan {
            births: vec![None; 2],
            parents: vec![Parent {
                base_score: 0.0,
                track_count: 2,
                tracks: vec![vec![(0, 3.0), (1, 1.0)], vec![(0, 5.0)]],
            }],
        };
        let ranked = rank(&scan.problems(), Some(1), &mut AssignmentSolver::default());
        assert_eq!(ranked[0].choices, [Choice::Track(1), Choice::Track(0)]);
        assert_eq!(ranked[0].score, 6.0);
    }

    #[test]
    fn k_best_children_equal_full_enumeration_for_every_k() {
        let mut rng = StdRng::seed_from_u64(11);
        for _ in 0..25 {
            let shape = Shape {
                parents: rng.random_range(1..=4),
                detections: rng.random_range(1..=3),
                tracks: 3,
                gated: 0.7,
                value: distinct,
            };
            let scan = shape.scan(&mut rng);
            let problems = scan.problems();
            let expected = enumerate_children(&problems);
            // Limits past the end cover the case of fewer than k children.
            for k in 1..=expected.len() + 2 {
                let mut solver = AssignmentSolver::default();
                let ranked = rank(&problems, Some(k), &mut solver);
                assert_eq!(ranked, expected[..k.min(expected.len())], "k = {k}");
                assert!(solver.solutions() <= problems.len() + k * shape.detections);
            }
            let unlimited = rank(&problems, None, &mut AssignmentSolver::default());
            assert_eq!(unlimited, expected);
        }
    }

    /// Ranks the parents in `keep` with the solver and with the reference, and
    /// checks that both give the same children in the same order, bit for bit.
    fn assert_equals_reference(scan: &Scan, keep: &[bool], limit: usize) -> Vec<Child> {
        let problems = scan.problems();
        let limit = NonZeroUsize::new(limit);
        let mut solver = AssignmentSolver::default();
        let mut seeds = best_children(&problems, &mut solver);
        seeds.retain(|(child, _)| keep[child.parent]);
        let ranked = k_best_children(&problems, seeds, limit, &mut solver);

        assert_eq!(ranked, reference::rank(&problems, keep, limit), "{scan:?}");
        assert!(ranked.is_sorted_by(|a, b| a > b), "{ranked:?}");
        let bound = problems.len() + ranked.len() * scan.births.len();
        assert!(solver.solutions() <= bound, "{}", solver.solutions());
        ranked
    }

    /// Random scans of `shape` with up to `shape.detections` detections. Some
    /// parents are repeated, and some are left out of the ranking.
    fn compare_with_reference(seed: u64, cases: usize, shape: Shape) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..cases {
            let mut scan = Shape {
                parents: rng.random_range(1..=shape.parents),
                detections: rng.random_range(0..=shape.detections),
                ..shape
            }
            .scan(&mut rng);
            scan.parents.push(scan.parents[0].clone());
            let mut keep: Vec<bool> = scan.parents.iter().map(|_| rng.random()).collect();
            keep[0] = true;
            for limit in [1, 2, 7, 40] {
                assert_equals_reference(&scan, &keep, limit);
            }
        }
    }

    const WIDE: Shape = Shape {
        parents: 6,
        detections: 14,
        tracks: 5,
        gated: 0.6,
        value: distinct,
    };

    #[test]
    fn ranking_equals_the_reference_without_ties() {
        compare_with_reference(21, 200, WIDE);
    }

    #[test]
    fn ranking_equals_the_reference_with_exact_ties() {
        let shape = Shape {
            value: tied,
            ..WIDE
        };
        compare_with_reference(22, 300, shape);
    }

    #[test]
    fn ranking_equals_the_reference_near_overflow() {
        let shape = Shape {
            value: extreme,
            ..WIDE
        };
        compare_with_reference(23, 300, shape);
    }

    #[test]
    fn ranking_equals_the_reference_without_tracks() {
        for (seed, value) in [(24, distinct as fn(&mut StdRng) -> f64), (25, tied)] {
            let shape = Shape {
                tracks: 0,
                value,
                ..WIDE
            };
            compare_with_reference(seed, 60, shape);
        }
    }

    /// Integer scores are exact, so the reference is not needed to know which
    /// scores must be kept and in which order all children must come.
    #[test]
    fn exact_ties_keep_the_enumerated_scores_and_order() {
        let mut rng = StdRng::seed_from_u64(26);
        let mut ties_at_the_cut = 0;
        for _ in 0..150 {
            let shape = Shape {
                parents: rng.random_range(1..=3),
                detections: rng.random_range(0..=4),
                tracks: 3,
                gated: 0.7,
                value: tied,
            };
            let scan = shape.scan(&mut rng);
            let expected = enumerate_children(&scan.problems());
            let keep = vec![true; shape.parents];
            // Zero stands for no limit.
            for limit in [0, expected.len(), expected.len() + 5] {
                assert_eq!(assert_equals_reference(&scan, &keep, limit), expected);
            }
            let cut = rng.random_range(1..=expected.len());
            let scores = |children: &[Child]| -> Vec<f64> {
                children.iter().map(|child| child.score).collect()
            };
            let kept = assert_equals_reference(&scan, &keep, cut);
            assert_eq!(scores(&kept), scores(&expected[..cut]));
            let next = expected.get(cut);
            ties_at_the_cut +=
                usize::from(next.is_some_and(|n| n.score == expected[cut - 1].score));
        }
        assert!(ties_at_the_cut > 50, "{ties_at_the_cut} ties");
    }

    /// Bounds every part that leaves one detection fewer choices, and compares
    /// with the best score that the part really has.
    #[test]
    fn bounds_are_never_below_the_best_score() {
        for (value, seed) in [(distinct as fn(&mut StdRng) -> f64, 31), (extreme, 32)] {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut solver = AssignmentSolver::default();
            for _ in 0..200 {
                let scan = Shape { value, ..WIDE }.scan(&mut rng);
                let problems = scan.problems();
                for (best, subset) in best_children(&problems, &mut solver) {
                    let mut open = OpenProblem::new(&problems[best.parent]);
                    let bounds = ScoreBounds::new(&open, &subset.prices);
                    for &choice in &best.choices {
                        open.excluded = vec![choice];
                        let bound = bounds.highest_score(&open);
                        if let Some(score) = solver.best_score(&open) {
                            let bound = bound.expect("the part has a child");
                            assert!(bound.is_nan() || bound >= score, "{bound} {score}");
                        }
                        open.excluded.clear();
                        open.decide(choice);
                    }
                }
            }
        }
    }

    /// A bound whose sums overflowed must keep its part, whatever the margin.
    #[test]
    fn a_bound_that_is_not_finite_excludes_nothing() {
        let scan = Scan {
            births: vec![Some(1.0)],
            parents: vec![Parent {
                base_score: 0.0,
                track_count: 0,
                tracks: vec![Vec::new()],
            }],
        };
        let problems = scan.problems();
        let part = OpenProblem::new(&problems[0]);
        let bound = |total: f64| {
            let bounds = ScoreBounds {
                prices: &[],
                surplus: vec![1.0],
                first: 0,
                total,
                terms: 3.0,
                magnitude: 1.0,
            };
            bounds.highest_score(&part).expect("the part has a child")
        };
        for total in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            assert_eq!(bound(total), f64::INFINITY, "total {total}");
        }
        assert!((bound(1.0) - 1.0).abs() < 1e-12, "{}", bound(1.0));
    }

    /// The bound must not only be valid but also do its work.
    #[test]
    fn most_parts_are_dropped_without_solving_them() {
        const K: usize = 50;
        let mut rng = StdRng::seed_from_u64(33);
        let shape = Shape {
            parents: 50,
            detections: 60,
            tracks: 10,
            gated: 0.4,
            value: distinct,
        };
        let scan = shape.scan(&mut rng);
        let mut solver = AssignmentSolver::default();
        let ranked = rank(&scan.problems(), Some(K), &mut solver);
        assert_eq!(ranked.len(), K);
        let solved = solver.solutions() - shape.parents;
        assert!(solved <= K * shape.detections / 5, "{solved} solutions");
    }

    #[test]
    fn the_queue_holds_no_more_subsets_than_children_are_needed() {
        let mut queue = Queue {
            subsets: BTreeMap::new(),
            needed: 2,
        };
        for parent in 0..5 {
            assert!(queue.admits(parent as f64));
            let child = Child {
                score: parent as f64,
                parent,
                choices: Vec::new(),
            };
            let subset = Subset {
                fixed: 0,
                excluded: Vec::new(),
                prices: Vec::new(),
            };
            queue.insert(child, subset);
            assert!(queue.subsets.len() <= 2);
        }
        assert!(!queue.admits(2.9));
        assert!(queue.admits(3.0) && queue.admits(f64::NAN));
        let taken = std::iter::from_fn(|| queue.pop_best());
        let parents: Vec<_> = taken.map(|(child, _)| child.parent).collect();
        assert_eq!(parents, [4, 3]);
    }

    #[test]
    fn a_scan_without_detections_gives_one_child_per_parent() {
        let parent = |base_score, track_count| Parent {
            base_score,
            track_count,
            tracks: Vec::new(),
        };
        let scan = Scan {
            births: Vec::new(),
            parents: vec![parent(-2.0, 1), parent(3.0, 0), parent(-1.0, 2)],
        };
        for (limit, expected) in [(Some(2), vec![1, 2]), (None, vec![1, 2, 0])] {
            let ranked = rank(&scan.problems(), limit, &mut AssignmentSolver::default());
            let parents: Vec<usize> = ranked.iter().map(|child| child.parent).collect();
            assert_eq!(parents, expected);
            assert!(ranked.iter().all(|child| child.choices.is_empty()));
        }
    }

    #[test]
    fn only_seeded_parents_have_children() {
        let mut rng = StdRng::seed_from_u64(3);
        let shape = Shape {
            parents: 3,
            detections: 2,
            ..WIDE
        };
        let scan = shape.scan(&mut rng);
        let problems = scan.problems();
        let mut solver = AssignmentSolver::default();
        let mut seeds = best_children(&problems, &mut solver);
        seeds.remove(1);
        let ranked = k_best_children(&problems, seeds, None, &mut solver);
        let expected: Vec<Child> = enumerate_children(&problems)
            .into_iter()
            .filter(|child| child.parent != 1)
            .collect();
        assert_eq!(ranked, expected);
    }

    #[test]
    fn exact_ties_rank_by_parent_and_then_by_choices() {
        let tied = Parent {
            base_score: 0.0,
            track_count: 1,
            tracks: vec![vec![(0, 1.0)]; 2],
        };
        let scan = Scan {
            births: vec![None; 2],
            parents: vec![tied; 2],
        };
        let ranked = rank(&scan.problems(), Some(4), &mut AssignmentSolver::default());
        let order: Vec<_> = ranked.iter().map(|c| (c.parent, c.choices[0])).collect();
        let first_two = [Choice::Track(0), Choice::FalseAlarm];
        assert_eq!(
            order,
            [0, 1]
                .iter()
                .flat_map(|&parent| first_two.map(|choice| (parent, choice)))
                .collect::<Vec<_>>()
        );
    }
}
