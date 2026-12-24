//! Ranked assignment for the MHT tree: the k best children of many parents.
//!
//! Each parent hypothesis defines one [`AssignmentProblem`]. A child gives
//! every detection exactly one [`Choice`], and no two detections the same
//! track. Enumerating the children is not feasible, because every unassigned
//! detection doubles their number, so they are generated best first with
//! Murty's partitioning over one queue that all parents share.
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
//! Crouse, D. F. (2016). On implementing 2D rectangular assignment algorithms.
//! *IEEE Trans. on Aerospace and Electronic Systems*, 52(4), 1679-1696.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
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
#[derive(Debug, Clone)]
pub(super) struct AssignmentProblem {
    /// Score of the child that misses every track and starts none.
    pub(super) base_score: f64,
    /// Number of tracks the parent holds.
    pub(super) track_count: usize,
    /// For each detection, its feasible choices and what each adds to
    /// `base_score`. Values must be finite, although their sum can overflow.
    /// A false alarm must always be among them, which makes every problem
    /// feasible.
    pub(super) options: Vec<Vec<(Choice, f64)>>,
}

impl AssignmentProblem {
    fn score(&self, choices: &[Choice]) -> f64 {
        self.options
            .iter()
            .zip(choices)
            .filter_map(|(options, choice)| options.iter().find(|(option, _)| option == choice))
            .fold(self.base_score, |score, (_, value)| score + value)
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

/// A set of children of one parent, represented by the best of them.
///
/// The set holds every child that repeats the first `fixed` choices of `best`
/// and does not give detection `fixed` a choice listed in `excluded`.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Subset {
    best: Child,
    fixed: usize,
    excluded: Vec<Choice>,
}

/// Best child of each parent, in parent order.
pub(super) fn best_children(
    problems: &[AssignmentProblem],
    solver: &mut AssignmentSolver,
) -> Vec<Child> {
    problems
        .iter()
        .enumerate()
        .filter_map(|(parent, problem)| best_in_subset(problem, parent, &[], &[], solver))
        .collect()
}

/// The `limit` best children over all parents in `seeds`, best first.
///
/// `seeds` holds the best child of each parent that may have children, as
/// [`best_children`] returns them. Without a limit, every child is returned.
/// Solves at most one assignment per detection for each child returned. What
/// that costs for a scan is described under "Limits" of
/// [`MhtTree`](super::MhtTree).
pub(super) fn k_best_children(
    problems: &[AssignmentProblem],
    seeds: Vec<Child>,
    limit: Option<NonZeroUsize>,
    solver: &mut AssignmentSolver,
) -> Vec<Child> {
    let limit = limit.map_or(usize::MAX, NonZeroUsize::get);
    let solved_before = solver.solutions();
    let mut queue: BinaryHeap<Subset> = seeds
        .into_iter()
        .map(|best| Subset {
            best,
            fixed: 0,
            excluded: Vec::new(),
        })
        .collect();
    let mut ranked = Vec::new();
    while let Some(subset) = queue.pop() {
        // The last child needed is never partitioned: nothing would use it.
        if ranked.len() + 1 < limit {
            partition(&problems[subset.best.parent], &subset, solver, &mut queue);
        }
        ranked.push(subset.best);
        if ranked.len() == limit {
            break;
        }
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
/// so there is one disjoint part per detection that is not fixed.
fn partition(
    problem: &AssignmentProblem,
    subset: &Subset,
    solver: &mut AssignmentSolver,
    queue: &mut BinaryHeap<Subset>,
) {
    let Child {
        parent, choices, ..
    } = &subset.best;
    for fixed in subset.fixed..choices.len() {
        let mut excluded = if fixed == subset.fixed {
            subset.excluded.clone()
        } else {
            Vec::new()
        };
        excluded.push(choices[fixed]);
        let best = best_in_subset(problem, *parent, &choices[..fixed], &excluded, solver);
        queue.extend(best.map(|best| Subset {
            best,
            fixed,
            excluded,
        }));
    }
}

/// Best child that starts with the choices `prefix` and gives the detection
/// after them none of `excluded`. `None` if there is no such child, or if its
/// score is not finite.
fn best_in_subset(
    problem: &AssignmentProblem,
    parent: usize,
    prefix: &[Choice],
    excluded: &[Choice],
    solver: &mut AssignmentSolver,
) -> Option<Child> {
    let open = OpenAssignment::new(problem, prefix, excluded)?;
    let columns = solver.solve(&open.costs)?;
    let mut choices = prefix.to_vec();
    choices.extend(open.choices(&columns));
    let score = problem.score(&choices);
    // When the best sum overflows to minus infinity, no other child of the
    // subset scores better, so the whole subset goes.
    score.is_finite().then_some(Child {
        score,
        parent,
        choices,
    })
}

/// The assignment left once a prefix of the detections is decided.
///
/// Rows are the undecided detections. There is one column per track, and one
/// per row for leaving that detection unassigned. The false alarm and the new
/// track share that last column: no other row competes for them, so only the
/// better of the two can be in the optimum.
struct OpenAssignment {
    track_count: usize,
    costs: CostMatrix,
    /// For each row, the choice its own column stands for.
    unassigned: Vec<Choice>,
}

impl OpenAssignment {
    /// `None` if the first open detection has no choice left.
    fn new(problem: &AssignmentProblem, prefix: &[Choice], excluded: &[Choice]) -> Option<Self> {
        let rows = &problem.options[prefix.len()..];
        let track_count = problem.track_count;
        let mut open = Self {
            track_count,
            costs: CostMatrix::forbidden(rows.len(), track_count + rows.len()),
            unassigned: vec![Choice::FalseAlarm; rows.len()],
        };
        for (row, options) in rows.iter().enumerate() {
            let barred = if row == 0 { excluded } else { &[] };
            let mut allowed = options
                .iter()
                .filter(|(choice, _)| !barred.contains(choice) && !takes_track(prefix, *choice))
                .peekable();
            allowed.peek()?;
            for &(choice, value) in allowed {
                open.allow(row, choice, -value);
            }
        }
        Some(open)
    }

    fn allow(&mut self, row: usize, choice: Choice, cost: f64) {
        let Choice::Track(track) = choice else {
            let column = self.track_count + row;
            if cost < self.costs.get(row, column) {
                self.costs.set(row, column, cost);
                self.unassigned[row] = choice;
            }
            return;
        };
        self.costs.set(row, track, cost);
    }

    fn choices<'a>(&'a self, columns: &'a [usize]) -> impl Iterator<Item = Choice> + 'a {
        columns
            .iter()
            .zip(&self.unassigned)
            .map(|(&column, &unassigned)| {
                if column < self.track_count {
                    Choice::Track(column)
                } else {
                    unassigned
                }
            })
    }
}

/// Whether `choice` is a track that a decided detection already has.
fn takes_track(prefix: &[Choice], choice: Choice) -> bool {
    matches!(choice, Choice::Track(_)) && prefix.contains(&choice)
}

/// Dense row-major costs. An infinite cost marks a forbidden cell.
#[derive(Debug, Clone)]
pub(super) struct CostMatrix {
    rows: usize,
    columns: usize,
    cells: Vec<f64>,
}

impl CostMatrix {
    fn forbidden(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            cells: vec![f64::INFINITY; rows * columns],
        }
    }

    fn get(&self, row: usize, column: usize) -> f64 {
        self.cells[row * self.columns + column]
    }

    fn set(&mut self, row: usize, column: usize, cost: f64) {
        self.cells[row * self.columns + column] = cost;
    }

    fn row(&self, row: usize) -> &[f64] {
        &self.cells[row * self.columns..][..self.columns]
    }
}

/// Minimum-cost assignment by shortest augmenting paths.
///
/// Rows are matched one at a time. Each row searches for the cheapest path of
/// reduced costs to a free column, and the path is then flipped. The struct
/// only keeps its working memory between calls.
#[derive(Debug, Default)]
pub(super) struct AssignmentSolver {
    solutions: usize,
    row_potential: Vec<f64>,
    column_potential: Vec<f64>,
    /// Row matched to each column.
    row_of: Vec<Option<usize>>,
    /// Column matched to each row.
    column_of: Vec<Option<usize>>,
    /// Cheapest known path to each column in the current search.
    distance: Vec<f64>,
    /// Row from which that path enters the column.
    entered_from: Vec<usize>,
    /// Columns whose distance is final, in the order they were reached.
    settled: Vec<usize>,
    is_settled: Vec<bool>,
}

impl AssignmentSolver {
    /// Number of assignments this solver was asked for since it was created.
    pub(super) fn solutions(&self) -> usize {
        self.solutions
    }

    /// Column of each row in the cheapest assignment that uses no forbidden
    /// cell, or `None` if there is none.
    pub(super) fn solve(&mut self, costs: &CostMatrix) -> Option<Vec<usize>> {
        self.solutions += 1;
        reset(&mut self.row_potential, costs.rows, 0.0);
        reset(&mut self.column_potential, costs.columns, 0.0);
        reset(&mut self.row_of, costs.columns, None);
        reset(&mut self.column_of, costs.rows, None);
        reset(&mut self.entered_from, costs.columns, 0);
        for row in 0..costs.rows {
            let free_column = self.find_free_column(costs, row)?;
            self.update_potentials(row, self.distance[free_column]);
            self.flip_path(free_column);
        }
        self.column_of.iter().copied().collect()
    }

    /// Dijkstra search from `row` over reduced costs. Returns the nearest
    /// column without a row.
    fn find_free_column(&mut self, costs: &CostMatrix, row: usize) -> Option<usize> {
        reset(&mut self.distance, costs.columns, f64::INFINITY);
        reset(&mut self.is_settled, costs.columns, false);
        self.settled.clear();
        let mut from = row;
        let mut travelled = 0.0;
        loop {
            self.relax(costs, from, travelled);
            let column = self.nearest_open_column()?;
            let Some(matched) = self.row_of[column] else {
                return Some(column);
            };
            travelled = self.distance[column];
            self.is_settled[column] = true;
            self.settled.push(column);
            from = matched;
        }
    }

    /// Shortens the distance of every open column that is cheaper through `from`.
    fn relax(&mut self, costs: &CostMatrix, from: usize, travelled: f64) {
        let offset = travelled - self.row_potential[from];
        for (column, &cost) in costs.row(from).iter().enumerate() {
            let candidate = offset + cost - self.column_potential[column];
            if !self.is_settled[column] && candidate < self.distance[column] {
                self.distance[column] = candidate;
                self.entered_from[column] = from;
            }
        }
    }

    /// Open column at the smallest distance, or `None` if none is reachable.
    fn nearest_open_column(&self) -> Option<usize> {
        let mut nearest = None;
        let mut smallest = f64::INFINITY;
        for (column, &distance) in self.distance.iter().enumerate() {
            if distance < smallest && !self.is_settled[column] {
                smallest = distance;
                nearest = Some(column);
            }
        }
        nearest
    }

    /// Keeps the reduced costs of matched cells at zero and of all other cells
    /// at or above zero. Must run before the path is flipped, because it needs
    /// the matching that the search saw.
    fn update_potentials(&mut self, row: usize, path_length: f64) {
        self.row_potential[row] += path_length;
        for &column in &self.settled {
            let slack = path_length - self.distance[column];
            self.column_potential[column] -= slack;
            if let Some(matched) = self.row_of[column] {
                self.row_potential[matched] += slack;
            }
        }
    }

    /// Gives every column on the path to the row that enters it. This frees
    /// each such row's previous column for the next one, back to the row that
    /// had none.
    fn flip_path(&mut self, free_column: usize) {
        let mut column = Some(free_column);
        while let Some(current) = column {
            let row = self.entered_from[current];
            self.row_of[current] = Some(row);
            column = self.column_of[row].replace(current);
        }
    }
}

/// Refills a buffer without giving up its allocation.
fn reset<T: Clone>(buffer: &mut Vec<T>, len: usize, value: T) {
    buffer.clear();
    buffer.resize(len, value);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    const TOLERANCE: f64 = 1e-9;

    fn random_costs(rng: &mut StdRng, rows: usize, columns: usize) -> CostMatrix {
        let mut costs = CostMatrix::forbidden(rows, columns);
        for row in 0..rows {
            for column in 0..columns {
                if rng.random::<f64>() < 0.6 {
                    costs.set(row, column, rng.random_range(-10.0..10.0));
                }
            }
        }
        costs
    }

    /// Lowest cost over every way to give the rows from `row` on a column of
    /// their own. Infinite if there is none.
    fn brute_force_cost(costs: &CostMatrix, row: usize, used: &mut Vec<bool>) -> f64 {
        if row == costs.rows {
            return 0.0;
        }
        let mut best = f64::INFINITY;
        for column in 0..costs.columns {
            if !used[column] {
                used[column] = true;
                let cost = costs.get(row, column) + brute_force_cost(costs, row + 1, used);
                used[column] = false;
                best = best.min(cost);
            }
        }
        best
    }

    fn assignment_cost(costs: &CostMatrix, columns: &[usize]) -> f64 {
        let mut distinct = columns.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), costs.rows, "a column was used twice");
        let cells = columns.iter().enumerate();
        cells.map(|(row, &column)| costs.get(row, column)).sum()
    }

    #[test]
    fn solver_equals_brute_force_with_forbidden_cells() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut solver = AssignmentSolver::default();
        let mut infeasible = 0;
        for case in 0..2000 {
            // Includes problems with more rows than columns: all infeasible.
            let (rows, columns) = (rng.random_range(0..=5), rng.random_range(1..=7));
            let costs = random_costs(&mut rng, rows, columns);
            let expected = brute_force_cost(&costs, 0, &mut vec![false; columns]);
            match solver.solve(&costs) {
                Some(assignment) => {
                    let actual = assignment_cost(&costs, &assignment);
                    assert!(
                        (actual - expected).abs() <= TOLERANCE,
                        "case {case}: {actual} instead of {expected}"
                    );
                }
                None => {
                    assert_eq!(expected, f64::INFINITY, "case {case}: feasible");
                    infeasible += 1;
                }
            }
        }
        assert_eq!(solver.solutions(), 2000);
        assert!((100..1900).contains(&infeasible), "{infeasible} infeasible");
    }

    #[test]
    fn solver_reports_a_row_without_an_allowed_cell() {
        let mut costs = CostMatrix::forbidden(2, 3);
        costs.set(0, 1, 1.0);
        assert_eq!(AssignmentSolver::default().solve(&costs), None);
        costs.set(1, 1, -5.0);
        assert_eq!(AssignmentSolver::default().solve(&costs), None);
        costs.set(0, 2, 40.0);
        assert_eq!(
            AssignmentSolver::default().solve(&costs),
            Some(vec![2, 1]),
            "the first row must move to its expensive column"
        );
    }

    /// Random problems with real-valued scores, so that ties do not occur.
    fn random_problem(rng: &mut StdRng, detections: usize) -> AssignmentProblem {
        let track_count = rng.random_range(0..=3);
        AssignmentProblem {
            base_score: rng.random_range(-5.0..5.0),
            track_count,
            options: (0..detections)
                .map(|_| random_options(rng, track_count))
                .collect(),
        }
    }

    fn random_options(rng: &mut StdRng, track_count: usize) -> Vec<(Choice, f64)> {
        let mut options = Vec::new();
        for track in 0..track_count {
            if rng.random::<f64>() < 0.7 {
                options.push((Choice::Track(track), rng.random_range(-4.0..8.0)));
            }
        }
        options.push((Choice::FalseAlarm, rng.random_range(-0.1..0.1)));
        if rng.random::<f64>() < 0.7 {
            options.push((Choice::NewTrack, rng.random_range(-3.0..1.0)));
        }
        options
    }

    fn enumerate_children(problems: &[AssignmentProblem]) -> Vec<Child> {
        let mut children = Vec::new();
        for (parent, problem) in problems.iter().enumerate() {
            let mut partial = vec![Vec::new()];
            for options in &problem.options {
                partial = partial
                    .iter()
                    .flat_map(|choices| extend_choices(choices, options))
                    .collect();
            }
            children.extend(partial.into_iter().map(|choices| Child {
                score: problem.score(&choices),
                parent,
                choices,
            }));
        }
        children.sort_by(|a, b| b.cmp(a));
        children
    }

    fn extend_choices(choices: &[Choice], options: &[(Choice, f64)]) -> Vec<Vec<Choice>> {
        options
            .iter()
            .filter(|(choice, _)| !takes_track(choices, *choice))
            .map(|(choice, _)| [choices, &[*choice]].concat())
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

    #[test]
    fn k_best_children_equal_full_enumeration_for_every_k() {
        let mut rng = StdRng::seed_from_u64(11);
        for _ in 0..25 {
            let detections = rng.random_range(1..=3);
            let problems: Vec<_> = (0..rng.random_range(1..=4))
                .map(|_| random_problem(&mut rng, detections))
                .collect();
            let expected = enumerate_children(&problems);
            // Limits past the end cover the case of fewer than k children.
            for k in 1..=expected.len() + 2 {
                let mut solver = AssignmentSolver::default();
                let ranked = rank(&problems, Some(k), &mut solver);
                assert_eq!(ranked, expected[..k.min(expected.len())], "k = {k}");
                assert!(solver.solutions() <= problems.len() + k * detections);
            }
            let unlimited = rank(&problems, None, &mut AssignmentSolver::default());
            assert_eq!(unlimited, expected);
        }
    }

    #[test]
    fn a_scan_without_detections_gives_one_child_per_parent() {
        let problem = |base_score, track_count| AssignmentProblem {
            base_score,
            track_count,
            options: Vec::new(),
        };
        let problems = [problem(-2.0, 1), problem(3.0, 0), problem(-1.0, 2)];
        for (limit, expected) in [(Some(2), vec![1, 2]), (None, vec![1, 2, 0])] {
            let ranked = rank(&problems, limit, &mut AssignmentSolver::default());
            let parents: Vec<usize> = ranked.iter().map(|child| child.parent).collect();
            assert_eq!(parents, expected);
            assert!(ranked.iter().all(|child| child.choices.is_empty()));
        }
    }

    #[test]
    fn only_seeded_parents_have_children() {
        let mut rng = StdRng::seed_from_u64(3);
        let problems: Vec<_> = (0..3).map(|_| random_problem(&mut rng, 2)).collect();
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
        let tied = AssignmentProblem {
            base_score: 0.0,
            track_count: 1,
            options: vec![
                vec![(Choice::Track(0), 1.0), (Choice::FalseAlarm, 0.0)],
                vec![(Choice::Track(0), 1.0), (Choice::FalseAlarm, 0.0)],
            ],
        };
        let problems = [tied.clone(), tied];
        let ranked = rank(&problems, Some(4), &mut AssignmentSolver::default());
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
