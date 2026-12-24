//! Slow ranking that the tests compare the fast one with.
//!
//! It is Murty's method in its plain form: every part of every subset is solved
//! on a dense cost matrix, and nothing is dropped. The fast ranking must give
//! the same children bit for bit, also where scores are tied.

use std::collections::BinaryHeap;
use std::num::NonZeroUsize;

use super::{AssignmentProblem, Child, Choice, reset};

/// The feasible choices of a detection and what each adds to the score.
pub(super) fn options(problem: &AssignmentProblem, detection: usize) -> Vec<(Choice, f64)> {
    let tracks = problem.tracks[detection].iter();
    [(Choice::FalseAlarm, 0.0)]
        .into_iter()
        .chain(problem.births[detection].map(|value| (Choice::NewTrack, value)))
        .chain(tracks.map(|&(track, value)| (Choice::Track(track), value)))
        .collect()
}

/// The `limit` best children of the parents in `keep`, best first.
pub(super) fn rank(
    problems: &[AssignmentProblem],
    keep: &[bool],
    limit: Option<NonZeroUsize>,
) -> Vec<Child> {
    let problems: Vec<DenseProblem> = problems.iter().map(DenseProblem::new).collect();
    let limit = limit.map_or(usize::MAX, NonZeroUsize::get);
    let mut solver = DenseSolver::default();
    let mut queue: BinaryHeap<Subset> = (0..problems.len())
        .filter(|&parent| keep[parent])
        .filter_map(|parent| best_in_subset(&problems[parent], parent, &[], &[], &mut solver))
        .map(|best| Subset {
            best,
            fixed: 0,
            excluded: Vec::new(),
        })
        .collect();
    let mut ranked = Vec::new();
    while ranked.len() < limit {
        let Some(subset) = queue.pop() else {
            break;
        };
        partition(
            &problems[subset.best.parent],
            &subset,
            &mut solver,
            &mut queue,
        );
        ranked.push(subset.best);
    }
    ranked.sort_by(|a, b| b.cmp(a));
    ranked
}

/// A problem with the choices of each detection in one list.
struct DenseProblem {
    base_score: f64,
    track_count: usize,
    options: Vec<Vec<(Choice, f64)>>,
}

impl DenseProblem {
    fn new(problem: &AssignmentProblem) -> Self {
        Self {
            base_score: problem.base_score,
            track_count: problem.track_count,
            options: (0..problem.tracks.len())
                .map(|detection| options(problem, detection))
                .collect(),
        }
    }

    fn score(&self, choices: &[Choice]) -> f64 {
        self.options
            .iter()
            .zip(choices)
            .filter_map(|(options, choice)| options.iter().find(|(option, _)| option == choice))
            .fold(self.base_score, |score, (_, value)| score + value)
    }
}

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

/// Splits what remains of a subset after its best child is taken.
///
/// Every other child first differs from the best one at exactly one detection,
/// so there is one disjoint part per detection that is not fixed.
fn partition(
    problem: &DenseProblem,
    subset: &Subset,
    solver: &mut DenseSolver,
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
    problem: &DenseProblem,
    parent: usize,
    prefix: &[Choice],
    excluded: &[Choice],
    solver: &mut DenseSolver,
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
    fn new(problem: &DenseProblem, prefix: &[Choice], excluded: &[Choice]) -> Option<Self> {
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
struct CostMatrix {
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
struct DenseSolver {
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

impl DenseSolver {
    /// Column of each row in the cheapest assignment that uses no forbidden
    /// cell, or `None` if there is none.
    fn solve(&mut self, costs: &CostMatrix) -> Option<Vec<usize>> {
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
