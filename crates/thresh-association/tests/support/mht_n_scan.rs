//! The N-scan commit rule, replayed over exhaustive enumerations.
//!
//! The rule is the `mht-tracking` requirement "N-scan pruning": after scan
//! `t > N`, commit the best hypothesis's decisions for scans `1..=t − N` and
//! remove exactly the hypotheses that decided any of those scans
//! differently. It is applied after every scan. Applying it once, after the
//! last scan, keeps different hypotheses, because an earlier commitment may
//! already have removed the one that is best at the end.
//!
//! The replay never extends a pruned set. For each scan it takes the
//! complete enumeration of the scans so far and drops the histories that
//! contradict what is already committed, so it depends on the enumeration
//! alone and works for every reference that produces [`Leaf`] values.
//!
//! Phases per scan: `agreeing → best → commit → agreeing`.

use super::mht_oracle::{self, Fixture, Hypothesis};

/// Separates the scans of a history key in the oracle's notation.
const SCAN_SEPARATOR: &str = " / ";

/// A complete history with its scores, from any reference enumeration.
#[derive(Clone, Debug)]
pub struct Leaf {
    /// The history in the notation of the oracle module docs.
    pub key: String,
    pub scan_scores: Vec<f64>,
    pub score: f64,
}

impl Leaf {
    /// The decisions of the first `scans` scans, oldest first.
    pub fn first_decisions(&self, scans: usize) -> Vec<&str> {
        self.key.split(SCAN_SEPARATOR).take(scans).collect()
    }

    fn agrees_with(&self, committed: &[String]) -> bool {
        self.first_decisions(committed.len()) == committed
    }
}

impl From<&Hypothesis> for Leaf {
    fn from(hypothesis: &Hypothesis) -> Self {
        Self {
            key: hypothesis.history_key(),
            scan_scores: hypothesis.scan_scores.clone(),
            score: hypothesis.score,
        }
    }
}

/// Every history of a scalar fixture, from the per-track recursion.
pub fn oracle_leaves(fixture: &Fixture) -> Vec<Leaf> {
    mht_oracle::enumerate(fixture)
        .iter()
        .map(Leaf::from)
        .collect()
}

/// The complete enumerations of the first scan, the first two, and so on up
/// to `scans`. `enumerate_first` enumerates the given number of first scans.
pub fn truncated_enumerations(
    scans: usize,
    enumerate_first: impl Fn(usize) -> Vec<Leaf>,
) -> Vec<Vec<Leaf>> {
    (1..=scans).map(enumerate_first).collect()
}

/// What the rule leaves after one scan.
#[derive(Clone, Debug)]
pub struct Retained {
    /// Every kept history, in enumeration order.
    pub kept: Vec<Leaf>,
    /// The highest-scoring kept history. Where scores tie, one of them.
    pub best: Leaf,
    /// Every decision committed so far, one rendered scan each, oldest first.
    pub committed: Vec<String>,
    /// How far the best history leads the best one that this scan's
    /// commitment removed. `None` if the commitment removed nothing.
    pub margin: Option<f64>,
}

/// Replays the rule over the enumerations of the first `1, 2, …` scans.
/// `depth` is N. `None` never commits.
pub fn replay_n_scan(truncated: &[Vec<Leaf>], depth: Option<usize>) -> Vec<Retained> {
    assert_ne!(depth, Some(0), "the rule needs a depth of at least 1");
    let mut committed = Vec::new();
    let mut steps = Vec::with_capacity(truncated.len());
    for (index, leaves) in truncated.iter().enumerate() {
        let settled = depth.map_or(0, |n| (index + 1).saturating_sub(n));
        let step = prune_one_scan(leaves, &committed, settled);
        committed.clone_from(&step.committed);
        steps.push(step);
    }
    steps
}

/// One scan of the rule: `settled` is the number of scans, `t − N`, whose
/// decisions are committed when it ends.
fn prune_one_scan(leaves: &[Leaf], committed: &[String], settled: usize) -> Retained {
    let (candidates, _) = split_by_agreement(leaves.to_vec(), committed);
    let best = best_leaf(&candidates)
        .expect("a committed history always has a child")
        .clone();
    let committed: Vec<String> = best
        .first_decisions(settled)
        .into_iter()
        .map(str::to_string)
        .collect();
    let (kept, removed) = split_by_agreement(candidates, &committed);
    let margin = best_leaf(&removed).map(|rival| best.score - rival.score);
    Retained {
        kept,
        best,
        committed,
        margin,
    }
}

/// The histories that repeat the committed decisions, and the others.
fn split_by_agreement(leaves: Vec<Leaf>, committed: &[String]) -> (Vec<Leaf>, Vec<Leaf>) {
    leaves
        .into_iter()
        .partition(|leaf| leaf.agrees_with(committed))
}

fn best_leaf(leaves: &[Leaf]) -> Option<&Leaf> {
    leaves.iter().max_by(|a, b| a.score.total_cmp(&b.score))
}
