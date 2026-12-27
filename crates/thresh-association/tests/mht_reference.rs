//! Exhaustive MHT reference for the committed C1–C9 and crossing fixtures.
//!
//! C1–C5, their declared models and their unpruned expected values come from
//! design.md Decision 6 of the `resolve-stonesoup-mht-imm-claims` change. C6,
//! the crossing fixture and the results of the N-scan rule come from Decision
//! 10 of `rebuild-native-mht-hypothesis-history`. C7–C9, whose tracks and
//! detections form groups that stay apart, meet or join, come from Decision 8 of
//! `cluster-native-mht-hypotheses`. The declared models define only these
//! fixtures' expected values; they do not specify the production tracker's
//! scoring, birth initialisation or gating, and nothing here exercises or
//! asserts native output.
//!
//! Two enumerations run over every fixture:
//!
//! - the per-track-recursion oracle in `support/mht_oracle.rs`, which is
//!   `std`-only and names no workspace crate (checked below with
//!   `include_str!`, for every file of the support module);
//! - a per-detection label product with a feasibility filter, written in
//!   this file: `label_product → filter_feasible → score_labels →
//!   key_history`. It updates tracks in information form and scores in log
//!   space, so it shares neither enumeration order nor arithmetic with the
//!   oracle.
//!
//! The crossing fixture has vector states, which the scalar oracle cannot
//! represent. It has its own pair: the recursion in `support/mht_crossing.rs`
//! with a gain-form filter per axis, and the label product with matrix
//! prediction and an information-form update.
//!
//! `support/mht_n_scan.rs` replays the N-scan commit rule over any of them.
//!
//! # Provenance
//!
//! The committed constants of C1–C5 were produced during the P0-C review by
//! two independently written Python enumerators, one labelling each detection
//! and one recursing per track. A third per-detection enumeration (2026-11-25)
//! matched every leaf count, best score, best history, gap and tie structure.
//! A fourth (2026-11-25, artifact review) matched every leaf count, best score
//! and best history, and produced the runner-up histories and scores. The
//! scratch scripts are not committed; this target is the reproduction. Here
//! the two Rust enumerations above produce identical history sets with scores
//! that agree within 1e-12, both reproduce every constant at atol 1e-10 plus
//! rtol 1e-9, and the C1 anchors are re-derived a third time in closed form.
//!
//! The N-scan results and C6 were produced for the design of the rebuild. A
//! separate Python enumeration (2026-12-24) that prunes its live set after
//! every scan, instead of replaying complete enumerations, matched every
//! count, commitment and final score of C1–C6. It also supplied the C6
//! commitments at N = 1 and N = 2, which the design does not list. The
//! crossing fixture's first scan is checked in closed form.
//!
//! # What is asserted
//!
//! Assertions about the unpruned enumeration cover only hypothesis sets and
//! counts, cumulative scores, within-scan exclusivity, ranking as ordered tie
//! groups (|Δ| ≤ 1e-9, membership-only within a group, no asserted prefix
//! ending inside a group) and the unpruned maximum.
//!
//! The N-scan assertions follow the `mht-tracking` requirement "N-scan
//! pruning": the hypotheses kept after each scan, the committed decisions and
//! the final best score. No commitment rests on a tie, so they hold for any
//! tie-break. Nothing here asserts k-best pruning, a track-ID policy, a
//! tie-break order or native output.
//!
//! History keys use the notation of the oracle module docs: per scan, track
//! events in track order (`A z0`, `B miss`), then unassigned detections in
//! index order (`z0 FA`, `z1 new`). A track born from detection `zj` of scan
//! `s` is named `N{s}z{j}`. These names are the reference's own labels for
//! its fixture tracks, used only to key histories; they are not track IDs.

// Another target may share these modules and use a different part of them.
#[allow(dead_code)]
mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use support::mht_crossing::{self, AxisState, PlanarFixture};
use support::mht_fixtures::{
    c1_deferred_resolution, c2_two_target_confirmation, c3_recent_agreement,
    c4_birth_across_a_miss, c5_empty_final_scan, c6_five_scans, c7_two_separate_groups,
    c8_meeting_groups, c9_joining_birth, crossing,
};
use support::mht_n_scan::{Leaf, Retained, oracle_leaves, replay_n_scan, truncated_enumerations};
use support::mht_oracle::{self, DetectionLabel, Fixture, Hypothesis, ScanRecord, TrackEvent};

/// Absolute tolerance for committed values.
const ATOL: f64 = 1e-10;
/// Relative tolerance for committed values.
const RTOL: f64 = 1e-9;
/// Agreement required between the two enumeration orders.
const ORDER_TOLERANCE: f64 = 1e-12;
/// Scores within this distance of their neighbour share a tie group.
const TIE_TOLERANCE: f64 = 1e-9;
/// The spec's cap on global hypotheses per committed fixture.
const HYPOTHESIS_BOUND: usize = 100_000;

/// Every file of the support module, by name.
const SUPPORT_SOURCES: [(&str, &str); 5] = [
    ("mod.rs", include_str!("support/mod.rs")),
    ("mht_crossing.rs", include_str!("support/mht_crossing.rs")),
    ("mht_fixtures.rs", include_str!("support/mht_fixtures.rs")),
    ("mht_n_scan.rs", include_str!("support/mht_n_scan.rs")),
    ("mht_oracle.rs", include_str!("support/mht_oracle.rs")),
];

// ---------------------------------------------------------------------------
// Committed values (design.md Decision 6 of the archived change)
// ---------------------------------------------------------------------------

/// A committed history and its cumulative score.
struct Ranked {
    history: &'static str,
    score: f64,
}

/// Committed tie-group structure at |Δ| ≤ 1e-9.
#[derive(Debug, PartialEq, Eq)]
struct TieStructure {
    groups: usize,
    tied_groups: usize,
    largest: usize,
    adjacent_tied_pairs: usize,
}

const UNTIED_27: TieStructure = untied(27);
const UNTIED_13: TieStructure = untied(13);
const UNTIED_9: TieStructure = untied(9);

const fn untied(leaves: usize) -> TieStructure {
    TieStructure {
        groups: leaves,
        tied_groups: 0,
        largest: 1,
        adjacent_tied_pairs: 0,
    }
}

/// A fixture with its committed expected values.
struct Reference {
    fixture: Fixture,
    leaves: usize,
    best: Ranked,
    runner_up: Ranked,
    gap: f64,
    ties: TieStructure,
}

/// C1–C5, whose unpruned rankings are committed below, and C6.
fn scalar_fixtures() -> Vec<Fixture> {
    let mut fixtures: Vec<Fixture> = references().into_iter().map(|r| r.fixture).collect();
    fixtures.push(c6_five_scans());
    fixtures
}

fn references() -> Vec<Reference> {
    vec![
        Reference {
            fixture: c1_deferred_resolution(),
            leaves: 27,
            best: Ranked {
                history: "A z0, B miss / A z0, B miss / A miss, B z0",
                score: -4.056137962656715,
            },
            runner_up: Ranked {
                history: "A miss, B z0 / A miss, B z0 / A miss, B z0",
                score: -4.36634826630236,
            },
            gap: 0.31021030364564517,
            ties: UNTIED_27,
        },
        Reference {
            fixture: c2_two_target_confirmation(),
            leaves: 51,
            best: Ranked {
                history: "A z0, B miss / A z0, B miss / A z0, B z1",
                score: -1.1827855182382336,
            },
            runner_up: Ranked {
                history: "A miss, B z0 / A z0, B miss / A z0, B z1",
                score: -1.3983633581276353,
            },
            gap: 0.2155778398894017,
            ties: TieStructure {
                groups: 50,
                tied_groups: 1,
                largest: 2,
                adjacent_tied_pairs: 1,
            },
        },
        Reference {
            fixture: c3_recent_agreement(),
            leaves: 13,
            best: Ranked {
                history: "A miss, B z0 / A miss, B z0 / A z0, B miss",
                score: -4.919774326293078,
            },
            runner_up: Ranked {
                history: "A miss, B miss, z0 FA / A miss, B z0 / A z0, B miss",
                score: -7.141592099531,
            },
            gap: 2.2218177732379196,
            ties: UNTIED_13,
        },
        Reference {
            fixture: c4_birth_across_a_miss(),
            leaves: 185,
            best: Ranked {
                history: "A z0, z1 new / A z0, N1z1 miss / A z0, N1z1 z1",
                score: 11.96617537989422,
            },
            runner_up: Ranked {
                history: "A z0, z1 FA / A z0 / A z0, z1 new",
                score: 11.044462926042648,
            },
            gap: 0.9217124538515726,
            ties: TieStructure {
                groups: 148,
                tied_groups: 31,
                largest: 4,
                adjacent_tied_pairs: 37,
            },
        },
        Reference {
            fixture: c5_empty_final_scan(),
            leaves: 9,
            best: Ranked {
                history: "A miss, B z0 / A miss, B z0 / A miss, B miss",
                score: -6.741456196614258,
            },
            runner_up: Ranked {
                history: "A z0, B miss / A miss, B z0 / A miss, B miss",
                score: -7.37469287881025,
            },
            gap: 0.6332366821959923,
            ties: UNTIED_9,
        },
    ]
}

// C1 hand anchors, derived in closed form (see
// `c1_hand_anchors_follow_from_closed_form`).
const C1_SCAN1_A_TAKES: f64 = -1.7802254585825268;
const C1_SCAN1_B_TAKES: f64 = -1.5802254585825266;
const C1_SCAN2_BEST: f64 = -1.228787824770912;
const C1_SCAN3_BEST: f64 = -1.0471246793032758;
const C1_TOTAL_BEST: f64 = -4.056137962656715;

// C2: ranks 10 and 11 form the only tie group.
const C2_TIE_RANK: usize = 10;
const C2_TIE_SCORE: f64 = -4.74083102492305;

// Every runner-up is unique: rank 3 trails rank 2 by at least this much in
// every fixture (design.md Decision 6; the smallest is C1's 0.059705…).
const RUNNER_UP_MARGIN: f64 = 0.0597;

// ---------------------------------------------------------------------------
// Second enumeration: per-detection label product with a feasibility filter
// ---------------------------------------------------------------------------

/// The label of one detection in the label product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Label {
    /// Assigned to the existing track at this index.
    Track(usize),
    FalseAlarm,
    Birth,
}

/// One scan of a branch: the tracks that existed and each detection's label.
#[derive(Clone, Debug)]
struct ScanLabels {
    names: Vec<String>,
    labels: Vec<Label>,
}

/// A partial history of the label-product enumeration.
#[derive(Clone, Debug)]
struct Branch {
    names: Vec<String>,
    means: Vec<f64>,
    variances: Vec<f64>,
    scans: Vec<ScanLabels>,
    scan_scores: Vec<f64>,
}

/// A predicted scan as seen by every child of one branch.
struct ScanContext<'a> {
    number: usize,
    detections: &'a [f64],
    means: &'a [f64],
    /// Predicted variances `P⁻`.
    variances: &'a [f64],
    fixture: &'a Fixture,
}

impl ScanContext<'_> {
    fn innovation_variance(&self, track: usize) -> f64 {
        self.variances[track] + self.fixture.measurement_variance
    }
}

fn enumerate_by_detection_labels(fixture: &Fixture) -> Vec<Leaf> {
    let root = Branch {
        names: fixture.priors.iter().map(|p| p.name.to_string()).collect(),
        means: fixture.priors.iter().map(|p| p.mean).collect(),
        variances: fixture.priors.iter().map(|p| p.variance).collect(),
        scans: Vec::new(),
        scan_scores: Vec::new(),
    };
    let mut branches = vec![root];
    for (index, detections) in fixture.scans.iter().enumerate() {
        branches = branches
            .iter()
            .flat_map(|branch| advance_branch(branch, index + 1, detections, fixture))
            .collect();
    }
    branches.iter().map(finish_branch).collect()
}

fn advance_branch(
    branch: &Branch,
    number: usize,
    detections: &[f64],
    fixture: &Fixture,
) -> Vec<Branch> {
    let predicted: Vec<f64> = branch
        .variances
        .iter()
        .map(|variance| variance + fixture.process_variance)
        .collect();
    let scan = ScanContext {
        number,
        detections,
        means: &branch.means,
        variances: &predicted,
        fixture,
    };
    let births = fixture.birth_density > 0.0;
    let candidates = label_product(branch.names.len(), detections.len(), births);
    filter_feasible(candidates, &scan)
        .into_iter()
        .map(|labels| child_branch(branch, labels, &scan))
        .collect()
}

/// Phase 1: every vector assigning each detection one of `Track(0..tracks)`,
/// `FalseAlarm` or, with births, `Birth`.
fn label_product(tracks: usize, detections: usize, births: bool) -> Vec<Vec<Label>> {
    let mut alphabet: Vec<Label> = (0..tracks).map(Label::Track).collect();
    alphabet.push(Label::FalseAlarm);
    if births {
        alphabet.push(Label::Birth);
    }
    let mut product = vec![Vec::new()];
    for _ in 0..detections {
        product = product
            .iter()
            .flat_map(|prefix: &Vec<Label>| {
                alphabet
                    .iter()
                    .map(move |&label| [prefix.as_slice(), &[label]].concat())
            })
            .collect();
    }
    product
}

/// Phase 2: keep label vectors in which no track takes two detections and
/// every assignment lies inside the gate.
fn filter_feasible(candidates: Vec<Vec<Label>>, scan: &ScanContext<'_>) -> Vec<Vec<Label>> {
    candidates
        .into_iter()
        .filter(|labels| tracks_are_exclusive(labels) && assignments_are_gated(labels, scan))
        .collect()
}

fn tracks_are_exclusive(labels: &[Label]) -> bool {
    let assigned: Vec<usize> = labels
        .iter()
        .filter_map(|label| match label {
            Label::Track(track) => Some(*track),
            _ => None,
        })
        .collect();
    let distinct: BTreeSet<usize> = assigned.iter().copied().collect();
    distinct.len() == assigned.len()
}

fn assignments_are_gated(labels: &[Label], scan: &ScanContext<'_>) -> bool {
    let Some(gate) = scan.fixture.gate else {
        return true;
    };
    labels
        .iter()
        .zip(scan.detections)
        .all(|(label, &z)| match *label {
            Label::Track(t) => (z - scan.means[t]).powi(2) / scan.innovation_variance(t) <= gate,
            _ => true,
        })
}

/// Phase 3: the scan's log score, summed per detection first and then over
/// the missed tracks, with every density evaluated in log space.
fn score_labels(labels: &[Label], scan: &ScanContext<'_>) -> f64 {
    let detection_terms: f64 = labels
        .iter()
        .zip(scan.detections)
        .map(|(&label, &z)| detection_term(label, z, scan))
        .sum();
    let missed = (0..scan.means.len())
        .filter(|&track| !labels.contains(&Label::Track(track)))
        .count();
    detection_terms + missed as f64 * (1.0 - scan.fixture.detection_probability).ln()
}

fn detection_term(label: Label, z: f64, scan: &ScanContext<'_>) -> f64 {
    let fixture = scan.fixture;
    match label {
        Label::Track(track) => {
            fixture.detection_probability.ln()
                + log_gaussian(z - scan.means[track], scan.innovation_variance(track))
                - fixture.false_alarm_density.ln()
        }
        Label::FalseAlarm => 0.0,
        Label::Birth => fixture.birth_density.ln() - fixture.false_alarm_density.ln(),
    }
}

fn log_gaussian(residual: f64, variance: f64) -> f64 {
    -0.5 * (residual * residual / variance + (2.0 * PI * variance).ln())
}

fn child_branch(parent: &Branch, labels: Vec<Label>, scan: &ScanContext<'_>) -> Branch {
    let score = score_labels(&labels, scan);
    let mut child = parent.clone();
    child.variances = scan.variances.to_vec();
    apply_labels(&mut child, &labels, scan);
    child.scans.push(ScanLabels {
        names: parent.names.clone(),
        labels,
    });
    child.scan_scores.push(score);
    child
}

/// Information-form update for assignments; births start at `(z, r)`.
fn apply_labels(child: &mut Branch, labels: &[Label], scan: &ScanContext<'_>) {
    let r = scan.fixture.measurement_variance;
    for (detection, (&label, &z)) in labels.iter().zip(scan.detections).enumerate() {
        match label {
            Label::Track(track) => information_update(child, track, z, r),
            Label::Birth => {
                child.names.push(format!("N{}z{}", scan.number, detection));
                child.means.push(z);
                child.variances.push(r);
            }
            Label::FalseAlarm => {}
        }
    }
}

fn information_update(branch: &mut Branch, track: usize, z: f64, r: f64) {
    let prior_variance = branch.variances[track];
    let variance = 1.0 / (1.0 / prior_variance + 1.0 / r);
    branch.means[track] = variance * (branch.means[track] / prior_variance + z / r);
    branch.variances[track] = variance;
}

fn finish_branch(branch: &Branch) -> Leaf {
    Leaf {
        key: key_history(&branch.scans),
        scan_scores: branch.scan_scores.clone(),
        // Summed last scan first: a different order from the oracle's.
        score: branch.scan_scores.iter().rev().sum(),
    }
}

/// Phase 4: the history key, in the notation of the oracle module docs.
fn key_history(scans: &[ScanLabels]) -> String {
    scans.iter().map(key_scan).collect::<Vec<_>>().join(" / ")
}

fn key_scan(scan: &ScanLabels) -> String {
    let track_events = scan.names.iter().enumerate().map(|(track, name)| {
        match scan
            .labels
            .iter()
            .position(|&label| label == Label::Track(track))
        {
            Some(detection) => format!("{name} z{detection}"),
            None => format!("{name} miss"),
        }
    });
    let unassigned = scan
        .labels
        .iter()
        .enumerate()
        .filter_map(|(detection, label)| match label {
            Label::FalseAlarm => Some(format!("z{detection} FA")),
            Label::Birth => Some(format!("z{detection} new")),
            Label::Track(_) => None,
        });
    track_events
        .chain(unassigned)
        .collect::<Vec<_>>()
        .join(", ")
}

// ---------------------------------------------------------------------------
// Shared assertion helpers
// ---------------------------------------------------------------------------

fn assert_close(actual: f64, expected: f64, what: &str) {
    let tolerance = ATOL + RTOL * expected.abs();
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: actual {actual:?}, expected {expected:?}, |Δ| {error:e} > {tolerance:e}"
    );
}

/// Leaves sorted by descending score. The order inside a tie group is
/// arbitrary and never asserted.
fn ranked(mut leaves: Vec<Leaf>) -> Vec<Leaf> {
    leaves.sort_by(|a, b| b.score.total_cmp(&a.score));
    leaves
}

/// Both enumerations of one fixture, each ranked, labelled for messages.
fn both_rankings(fixture: &Fixture) -> [(&'static str, Vec<Leaf>); 2] {
    [
        ("per-track recursion", ranked(oracle_leaves(fixture))),
        (
            "per-detection label product",
            ranked(enumerate_by_detection_labels(fixture)),
        ),
    ]
}

/// Scores whose neighbours lie within `TIE_TOLERANCE`, compared by membership.
#[derive(Debug)]
struct TieGroup {
    highest: f64,
    lowest: f64,
    keys: BTreeSet<String>,
}

fn tie_groups(ranked: &[Leaf]) -> Vec<TieGroup> {
    let mut groups: Vec<TieGroup> = Vec::new();
    for leaf in ranked {
        match groups.last_mut() {
            Some(group) if group.lowest - leaf.score <= TIE_TOLERANCE => {
                group.lowest = leaf.score;
                group.keys.insert(leaf.key.clone());
            }
            _ => groups.push(TieGroup {
                highest: leaf.score,
                lowest: leaf.score,
                keys: BTreeSet::from([leaf.key.clone()]),
            }),
        }
    }
    groups
}

fn tie_structure(groups: &[TieGroup]) -> TieStructure {
    let sizes: Vec<usize> = groups.iter().map(|group| group.keys.len()).collect();
    TieStructure {
        groups: sizes.len(),
        tied_groups: sizes.iter().filter(|&&size| size > 1).count(),
        largest: sizes.iter().copied().max().unwrap_or(0),
        adjacent_tied_pairs: sizes.iter().map(|size| size - 1).sum(),
    }
}

/// The number of whole groups that make up the first `ranks` ranks, or
/// `None` if a prefix of that length would end inside a tie group.
fn prefix_boundary(groups: &[TieGroup], ranks: usize) -> Option<usize> {
    let mut covered = 0;
    for (index, group) in groups.iter().enumerate() {
        if covered == ranks {
            return Some(index);
        }
        covered += group.keys.len();
    }
    (covered == ranks).then_some(groups.len())
}

/// The groups covering the first `ranks` ranks. Panics if the prefix would
/// end inside a tie group, so no assertion can depend on a tie-break.
fn ranked_prefix(groups: &[TieGroup], ranks: usize) -> &[TieGroup] {
    let whole = prefix_boundary(groups, ranks)
        .unwrap_or_else(|| panic!("a prefix of {ranks} ranks ends inside a tie group"));
    &groups[..whole]
}

/// Asserts the single history of a singleton group against a committed one.
fn assert_singleton(group: &TieGroup, expected: &Ranked, what: &str) {
    let keys: Vec<&str> = group.keys.iter().map(String::as_str).collect();
    assert_eq!(keys, [expected.history], "{what}: history");
    assert_close(group.highest, expected.score, what);
}

fn births_in(record: &ScanRecord, number: usize) -> Vec<String> {
    record
        .unassigned
        .iter()
        .filter(|&&(_, label)| label == DetectionLabel::NewTrack)
        .map(|&(detection, _)| format!("N{number}z{detection}"))
        .collect()
}

fn sorted(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    names
}

fn assert_one_event_per_existing_track(hypothesis: &Hypothesis, fixture: &Fixture) {
    let mut existing: Vec<String> = fixture.priors.iter().map(|p| p.name.to_string()).collect();
    for (index, record) in hypothesis.scans.iter().enumerate() {
        let named = record
            .track_events
            .iter()
            .map(|(name, _)| name.clone())
            .collect();
        assert_eq!(
            sorted(named),
            sorted(existing.clone()),
            "{}: scan {} of {}",
            fixture.name,
            index + 1,
            hypothesis.history_key()
        );
        existing.extend(births_in(record, index + 1));
    }
}

fn detection_use_counts(record: &ScanRecord) -> Vec<usize> {
    let mut counts = vec![0; record.detections];
    let by_tracks = record
        .track_events
        .iter()
        .filter_map(|(_, event)| match event {
            TrackEvent::Detected(detection) => Some(*detection),
            TrackEvent::Missed => None,
        });
    let by_labels = record.unassigned.iter().map(|&(detection, _)| detection);
    for detection in by_tracks.chain(by_labels) {
        counts[detection] += 1;
    }
    counts
}

/// Largest per-scan or cumulative residual between the two enumerations,
/// after asserting that they produce the same set of histories.
fn order_residual(oracle: &[Leaf], labelled: &[Leaf], what: &str) -> f64 {
    let by_key: BTreeMap<&str, &Leaf> = labelled.iter().map(|l| (l.key.as_str(), l)).collect();
    let oracle_keys: BTreeSet<&str> = oracle.iter().map(|l| l.key.as_str()).collect();
    assert_eq!(
        by_key.len(),
        labelled.len(),
        "{what}: duplicate label-product keys"
    );
    assert_eq!(
        oracle_keys.len(),
        oracle.len(),
        "{what}: duplicate oracle keys"
    );
    assert!(
        by_key.keys().copied().eq(oracle_keys.iter().copied()),
        "{what}: the two enumerations produce different history sets"
    );
    oracle
        .iter()
        .map(|leaf| leaf_residual(leaf, by_key[leaf.key.as_str()]))
        .fold(0.0, f64::max)
}

fn leaf_residual(a: &Leaf, b: &Leaf) -> f64 {
    assert_eq!(a.scan_scores.len(), b.scan_scores.len(), "{}", a.key);
    // `f64::max` drops a NaN operand, so reject non-finite scores first.
    let all_scores = a.scan_scores.iter().chain(&b.scan_scores);
    for score in all_scores.chain([&a.score, &b.score]) {
        assert!(score.is_finite(), "{}: non-finite score {score}", a.key);
    }
    a.scan_scores
        .iter()
        .zip(&b.scan_scores)
        .map(|(x, y)| (x - y).abs())
        .fold((a.score - b.score).abs(), f64::max)
}

// ---------------------------------------------------------------------------
// Independence
// ---------------------------------------------------------------------------

#[test]
fn oracle_source_names_no_thresh_crate() {
    for (file, source) in SUPPORT_SOURCES {
        assert!(!source.is_empty(), "{file}");
        assert!(
            !source.contains("thresh_"),
            "{file}: the reference must not name a workspace crate"
        );
    }
}

/// Whether the `use` path stays inside `std` or the support module.
fn import_is_independent(path: &str) -> bool {
    path.starts_with("std::") || (path.starts_with("super::") && !path.contains("super::super"))
}

#[test]
fn oracle_source_imports_only_std() {
    for (file, source) in SUPPORT_SOURCES {
        let imports: Vec<&str> = source
            .lines()
            .map(|line| line.trim().trim_start_matches("pub "))
            .filter_map(|line| line.strip_prefix("use "))
            .collect();
        assert!(!imports.is_empty() || file == "mod.rs", "{file}");
        for import in imports {
            assert!(
                import_is_independent(import),
                "{file}: import from outside std and the support module: {import}"
            );
        }
        for needle in OUTSIDE_CODE {
            assert!(!source.contains(needle), "{file}: contains {needle:?}");
        }
    }
}

/// Text that would bring in other code without a `use` line: an inline path to
/// a crate that this package depends on, or a file from another directory.
const OUTSIDE_CODE: [&str; 7] = [
    "crate::",
    "extern crate",
    "nalgebra",
    "rand::",
    "criterion::",
    "path = ",
    "include!",
];

/// The source checks cover the whole support module only while the list names
/// every file in its directory. Reading the directory, instead of the `mod`
/// lines, also finds private and nested modules.
#[test]
fn oracle_source_checks_cover_every_support_file() {
    let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/support");
    let present: BTreeSet<String> = std::fs::read_dir(directory)
        .expect("the support directory is readable")
        .map(|entry| entry.expect("readable entry").file_name())
        .map(|name| name.to_string_lossy().into_owned())
        // Editors and file managers leave hidden files. They cannot be modules,
        // because the checks reject the attribute that would name them.
        .filter(|name| !name.starts_with('.'))
        .collect();
    let checked: BTreeSet<String> = SUPPORT_SOURCES
        .iter()
        .map(|(file, _)| file.to_string())
        .collect();
    assert_eq!(checked, present);
}

// ---------------------------------------------------------------------------
// Counts and agreement between the two enumeration orders
// ---------------------------------------------------------------------------

#[test]
fn leaf_counts_match_committed_values_within_hypothesis_bound() {
    for reference in references() {
        let name = reference.fixture.name;
        assert!(reference.leaves <= HYPOTHESIS_BOUND, "{name}");
        for (order, leaves) in both_rankings(&reference.fixture) {
            assert_eq!(leaves.len(), reference.leaves, "{name}: {order}");
        }
    }
}

#[test]
fn enumeration_orders_agree_on_histories_and_scores() {
    let mut worst: f64 = 0.0;
    for fixture in &scalar_fixtures() {
        let oracle = oracle_leaves(fixture);
        let labelled = enumerate_by_detection_labels(fixture);
        let residual = order_residual(&oracle, &labelled, fixture.name);
        assert!(
            residual <= ORDER_TOLERANCE,
            "{}: enumeration orders differ by {residual:e}",
            fixture.name
        );
        worst = worst.max(residual);
    }
    println!("maximum residual between enumeration orders: {worst:e}");
}

// ---------------------------------------------------------------------------
// Structural assertions on the reference
// ---------------------------------------------------------------------------

#[test]
fn no_detection_is_reused_within_a_scan() {
    for fixture in scalar_fixtures() {
        for hypothesis in mht_oracle::enumerate(&fixture) {
            for record in &hypothesis.scans {
                let counts = detection_use_counts(record);
                assert!(
                    counts.iter().all(|&count| count == 1),
                    "{}: {} uses detections {counts:?} times",
                    fixture.name,
                    hypothesis.history_key()
                );
            }
        }
    }
}

#[test]
fn every_existing_track_has_one_event_per_scan() {
    for fixture in &scalar_fixtures() {
        for hypothesis in mht_oracle::enumerate(fixture) {
            assert_eq!(hypothesis.scans.len(), fixture.scans.len());
            assert_one_event_per_existing_track(&hypothesis, fixture);
        }
    }
}

#[test]
fn cumulative_scores_equal_sum_of_scan_scores() {
    for fixture in &scalar_fixtures() {
        for hypothesis in mht_oracle::enumerate(fixture) {
            assert_eq!(hypothesis.scan_scores.len(), fixture.scans.len());
            let sum: f64 = hypothesis.scan_scores.iter().sum();
            assert_close(hypothesis.score, sum, fixture.name);
        }
    }
}

// ---------------------------------------------------------------------------
// Committed values
// ---------------------------------------------------------------------------

#[test]
fn best_histories_and_scores_match_committed_values() {
    for reference in references() {
        for (order, leaves) in both_rankings(&reference.fixture) {
            let what = format!("{} best ({order})", reference.fixture.name);
            let groups = tie_groups(&leaves);
            let prefix = ranked_prefix(&groups, 1);
            assert_singleton(&prefix[0], &reference.best, &what);
        }
    }
}

#[test]
fn runner_up_histories_scores_and_gaps_match_committed_values() {
    for reference in references() {
        for (order, leaves) in both_rankings(&reference.fixture) {
            let what = format!("{} runner-up ({order})", reference.fixture.name);
            let groups = tie_groups(&leaves);
            let prefix = ranked_prefix(&groups, 2);
            assert_singleton(&prefix[1], &reference.runner_up, &what);
            assert_close(prefix[0].highest - prefix[1].highest, reference.gap, &what);
            let rank_three = groups[2].highest;
            assert!(prefix[1].lowest - rank_three >= RUNNER_UP_MARGIN, "{what}");
        }
    }
}

#[test]
fn c1_per_scan_scores_match_hand_anchors() {
    let references = references();
    let c1 = &references[0];
    for (order, leaves) in both_rankings(&c1.fixture) {
        let what = format!("C1 ({order})");
        // Ranks 1 and 2 are whole tie groups, so reading them is order-free.
        ranked_prefix(&tie_groups(&leaves), 2);
        let best = &leaves[0];
        let runner_up = &leaves[1];
        assert_eq!(best.key, c1.best.history, "{what}");
        assert_eq!(runner_up.key, c1.runner_up.history, "{what}");
        assert_close(best.scan_scores[0], C1_SCAN1_A_TAKES, &what);
        assert_close(best.scan_scores[1], C1_SCAN2_BEST, &what);
        assert_close(best.scan_scores[2], C1_SCAN3_BEST, &what);
        assert_close(best.score, C1_TOTAL_BEST, &what);
        assert_close(runner_up.scan_scores[0], C1_SCAN1_B_TAKES, &what);
    }
}

/// `ln(P_D N(d; 0, S) / λ_FA) + ln(1 − P_D)` for one assignment and one miss.
fn closed_form_scan(residual: f64, innovation_variance: f64) -> f64 {
    (0.9_f64 / 0.05).ln()
        - residual * residual / (2.0 * innovation_variance)
        - 0.5 * (2.0 * PI * innovation_variance).ln()
        + 0.1_f64.ln()
}

#[test]
fn c1_hand_anchors_follow_from_closed_form() {
    // Scan 1: either prior predicts to P⁻ = 1.5, so S = 2. A sees residual
    // 2.1, B sees −1.9.
    assert_close(
        closed_form_scan(2.1, 2.0),
        C1_SCAN1_A_TAKES,
        "scan 1, A takes",
    );
    assert_close(
        closed_form_scan(-1.9, 2.0),
        C1_SCAN1_B_TAKES,
        "scan 1, B takes",
    );
    // Scan 2 after A took 2.1: K = 0.75, m = 1.575, P = 0.375, so P⁻ = 0.875,
    // S = 1.375 and the residual to 3.0 is 1.425. B is missed.
    assert_close(closed_form_scan(1.425, 1.375), C1_SCAN2_BEST, "scan 2");
    // Scan 3: B missed twice, so P⁻ = 1 + 3 × 0.5 = 2.5, S = 3 and the
    // residual to 5.0 is 1. A is missed.
    assert_close(closed_form_scan(1.0, 3.0), C1_SCAN3_BEST, "scan 3");
    assert_close(
        C1_SCAN1_A_TAKES + C1_SCAN2_BEST + C1_SCAN3_BEST,
        C1_TOTAL_BEST,
        "total",
    );
}

#[test]
fn c4_best_history_carries_a_birth_across_a_miss() {
    let fixture = c4_birth_across_a_miss();
    assert_eq!(fixture.scans[0][1], 5.0);
    assert_eq!(fixture.scans[2][1], 5.2);
    let best = mht_oracle::enumerate(&fixture)
        .into_iter()
        .max_by(|a, b| a.score.total_cmp(&b.score))
        .expect("C4 has hypotheses");
    let born = (1, DetectionLabel::NewTrack);
    assert!(
        best.scans[0].unassigned.contains(&born),
        "born from 5.0 at scan 1"
    );
    let newborn = |record: &ScanRecord| {
        record
            .track_events
            .iter()
            .find(|(name, _)| name == "N1z1")
            .map(|&(_, event)| event)
    };
    assert_eq!(
        newborn(&best.scans[1]),
        Some(TrackEvent::Missed),
        "missed at scan 2"
    );
    assert_eq!(
        newborn(&best.scans[2]),
        Some(TrackEvent::Detected(1)),
        "5.2 at scan 3"
    );
}

// ---------------------------------------------------------------------------
// Ranking as ordered tie groups
// ---------------------------------------------------------------------------

#[test]
fn ranking_tie_groups_agree_between_enumeration_orders() {
    for reference in references() {
        let [(_, oracle), (_, labelled)] = both_rankings(&reference.fixture);
        let (oracle, labelled) = (tie_groups(&oracle), tie_groups(&labelled));
        let name = reference.fixture.name;
        assert_eq!(oracle.len(), labelled.len(), "{name}: group count");
        for (rank, (a, b)) in oracle.iter().zip(&labelled).enumerate() {
            assert_eq!(a.keys, b.keys, "{name}: group {}", rank + 1);
            assert!((a.highest - b.highest).abs() <= ORDER_TOLERANCE, "{name}");
            assert!((a.lowest - b.lowest).abs() <= ORDER_TOLERANCE, "{name}");
        }
    }
}

#[test]
fn tie_group_structure_matches_committed_values() {
    for reference in references() {
        for (order, leaves) in both_rankings(&reference.fixture) {
            let groups = tie_groups(&leaves);
            assert_eq!(
                tie_structure(&groups),
                reference.ties,
                "{} ({order})",
                reference.fixture.name
            );
        }
    }
}

#[test]
fn c2_ranks_ten_and_eleven_form_the_only_tie_group() {
    for (order, leaves) in both_rankings(&c2_two_target_confirmation()) {
        let groups = tie_groups(&leaves);
        let through_tie = ranked_prefix(&groups, C2_TIE_RANK + 1);
        assert_eq!(through_tie.len(), C2_TIE_RANK, "{order}");
        let tie = &through_tie[C2_TIE_RANK - 1];
        assert_eq!(tie.keys.len(), 2, "{order}");
        assert_close(tie.highest, C2_TIE_SCORE, order);
        assert_close(tie.lowest, C2_TIE_SCORE, order);
        let mut others = groups
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != C2_TIE_RANK - 1);
        assert!(others.all(|(_, group)| group.keys.len() == 1), "{order}");
    }
}

#[test]
fn asserted_prefixes_end_on_tie_group_boundaries() {
    for reference in references() {
        let groups = tie_groups(&ranked(oracle_leaves(&reference.fixture)));
        let name = reference.fixture.name;
        // The best and runner-up prefixes each end on a group boundary.
        assert_eq!(prefix_boundary(&groups, 1), Some(1), "{name}");
        assert_eq!(prefix_boundary(&groups, 2), Some(2), "{name}");
        assert_eq!(
            prefix_boundary(&groups, reference.leaves),
            Some(groups.len())
        );
    }
    // A prefix ending between C2 ranks 10 and 11 would split the tie.
    let groups = tie_groups(&ranked(oracle_leaves(&c2_two_target_confirmation())));
    assert_eq!(
        prefix_boundary(&groups, C2_TIE_RANK - 1),
        Some(C2_TIE_RANK - 1)
    );
    assert_eq!(prefix_boundary(&groups, C2_TIE_RANK), None);
    assert_eq!(prefix_boundary(&groups, C2_TIE_RANK + 1), Some(C2_TIE_RANK));
}

#[test]
fn tie_groups_are_separated_far_above_tie_tolerance() {
    let mut smallest = f64::INFINITY;
    for reference in references() {
        let groups = tie_groups(&ranked(oracle_leaves(&reference.fixture)));
        for pair in groups.windows(2) {
            smallest = smallest.min(pair[0].lowest - pair[1].highest);
        }
        for group in &groups {
            assert!(group.highest - group.lowest <= TIE_TOLERANCE);
        }
    }
    // design.md records 0.0046 (C4) as the smallest separation.
    assert!(smallest > 1e-3, "smallest group separation {smallest:e}");
}

#[test]
fn map_without_pruning_matches_committed_best_history() {
    for reference in references() {
        let fixture = &reference.fixture;
        let enumerations = [
            oracle_leaves(fixture),
            enumerate_by_detection_labels(fixture),
        ];
        for leaves in enumerations {
            let map = leaves
                .iter()
                .max_by(|a, b| a.score.total_cmp(&b.score))
                .expect("every fixture has hypotheses");
            let at_map = leaves
                .iter()
                .filter(|leaf| map.score - leaf.score <= TIE_TOLERANCE)
                .count();
            assert_eq!(at_map, 1, "{}: the MAP is unique", fixture.name);
            assert_eq!(map.key, reference.best.history, "{}", fixture.name);
            assert_close(map.score, reference.best.score, fixture.name);
        }
    }
}

// ---------------------------------------------------------------------------
// The N-scan commit rule
// ---------------------------------------------------------------------------

/// Expected results of the N-scan rule for one fixture and one depth.
struct NScanCase {
    fixture: Fixture,
    depth: usize,
    /// Hypotheses kept after each scan.
    kept: &'static [usize],
    /// Every decision committed by the last scan, oldest first. Decisions are
    /// never revisited, so after scan `t` the first `t − N` are committed.
    committed: &'static [&'static str],
    best_score: f64,
    /// Rank of the final best history among all unpruned histories.
    rank: usize,
}

const A_TAKES: &str = "A z0, B miss";
const B_TAKES: &str = "A miss, B z0";

/// C1–C5 from design.md Decision 10 of `rebuild-native-mht-hypothesis-history`.
fn short_n_scan_cases() -> Vec<NScanCase> {
    vec![
        NScanCase {
            fixture: c1_deferred_resolution(),
            depth: 1,
            kept: &[3, 3, 3],
            committed: &[B_TAKES, B_TAKES],
            best_score: -4.36634826630236,
            rank: 2,
        },
        NScanCase {
            fixture: c1_deferred_resolution(),
            depth: 2,
            kept: &[3, 9, 9],
            committed: &[A_TAKES],
            best_score: -4.056137962656715,
            rank: 1,
        },
        NScanCase {
            fixture: c2_two_target_confirmation(),
            depth: 1,
            kept: &[3, 3, 5],
            committed: &[B_TAKES, A_TAKES],
            best_score: -1.3983633581276353,
            rank: 2,
        },
        NScanCase {
            fixture: c2_two_target_confirmation(),
            depth: 2,
            kept: &[3, 9, 17],
            committed: &[A_TAKES],
            best_score: -1.1827855182382336,
            rank: 1,
        },
        NScanCase {
            fixture: c3_recent_agreement(),
            depth: 1,
            kept: &[3, 3, 2],
            committed: &[A_TAKES, B_TAKES],
            best_score: -7.83469287881025,
            rank: 4,
        },
        NScanCase {
            fixture: c3_recent_agreement(),
            depth: 2,
            kept: &[3, 7, 4],
            committed: &[B_TAKES],
            best_score: -4.919774326293078,
            rank: 1,
        },
        NScanCase {
            fixture: c4_birth_across_a_miss(),
            depth: 1,
            kept: &[6, 3, 6],
            committed: &["A z0, z1 FA", "A z0"],
            best_score: 11.044462926042648,
            rank: 2,
        },
        NScanCase {
            fixture: c4_birth_across_a_miss(),
            depth: 2,
            kept: &[6, 20, 30],
            committed: &["A z0, z1 new"],
            best_score: 11.96617537989422,
            rank: 1,
        },
        NScanCase {
            fixture: c5_empty_final_scan(),
            depth: 1,
            kept: &[3, 3, 1],
            committed: &[B_TAKES, B_TAKES],
            best_score: -6.741456196614258,
            rank: 1,
        },
        NScanCase {
            fixture: c5_empty_final_scan(),
            depth: 2,
            kept: &[3, 9, 3],
            committed: &[B_TAKES],
            best_score: -6.741456196614258,
            rank: 1,
        },
    ]
}

/// C6. Counts, scores and ranks are from the same decision, and so are the
/// commitments at N = 3. The commitments at N = 1 and N = 2 are this
/// reference's own.
fn c6_n_scan_cases() -> Vec<NScanCase> {
    vec![
        NScanCase {
            fixture: c6_five_scans(),
            depth: 1,
            kept: &[3, 3, 3, 3, 3],
            committed: &[B_TAKES, B_TAKES, B_TAKES, B_TAKES],
            best_score: C6_BEST,
            rank: 1,
        },
        NScanCase {
            fixture: c6_five_scans(),
            depth: 2,
            kept: &[3, 9, 9, 9, 9],
            committed: &[A_TAKES, A_TAKES, B_TAKES],
            best_score: -6.4059991137972965,
            rank: 3,
        },
        NScanCase {
            fixture: c6_five_scans(),
            depth: 3,
            kept: &[3, 9, 27, 27, 27],
            committed: &[A_TAKES, B_TAKES],
            best_score: -6.039152683541779,
            rank: 2,
        },
    ]
}

const C6_BEST: f64 = -5.8862025153065165;

fn all_n_scan_cases() -> Vec<NScanCase> {
    let mut cases = short_n_scan_cases();
    cases.extend(c6_n_scan_cases());
    cases
}

/// The replay over each enumeration of a scalar fixture, labelled.
fn both_replays(fixture: &Fixture, depth: Option<usize>) -> [(&'static str, Vec<Retained>); 2] {
    let scans = fixture.scans.len();
    let recursion = truncated_enumerations(scans, |n| oracle_leaves(&fixture.truncated(n)));
    let labels = truncated_enumerations(scans, |n| {
        enumerate_by_detection_labels(&fixture.truncated(n))
    });
    [
        ("per-track recursion", replay_n_scan(&recursion, depth)),
        ("per-detection label product", replay_n_scan(&labels, depth)),
    ]
}

fn kept_counts(steps: &[Retained]) -> Vec<usize> {
    steps.iter().map(|step| step.kept.len()).collect()
}

fn assert_n_scan_case(case: &NScanCase) {
    let unpruned = oracle_leaves(&case.fixture);
    for (order, steps) in both_replays(&case.fixture, Some(case.depth)) {
        let what = format!("{} at N = {} ({order})", case.fixture.name, case.depth);
        assert_eq!(kept_counts(&steps), case.kept, "{what}: kept");
        for (index, step) in steps.iter().enumerate() {
            let settled = (index + 1).saturating_sub(case.depth);
            assert_eq!(step.committed, case.committed[..settled], "{what}");
        }
        let best = &steps.last().expect("every fixture has scans").best;
        assert_close(best.score, case.best_score, &what);
        let above = unpruned
            .iter()
            .filter(|leaf| leaf.score > best.score + TIE_TOLERANCE)
            .count();
        assert_eq!(above + 1, case.rank, "{what}: rank");
    }
}

#[test]
fn n_scan_rule_matches_committed_results_for_c1_to_c5() {
    for case in short_n_scan_cases() {
        assert_n_scan_case(&case);
    }
}

#[test]
fn n_scan_rule_matches_committed_results_for_c6_at_each_depth() {
    for case in c6_n_scan_cases() {
        assert_n_scan_case(&case);
    }
}

#[test]
fn n_scan_rule_without_a_depth_keeps_every_history() {
    let counts: [&[usize]; 6] = [
        &[3, 9, 27],
        &[3, 9, 51],
        &[3, 7, 13],
        &[6, 20, 185],
        &[3, 9, 9],
        &[3, 9, 27, 81, 243],
    ];
    for (fixture, expected) in scalar_fixtures().iter().zip(counts) {
        // A window as long as the fixture never commits either.
        for depth in [None, Some(fixture.scans.len())] {
            for (order, steps) in both_replays(fixture, depth) {
                assert_eq!(kept_counts(&steps), expected, "{}: {order}", fixture.name);
                assert!(steps.iter().all(|step| step.committed.is_empty()));
            }
        }
    }
}

#[test]
fn c6_has_243_untied_histories() {
    for (order, leaves) in both_rankings(&c6_five_scans()) {
        let groups = tie_groups(&leaves);
        assert_eq!(tie_structure(&groups), untied(243), "{order}");
        assert_close(leaves[0].score, C6_BEST, order);
        let smallest = leaves
            .windows(2)
            .map(|pair| pair[0].score - pair[1].score)
            .fold(f64::INFINITY, f64::min);
        // design.md records 3.1e-4 as the smallest adjacent gap.
        assert!(
            (3.1e-4..3.2e-4).contains(&smallest),
            "{order}: {smallest:e}"
        );
    }
}

#[test]
fn n_scan_rule_keeps_the_same_histories_from_both_enumeration_orders() {
    for case in all_n_scan_cases() {
        let [(_, recursion), (_, labels)] = both_replays(&case.fixture, Some(case.depth));
        for (scan, (a, b)) in recursion.iter().zip(&labels).enumerate() {
            let what = format!(
                "{} at N = {}, scan {}",
                case.fixture.name,
                case.depth,
                scan + 1
            );
            assert!(
                order_residual(&a.kept, &b.kept, &what) <= ORDER_TOLERANCE,
                "{what}"
            );
            assert_eq!(a.best.key, b.best.key, "{what}");
        }
    }
}

/// A commitment decided by a tie would depend on summation order, and no
/// implementation could be required to reproduce it.
#[test]
fn n_scan_rule_commitments_do_not_rest_on_ties() {
    let mut margins = Vec::new();
    for case in all_n_scan_cases() {
        for (_, steps) in both_replays(&case.fixture, Some(case.depth)) {
            let removed = steps.iter().enumerate().filter_map(|(index, step)| {
                step.margin
                    .map(|margin| (margin, case.fixture.name, index + 1))
            });
            margins.extend(removed);
        }
    }
    let (smallest, fixture, scan) = margins
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .expect("commitments remove hypotheses");
    // design.md records 0.143 (C3, scan 2) as the smallest margin.
    assert_eq!((fixture, scan), ("C3 recent agreement", 2));
    assert!((0.143..0.144).contains(&smallest), "{smallest}");
}

#[test]
fn n_scan_rule_applied_only_after_the_last_scan_gives_another_result() {
    let fixture = c4_birth_across_a_miss();
    let every_scan = both_replays(&fixture, Some(1));
    for (order, steps) in &every_scan {
        assert_eq!(steps[2].kept.len(), 6, "{order}");
    }
    let leaves = oracle_leaves(&fixture);
    let best = ranked(leaves.clone()).remove(0);
    let once = leaves
        .iter()
        .filter(|leaf| leaf.first_decisions(2) == best.first_decisions(2))
        .count();
    assert_eq!(once, 9);
}

// ---------------------------------------------------------------------------
// C7–C9: groups of tracks and detections that stay apart, meet or join
// ---------------------------------------------------------------------------

/// Expected results of the N-scan rule for a clustering fixture.
struct ClusterCase {
    /// `None` is without N-scan pruning.
    depth: Option<usize>,
    /// Hypotheses kept after each scan.
    kept: &'static [usize],
    best_score: f64,
}

const fn cluster_case(
    depth: Option<usize>,
    kept: &'static [usize],
    best_score: f64,
) -> ClusterCase {
    ClusterCase {
        depth,
        kept,
        best_score,
    }
}

/// C7–C9 from design.md Decision 8 of `cluster-native-mht-hypotheses`.
fn cluster_cases() -> [(Fixture, [ClusterCase; 3]); 3] {
    [
        (
            c7_two_separate_groups(),
            [
                cluster_case(None, &[9, 63, 663], C7_BEST),
                cluster_case(Some(1), &[9, 9, 10], -9.233056236937884),
                cluster_case(Some(2), &[9, 63, 68], C7_BEST),
            ],
        ),
        (
            c8_meeting_groups(),
            [
                cluster_case(None, &[4, 8, 32, 128], C8_BEST),
                cluster_case(Some(1), &[4, 1, 4, 4], C8_BEST),
                cluster_case(Some(2), &[4, 8, 4, 16], C8_BEST),
            ],
        ),
        (
            c9_joining_birth(),
            [
                cluster_case(None, &[3, 20, 84, 940, 14_447], C9_BEST),
                cluster_case(Some(1), &[3, 6, 3, 6, 9], 16.34296862824796),
                cluster_case(Some(2), &[3, 20, 23, 42, 115], C9_BEST),
            ],
        ),
    ]
}

const C7_BEST: f64 = -6.10255984453131;
const C8_BEST: f64 = 5.523444978599803;
const C9_BEST: f64 = 17.47698432362521;

/// Both enumerations of the first scan, the first two, and so on.
fn both_truncated_enumerations(fixture: &Fixture) -> [(&'static str, Vec<Vec<Leaf>>); 2] {
    let scans = fixture.scans.len();
    [
        (
            "per-track recursion",
            truncated_enumerations(scans, |n| oracle_leaves(&fixture.truncated(n))),
        ),
        (
            "per-detection label product",
            truncated_enumerations(scans, |n| {
                enumerate_by_detection_labels(&fixture.truncated(n))
            }),
        ),
    ]
}

/// How far the best history of a scan leads the next one. A native tree could
/// not be required to reproduce a best history that is tied.
fn best_lead(step: &Retained) -> f64 {
    let rivals = step.kept.iter().filter(|leaf| leaf.key != step.best.key);
    let leads = rivals.map(|leaf| step.best.score - leaf.score);
    leads.fold(f64::INFINITY, f64::min)
}

/// The counts and scores of the `mht-tracking` scenarios "Conformance with the
/// exhaustive reference", "Two distant groups have separate lists", "A rival
/// hypothesis links two clusters" and "Clusters of different age merge".
#[test]
fn clustering_fixtures_match_committed_values_at_each_depth() {
    let mut smallest_lead = f64::INFINITY;
    for (fixture, cases) in cluster_cases() {
        for (order, enumerations) in both_truncated_enumerations(&fixture) {
            for case in &cases {
                let what = format!("{} at N = {:?} ({order})", fixture.name, case.depth);
                let steps = replay_n_scan(&enumerations, case.depth);
                assert_eq!(kept_counts(&steps), case.kept, "{what}: kept");
                let best = &steps.last().expect("every fixture has scans").best;
                assert_close(best.score, case.best_score, &what);
                smallest_lead = steps.iter().map(best_lead).fold(smallest_lead, f64::min);
            }
        }
    }
    // design.md records 0.044 (C7 at N = 1) as the smallest lead.
    assert!((0.044..0.045).contains(&smallest_lead), "{smallest_lead}");
}

#[test]
fn clustering_fixtures_agree_between_enumeration_orders() {
    for (fixture, _) in cluster_cases() {
        let labelled = enumerate_by_detection_labels(&fixture);
        let residual = order_residual(&oracle_leaves(&fixture), &labelled, fixture.name);
        assert!(
            residual <= ORDER_TOLERANCE,
            "{}: {residual:e}",
            fixture.name
        );
    }
}

/// The two groups of C7 are C2 and C3, which never interact, so every history
/// of one goes with every history of the other.
#[test]
fn c7_is_the_product_of_c2_and_c3() {
    let leaves = |fixture: &Fixture| ranked(oracle_leaves(fixture));
    let (near, far) = (
        leaves(&c2_two_target_confirmation()),
        leaves(&c3_recent_agreement()),
    );
    let both = leaves(&c7_two_separate_groups());
    assert_eq!(both.len(), near.len() * far.len());
    let mut sums: Vec<f64> = near
        .iter()
        .flat_map(|near| far.iter().map(move |far| near.score + far.score))
        .collect();
    sums.sort_by(|a, b| b.total_cmp(a));
    for (rank, (leaf, sum)) in both.iter().zip(sums).enumerate() {
        assert_close(leaf.score, sum, &format!("C7 rank {}", rank + 1));
    }
}

fn hand_leaf(key: &str, score: f64) -> Leaf {
    Leaf {
        key: key.to_string(),
        scan_scores: vec![score],
        score,
    }
}

/// Three scans at N = 1, by hand. Scan 2 commits `b`, so scan 3 cannot
/// return to `a`, although `a / p / x` has the highest score of all.
#[test]
fn n_scan_rule_replay_follows_a_hand_worked_case() {
    let truncated = vec![
        vec![hand_leaf("a", 5.0), hand_leaf("b", 1.0)],
        vec![
            hand_leaf("a / p", 2.0),
            hand_leaf("b / p", 3.0),
            hand_leaf("b / q", -9.0),
        ],
        vec![
            hand_leaf("a / p / x", 9.0),
            hand_leaf("b / p / x", 1.0),
            hand_leaf("b / q / x", 4.0),
            hand_leaf("b / q / y", -20.0),
        ],
    ];
    let steps = replay_n_scan(&truncated, Some(1));
    let kept: Vec<Vec<&str>> = steps
        .iter()
        .map(|step| step.kept.iter().map(|leaf| leaf.key.as_str()).collect())
        .collect();
    // The low score of `b / q` does not remove it: it agrees with the commitment.
    assert_eq!(kept[0], ["a", "b"]);
    assert_eq!(kept[1], ["b / p", "b / q"]);
    assert_eq!(kept[2], ["b / q / x", "b / q / y"]);
    assert_eq!(steps[1].committed, ["b"]);
    assert_eq!(steps[2].committed, ["b", "q"]);
    assert_eq!(steps[2].best.key, "b / q / x");
    let margins: Vec<Option<f64>> = steps.iter().map(|step| step.margin).collect();
    assert_eq!(margins, [None, Some(1.0), Some(3.0)]);
}

// ---------------------------------------------------------------------------
// Crossing fixture: vector states
// ---------------------------------------------------------------------------

type Matrix = [[f64; 2]; 2];

/// One axis of a track in the second enumeration, as a plain mean vector and
/// covariance matrix over `(position, velocity)`.
#[derive(Clone, Copy, Debug)]
struct MatrixAxis {
    mean: [f64; 2],
    covariance: Matrix,
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    let entry = |i: usize, j: usize| a[i][0] * b[0][j] + a[i][1] * b[1][j];
    [[entry(0, 0), entry(0, 1)], [entry(1, 0), entry(1, 1)]]
}

fn apply(a: &Matrix, x: &[f64; 2]) -> [f64; 2] {
    a.map(|row| row[0] * x[0] + row[1] * x[1])
}

fn inverse(a: &Matrix) -> Matrix {
    let determinant = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    [
        [a[1][1] / determinant, -a[0][1] / determinant],
        [-a[1][0] / determinant, a[0][0] / determinant],
    ]
}

/// `F m` and `F P Fᵀ + q [[1/3, 1/2], [1/2, 1]]`.
fn matrix_predict(axis: &MatrixAxis, q: f64) -> MatrixAxis {
    const F: Matrix = [[1.0, 1.0], [0.0, 1.0]];
    const F_TRANSPOSED: Matrix = [[1.0, 0.0], [1.0, 1.0]];
    let mut covariance = multiply(&multiply(&F, &axis.covariance), &F_TRANSPOSED);
    covariance[0][0] += q / 3.0;
    covariance[0][1] += q / 2.0;
    covariance[1][0] += q / 2.0;
    covariance[1][1] += q;
    MatrixAxis {
        mean: apply(&F, &axis.mean),
        covariance,
    }
}

/// The update in information form: the measurement adds `1/r` to the
/// position entry of `P⁻¹` and `z/r` to the information vector.
fn matrix_update(axis: &MatrixAxis, z: f64, r: f64) -> MatrixAxis {
    let mut information = inverse(&axis.covariance);
    let mut vector = apply(&information, &axis.mean);
    information[0][0] += 1.0 / r;
    vector[0] += z / r;
    let covariance = inverse(&information);
    MatrixAxis {
        mean: apply(&covariance, &vector),
        covariance,
    }
}

/// A partial history of the planar label-product enumeration.
#[derive(Clone, Debug)]
struct PlanarBranch {
    tracks: Vec<[MatrixAxis; 2]>,
    scans: Vec<ScanLabels>,
    scan_scores: Vec<f64>,
}

fn planar_root(fixture: &PlanarFixture) -> PlanarBranch {
    let covariance = [
        [fixture.prior_position_variance, 0.0],
        [0.0, fixture.prior_velocity_variance],
    ];
    let tracks = fixture.priors.iter().map(|prior| {
        [0, 1].map(|axis| MatrixAxis {
            mean: [prior.position[axis], prior.velocity[axis]],
            covariance,
        })
    });
    PlanarBranch {
        tracks: tracks.collect(),
        scans: Vec::new(),
        scan_scores: Vec::new(),
    }
}

/// Every history of a planar fixture, from the per-detection label product.
fn enumerate_planar_by_detection_labels(fixture: &PlanarFixture) -> Vec<Leaf> {
    let mut branches = vec![planar_root(fixture)];
    for detections in &fixture.scans {
        branches = branches
            .iter()
            .flat_map(|branch| advance_planar_branch(branch, detections, fixture))
            .collect();
    }
    let finish = |branch: &PlanarBranch| Leaf {
        key: key_history(&branch.scans),
        scan_scores: branch.scan_scores.clone(),
        // Summed last scan first, as in `finish_branch`.
        score: branch.scan_scores.iter().rev().sum(),
    };
    branches.iter().map(finish).collect()
}

fn advance_planar_branch(
    branch: &PlanarBranch,
    detections: &[[f64; 2]],
    fixture: &PlanarFixture,
) -> Vec<PlanarBranch> {
    let predicted: Vec<[MatrixAxis; 2]> = branch
        .tracks
        .iter()
        .map(|axes| axes.map(|axis| matrix_predict(&axis, fixture.process_intensity)))
        .collect();
    label_product(predicted.len(), detections.len(), false)
        .into_iter()
        .filter(|labels| tracks_are_exclusive(labels))
        .map(|labels| planar_child(branch, &predicted, labels, detections, fixture))
        .collect()
}

fn planar_child(
    parent: &PlanarBranch,
    predicted: &[[MatrixAxis; 2]],
    labels: Vec<Label>,
    detections: &[[f64; 2]],
    fixture: &PlanarFixture,
) -> PlanarBranch {
    let r = fixture.measurement_variance;
    let gain = fixture.detection_probability.ln() - fixture.false_alarm_density.ln();
    let mut child = parent.clone();
    child.tracks = predicted.to_vec();
    let mut score = 0.0;
    let mut missed = predicted.len();
    for (label, z) in labels.iter().zip(detections) {
        let Label::Track(track) = *label else {
            continue;
        };
        missed -= 1;
        score += gain;
        for (axis, &component) in child.tracks[track].iter_mut().zip(z) {
            score += log_gaussian(component - axis.mean[0], axis.covariance[0][0] + r);
            *axis = matrix_update(axis, component, r);
        }
    }
    score += missed as f64 * (1.0 - fixture.detection_probability).ln();
    child.scan_scores.push(score);
    child.scans.push(ScanLabels {
        names: fixture.priors.iter().map(|p| p.name.to_string()).collect(),
        labels,
    });
    child
}

const CROSSING_LEAVES: usize = 15_379;
const CROSSING_BEST: f64 = 21.266217728563273;
const CROSSING_GAP: f64 = 0.45454594295229356;

/// Both enumerations of the first scans of the crossing fixture, labelled.
fn both_crossing_enumerations() -> [(&'static str, Vec<Vec<Leaf>>); 2] {
    let fixture = crossing();
    let scans = fixture.scans.len();
    [
        (
            "per-track recursion",
            truncated_enumerations(scans, |n| mht_crossing::enumerate(&fixture.truncated(n))),
        ),
        (
            "per-detection label product",
            truncated_enumerations(scans, |n| {
                enumerate_planar_by_detection_labels(&fixture.truncated(n))
            }),
        ),
    ]
}

#[test]
fn crossing_enumeration_orders_agree_on_histories_and_scores() {
    let [(_, recursion), (_, labels)] = both_crossing_enumerations();
    let mut worst: f64 = 0.0;
    for (scan, (a, b)) in recursion.iter().zip(&labels).enumerate() {
        worst = worst.max(order_residual(
            a,
            b,
            &format!("crossing, scan {}", scan + 1),
        ));
    }
    assert!(worst <= ORDER_TOLERANCE, "orders differ by {worst:e}");
    println!("maximum residual between crossing enumeration orders: {worst:e}");
}

#[test]
fn crossing_counts_best_score_and_gap_match_committed_values() {
    for (order, truncated) in both_crossing_enumerations() {
        let counts: Vec<usize> = truncated.iter().map(Vec::len).collect();
        assert_eq!(counts, [13, 169, 1183, CROSSING_LEAVES], "{order}");
        let leaves = ranked(truncated.into_iter().next_back().unwrap_or_default());
        assert_close(leaves[0].score, CROSSING_BEST, order);
        assert_close(leaves[0].score - leaves[1].score, CROSSING_GAP, order);
    }
    const { assert!(CROSSING_LEAVES <= HYPOTHESIS_BOUND) };
}

#[test]
fn crossing_n_scan_rule_keeps_committed_counts_and_the_unpruned_best_history() {
    let cases: [(Option<usize>, [usize; 4]); 4] = [
        (None, [13, 169, 1183, 15_379]),
        (Some(3), [13, 169, 1183, 1183]),
        (Some(2), [13, 169, 91, 91]),
        (Some(1), [13, 13, 7, 13]),
    ];
    for (order, truncated) in both_crossing_enumerations() {
        let unpruned = best_key(&truncated[3]);
        for (depth, counts) in cases {
            let steps = replay_n_scan(&truncated, depth);
            assert_eq!(kept_counts(&steps), counts, "{order} at N = {depth:?}");
            let last = &steps[3];
            assert_eq!(last.best.key, unpruned, "{order} at N = {depth:?}");
            assert_close(last.best.score, CROSSING_BEST, order);
            // As for the scalar fixtures, no commitment may rest on a tie.
            for step in &steps {
                assert!(step.margin.is_none_or(|margin| margin > 1e-3), "{order}");
            }
        }
    }
}

fn best_key(leaves: &[Leaf]) -> String {
    ranked(leaves.to_vec()).remove(0).key
}

/// The first scan by hand. Each axis predicts to `P⁻_pp = 1 + 1/4 + 1/60`,
/// so `S = 91/60`. A predicts to (1, 1) and B to (1, 3), and they take
/// (1.2, 0.9) and (0.9, 3.1).
#[test]
fn crossing_first_scan_score_matches_closed_form() {
    let s = 91.0 / 60.0;
    let squared_residuals = 0.2_f64.powi(2) + 3.0 * 0.1_f64.powi(2);
    let expected =
        2.0 * (0.9_f64 / 0.01).ln() - squared_residuals / (2.0 * s) - 2.0 * (2.0 * PI * s).ln();
    for (order, truncated) in both_crossing_enumerations() {
        let direct = truncated[0]
            .iter()
            .find(|leaf| leaf.key == "A z0, B z1, z2 FA")
            .expect("both tracks can be detected");
        assert_close(direct.score, expected, order);
    }
}

#[test]
fn crossing_axis_filters_match_a_hand_worked_cycle() {
    let prior = AxisState {
        position: 0.0,
        velocity: 1.0,
        position_variance: 1.0,
        covariance: 0.0,
        velocity_variance: 0.25,
    };
    // With q = 3/4: P⁻ = [[1.5, 0.625], [0.625, 1]]. With r = 1: S = 2.5 and
    // K = (0.6, 0.25), so z = 2 moves the mean from (1, 1) to (1.6, 1.25).
    let expected = AxisState {
        position: 1.6,
        velocity: 1.25,
        position_variance: 0.6,
        covariance: 0.25,
        velocity_variance: 0.84375,
    };
    let gain_form = prior.predict(0.75).update(2.0, 1.0);
    let matrix = MatrixAxis {
        mean: [0.0, 1.0],
        covariance: [[1.0, 0.0], [0.0, 0.25]],
    };
    let information_form = matrix_update(&matrix_predict(&matrix, 0.75), 2.0, 1.0);
    let pairs = [
        (
            gain_form.position,
            information_form.mean[0],
            expected.position,
        ),
        (
            gain_form.velocity,
            information_form.mean[1],
            expected.velocity,
        ),
        (
            gain_form.position_variance,
            information_form.covariance[0][0],
            expected.position_variance,
        ),
        (
            gain_form.covariance,
            information_form.covariance[0][1],
            expected.covariance,
        ),
        (
            gain_form.velocity_variance,
            information_form.covariance[1][1],
            expected.velocity_variance,
        ),
    ];
    for (gain, information, value) in pairs {
        assert!((gain - value).abs() <= 1e-14, "{gain} against {value}");
        assert!(
            (information - value).abs() <= 1e-14,
            "{information} against {value}"
        );
    }
}

// ---------------------------------------------------------------------------
// Phase tests for the label-product enumeration
// ---------------------------------------------------------------------------

fn unit_scan<'a>(
    detections: &'a [f64],
    means: &'a [f64],
    variances: &'a [f64],
    fixture: &'a Fixture,
) -> ScanContext<'a> {
    ScanContext {
        number: 1,
        detections,
        means,
        variances,
        fixture,
    }
}

#[test]
fn label_product_enumerates_every_label_vector() {
    use Label::{Birth, FalseAlarm, Track};
    let product = label_product(2, 2, false);
    assert_eq!(product.len(), 9);
    assert_eq!(product[0], [Track(0), Track(0)]);
    assert_eq!(product[8], [FalseAlarm, FalseAlarm]);
    let distinct: BTreeSet<String> = product.iter().map(|v| format!("{v:?}")).collect();
    assert_eq!(distinct.len(), 9);
    assert_eq!(label_product(2, 2, true).len(), 16);
    assert!(label_product(1, 1, true).contains(&vec![Birth]));
    assert_eq!(label_product(3, 0, true), vec![Vec::<Label>::new()]);
}

#[test]
fn filter_feasible_rejects_shared_tracks_and_gated_detections() {
    use Label::{FalseAlarm, Track};
    let fixture = c3_recent_agreement();
    // S = 2 for both tracks. z = 5: A gives 12.5 > 9, B gives 0.5 <= 9.
    let scan = unit_scan(&[5.0, 0.0], &[0.0, 4.0], &[1.5, 1.5], &fixture);
    let kept = filter_feasible(label_product(2, 2, false), &scan);
    let expected = vec![
        vec![Track(1), Track(0)],
        vec![Track(1), FalseAlarm],
        vec![FalseAlarm, Track(0)],
        vec![FalseAlarm, Track(1)],
        vec![FalseAlarm, FalseAlarm],
    ];
    assert_eq!(kept, expected);
}

#[test]
fn score_labels_sums_detection_terms_and_misses() {
    use Label::{Birth, FalseAlarm, Track};
    let fixture = c4_birth_across_a_miss();
    // One track at 0 with P⁻ = 0.75, so S = 1.25.
    let scan = unit_scan(&[0.5, 9.0, -4.0], &[0.0], &[0.75], &fixture);
    let assigned = (0.9_f64 / 0.01).ln() - 0.25 / 2.5 - 0.5 * (2.5 * PI).ln();
    let birth = 2.0_f64.ln();
    let score = score_labels(&[Track(0), Birth, FalseAlarm], &scan);
    assert!((score - (assigned + birth)).abs() <= 1e-14, "{score:?}");
    let all_false = score_labels(&[FalseAlarm, FalseAlarm, FalseAlarm], &scan);
    assert!((all_false - 0.1_f64.ln()).abs() <= 1e-14, "{all_false:?}");
}

#[test]
fn key_history_renders_tracks_then_unassigned_detections() {
    use Label::{Birth, FalseAlarm, Track};
    let scans = [
        ScanLabels {
            names: vec!["A".to_string()],
            labels: vec![Track(0), Birth],
        },
        ScanLabels {
            names: vec!["A".to_string(), "N1z1".to_string()],
            labels: vec![FalseAlarm, Track(1)],
        },
        ScanLabels {
            names: vec!["A".to_string(), "N1z1".to_string()],
            labels: Vec::new(),
        },
    ];
    assert_eq!(
        key_history(&scans),
        "A z0, z1 new / A miss, N1z1 z1, z0 FA / A miss, N1z1 miss"
    );
}

// ---------------------------------------------------------------------------
// Phase tests for the per-track-recursion oracle
// ---------------------------------------------------------------------------

/// These live here rather than in the oracle, because every target that
/// declares the support module would compile them again.
mod oracle_phases {
    use std::f64::consts::PI;

    use super::support::mht_oracle::*;

    fn model(gate: Option<f64>, birth_density: f64) -> Fixture {
        Fixture {
            name: "unit",
            priors: vec![
                Prior {
                    name: "A",
                    mean: 0.0,
                    variance: 1.0,
                },
                Prior {
                    name: "B",
                    mean: 4.0,
                    variance: 1.0,
                },
            ],
            scans: Vec::new(),
            detection_probability: 0.9,
            process_variance: 0.5,
            measurement_variance: 0.5,
            false_alarm_density: 0.05,
            birth_density,
            gate,
        }
    }

    fn track(name: &str, mean: f64, variance: f64) -> TrackState {
        TrackState {
            name: name.to_string(),
            mean,
            variance,
        }
    }

    fn assert_near(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-14,
            "actual {actual:?}, expected {expected:?}"
        );
    }

    #[test]
    fn predict_tracks_adds_process_variance_and_keeps_means() {
        let predicted = predict_tracks(&[track("A", 0.0, 1.0), track("B", 4.0, 0.375)], 0.5);
        assert_eq!(
            predicted,
            vec![track("A", 0.0, 1.5), track("B", 4.0, 0.875)]
        );
    }

    #[test]
    fn enumerate_track_events_gives_each_detection_to_at_most_one_track() {
        use TrackEvent::{Detected, Missed};
        let predicted = [track("A", 0.0, 1.5), track("B", 4.0, 1.5)];
        let events = enumerate_track_events(&predicted, &[1.0, 3.0], &model(None, 0.0));
        // Three choices per track, minus the two that share a detection.
        let expected = vec![
            vec![Missed, Missed],
            vec![Missed, Detected(0)],
            vec![Missed, Detected(1)],
            vec![Detected(0), Missed],
            vec![Detected(0), Detected(1)],
            vec![Detected(1), Missed],
            vec![Detected(1), Detected(0)],
        ];
        assert_eq!(events, expected);
    }

    #[test]
    fn enumerate_track_events_excludes_detections_outside_the_gate() {
        use TrackEvent::{Detected, Missed};
        // S = 2 for both tracks. z = 5: A gives 12.5 > 9, B gives 0.5 <= 9.
        // z = 0: A gives 0 <= 9, B gives 8 <= 9.
        let predicted = [track("A", 0.0, 1.5), track("B", 4.0, 1.5)];
        let events = enumerate_track_events(&predicted, &[5.0, 0.0], &model(Some(9.0), 0.0));
        let expected = vec![
            vec![Missed, Missed],
            vec![Missed, Detected(0)],
            vec![Missed, Detected(1)],
            vec![Detected(1), Missed],
            vec![Detected(1), Detected(0)],
        ];
        assert_eq!(events, expected);
    }

    #[test]
    fn label_remaining_detections_offers_new_track_only_with_births() {
        use DetectionLabel::{FalseAlarm, NewTrack};
        let taken = [TrackEvent::Missed, TrackEvent::Detected(1)];
        assert_eq!(
            label_remaining_detections(&taken, 3, false),
            vec![vec![(0, FalseAlarm), (2, FalseAlarm)]]
        );
        assert_eq!(
            label_remaining_detections(&taken, 3, true),
            vec![
                vec![(0, FalseAlarm), (2, FalseAlarm)],
                vec![(0, FalseAlarm), (2, NewTrack)],
                vec![(0, NewTrack), (2, FalseAlarm)],
                vec![(0, NewTrack), (2, NewTrack)],
            ]
        );
        assert_eq!(
            label_remaining_detections(&[TrackEvent::Missed], 0, true),
            vec![Vec::new()]
        );
    }

    #[test]
    fn score_event_sums_textbook_terms() {
        let fixture = model(None, 0.02);
        let predicted = [track("A", 0.0, 1.5), track("B", 4.0, 1.5)];
        let event = ScanEvent {
            track_events: vec![TrackEvent::Detected(0), TrackEvent::Missed],
            labels: vec![
                (1, DetectionLabel::NewTrack),
                (2, DetectionLabel::FalseAlarm),
            ],
        };
        // A takes z = 2.1 with S = 2: ln(0.9 N(2.1; 0, 2) / 0.05).
        let density = (-2.1_f64 * 2.1 / 4.0).exp() / (4.0 * PI).sqrt();
        let expected = (0.9 * density / 0.05).ln() + 0.1_f64.ln() + (0.02_f64 / 0.05).ln() + 0.0;
        assert_near(
            score_event(&predicted, &event, &[2.1, 7.0, -3.0], &fixture),
            expected,
        );
    }

    #[test]
    fn extend_history_updates_tracks_appends_births_and_accumulates_score() {
        let fixture = model(None, 0.02);
        let parent = Hypothesis {
            tracks: vec![track("A", 0.0, 1.0), track("B", 4.0, 1.0)],
            scans: Vec::new(),
            scan_scores: vec![-1.0],
            score: -1.0,
        };
        let predicted = predict_tracks(&parent.tracks, 0.5);
        let event = ScanEvent {
            track_events: vec![TrackEvent::Detected(1), TrackEvent::Missed],
            labels: vec![(0, DetectionLabel::NewTrack)],
        };
        let scan = Scan {
            number: 2,
            detections: &[7.0, 2.1],
        };
        let child = extend_history(&parent, &predicted, event, -0.25, &scan, &fixture);
        // A: K = 1.5 / 2 = 0.75, m = 0.75 * 2.1, P = 0.25 * 1.5.
        assert_eq!(child.tracks[0].name, "A");
        assert_near(child.tracks[0].mean, 1.575);
        assert_near(child.tracks[0].variance, 0.375);
        assert_eq!(child.tracks[1], track("B", 4.0, 1.5));
        assert_eq!(child.tracks[2], track("N2z0", 7.0, 0.5));
        assert_eq!(child.scan_scores, vec![-1.0, -0.25]);
        assert_near(child.score, -1.25);
        assert_eq!(child.history_key(), "A z1, B miss, z0 new");
    }

    #[test]
    fn history_key_renders_tracks_then_unassigned_detections() {
        let hypothesis = Hypothesis {
            tracks: Vec::new(),
            scans: vec![
                ScanRecord {
                    detections: 2,
                    track_events: vec![("A".to_string(), TrackEvent::Detected(0))],
                    unassigned: vec![(1, DetectionLabel::NewTrack)],
                },
                ScanRecord {
                    detections: 1,
                    track_events: vec![
                        ("A".to_string(), TrackEvent::Missed),
                        ("N1z1".to_string(), TrackEvent::Missed),
                    ],
                    unassigned: vec![(0, DetectionLabel::FalseAlarm)],
                },
            ],
            scan_scores: Vec::new(),
            score: 0.0,
        };
        assert_eq!(
            hypothesis.history_key(),
            "A z0, z1 new / A miss, N1z1 miss, z0 FA"
        );
    }

    #[test]
    fn enumerate_expands_every_scan_without_pruning() {
        let mut fixture = model(None, 0.0);
        fixture.scans = vec![vec![2.1], vec![3.0]];
        // Per scan: both miss (z0 false alarm), A takes z0, or B takes z0.
        let leaves = enumerate(&fixture);
        assert_eq!(leaves.len(), 9);
        assert!(leaves.iter().all(|leaf| leaf.scans.len() == 2));
        assert_eq!(
            leaves[0].history_key(),
            "A miss, B miss, z0 FA / A miss, B miss, z0 FA"
        );
    }
}
