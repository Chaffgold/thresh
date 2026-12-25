//! Native conformance of [`MhtTree`] and [`MhtForest`] with the exhaustive MHT
//! reference.
//!
//! This target verifies the `mht-tracking` requirement "Native conformance
//! with the exhaustive reference". It runs the native tree over the committed
//! fixtures and compares, after every scan, the kept histories, every
//! cumulative score, the best history and the committed decisions. The best
//! score alone would be weak evidence: at N = 2 it equals the unpruned maximum
//! in all of C1–C5.
//!
//! The `mht_reference` target checks the reference itself and asserts no native
//! output, so the two targets fail for different reasons.
//!
//! # Independence
//!
//! The tree needs a track model, and the numbers it produces depend on it. The
//! [`Filter`] below is therefore written separately: a matrix Kalman filter
//! with a Cholesky factor of the innovation covariance and a Joseph-form
//! update, where the reference has scalar gain-form filters. From the reference
//! it takes only the declared fixture parameters. Histories are rendered here
//! too, in the notation that the module docs of `support/mht_oracle.rs` define.
//!
//! # The clustered form
//!
//! The module `clustered` checks [`MhtForest`]. It writes out the hypotheses
//! that the clusters represent, one from each, and compares them with the same
//! reference. The module `generated` compares it with [`MhtTree`] on generated
//! scenes, and checks what must hold under a hypothesis limit.
//!
//! The tracker has a track model of its own, so nothing here is evidence about
//! `AssociationStrategy::Mht`. The `mht_tracker` target of `thresh-tracker`
//! covers that.

// This target uses only a part of the shared modules.
#[allow(dead_code)]
mod support;

#[path = "mht_conformance/clustered.rs"]
mod clustered;
#[path = "mht_conformance/generated.rs"]
mod generated;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::f64::consts::PI;
use std::num::NonZeroUsize;
use std::rc::Rc;

use nalgebra::{Cholesky, Const, Matrix2, Matrix4, SMatrix, SVector, Vector2, Vector4};
use thresh_association::mht::{
    DetectionLabel, Innovation, Leaf, MhtForest, MhtTree, MhtTreeConfig, ScanRecord, TrackEvent,
    TrackKey, TrackModel,
};

use support::mht_crossing;
use support::mht_fixtures::{
    c1_deferred_resolution, c2_two_target_confirmation, c3_recent_agreement,
    c4_birth_across_a_miss, c5_empty_final_scan, c6_five_scans, crossing,
};
use support::mht_n_scan::{self, Retained, oracle_leaves, replay_n_scan, truncated_enumerations};
use support::mht_oracle::Fixture;

/// Absolute tolerance of the reference requirements.
const ATOL: f64 = 1e-10;
/// Relative tolerance of the reference requirements.
const RTOL: f64 = 1e-9;
/// Scores this close are tied: their order is not specified.
const TIE_TOLERANCE: f64 = 1e-9;
/// Separates the scans of a history key.
const SCAN_SEPARATOR: &str = " / ";

// ---------------------------------------------------------------------------
// The adapter: a linear Gaussian track model
// ---------------------------------------------------------------------------

/// Kalman filter with `N` states and `M` measured components.
struct Filter<const N: usize, const M: usize> {
    transition: SMatrix<f64, N, N>,
    process: SMatrix<f64, N, N>,
    observation: SMatrix<f64, M, N>,
    noise: SMatrix<f64, M, M>,
    /// Every estimate holds a handle to this token, which counts them.
    live: Rc<()>,
}

struct Estimate<const N: usize> {
    mean: SVector<f64, N>,
    covariance: SMatrix<f64, N, N>,
    _live: Rc<()>,
}

struct Predicted<const N: usize, const M: usize> {
    mean: SVector<f64, N>,
    covariance: SMatrix<f64, N, N>,
    /// Factor of the innovation covariance, if it is positive definite.
    factor: Option<Cholesky<f64, Const<M>>>,
}

impl<const N: usize, const M: usize> Filter<N, M> {
    fn estimate(&self, mean: SVector<f64, N>, covariance: SMatrix<f64, N, N>) -> Estimate<N> {
        Estimate {
            mean,
            covariance,
            _live: Rc::clone(&self.live),
        }
    }

    /// Number of estimates that exist anywhere.
    fn live_estimates(&self) -> usize {
        Rc::strong_count(&self.live) - 1
    }
}

impl<const N: usize, const M: usize> TrackModel for Filter<N, M> {
    type State = Estimate<N>;
    type Prediction = Predicted<N, M>;
    type Detection = SVector<f64, M>;

    fn predict(&self, state: &Estimate<N>) -> Predicted<N, M> {
        let covariance =
            self.transition * state.covariance * self.transition.transpose() + self.process;
        let innovation = self.observation * covariance * self.observation.transpose() + self.noise;
        Predicted {
            mean: self.transition * state.mean,
            covariance,
            factor: innovation.cholesky(),
        }
    }

    fn innovation(&self, prediction: &Predicted<N, M>, z: &SVector<f64, M>) -> Option<Innovation> {
        let factor = prediction.factor.as_ref()?;
        let residual = z - self.observation * prediction.mean;
        let d2 = residual.dot(&factor.solve(&residual));
        let log_determinant = 2.0 * factor.l_dirty().diagonal().map(f64::ln).sum();
        Some(Innovation {
            d2,
            log_density: -0.5 * (d2 + M as f64 * (2.0 * PI).ln() + log_determinant),
        })
    }

    fn update(&self, prediction: &Predicted<N, M>, z: &SVector<f64, M>) -> Estimate<N> {
        let factor = prediction.factor.as_ref();
        let factor = factor.expect("an infeasible assignment is never updated");
        let gain = prediction.covariance * self.observation.transpose() * factor.inverse();
        let residual = z - self.observation * prediction.mean;
        let kept = SMatrix::<f64, N, N>::identity() - gain * self.observation;
        self.estimate(
            prediction.mean + gain * residual,
            kept * prediction.covariance * kept.transpose() + gain * self.noise * gain.transpose(),
        )
    }

    fn miss(&self, prediction: &Predicted<N, M>) -> Estimate<N> {
        self.estimate(prediction.mean, prediction.covariance)
    }

    /// The fixtures start a track at its detection with the measurement
    /// variance. Unmeasured components would need a prior as well, but only the
    /// scalar birth fixture has births.
    fn birth(&self, z: &SVector<f64, M>) -> Option<Estimate<N>> {
        let lift = self.observation.transpose();
        let usable = z.iter().all(|component| component.is_finite());
        usable.then(|| self.estimate(lift * z, lift * self.noise * self.observation))
    }
}

// ---------------------------------------------------------------------------
// Fixtures as seen by the native tree
// ---------------------------------------------------------------------------

/// A fixture in native form, with the reference enumerations of its first
/// scan, its first two scans, and so on.
struct Scene<const N: usize, const M: usize> {
    name: &'static str,
    filter: Filter<N, M>,
    track_names: Vec<&'static str>,
    priors: Vec<(SVector<f64, N>, SMatrix<f64, N, N>)>,
    /// Both limits are off. The tests choose them.
    config: MhtTreeConfig,
    gate: Option<f64>,
    scans: Vec<Vec<SVector<f64, M>>>,
    reference: Vec<Vec<mht_n_scan::Leaf>>,
}

fn scalar_scene(fixture: &Fixture) -> Scene<1, 1> {
    let scalar = SMatrix::<f64, 1, 1>::new;
    let priors = fixture.priors.iter();
    Scene {
        name: fixture.name,
        filter: Filter {
            transition: scalar(1.0),
            process: scalar(fixture.process_variance),
            observation: scalar(1.0),
            noise: scalar(fixture.measurement_variance),
            live: Rc::default(),
        },
        track_names: priors.clone().map(|prior| prior.name).collect(),
        priors: priors
            .map(|prior| (scalar(prior.mean), scalar(prior.variance)))
            .collect(),
        config: MhtTreeConfig {
            detection_prob: fixture.detection_probability,
            false_alarm_density: fixture.false_alarm_density,
            birth_density: fixture.birth_density,
            n_scan: None,
            k_best: None,
        },
        gate: fixture.gate,
        scans: fixture
            .scans
            .iter()
            .map(|scan| scan.iter().map(|&z| scalar(z)).collect())
            .collect(),
        reference: truncated_enumerations(fixture.scans.len(), |scans| {
            oracle_leaves(&fixture.truncated(scans))
        }),
    }
}

/// The crossing fixture with the state (x, y, vx, vy). The reference filters
/// each axis separately, while the native filter works on the joint state.
fn crossing_scene() -> Scene<4, 2> {
    let fixture = crossing();
    let priors = fixture.priors.iter();
    let q = fixture.process_intensity;
    let (position, velocity) = (
        fixture.prior_position_variance,
        fixture.prior_velocity_variance,
    );
    let variances = Vector4::new(position, position, velocity, velocity);
    #[rustfmt::skip]
    let (transition, process) = (
        Matrix4::new(
            1.0, 0.0, 1.0, 0.0,
            0.0, 1.0, 0.0, 1.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ),
        Matrix4::new(
            q / 3.0, 0.0,     q / 2.0, 0.0,
            0.0,     q / 3.0, 0.0,     q / 2.0,
            q / 2.0, 0.0,     q,       0.0,
            0.0,     q / 2.0, 0.0,     q,
        ),
    );
    Scene {
        name: fixture.name,
        filter: Filter {
            transition,
            process,
            observation: SMatrix::identity(),
            noise: Matrix2::identity() * fixture.measurement_variance,
            live: Rc::default(),
        },
        track_names: priors.clone().map(|prior| prior.name).collect(),
        priors: priors
            .map(|prior| {
                let ([x, y], [vx, vy]) = (prior.position, prior.velocity);
                (
                    Vector4::new(x, y, vx, vy),
                    Matrix4::from_diagonal(&variances),
                )
            })
            .collect(),
        config: MhtTreeConfig {
            detection_prob: fixture.detection_probability,
            false_alarm_density: fixture.false_alarm_density,
            birth_density: 0.0,
            n_scan: None,
            k_best: None,
        },
        gate: None,
        scans: fixture
            .scans
            .iter()
            .map(|scan| scan.iter().map(|&[x, y]| Vector2::new(x, y)).collect())
            .collect(),
        reference: truncated_enumerations(fixture.scans.len(), |scans| {
            mht_crossing::enumerate(&fixture.truncated(scans))
        }),
    }
}

/// C1–C5, in order.
fn short_scenes() -> [Scene<1, 1>; 5] {
    [
        c1_deferred_resolution(),
        c2_two_target_confirmation(),
        c3_recent_agreement(),
        c4_birth_across_a_miss(),
        c5_empty_final_scan(),
    ]
    .map(|fixture| scalar_scene(&fixture))
}

// ---------------------------------------------------------------------------
// Running the native tree
// ---------------------------------------------------------------------------

/// A kept hypothesis, with its complete history in the reference's notation.
#[derive(Debug, Clone, PartialEq)]
struct Kept {
    key: String,
    score: f64,
}

/// The native tree after one scan.
#[derive(Debug, Clone, PartialEq)]
struct Outcome {
    /// Kept hypotheses in the order of the tree, best first.
    kept: Vec<Kept>,
    /// Every decision committed so far, oldest first.
    committed: Vec<String>,
    /// Tracks of the best hypothesis.
    best_tracks: Vec<TrackKey>,
}

impl Outcome {
    /// Score by history. Fails if two hypotheses have the same history.
    fn scores(&self) -> BTreeMap<&str, f64> {
        let kept = self.kept.iter();
        let scores: BTreeMap<&str, f64> =
            kept.map(|leaf| (leaf.key.as_str(), leaf.score)).collect();
        assert_eq!(scores.len(), self.kept.len(), "histories are distinct");
        scores
    }
}

impl<const N: usize, const M: usize> Scene<N, M> {
    /// A tree that holds the priors. A limit of `None` is off.
    fn tree(&self, n_scan: Option<usize>, k_best: Option<usize>) -> MhtTree<Estimate<N>> {
        let limit = |limit: usize| NonZeroUsize::new(limit).expect("limits are positive");
        let config = MhtTreeConfig {
            n_scan: n_scan.map(limit),
            k_best: k_best.map(limit),
            ..self.config
        };
        let priors = self.priors.iter();
        let priors = priors.map(|&(mean, covariance)| self.filter.estimate(mean, covariance));
        MhtTree::new(config, priors.collect()).expect("the fixture is a valid configuration")
    }

    /// Runs all scans and records the tree after each of them.
    fn run(&self, n_scan: Option<usize>, k_best: Option<usize>) -> Vec<Outcome> {
        let mut tree = self.tree(n_scan, k_best);
        let mut committed: Vec<String> = Vec::new();
        let mut outcomes = Vec::new();
        for scan in &self.scans {
            if let Some(record) = tree.step(&self.filter, scan, self.gate) {
                committed.push(self.render_scan(&record));
                assert_eq!(record.scan, committed.len(), "scans are committed in order");
            }
            outcomes.push(self.outcome(&tree, &committed));
        }
        outcomes
    }

    fn outcome(&self, tree: &MhtTree<Estimate<N>>, committed: &[String]) -> Outcome {
        let kept = tree.leaves().iter().map(|leaf| Kept {
            key: self.history_key(leaf, committed),
            score: leaf.score(),
        });
        let best_tracks = tree.leaves()[0].tracks().iter().map(|&(key, _)| key);
        Outcome {
            kept: kept.collect(),
            committed: committed.to_vec(),
            best_tracks: best_tracks.collect(),
        }
    }

    /// The complete history: what every hypothesis shares, then the window.
    fn history_key(&self, leaf: &Leaf<Estimate<N>>, committed: &[String]) -> String {
        let window = leaf.window().iter().map(|record| self.render_scan(record));
        let scans: Vec<String> = committed.iter().cloned().chain(window).collect();
        scans.join(SCAN_SEPARATOR)
    }

    fn render_scan(&self, record: &ScanRecord<Estimate<N>>) -> String {
        let tracks = record.tracks.iter().map(|track| {
            let name = self.track_name(track.key);
            match track.event {
                TrackEvent::Missed => format!("{name} miss"),
                TrackEvent::Detected(j) => format!("{name} z{j}"),
            }
        });
        let unassigned = record.unassigned.iter().map(|&(j, label)| match label {
            DetectionLabel::FalseAlarm => format!("z{j} FA"),
            DetectionLabel::NewTrack(key) => {
                let scan = record.scan;
                assert_eq!(key, TrackKey::Born { scan, detection: j });
                format!("z{j} new")
            }
        });
        tracks.chain(unassigned).collect::<Vec<_>>().join(", ")
    }

    fn track_name(&self, key: TrackKey) -> String {
        match key {
            TrackKey::Prior(index) => self.track_names[index].to_string(),
            TrackKey::Born { scan, detection } => format!("N{scan}z{detection}"),
        }
    }

    /// The same scene in another unit of length, with `scale` new units per
    /// old one. Positions and velocities are both proportional to length.
    fn in_unit(&self, scale: f64) -> Self {
        let volume = scale.powi(i32::try_from(M).expect("small"));
        Self {
            name: self.name,
            filter: Filter {
                transition: self.filter.transition,
                process: self.filter.process * scale.powi(2),
                observation: self.filter.observation,
                noise: self.filter.noise * scale.powi(2),
                live: Rc::default(),
            },
            track_names: self.track_names.clone(),
            priors: self
                .priors
                .iter()
                .map(|(mean, covariance)| (mean * scale, covariance * scale.powi(2)))
                .collect(),
            config: MhtTreeConfig {
                false_alarm_density: self.config.false_alarm_density / volume,
                birth_density: self.config.birth_density / volume,
                ..self.config
            },
            gate: self.gate,
            scans: self
                .scans
                .iter()
                .map(|scan| scan.iter().map(|z| z * scale).collect())
                .collect(),
            reference: self.reference.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

/// Checks one score and returns its error.
fn assert_close(actual: f64, expected: f64, what: &str) -> f64 {
    let tolerance = ATOL + RTOL * expected.abs();
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: native {actual:?}, expected {expected:?}, |Δ| {error:e} > {tolerance:e}"
    );
    error
}

fn kept_counts(outcomes: &[Outcome]) -> Vec<usize> {
    outcomes.iter().map(|outcome| outcome.kept.len()).collect()
}

fn final_best_score(outcomes: &[Outcome]) -> f64 {
    outcomes.last().expect("scans were processed").kept[0].score
}

/// Compares one scan with the reference: kept histories, scores, best history
/// and committed decisions. Returns the largest score error.
fn assert_scan_conforms(native: &Outcome, reference: &Retained, what: &str) -> f64 {
    let actual = native.scores();
    let expected: BTreeMap<&str, f64> = reference
        .kept
        .iter()
        .map(|leaf| (leaf.key.as_str(), leaf.score))
        .collect();
    assert!(
        actual.keys().eq(expected.keys()),
        "{what}: the kept histories differ\nnative: {actual:#?}\nreference: {expected:#?}"
    );
    let errors = actual
        .iter()
        .map(|(key, &score)| assert_close(score, expected[key], &format!("{what}: {key}")));
    let worst = errors.fold(0.0, f64::max);

    let lead = expected
        .iter()
        .filter(|(key, _)| **key != reference.best.key)
        .map(|(_, score)| reference.best.score - score)
        .fold(f64::INFINITY, f64::min);
    assert!(lead > TIE_TOLERANCE, "{what}: the best history is tied");
    assert_eq!(native.kept[0].key, reference.best.key, "{what}: best");
    assert_eq!(native.committed, reference.committed, "{what}: committed");
    assert!(
        native.kept.is_sorted_by(|a, b| a.score >= b.score),
        "{what}: hypotheses are ranked best first"
    );
    worst
}

/// Compares every scan of a run without a k-best limit with the reference.
/// `counts` pins the number of kept hypotheses to the value in the spec, so a
/// defect that native code and reference share would still show.
fn assert_conforms<const N: usize, const M: usize>(
    scene: &Scene<N, M>,
    depth: Option<usize>,
    counts: &[usize],
) -> Vec<Outcome> {
    let native = scene.run(depth, None);
    let reference = replay_n_scan(&scene.reference, depth);
    assert_eq!(native.len(), reference.len());
    let mut worst: f64 = 0.0;
    for (index, (native, reference)) in native.iter().zip(&reference).enumerate() {
        let what = format!("{} at N = {depth:?}, scan {}", scene.name, index + 1);
        worst = worst.max(assert_scan_conforms(native, reference, &what));
    }
    assert_eq!(kept_counts(&native), counts, "{} at {depth:?}", scene.name);
    println!(
        "{} at N = {depth:?}: maximum residual {worst:e}",
        scene.name
    );
    native
}

/// The reference's children of the given hypotheses at the scan with index
/// `scan`, over all parents.
fn reference_children<'a, const N: usize, const M: usize>(
    scene: &'a Scene<N, M>,
    scan: usize,
    parents: &BTreeSet<&str>,
) -> Vec<&'a mht_n_scan::Leaf> {
    let parent_of = |key: &'a str| key.rsplit_once(SCAN_SEPARATOR).map(|(parent, _)| parent);
    scene.reference[scan]
        .iter()
        .filter(|leaf| parent_of(&leaf.key).is_none_or(|parent| parents.contains(parent)))
        .collect()
}

/// Checks a run with a k-best limit against full enumeration, scan by scan.
///
/// Each scan starts from the hypotheses that the native tree kept after the
/// previous one. Which members of a tie survive a cut is not specified, so the
/// reference cannot predict the parents, only what must follow from them.
fn assert_k_best_conforms<const N: usize, const M: usize>(
    scene: &Scene<N, M>,
    depth: Option<usize>,
    k: usize,
) -> Vec<Outcome> {
    let native = scene.run(depth, Some(k));
    let mut parents = BTreeSet::new();
    for (index, outcome) in native.iter().enumerate() {
        let what = format!(
            "{} at N = {depth:?}, k = {k}, scan {}",
            scene.name,
            index + 1
        );
        let mut children = reference_children(scene, index, &parents);
        children.sort_by(|a, b| b.score.total_cmp(&a.score));
        let settled = depth.map_or(0, |n| (index + 1).saturating_sub(n));
        let committed = children[0].first_decisions(settled);
        assert_eq!(outcome.committed, committed, "{what}: committed");
        children.retain(|child| child.first_decisions(settled) == committed);

        let by_key: BTreeMap<&str, f64> = children
            .iter()
            .map(|child| (child.key.as_str(), child.score))
            .collect();
        for (key, score) in outcome.scores() {
            let expected = by_key.get(key);
            let expected = expected.unwrap_or_else(|| panic!("{what}: {key} is infeasible"));
            assert_close(score, *expected, &format!("{what}: {key}"));
        }
        assert_eq!(outcome.kept.len(), children.len().min(k), "{what}: kept");
        for (kept, best) in outcome.kept.iter().zip(&children) {
            assert_close(kept.score, best.score, &format!("{what}: k best scores"));
        }
        parents = outcome.scores().into_keys().collect();
    }
    native
}

// ---------------------------------------------------------------------------
// Every scan against the reference
// ---------------------------------------------------------------------------

/// Scenario "Kept hypotheses under N-scan pruning", column "No pruning".
///
/// Also covers "Expanding hypotheses at a new scan": without pruning, the
/// children kept for every hypothesis are all of its feasible assignments, and
/// each scores its parent's score plus the terms of the scan.
#[test]
fn unpruned_tree_conforms_for_c1_to_c5() {
    let counts = [[3, 9, 27], [3, 9, 51], [3, 7, 13], [6, 20, 185], [3, 9, 9]];
    for (scene, counts) in short_scenes().iter().zip(counts) {
        assert_conforms(scene, None, &counts);
    }
}

/// Scenario "Kept hypotheses under N-scan pruning", column "N = 1".
#[test]
fn n_scan_depth_1_conforms_for_c1_to_c5() {
    let counts = [[3, 3, 3], [3, 3, 5], [3, 3, 2], [6, 3, 6], [3, 3, 1]];
    for (scene, counts) in short_scenes().iter().zip(counts) {
        assert_conforms(scene, Some(1), &counts);
    }
}

/// Scenario "Kept hypotheses under N-scan pruning", column "N = 2".
#[test]
fn n_scan_depth_2_conforms_for_c1_to_c5() {
    let counts = [[3, 9, 9], [3, 9, 17], [3, 7, 4], [6, 20, 30], [3, 9, 3]];
    for (scene, counts) in short_scenes().iter().zip(counts) {
        assert_conforms(scene, Some(2), &counts);
    }
}

/// C6 separates the depths: each ends with another set of hypotheses.
#[test]
fn c6_conforms_unpruned_and_at_depths_1_and_2() {
    let scene = scalar_scene(&c6_five_scans());
    for (depth, counts, best) in [
        (None, [3, 9, 27, 81, 243], -5.8862025153065165),
        (Some(1), [3, 3, 3, 3, 3], -5.8862025153065165),
        (Some(2), [3, 9, 9, 9, 9], -6.4059991137972965),
    ] {
        let native = assert_conforms(&scene, depth, &counts);
        assert_close(final_best_score(&native), best, "C6 final best score");
    }
}

/// Scenarios "Pruning with N=3" and "Committed decisions are not revisited".
///
/// The 27 hypotheses kept after scan 5 are all 3 × 3 × 3 possibilities of scans
/// 3 to 5, so no recent ambiguity that the committed decisions allow is lost.
#[test]
fn c6_at_depth_3_commits_two_scans_and_keeps_the_recent_ambiguity() {
    let scene = scalar_scene(&c6_five_scans());
    let native = assert_conforms(&scene, Some(3), &[3, 9, 27, 27, 27]);
    let (a_takes, b_takes) = ("A z0, B miss", "A miss, B z0");
    assert!(native[2].committed.is_empty());
    assert_eq!(native[3].committed, [a_takes]);
    assert_eq!(native[4].committed, [a_takes, b_takes]);
    assert_close(
        final_best_score(&native),
        -6.039152683541779,
        "C6 at N = 3: final best score",
    );
}

/// Scenario "Crossing fixture with a vector state".
#[test]
fn crossing_fixture_conforms_unpruned() {
    let native = assert_conforms(&crossing_scene(), None, &[13, 169, 1183, 15_379]);
    assert_close(
        final_best_score(&native),
        21.266217728563273,
        "crossing: maximum score",
    );
}

/// The crossing fixture under the N-scan rule.
#[test]
fn crossing_fixture_conforms_at_each_depth() {
    let scene = crossing_scene();
    for (depth, counts) in [
        (1, [13, 13, 7, 13]),
        (2, [13, 169, 91, 91]),
        (3, [13, 169, 1183, 1183]),
    ] {
        assert_conforms(&scene, Some(depth), &counts);
    }
}

// ---------------------------------------------------------------------------
// Scores
// ---------------------------------------------------------------------------

/// Scenario "The same assignment scores differently under different histories".
#[test]
fn c1_scan_3_score_depends_on_the_history_of_the_parent() {
    let outcomes = scalar_scene(&c1_deferred_resolution()).run(None, None);
    let (parents, children) = (outcomes[1].scores(), outcomes[2].scores());
    let (a_takes, b_takes) = ("A z0, B miss", "A miss, B z0");
    for (earlier, expected) in [
        (a_takes, -1.0471246793032758),
        (b_takes, -2.230062255676194),
    ] {
        let parent = [earlier, earlier].join(SCAN_SEPARATOR);
        let child = [&parent, b_takes].join(SCAN_SEPARATOR);
        let scan_score = children[child.as_str()] - parents[parent.as_str()];
        assert_close(scan_score, expected, &child);
    }
}

/// The same histories must have the same scores after every scan. The order is
/// not compared, because it is unspecified inside a tie.
fn assert_unit_does_not_matter<const N: usize, const M: usize>(metres: &Scene<N, M>) {
    let kilometres = metres.in_unit(1e-3);
    let runs = metres.run(None, None);
    for (metres, kilometres) in runs.iter().zip(&kilometres.run(None, None)) {
        let (expected, actual) = (metres.scores(), kilometres.scores());
        assert!(actual.keys().eq(expected.keys()));
        for (key, &score) in &actual {
            assert_close(score, expected[key], key);
        }
    }
}

/// Scenario "Changing the measurement unit does not change the scores".
///
/// C4 has births, so both densities are converted. The crossing fixture has a
/// density per area and a velocity.
#[test]
fn scores_are_the_same_in_metres_and_kilometres() {
    assert_unit_does_not_matter(&scalar_scene(&c4_birth_across_a_miss()));
    assert_unit_does_not_matter(&crossing_scene());
}

// ---------------------------------------------------------------------------
// The k-best limit
// ---------------------------------------------------------------------------

/// Scenario "A small limit can lose the best history".
#[test]
fn c1_with_a_small_limit_can_lose_the_best_history() {
    let scene = scalar_scene(&c1_deferred_resolution());
    for (k, expected) in [(2, -4.36634826630236), (3, -4.056137962656715)] {
        let native = assert_k_best_conforms(&scene, None, k);
        let best = final_best_score(&native);
        assert_close(best, expected, &format!("C1 at k = {k}"));
    }
}

/// Scenario "N-scan pruning precedes k-best pruning". In the other order, the
/// limit would spend places on hypotheses that the commitment then removes,
/// and fewer than 5 would be left after scan 3.
#[test]
fn c2_applies_n_scan_pruning_before_the_limit() {
    let scene = scalar_scene(&c2_two_target_confirmation());
    let native = assert_k_best_conforms(&scene, Some(2), 5);
    assert_eq!(kept_counts(&native), [3, 5, 5]);
}

/// Scenario "Agreement with full enumeration", including limits that cut
/// through a tie, which C2 and C4 have.
#[test]
fn kept_scores_equal_the_highest_of_the_full_enumeration() {
    let long = scalar_scene(&c6_five_scans());
    for scene in short_scenes().iter().chain([&long]) {
        for depth in [None, Some(1), Some(2)] {
            for k in [1, 2, 4, 7, 10, 15, 40, 1000] {
                assert_k_best_conforms(scene, depth, k);
            }
        }
    }
}

/// Number of distinct estimates that can be reached through the tree.
fn reachable_estimates<const N: usize>(tree: &MhtTree<Estimate<N>>) -> usize {
    let current = tree.leaves().iter().flat_map(Leaf::tracks);
    let records = tree.leaves().iter().flat_map(Leaf::window);
    let recorded = records.flat_map(|record| &record.tracks);
    let states: HashSet<*const Estimate<N>> = current
        .map(|(_, state)| Rc::as_ptr(state))
        .chain(recorded.map(|track| Rc::as_ptr(&track.state)))
        .collect();
    states.len()
}

/// Scenario "Retaining top 50 hypotheses".
#[test]
fn crossing_fixture_keeps_the_50_best_of_650_children() {
    let scene = crossing_scene();
    let native = assert_k_best_conforms(&scene, None, 50);
    assert_eq!(kept_counts(&native), [13, 50, 50, 50]);
    let parents = native[2].scores().into_keys().collect();
    assert_eq!(reference_children(&scene, 3, &parents).len(), 650);

    // Nothing is stored for the children that were not kept.
    let mut tree = scene.tree(None, Some(50));
    for scan in &scene.scans {
        tree.step(&scene.filter, scan, scene.gate);
        assert_eq!(scene.filter.live_estimates(), reachable_estimates(&tree));
    }
}

// ---------------------------------------------------------------------------
// Repeatability and track identity
// ---------------------------------------------------------------------------

/// Scenario "Repeated runs agree", for the tree. C4 has tied hypotheses, and
/// k = 4 and k = 15 cut through a tie.
#[test]
fn repeated_runs_of_c4_are_identical_despite_ties() {
    let scene = scalar_scene(&c4_birth_across_a_miss());
    let unpruned = scene.run(None, None);
    let tied = unpruned[2]
        .kept
        .windows(2)
        .filter(|pair| pair[0].score - pair[1].score <= TIE_TOLERANCE);
    assert!(tied.count() > 0, "the case must contain ties");
    for (depth, k) in [
        (None, None),
        (Some(2), None),
        (None, Some(4)),
        (Some(2), Some(15)),
    ] {
        let first = scene.run(depth, k);
        for _ in 0..5 {
            assert_eq!(scene.run(depth, k), first, "N = {depth:?}, k = {k:?}");
        }
    }
}

/// The track that C4's scan-1 detection at 5.0 starts.
const BORN_AT_5: TrackKey = TrackKey::Born {
    scan: 1,
    detection: 1,
};

/// Scenario "Birth recovered after a miss".
#[test]
fn c4_best_history_recovers_the_birth_after_a_miss() {
    let native = scalar_scene(&c4_birth_across_a_miss()).run(None, None);
    assert_eq!(kept_counts(&native), [6, 20, 185]);
    assert_eq!(native[2].best_tracks, [TrackKey::Prior(0), BORN_AT_5]);
    assert_close(final_best_score(&native), 11.96617537989422, "C4");
}

/// Scenario "An uncommitted birth is withdrawn and restored". The key plays
/// the part of the ID, which the tracker derives from it.
#[test]
fn c4_birth_is_withdrawn_and_restored_under_the_same_key() {
    let native = scalar_scene(&c4_birth_across_a_miss()).run(Some(2), None);
    let reported = native
        .iter()
        .map(|outcome| outcome.best_tracks.contains(&BORN_AT_5));
    assert_eq!(reported.collect::<Vec<_>>(), [true, false, true]);
}
