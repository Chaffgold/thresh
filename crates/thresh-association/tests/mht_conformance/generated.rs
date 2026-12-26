//! [`MhtForest`] on generated scenes: against [`MhtTree`] without a hypothesis
//! limit, against the exhaustive reference with one, and against itself.
//!
//! Without a limit, both forms must represent the same hypotheses with the same
//! scores and commit the same decisions. With a limit they need not, so there
//! the tests check what must hold for any limit.

use std::collections::HashMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::clustered::{Global, combinations, limited, list_lengths, run_clustered};
use super::support::mht_oracle::Prior;
use super::*;

const GATE: Option<f64> = Some(9.0);
const DETECTION_PROB: f64 = 0.9;
const FALSE_ALARM_DENSITY: f64 = 0.02;

// ---------------------------------------------------------------------------
// Model and scenes
// ---------------------------------------------------------------------------

/// A position on one of several lanes. Lanes never interact.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Position {
    lane: usize,
    z: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Coasting {
    mean: Position,
    variance: f64,
    /// Misses since the last detection.
    coasted: usize,
}

/// Scalar random walk on each lane, whose tracks end after some misses in a row.
struct Lanes {
    max_coasted: usize,
}

impl Lanes {
    const PROCESS: f64 = 1.5;
    const NOISE: f64 = 0.5;
}

impl TrackModel for Lanes {
    type State = Coasting;
    type Prediction = Coasting;
    type Detection = Position;

    fn predict(&self, state: &Coasting) -> Coasting {
        Coasting {
            variance: state.variance + Self::PROCESS,
            ..*state
        }
    }

    fn innovation(&self, prediction: &Coasting, detection: &Position) -> Option<Innovation> {
        let s = prediction.variance + Self::NOISE;
        (prediction.mean.lane == detection.lane).then(|| {
            let d2 = (detection.z - prediction.mean.z).powi(2) / s;
            Innovation {
                d2,
                log_density: -0.5 * (d2 + (2.0 * PI * s).ln()),
            }
        })
    }

    fn update(&self, prediction: &Coasting, detection: &Position) -> Coasting {
        let gain = prediction.variance / (prediction.variance + Self::NOISE);
        let mut mean = prediction.mean;
        mean.z += gain * (detection.z - mean.z);
        Coasting {
            mean,
            variance: (1.0 - gain) * prediction.variance,
            coasted: 0,
        }
    }

    fn miss(&self, prediction: &Coasting) -> Coasting {
        Coasting {
            coasted: prediction.coasted + 1,
            ..*prediction
        }
    }

    fn birth(&self, detection: &Position) -> Option<Coasting> {
        detection.z.is_finite().then_some(Coasting {
            mean: *detection,
            variance: Self::NOISE,
            coasted: 0,
        })
    }

    fn is_retired(&self, state: &Coasting) -> bool {
        state.coasted >= self.max_coasted
    }
}

struct Scenario {
    model: Lanes,
    config: MhtTreeConfig,
    priors: Vec<Position>,
    scans: Vec<Vec<Position>>,
}

/// Objects that swing through each other. They are about 6 or more apart at
/// first, all meet at 0 after half a period, and are as far apart on the other
/// side after a whole one.
struct Swinging {
    amplitudes: Vec<f64>,
    period: f64,
}

impl Swinging {
    fn new(rng: &mut StdRng) -> Self {
        let sides = [-1.0, 1.0, 2.2].into_iter();
        let objects = rng.random_range(2..=3);
        Self {
            amplitudes: sides
                .take(objects)
                .map(|side| side * rng.random_range(4.5..7.0))
                .collect(),
            period: rng.random_range(8.0..11.0),
        }
    }

    /// Position of an object. Scans count from 1, and 0 is the start.
    fn position(&self, object: usize, scan: usize) -> f64 {
        self.amplitudes[object] * (PI * scan as f64 / self.period).cos()
    }
}

/// At most `most` detections of the objects and of clutter in one scan of one
/// lane. Some scans are empty, and some detections are unusable.
fn scan_of(
    rng: &mut StdRng,
    lane: usize,
    paths: &Swinging,
    scan: usize,
    most: usize,
) -> Vec<Position> {
    if rng.random_bool(0.05) {
        return Vec::new();
    }
    let mut detections = Vec::new();
    for object in 0..paths.amplitudes.len() {
        if rng.random_bool(0.85) {
            detections.push(paths.position(object, scan) + rng.random_range(-0.8..0.8));
        }
    }
    if rng.random_bool(0.25) {
        detections.push(rng.random_range(-12.0..25.0));
    }
    if rng.random_bool(0.05) {
        detections.push([f64::NAN, f64::INFINITY][rng.random_range(0..2)]);
    }
    // The clutter must not always come last.
    let by = rng.random_range(0..=detections.len());
    detections.rotate_left(by);
    detections.truncate(most);
    let positions = detections.into_iter().map(|z| Position { lane, z });
    positions.collect()
}

fn scenario(rng: &mut StdRng, scans: usize) -> Scenario {
    let paths = Swinging::new(rng);
    let priors = rng.random_range(0..=paths.amplitudes.len());
    let birth_density = [0.0, 0.002, 0.03][rng.random_range(0..3)];
    Scenario {
        model: Lanes {
            max_coasted: rng.random_range(1..=3),
        },
        config: base_config(birth_density),
        priors: (0..priors)
            .map(|object| Position {
                lane: 0,
                z: paths.position(object, 0),
            })
            .collect(),
        scans: (1..=scans)
            .map(|scan| scan_of(rng, 0, &paths, scan, 3))
            .collect(),
    }
}

/// Both limits are off.
fn base_config(birth_density: f64) -> MhtTreeConfig {
    MhtTreeConfig {
        detection_prob: DETECTION_PROB,
        false_alarm_density: FALSE_ALARM_DENSITY,
        birth_density,
        n_scan: None,
        k_best: None,
    }
}

fn initial_states(priors: &[Position]) -> Vec<Coasting> {
    let states = priors.iter().map(|&mean| Coasting {
        mean,
        variance: 1.0,
        coasted: 0,
    });
    states.collect()
}

fn forest_for(scenario: &Scenario, config: MhtTreeConfig) -> MhtForest<Coasting> {
    let initial = initial_states(&scenario.priors);
    MhtForest::new(config, initial).expect("valid configuration")
}

// ---------------------------------------------------------------------------
// Comparable forms of hypotheses
// ---------------------------------------------------------------------------

type Decision = (Vec<(TrackKey, TrackEvent)>, Vec<(usize, DetectionLabel)>);

fn decision(record: &ScanRecord<Coasting>) -> Decision {
    let tracks = record.tracks.iter().map(|track| (track.key, track.event));
    (tracks.collect(), record.unassigned.clone())
}

type Tracks = Vec<(TrackKey, Coasting)>;

fn values(tracks: &[(TrackKey, Rc<Coasting>)]) -> Tracks {
    tracks.iter().map(|(key, state)| (*key, **state)).collect()
}

/// Score and current tracks by history.
type Hypotheses = HashMap<Vec<Decision>, (f64, Tracks)>;

fn hypotheses_of_tree(tree: &MhtTree<Coasting>) -> Hypotheses {
    let leaves = tree.leaves().iter().map(|leaf| {
        let window = leaf.window().iter().map(|record| decision(record));
        (window.collect(), (leaf.score(), values(leaf.tracks())))
    });
    leaves.collect()
}

fn hypotheses_of_forest(globals: &[Global<Coasting>]) -> Hypotheses {
    let globals = globals.iter().map(|global| {
        let window = global.window.iter().map(decision);
        (window.collect(), (global.score, values(&global.tracks)))
    });
    globals.collect()
}

/// A track, or a detection of a scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Node {
    Track(TrackKey),
    Detection(usize, usize),
}

/// Everything that the hypotheses of a list mention: current tracks, and the
/// tracks and detections of their records, with every link between two of them.
fn nodes_and_links(leaves: &[Leaf<Coasting>]) -> (HashSet<Node>, Vec<(Node, Node)>) {
    let mut nodes = HashSet::new();
    let mut links = Vec::new();
    for leaf in leaves {
        nodes.extend(leaf.tracks().iter().map(|(key, _)| Node::Track(*key)));
        for record in leaf.window() {
            nodes.extend(record.tracks.iter().map(|track| Node::Track(track.key)));
            let unassigned = record.unassigned.iter();
            nodes.extend(unassigned.map(|&(j, _)| Node::Detection(record.scan, j)));
            links.extend(assignment_links(record));
            links.extend(birth_links(record));
        }
    }
    nodes.extend(
        links
            .iter()
            .flat_map(|&(track, detection)| [track, detection]),
    );
    (nodes, links)
}

/// Every track of a record that was assigned a detection, with that detection.
fn assignment_links(record: &ScanRecord<Coasting>) -> impl Iterator<Item = (Node, Node)> {
    record.tracks.iter().filter_map(|track| match track.event {
        TrackEvent::Detected(j) => Some((Node::Track(track.key), Node::Detection(record.scan, j))),
        TrackEvent::Missed => None,
    })
}

/// Every track that a record started, with the detection it started from.
fn birth_links(record: &ScanRecord<Coasting>) -> impl Iterator<Item = (Node, Node)> {
    let unassigned = record.unassigned.iter();
    unassigned.filter_map(|&(j, label)| match label {
        DetectionLabel::NewTrack(key) => Some((Node::Track(key), Node::Detection(record.scan, j))),
        DetectionLabel::FalseAlarm => None,
    })
}

/// The cluster of every track that is current in some hypothesis.
fn cluster_of_tracks(forest: &MhtForest<Coasting>) -> BTreeMap<TrackKey, usize> {
    let clusters = forest.clusters().iter().enumerate();
    let tracks = clusters.flat_map(|(index, cluster)| {
        let tracks = cluster.leaves().iter().flat_map(Leaf::tracks);
        tracks.map(move |(key, _)| (*key, index))
    });
    tracks.collect()
}

// ---------------------------------------------------------------------------
// Without a hypothesis limit: the same as one list
// ---------------------------------------------------------------------------

/// What the generated scenes contained. A comparison that never merges or
/// splits a cluster would prove nothing.
#[derive(Debug, Default)]
struct Exercised {
    scans: usize,
    merges: usize,
    splits: usize,
    committed_births: usize,
    one_sided_retirements: usize,
    edits: usize,
    tied_commitments: usize,
    stopped: usize,
    residual: f64,
}

/// Whether two tracks that `before` holds in one cluster are in two in `after`.
fn separates(before: &BTreeMap<TrackKey, usize>, after: &BTreeMap<TrackKey, usize>) -> bool {
    let mut new_cluster_of: HashMap<usize, usize> = HashMap::new();
    before.iter().any(|(key, old)| {
        let new = after.get(key);
        new.is_some_and(|&new| *new_cluster_of.entry(*old).or_insert(new) != new)
    })
}

/// Whether only some hypotheses of a cluster have retired a track.
fn retires_on_one_side(forest: &MhtForest<Coasting>) -> bool {
    let is_current = |leaf: &Leaf<Coasting>, key| leaf.tracks().iter().any(|(k, _)| *k == key);
    forest.clusters().iter().any(|cluster| {
        cluster.leaves().iter().any(|leaf| {
            let recorded = leaf.window().iter().flat_map(|record| &record.tracks);
            let mut retired = recorded.filter(|track| !is_current(leaf, track.key));
            retired.any(|t| {
                cluster
                    .leaves()
                    .iter()
                    .any(|other| is_current(other, t.key))
            })
        })
    })
}

/// Both forms side by side on one scene.
struct Comparison<'a> {
    scenario: &'a Scenario,
    tree: MhtTree<Coasting>,
    forest: MhtForest<Coasting>,
    committed: usize,
    seen: &'a mut Exercised,
}

/// A scene with more hypotheses is stopped, because the comparison writes all
/// of them out.
const MOST_HYPOTHESES: usize = 2_000;

impl Comparison<'_> {
    /// Processes one scan. Returns whether the scene can go on.
    fn step(&mut self, scan: &[Position], what: &str) -> bool {
        let before = cluster_of_tracks(&self.forest);
        let one = self.tree.step(&self.scenario.model, scan, GATE);
        let many = self.forest.step(&self.scenario.model, scan, GATE);
        self.seen.scans += 1;
        if !self.same_commitment(one.as_deref(), many.as_ref(), what) {
            return false;
        }
        if self.tree.leaves().len() > MOST_HYPOTHESES {
            self.seen.stopped += 1;
            return false;
        }
        self.compare_hypotheses(what);
        let after = cluster_of_tracks(&self.forest);
        self.seen.splits += usize::from(separates(&before, &after));
        self.seen.merges += usize::from(separates(&after, &before));
        self.seen.one_sided_retirements += usize::from(retires_on_one_side(&self.forest));
        true
    }

    /// Returns `false` if the two forms committed different members of a tie.
    fn same_commitment(
        &mut self,
        one: Option<&ScanRecord<Coasting>>,
        many: Option<&ScanRecord<Coasting>>,
        what: &str,
    ) -> bool {
        assert_eq!(one.is_some(), many.is_some(), "{what}: a scan is due");
        let (Some(one), Some(many)) = (one, many) else {
            return true;
        };
        self.committed += 1;
        assert_eq!((one.scan, many.scan), (self.committed, self.committed));
        if decision(one) != decision(many) {
            let best = combined_best(&self.forest);
            let gap = (self.tree.leaves()[0].score() - best).abs();
            assert!(
                gap <= TIE_TOLERANCE,
                "{what}: committed\n{one:#?}\n{many:#?}"
            );
            self.seen.tied_commitments += 1;
            return false;
        }
        for (one, many) in one.tracks.iter().zip(&many.tracks) {
            assert_eq!(one.state, many.state, "{what}: state of a committed record");
            assert_close(many.score, one.score, what);
        }
        let births = one.unassigned.iter();
        let births = births.filter(|(_, label)| *label != DetectionLabel::FalseAlarm);
        self.seen.committed_births += births.count();
        true
    }

    fn compare_hypotheses(&mut self, what: &str) {
        let represented: usize = list_lengths(&self.forest).iter().product();
        assert_eq!(represented, self.tree.leaves().len(), "{what}: hypotheses");
        let globals = combinations(&self.forest, self.committed);
        let expected = hypotheses_of_tree(&self.tree);
        let actual = hypotheses_of_forest(&globals);
        assert_eq!(actual.len(), represented, "{what}: histories are distinct");
        for (history, (score, tracks)) in &actual {
            let expected = expected.get(history);
            let (expected, expected_tracks) =
                expected.unwrap_or_else(|| panic!("{what}: the tree lacks {history:?}"));
            assert_eq!(tracks, expected_tracks, "{what}: {history:?}");
            let error = assert_close(*score, *expected, what);
            self.seen.residual = self.seen.residual.max(error);
        }
        let best = self.tree.leaves()[0].score();
        assert_close(globals[0].score, best, &format!("{what}: best"));
    }

    /// Moves one track, as the tracker does when it corrects a state.
    fn edit(&mut self, rng: &mut StdRng, what: &str) {
        let keys: Vec<TrackKey> = cluster_of_tracks(&self.forest).into_keys().collect();
        if keys.is_empty() {
            return;
        }
        let key = keys[rng.random_range(0..keys.len())];
        let by = rng.random_range(-1.0..1.0);
        let moved = |state: &Coasting| {
            let mut state = *state;
            state.mean.z += by;
            state
        };
        assert!(self.tree.edit_track(key, moved) && self.forest.edit_track(key, moved));
        self.compare_hypotheses(what);
        self.seen.edits += 1;
    }
}

/// Score of the combination of the first hypotheses.
fn combined_best(forest: &MhtForest<Coasting>) -> f64 {
    let best = forest.clusters().iter().map(|c| c.leaves()[0].score());
    forest.committed_score() + best.sum::<f64>()
}

/// Runs `scenes` generated scenes at one N-scan depth, or without N-scan pruning
/// if it is zero.
fn compare_scenes(n_scan: usize, scenes: u64) -> Exercised {
    let mut seen = Exercised::default();
    for seed in 0..scenes {
        let mut rng = StdRng::seed_from_u64(1_000 * n_scan as u64 + seed);
        let scenario = scenario(&mut rng, 14);
        let config = limited(n_scan, 0, scenario.config);
        let initial = initial_states(&scenario.priors);
        let mut comparison = Comparison {
            tree: MhtTree::new(config, initial).expect("valid configuration"),
            forest: forest_for(&scenario, config),
            scenario: &scenario,
            committed: 0,
            seen: &mut seen,
        };
        for (index, scan) in scenario.scans.iter().enumerate() {
            let what = format!("N = {n_scan}, scene {seed}, scan {}", index + 1);
            if !comparison.step(scan, &what) {
                break;
            }
            if rng.random_bool(0.1) {
                comparison.edit(&mut rng, &what);
            }
        }
    }
    println!("{scenes} generated scenes at N = {n_scan}: {seen:?}");
    for (what, count) in [
        ("merges", seen.merges),
        ("splits", seen.splits),
        ("one-sided retirements", seen.one_sided_retirements),
        ("edits", seen.edits),
    ] {
        // Without commitments, clusters never separate.
        let least = if what == "splits" && n_scan == 0 {
            0
        } else {
            20
        };
        assert!(count >= least, "too few {what}: {count}");
    }
    assert!(n_scan == 0 || seen.committed_births >= 20, "{seen:?}");
    assert!(seen.tied_commitments as u64 * 100 <= scenes, "{seen:?}");
    seen
}

/// Scenario "Agreement with the single list on generated scenes", at N = 1.
#[test]
fn clusters_agree_with_one_list_at_depth_1() {
    compare_scenes(1, 150);
}

#[test]
fn clusters_agree_with_one_list_at_depth_2() {
    compare_scenes(2, 150);
}

#[test]
fn clusters_agree_with_one_list_at_depth_3() {
    compare_scenes(3, 150);
}

#[test]
fn clusters_agree_with_one_list_without_n_scan_pruning() {
    let seen = compare_scenes(0, 150);
    assert_eq!(seen.splits, 0, "nothing is committed, so nothing separates");
}

// ---------------------------------------------------------------------------
// With a hypothesis limit
// ---------------------------------------------------------------------------

/// Checks what must hold after every scan, for any limit.
fn assert_invariants(forest: &MhtForest<Coasting>, config: &MhtTreeConfig, what: &str) {
    let limit = config.k_best.expect("a limit").get();
    let mut seen = HashSet::new();
    for cluster in forest.clusters() {
        let leaves = cluster.leaves();
        assert!((1..=limit).contains(&leaves.len()), "{what}: list length");
        assert!(leaves.is_sorted_by(|a, b| a.score() >= b.score()), "{what}");
        let histories = leaves.iter().map(|leaf| {
            let window = leaf.window().iter().map(|record| decision(record));
            window.collect::<Vec<_>>()
        });
        let distinct: HashSet<_> = histories.collect();
        assert_eq!(distinct.len(), leaves.len(), "{what}: duplicates");
        for leaf in leaves {
            assert_close(leaf.score(), recorded_terms(leaf, config), what);
        }
        let (nodes, links) = nodes_and_links(leaves);
        assert!(!nodes.is_empty(), "{what}: a cluster about nothing");
        assert!(
            is_connected(&nodes, &links),
            "{what}: two groups in a cluster"
        );
        for node in nodes {
            assert!(seen.insert(node), "{what}: {node:?} is in two clusters");
        }
    }
}

/// The score of a hypothesis, added up from the records of its window.
fn recorded_terms(leaf: &Leaf<Coasting>, config: &MhtTreeConfig) -> f64 {
    let birth = config.birth_density.ln() - config.false_alarm_density.ln();
    let terms = leaf.window().iter().map(|record| {
        let tracks: f64 = record.tracks.iter().map(|track| track.score).sum();
        let labels = record.unassigned.iter();
        let births = labels.filter(|(_, label)| *label != DetectionLabel::FalseAlarm);
        births.fold(tracks, |sum, _| sum + birth)
    });
    terms.sum()
}

/// Grows a set from one node along the links until nothing is added.
fn is_connected(nodes: &HashSet<Node>, links: &[(Node, Node)]) -> bool {
    let mut reached: HashSet<Node> = nodes.iter().copied().take(1).collect();
    loop {
        let before = reached.len();
        for &(a, b) in links {
            if reached.contains(&a) || reached.contains(&b) {
                reached.extend([a, b]);
            }
        }
        if reached.len() == before {
            return reached.len() == nodes.len();
        }
    }
}

#[test]
fn clusters_stay_disjoint_and_ranked_under_a_limit() {
    let (mut merges, mut splits, mut full) = (0, 0, 0);
    for seed in 0..200 {
        let mut rng = StdRng::seed_from_u64(seed);
        let scenario = scenario(&mut rng, 40);
        let k = [2, 3, 5, 8, 20][seed as usize % 5];
        let config = limited(1 + seed as usize % 3, k, scenario.config);
        let mut forest = forest_for(&scenario, config);
        for (index, scan) in scenario.scans.iter().enumerate() {
            let before = cluster_of_tracks(&forest);
            forest.step(&scenario.model, scan, GATE);
            assert_invariants(
                &forest,
                &config,
                &format!("scene {seed}, scan {}", index + 1),
            );
            let after = cluster_of_tracks(&forest);
            merges += usize::from(separates(&after, &before));
            splits += usize::from(separates(&before, &after));
            full += usize::from(list_lengths(&forest).contains(&k));
        }
    }
    println!("{merges} merges, {splits} splits, {full} scans with a full list");
    assert!(merges >= 100 && splits >= 100 && full >= 1000);
}

/// A small fixture of the scalar reference with two tracks that can meet.
fn random_fixture(rng: &mut StdRng) -> Fixture {
    let apart = rng.random_range(3.0..9.0);
    let prior = |name, mean| Prior {
        name,
        mean,
        variance: 1.0,
    };
    let scans = (0..4).map(|scan| {
        let most = if scan == 3 { 1 } else { 2 };
        let detections = (0..rng.random_range(0..=most)).map(|_| {
            let near = [0.0, apart / 2.0, apart][rng.random_range(0..3)];
            near + rng.random_range(-1.5..1.5)
        });
        detections.collect()
    });
    Fixture {
        name: "generated",
        scans: scans.collect(),
        priors: vec![prior("A", 0.0), prior("B", apart)],
        detection_probability: DETECTION_PROB,
        process_variance: 0.5,
        measurement_variance: 0.5,
        false_alarm_density: FALSE_ALARM_DENSITY,
        birth_density: 0.01,
        gate: GATE,
    }
}

/// Scenario "Represented hypotheses are feasible". The key of a hypothesis
/// starts with the committed decisions, so finding it in the enumeration also
/// shows that its window agrees with them.
#[test]
fn hypotheses_kept_under_a_limit_are_in_the_full_enumeration() {
    let mut rng = StdRng::seed_from_u64(11);
    let (mut checked, mut beyond_one_list) = (0, 0);
    for case in 0..60 {
        let scene = scalar_scene(&random_fixture(&mut rng));
        let enumerated: Vec<HashMap<&str, f64>> = scene
            .reference
            .iter()
            .map(|leaves| leaves.iter().map(|l| (l.key.as_str(), l.score)).collect())
            .collect();
        for (k, n_scan) in [2, 3, 5, 8]
            .into_iter()
            .flat_map(|k| [(k, 1), (k, 2), (k, 0)])
        {
            let steps = run_clustered(&scene, n_scan, k);
            for ((outcome, lengths), enumerated) in steps.iter().zip(&enumerated) {
                let what = format!("case {case}, k = {k}, N = {n_scan}");
                assert!(lengths.iter().all(|&length| length <= k), "{what}");
                for (key, score) in outcome.scores() {
                    let expected = enumerated.get(key);
                    let expected = expected.unwrap_or_else(|| panic!("{what}: {key:?}"));
                    assert_close(score, *expected, &what);
                }
                checked += outcome.kept.len();
                beyond_one_list += usize::from(outcome.kept.len() > k);
            }
        }
    }
    println!("{checked} hypotheses, {beyond_one_list} scans with more than k of them");
    assert!(beyond_one_list > 100, "the lists must multiply");
}

// ---------------------------------------------------------------------------
// Separate groups do not influence each other
// ---------------------------------------------------------------------------

/// Several scenes, each on a lane of its own, and all of them in one.
struct Lanewise {
    alone: Vec<Scenario>,
    together: Scenario,
}

impl Lanewise {
    fn new(alone: Vec<Scenario>) -> Self {
        let scans = (0..alone[0].scans.len()).map(|scan| {
            let detections = alone
                .iter()
                .flat_map(|lane| lane.scans[scan].iter().copied());
            detections.collect()
        });
        let together = Scenario {
            model: Lanes {
                max_coasted: alone[0].model.max_coasted,
            },
            config: alone[0].config,
            priors: alone.iter().flat_map(|lane| lane.priors.clone()).collect(),
            scans: scans.collect(),
        };
        Self { alone, together }
    }

    /// Lane of a track of the joint scene and its key in the scene of the lane.
    fn locate(&self, key: TrackKey) -> (usize, TrackKey) {
        let sizes = |size: &dyn Fn(&Scenario) -> usize, mut index: usize| {
            for (lane, scenario) in self.alone.iter().enumerate() {
                match index.checked_sub(size(scenario)) {
                    None => return (lane, index),
                    Some(rest) => index = rest,
                }
            }
            panic!("{key:?} is in no lane")
        };
        match key {
            TrackKey::Prior(index) => {
                let (lane, index) = sizes(&|s| s.priors.len(), index);
                (lane, TrackKey::Prior(index))
            }
            TrackKey::Born { scan, detection } => {
                let (lane, detection) = sizes(&|s| s.scans[scan - 1].len(), detection);
                (lane, TrackKey::Born { scan, detection })
            }
        }
    }

    /// A hypothesis of the joint scene in the keys of its lane.
    fn translate(&self, leaf: &Leaf<Coasting>) -> (HashSet<usize>, Plain) {
        let mut lanes = HashSet::new();
        let mut own = |key| {
            let (lane, key) = self.locate(key);
            lanes.insert(lane);
            key
        };
        let window = leaf.window().iter().map(|record| {
            let scan = record.scan;
            let mut own_detection = |detection| match own(TrackKey::Born { scan, detection }) {
                TrackKey::Born { detection, .. } => detection,
                TrackKey::Prior(_) => unreachable!("a detection"),
            };
            let labels = record.unassigned.iter().map(|&(j, label)| {
                let detection = own_detection(j);
                let started = DetectionLabel::NewTrack(TrackKey::Born { scan, detection });
                let is_alarm = label == DetectionLabel::FalseAlarm;
                (detection, if is_alarm { label } else { started })
            });
            let labels = labels.collect();
            let events: Vec<_> = (record.tracks.iter())
                .map(|track| match track.event {
                    TrackEvent::Missed => TrackEvent::Missed,
                    TrackEvent::Detected(j) => TrackEvent::Detected(own_detection(j)),
                })
                .collect();
            let keys = record.tracks.iter().map(|track| own(track.key));
            (keys.zip(events).collect(), labels)
        });
        let window: Vec<Decision> = window.collect();
        let tracks = values(leaf.tracks()).into_iter();
        let tracks = tracks.map(|(key, mut state)| {
            state.mean.lane = 0;
            (own(key), state)
        });
        let tracks = tracks.collect();
        (lanes, (window, leaf.score(), tracks))
    }
}

/// History, score and current tracks of a hypothesis.
type Plain = (Vec<Decision>, f64, Tracks);

fn plain(leaf: &Leaf<Coasting>) -> Plain {
    let window = leaf.window().iter().map(|record| decision(record));
    let mut tracks = values(leaf.tracks());
    for (_, state) in &mut tracks {
        state.mean.lane = 0;
    }
    (window.collect(), leaf.score(), tracks)
}

fn plain_clusters(forest: &MhtForest<Coasting>) -> Vec<Vec<Plain>> {
    let clusters = forest.clusters().iter();
    clusters
        .map(|cluster| cluster.leaves().iter().map(plain).collect())
        .collect()
}

/// The clusters of the joint scene, by lane. Fails if one spans two lanes.
fn clusters_by_lane(scene: &Lanewise, forest: &MhtForest<Coasting>) -> Vec<Vec<Vec<Plain>>> {
    let mut by_lane = vec![Vec::new(); scene.alone.len()];
    for cluster in forest.clusters() {
        let mut lanes = HashSet::new();
        let leaves = cluster.leaves().iter().map(|leaf| {
            let (own, leaf) = scene.translate(leaf);
            lanes.extend(own);
            leaf
        });
        let leaves: Vec<Plain> = leaves.collect();
        assert_eq!(lanes.len(), 1, "a cluster spans lanes {lanes:?}");
        by_lane[lanes.into_iter().next().expect("one lane")].push(leaves);
    }
    by_lane
}

/// With the same limit, every group gets bit for bit the clusters that it has
/// when it is processed alone.
#[test]
fn separate_groups_do_not_influence_each_other_under_a_limit() {
    for seed in 0..40 {
        let mut rng = StdRng::seed_from_u64(seed);
        let k = [2, 5, 10][seed as usize % 3];
        let config = limited(1 + seed as usize % 3, k, base_config(0.01));
        let lanes = (0..4).map(|lane| {
            let mut scenario = scenario(&mut rng, 20);
            scenario.model.max_coasted = 2;
            scenario.config = config;
            let positions = scenario.scans.iter_mut().flatten();
            for position in positions.chain(&mut scenario.priors) {
                position.lane = lane;
            }
            scenario
        });
        let scene = Lanewise::new(lanes.collect());
        let mut together = forest_for(&scene.together, config);
        let mut alone: Vec<_> = scene.alone.iter().map(|s| forest_for(s, config)).collect();
        for scan in 0..scene.together.scans.len() {
            together.step(&scene.together.model, &scene.together.scans[scan], GATE);
            let by_lane = clusters_by_lane(&scene, &together);
            let mut committed = 0.0;
            for (lane, forest) in alone.iter_mut().enumerate() {
                let scenario = &scene.alone[lane];
                forest.step(&scenario.model, &scenario.scans[scan], GATE);
                let what = format!("seed {seed}, scan {}, lane {lane}", scan + 1);
                assert_eq!(by_lane[lane], plain_clusters(forest), "{what}");
                committed += forest.committed_score();
            }
            assert_close(together.committed_score(), committed, "committed score");
        }
    }
}

/// One track among false alarms, without births. Every hypothesis list of such
/// a group concerns the track alone, so splitting never multiplies it and the
/// limit cuts exactly where it cuts in a tree of the group.
fn single_target(rng: &mut StdRng, lane: usize, config: MhtTreeConfig) -> Scenario {
    let scans = (0..15).map(|_| {
        let count = rng.random_range(0..=3);
        let detections = (0..count).map(|_| Position {
            lane,
            z: rng.random_range(-3.0..3.0),
        });
        detections.collect()
    });
    Scenario {
        model: Lanes {
            max_coasted: usize::MAX,
        },
        config,
        scans: scans.collect(),
        priors: vec![Position { lane, z: 0.0 }],
    }
}

/// Every group gets the hypotheses that [`MhtTree`] keeps for it alone with the
/// same limit, while one tree for the whole scene would share the limit.
#[test]
fn separate_groups_equal_one_tree_each_under_a_limit() {
    let mut cut = 0;
    for seed in 0..60 {
        let mut rng = StdRng::seed_from_u64(seed);
        let k = [2, 5, 20][seed as usize % 3];
        let config = limited(1 + seed as usize % 3, k, base_config(0.0));
        let lanes = (0..5).map(|lane| single_target(&mut rng, lane, config));
        let scene = Lanewise::new(lanes.collect());
        let mut together = forest_for(&scene.together, config);
        let trees = scene.alone.iter().map(|lane| {
            MhtTree::new(config, initial_states(&lane.priors)).expect("valid configuration")
        });
        let mut trees: Vec<MhtTree<Coasting>> = trees.collect();
        let mut committed = vec![0.0; trees.len()];
        for scan in 0..scene.together.scans.len() {
            together.step(&scene.together.model, &scene.together.scans[scan], GATE);
            let by_lane = clusters_by_lane(&scene, &together);
            for (lane, tree) in trees.iter_mut().enumerate() {
                let what = format!("seed {seed}, scan {}, lane {lane}", scan + 1);
                let scenario = &scene.alone[lane];
                if let Some(record) = tree.step(&scenario.model, &scenario.scans[scan], GATE) {
                    committed[lane] += record.tracks.iter().map(|t| t.score).sum::<f64>();
                }
                assert_lane_equals_tree(&by_lane[lane], tree, committed[lane], &what);
                cut += usize::from(tree.leaves().len() == k);
            }
        }
    }
    assert!(cut > 1000, "the limit must matter: {cut}");
}

/// Compares the list of the lane's track with the tree. All other clusters of
/// the lane are detections that every hypothesis calls a false alarm.
fn assert_lane_equals_tree(
    clusters: &[Vec<Plain>],
    tree: &MhtTree<Coasting>,
    committed: f64,
    what: &str,
) {
    let has_track = |list: &&Vec<Plain>| !list[0].2.is_empty();
    let (with_track, alarms): (Vec<_>, Vec<_>) = clusters.iter().partition(has_track);
    assert_eq!(with_track.len(), 1, "{what}: one track");
    assert!(alarms.iter().all(|list| list.len() == 1), "{what}: alarms");
    assert_eq!(with_track[0].len(), tree.leaves().len(), "{what}: kept");
    for ((window, score, tracks), leaf) in with_track[0].iter().zip(tree.leaves()) {
        let (expected_window, expected_score, expected_tracks) = plain(leaf);
        assert_close(committed + score, expected_score, what);
        assert_eq!(*tracks, expected_tracks, "{what}: tracks");
        // The older scans of the window have the same track events. Its false
        // alarms can be in a cluster of their own.
        let events = window.iter().map(|(events, _)| events);
        assert!(
            events.eq(expected_window.iter().map(|(events, _)| events)),
            "{what}"
        );
    }
}

// ---------------------------------------------------------------------------
// Repeatability
// ---------------------------------------------------------------------------

/// Scenario "Repeated runs with merging and splitting clusters agree". Objects
/// on both sides of a detection, at the same distance, give tied scores.
#[test]
fn repeated_runs_give_the_same_clusters_in_the_same_order() {
    let config = limited(2, 6, base_config(0.03));
    let model = Lanes { max_coasted: 3 };
    let scans: Vec<Vec<Position>> = (0..24)
        .map(|scan| {
            let apart = [6.0, 4.0, 2.0, 0.0, 2.0, 4.0][scan % 6];
            let positions = [-apart, apart, 0.0].into_iter();
            positions.map(|z| Position { lane: 0, z }).collect()
        })
        .collect();
    let run = || {
        let mut forest = MhtForest::new(config, vec![]).expect("valid configuration");
        let step = |scan: &Vec<Position>| {
            let committed = forest
                .step(&model, scan, GATE)
                .map(|record| decision(&record));
            (
                committed,
                plain_clusters(&forest),
                cluster_of_tracks(&forest),
            )
        };
        scans.iter().map(step).collect::<Vec<_>>()
    };
    let first = run();
    let mut tied = 0;
    let (mut merges, mut splits) = (0, 0);
    for pair in first.windows(2) {
        merges += usize::from(separates(&pair[1].2, &pair[0].2));
        splits += usize::from(separates(&pair[0].2, &pair[1].2));
        for list in &pair[1].1 {
            tied += list
                .windows(2)
                .filter(|w| w[0].1 - w[1].1 <= TIE_TOLERANCE)
                .count();
        }
    }
    println!("{tied} ties, {merges} merges, {splits} splits");
    assert!(tied > 0 && merges > 0 && splits > 0, "the case must occur");
    for _ in 0..5 {
        assert_eq!(run(), first);
    }
}
