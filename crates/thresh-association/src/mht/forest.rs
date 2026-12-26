//! Clustered MHT: one list of hypotheses per independent group of tracks and
//! detections.
//!
//! [`MhtForest::step`] processes one scan in these phases:
//!
//! 1. Predict every distinct track state and evaluate its gated detections.
//! 2. Group the clusters whose gates contain the same detection.
//! 3. Merge the lists of each group into its k best combinations.
//! 4. Take each merged list through the scan, as
//!    [`MhtTree`](super::MhtTree) does with its only list.
//! 5. Split each list into the groups that its remaining decisions link.
//! 6. Join what the groups committed into one record for the scene.
//!
//! # Why this gives the hypotheses of one list
//!
//! Without a hypothesis limit, the combinations of one hypothesis per cluster
//! are the hypotheses that one list for the scene would hold.
//!
//! - Whether an assignment is feasible depends on the history of the track, and
//!   on the detection being used only once. Groups share neither tracks nor
//!   detections, so any choice for one goes with any choice for another.
//! - A score is a sum in which each term depends on one track or one detection.
//!   The best combination therefore consists of the best hypothesis of each
//!   cluster, and what the groups commit is what the scene commits.
//!
//! With a limit, the lists keep the best hypotheses of each cluster, and their
//! combinations can include some that one list had already discarded.

use super::cluster::{MhtCluster, join_records, merge, split};
use super::kbest::AssignmentSolver;
use super::scan::ScanWork;
use super::tree::{Leaf, MhtTreeConfig, ScanRecord, TrackKey, TrackModel, edit_states};
use crate::jpda::{find_root, union_sets};
use std::rc::Rc;

/// Multi-hypothesis tracking with one list of hypotheses per cluster.
///
/// # Clusters
///
/// A cluster is a set of tracks and of detections that are not committed yet,
/// with a ranked list of hypotheses about them. No track and no detection is in
/// two clusters. A global hypothesis is one hypothesis from every cluster. Its
/// score is [`committed_score`](Self::committed_score) plus the scores of its
/// parts, and the best one consists of the first hypothesis of every cluster.
///
/// Clusters merge when a detection lies in the gates of tracks of both, in any
/// of their hypotheses. They separate as soon as no remaining hypothesis links
/// them by an assignment. Lying in the same gate does not hold them together.
///
/// # Relation to `MhtTree`
///
/// Without a hypothesis limit, the global hypotheses, their scores and the
/// committed decisions are those of an [`MhtTree`](super::MhtTree) with the
/// same configuration, for every N-scan depth. Where the best score is tied
/// they can commit different members of the tie. Scores are assumed not to
/// overflow: a tree drops a hypothesis whose score for the whole scene is not
/// finite, while the clusters can still hold its parts.
///
/// With a limit, [`k_best`](MhtTreeConfig::k_best) applies to each cluster, so
/// separate groups do not compete for places. The result is usually at least as
/// good as with one list, but that is not guaranteed.
///
/// # Ranking and ties
///
/// Processing the same scans again gives the same clusters and hypotheses in
/// the same order. The order among scores that are equal up to rounding is
/// repeatable but arbitrary.
///
/// # Storage
///
/// Between scans, each cluster holds the current track states of its hypotheses
/// and one record for each of their uncommitted scans: at most
/// `k_best * n_scan` records. Every cluster contains a track or a detection that
/// is current or in one of these records, which bounds their number.
///
/// # Limits
///
/// A group of targets that share detections is one cluster and has one list, so
/// its ambiguities compete as in [`MhtTree`](super::MhtTree). Wide gates or dense
/// clutter can connect most of a scene.
///
/// A merge keeps the best combinations of the parents. It does not look ahead at
/// the new scan, so a combination that would have had a kept child can be lost.
///
/// The time per scan is that of an [`MhtTree`](super::MhtTree) for each group.
#[derive(Debug)]
pub struct MhtForest<S> {
    config: MhtTreeConfig,
    /// Number of scans processed.
    scan: usize,
    clusters: Vec<MhtCluster<S>>,
    committed_score: f64,
    solver: AssignmentSolver,
}

/// Clusters that compete for detections, and those detections. Both in
/// ascending order.
#[derive(Debug, Default)]
struct Group {
    clusters: Vec<usize>,
    detections: Vec<usize>,
}

impl<S> MhtForest<S> {
    /// Creates a forest with one cluster for each of the `initial` tracks, which
    /// become [`TrackKey::Prior`] 0, 1 and so on.
    ///
    /// # Errors
    ///
    /// If [`MhtTreeConfig::validate`] rejects the configuration.
    pub fn new(config: MhtTreeConfig, initial: Vec<S>) -> Result<Self, String> {
        config.validate()?;
        let clusters = initial.into_iter().enumerate().map(|(index, state)| {
            let only = Leaf {
                score: 0.0,
                tracks: vec![(TrackKey::Prior(index), Rc::new(state))],
                window: Vec::new(),
            };
            MhtCluster { leaves: vec![only] }
        });
        Ok(Self {
            config,
            scan: 0,
            clusters: clusters.collect(),
            committed_score: 0.0,
            solver: AssignmentSolver::default(),
        })
    }

    /// Processes one scan. Returns the scan it committed for the whole scene:
    /// scan t − N for every scan t > N, also if nothing happened in it.
    ///
    /// The gate and scans without detections are treated as in
    /// [`MhtTree::step`](super::MhtTree::step).
    pub fn step<M: TrackModel<State = S>>(
        &mut self,
        model: &M,
        detections: &[M::Detection],
        gate: Option<f64>,
    ) -> Option<ScanRecord<S>> {
        self.scan += 1;
        let mut work = ScanWork::new(model, detections, self.scan, &self.config, gate);
        let groups = group_by_gates(&mut work, &self.clusters, detections.len());
        let birth = self.config.birth_score().unwrap_or(0.0);
        let mut committed = Vec::new();
        let mut clusters = Vec::new();
        for group in &groups {
            let members = group.clusters.iter().map(|&c| self.clusters[c].leaves());
            let lists: Vec<&[Leaf<S>]> = members.collect();
            let merged;
            let parents = if let [only] = lists[..] {
                only
            } else {
                merged = merge(&lists, self.config.k_best);
                &merged
            };
            let (children, record) = work.advance(parents, &group.detections, &mut self.solver);
            committed.extend(record);
            clusters.extend(split(children, birth));
        }
        // The old clusters live until here, as `ScanWork` requires.
        self.clusters = clusters;

        let due = self.config.committed_by(self.scan)?;
        let record = join_records(due, &committed.iter().collect::<Vec<_>>());
        self.committed_score += record.score(birth);
        Some(record)
    }

    /// The clusters after the last scan. Empty if there is no track and no
    /// detection in the window.
    pub fn clusters(&self) -> &[MhtCluster<S>] {
        &self.clusters
    }

    /// Number of scans processed.
    pub fn scan(&self) -> usize {
        self.scan
    }

    /// What the committed scans add to the score of every global hypothesis.
    pub fn committed_score(&self) -> f64 {
        self.committed_score
    }

    /// Replaces the current state of a track in every hypothesis that holds it.
    ///
    /// `f` runs once per distinct state. Records of past scans keep the states
    /// they had. Returns whether any hypothesis holds the track.
    pub fn edit_track(&mut self, key: TrackKey, f: impl FnMut(&S) -> S) -> bool {
        let leaves = self.clusters.iter_mut().flat_map(|c| &mut c.leaves);
        edit_states(leaves, key, f)
    }
}

/// Predicts the tracks of all clusters and groups the clusters that have a
/// detection in common. A detection in no gate forms a group alone. The groups
/// are ordered by their first cluster, then by their first detection.
fn group_by_gates<M: TrackModel>(
    work: &mut ScanWork<'_, M>,
    clusters: &[MhtCluster<M::State>],
    detections: usize,
) -> Vec<Group> {
    // Clusters first, then detections.
    let mut links: Vec<usize> = (0..clusters.len() + detections).collect();
    for (index, cluster) in clusters.iter().enumerate() {
        let predictions = work.predict(cluster.leaves());
        for detection in work.gated_detections(predictions) {
            union_sets(&mut links, index, clusters.len() + detection);
        }
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut group_of_root = vec![None; links.len()];
    for node in 0..links.len() {
        let root = find_root(&mut links, node);
        let group = *group_of_root[root].get_or_insert_with(|| {
            groups.push(Group::default());
            groups.len() - 1
        });
        match node.checked_sub(clusters.len()) {
            None => groups[group].clusters.push(node),
            Some(detection) => groups[group].detections.push(detection),
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::super::test_model::{BASE, Scalar, Walk, assert_near, long_run, pruned};
    use super::super::tree::{DetectionLabel, TrackEvent};
    use super::*;
    use std::collections::HashSet;

    const GATE: Option<f64> = Some(9.0);

    fn forest(config: MhtTreeConfig, initial: Vec<Scalar>) -> MhtForest<Scalar> {
        MhtForest::new(config, initial).expect("valid configuration")
    }

    fn with_births(birth_density: f64, config: MhtTreeConfig) -> MhtTreeConfig {
        MhtTreeConfig {
            birth_density,
            ..config
        }
    }

    fn list_lengths(forest: &MhtForest<Scalar>) -> Vec<usize> {
        let clusters = forest.clusters().iter();
        clusters.map(|cluster| cluster.leaves().len()).collect()
    }

    fn all_leaves(forest: &MhtForest<Scalar>) -> impl Iterator<Item = &Leaf<Scalar>> {
        forest.clusters().iter().flat_map(MhtCluster::leaves)
    }

    #[test]
    fn an_invalid_configuration_is_rejected() {
        let config = MhtTreeConfig {
            detection_prob: 1.5,
            ..BASE
        };
        let error = MhtForest::<Scalar>::new(config, vec![]).unwrap_err();
        assert!(error.contains("detection_prob"), "{error}");
    }

    #[test]
    fn every_prior_track_starts_a_cluster() {
        let model = Walk::default();
        let forest = forest(BASE, model.priors(&[(0.0, 1.0), (0.0, 1.0), (50.0, 1.0)]));
        let keys = all_leaves(&forest).map(|leaf| leaf.tracks()[0].0);
        assert_eq!(keys.collect::<Vec<_>>(), [0, 1, 2].map(TrackKey::Prior));
        assert_eq!(list_lengths(&forest), [1, 1, 1]);
        assert_eq!((forest.scan(), forest.committed_score()), (0, 0.0));
    }

    #[test]
    fn every_scan_that_is_due_is_committed_even_without_tracks_and_detections() {
        let model = Walk::default();
        let mut forest = forest(pruned(2, 0, BASE), vec![]);
        for scan in 1..=4 {
            let committed = forest.step(&model, &[], GATE);
            let committed = committed.map(|record| {
                assert!(record.tracks.is_empty() && record.unassigned.is_empty());
                record.scan
            });
            assert_eq!(committed, [None, None, Some(1), Some(2)][scan - 1]);
            assert!(forest.clusters().is_empty());
            assert_eq!(forest.scan(), scan);
        }
    }

    /// Lone false alarms, and a track that every hypothesis retired, stay until
    /// the last scan that mentions them is committed.
    #[test]
    fn a_cluster_disappears_when_its_last_decision_is_committed() {
        let model = Walk {
            max_coasted: 1,
            ..Walk::default()
        };
        let mut forest = forest(pruned(2, 0, BASE), model.priors(&[(0.0, 1.0)]));
        // The track misses scan 1 and retires. The detections are far away.
        let scans: [&[f64]; 4] = [&[90.0, 70.0], &[50.0], &[], &[]];
        let (alarm, miss) = (DetectionLabel::FalseAlarm, 0.1_f64.ln());
        let expected = [
            (3, None),
            (4, None),
            (1, Some((1, vec![(0, alarm), (1, alarm)]))),
            (0, Some((0, vec![(0, alarm)]))),
        ];
        for (scan, (clusters, committed)) in scans.into_iter().zip(expected) {
            let record = forest.step(&model, scan, GATE);
            let record = record.map(|record| (record.tracks.len(), record.unassigned));
            assert_eq!(record, committed);
            assert_eq!(forest.clusters().len(), clusters);
        }
        assert_near(forest.committed_score(), miss);
    }

    #[test]
    fn the_committed_record_covers_all_clusters_in_order() {
        let model = Walk::default();
        let config = with_births(0.02, pruned(1, 0, BASE));
        let mut forest = forest(config, model.priors(&[(50.0, 1.0), (0.0, 1.0)]));
        let first = [90.0, 50.1, 0.1];
        assert!(forest.step(&model, &first, GATE).is_none());
        let committed = forest.step(&model, &[90.1, 50.0, 0.0], GATE);
        let committed = committed.expect("scan 1 is due");
        let tracks = committed
            .tracks
            .iter()
            .map(|track| (track.key, track.event));
        let expected = [
            (TrackKey::Prior(0), TrackEvent::Detected(1)),
            (TrackKey::Prior(1), TrackEvent::Detected(2)),
        ];
        assert_eq!(tracks.collect::<Vec<_>>(), expected);
        let key = TrackKey::Born {
            scan: 1,
            detection: 0,
        };
        assert_eq!(committed.unassigned, [(0, DetectionLabel::NewTrack(key))]);
        let terms: f64 = committed.tracks.iter().map(|track| track.score).sum();
        assert_near(forest.committed_score(), terms + (0.02_f64 / 0.05).ln());
    }

    /// `mht-tracking` scenario "A small limit covers the first scan of a large
    /// scene".
    #[test]
    fn a_limit_of_two_covers_every_birth_of_a_first_scan() {
        let detections: Vec<f64> = (0..60).map(|j| f64::from(j) * 100.0).collect();
        let model = Walk::default();
        let mut forest = forest(with_births(0.005, pruned(3, 2, BASE)), vec![]);
        forest.step(&model, &detections, GATE);
        assert_eq!(forest.clusters().len(), 60);
        for (detection, cluster) in forest.clusters().iter().enumerate() {
            let key = TrackKey::Born { scan: 1, detection };
            let mut tracks = cluster.leaves().iter().flat_map(Leaf::tracks);
            assert!(tracks.any(|(held, _)| *held == key), "{key:?}");
        }
    }

    #[test]
    fn an_unusable_detection_adds_nothing_to_a_score() {
        let model = Walk::default();
        let priors = [(0.0, 1.0), (4.0, 1.0)];
        let scores = |extra: &[f64]| {
            let mut forest = forest(with_births(0.02, BASE), model.priors(&priors));
            for z in [2.1, 3.0] {
                forest.step(&model, &[extra, &[z]].concat(), None);
            }
            let lists = forest.clusters().iter().map(MhtCluster::leaves);
            let lists = lists.map(|list| list.iter().map(Leaf::score).collect());
            lists.collect::<Vec<Vec<f64>>>()
        };
        let clean = scores(&[]);
        assert_eq!(clean.len(), 1);
        for extra in [f64::NAN, f64::INFINITY] {
            let mut lists = scores(&[extra]);
            // One cluster per scan for the unusable detection.
            let (lone, other): (Vec<_>, Vec<_>) = lists.drain(..).partition(|list| list.len() == 1);
            assert_eq!(lone, [[0.0], [0.0]]);
            assert_eq!(other, clean);
        }
    }

    #[test]
    fn edit_track_changes_one_track_once_per_distinct_state() {
        let model = Walk::default();
        let mut forest = forest(BASE, model.priors(&[(0.0, 1.0), (4.0, 1.0), (90.0, 1.0)]));
        forest.step(&model, &[2.1, 90.0], GATE);
        forest.step(&model, &[3.0, 90.0], GATE);
        let means = |forest: &MhtForest<Scalar>, key: TrackKey| -> Vec<f64> {
            let tracks = all_leaves(forest).flat_map(Leaf::tracks);
            let states = tracks.filter(|(held, _)| *held == key);
            states.map(|(_, state)| state.mean).collect()
        };
        let keys = [0, 1, 2].map(TrackKey::Prior);
        let before = keys.map(|key| means(&forest, key));
        let mut edits = 0;
        let edited = forest.edit_track(keys[1], |state| {
            edits += 1;
            model.state(state.mean + 100.0, state.variance, state.coasted)
        });
        assert!(edited);
        assert_eq!(edits, 4, "hit or missed, twice");
        assert_eq!(means(&forest, keys[0]), before[0]);
        assert_eq!(means(&forest, keys[2]), before[2]);
        let shifted: Vec<f64> = before[1].iter().map(|mean| mean + 100.0).collect();
        assert_eq!(means(&forest, keys[1]), shifted);
        assert!(!forest.edit_track(TrackKey::Prior(3), |_| unreachable!("no leaf holds it")));
    }

    // -- storage and cost ---------------------------------------------------

    /// The limit acts on the parents of a merge. Without it, the second scan
    /// would solve one problem for each of the 9 combinations of the two lists.
    #[test]
    fn merged_lists_are_limited_before_the_scan_is_expanded() {
        const K: usize = 3;
        let model = Walk::default();
        let priors = model.priors(&[(0.0, 1.0), (8.0, 1.0)]);
        let mut forest = forest(pruned(3, K, BASE), priors);
        forest.step(&model, &[0.1, 0.4, 7.8, 8.2], GATE);
        assert_eq!(list_lengths(&forest), [K, K]);

        let solved = forest.solver.solutions();
        // Between the two tracks, inside the gates of both.
        let detections = [4.0];
        forest.step(&model, &detections, GATE);

        let solved = forest.solver.solutions() - solved;
        assert!(solved <= K + K * detections.len(), "{solved} solutions");
    }

    fn current_states(forest: &MhtForest<Scalar>) -> HashSet<*const Scalar> {
        let tracks = all_leaves(forest).flat_map(Leaf::tracks);
        tracks.map(|(_, state)| Rc::as_ptr(state)).collect()
    }

    /// Checks what is stored after a scan. Returns the number of live states.
    fn assert_storage(forest: &MhtForest<Scalar>, model: &Walk, records: usize) -> usize {
        let mut states = current_states(forest);
        let mut nodes = HashSet::new();
        for cluster in forest.clusters() {
            let window = cluster.leaves().iter().flat_map(Leaf::window);
            let stored: HashSet<_> = window.clone().map(Rc::as_ptr).collect();
            assert!(stored.len() <= records, "{} records", stored.len());
            for record in window {
                let scan = record.scan;
                assert!(scan <= forest.scan() && scan + 3 > forest.scan());
                states.extend(record.tracks.iter().map(|track| Rc::as_ptr(&track.state)));
                nodes.extend(record.tracks.iter().map(|track| track.key));
                let labels = record.unassigned.iter();
                nodes.extend(labels.map(|&(detection, _)| TrackKey::Born { scan, detection }));
            }
        }
        assert!(forest.clusters().len() <= nodes.len());
        // Nothing outlives the leaves and records that can be reached.
        assert_eq!(model.live.get(), states.len());
        model.live.get()
    }

    /// `mht-tracking` scenario "Storage does not grow with time".
    #[test]
    fn storage_does_not_grow_with_time() {
        const N: usize = 3;
        const K: usize = 20;
        // Two groups that never meet, and three detections in each.
        let model = Walk::default();
        let priors = [(0.0, 1.0), (4.0, 1.0), (500.0, 1.0), (504.0, 1.0)];
        let mut forest = forest(pruned(N, K, BASE), model.priors(&priors));
        let mut live = Vec::new();
        for near in long_run() {
            let detections = [near, near.map(|z| z + 500.0)].concat();
            forest.step(&model, &detections, GATE);
            assert!(list_lengths(&forest).iter().all(|&length| length <= K));
            live.push(assert_storage(&forest, &model, K * N));
        }
        let (early, late) = live.split_at(live.len() / 2);
        assert!(late.iter().max() <= early.iter().max(), "{live:?}");
        drop(forest);
        assert_eq!(model.live.get(), 0);
    }

    #[test]
    fn storage_and_cost_are_bounded_when_tracks_are_born_and_retired() {
        const N: usize = 3;
        const K: usize = 15;
        let model = Walk {
            max_coasted: 2,
            ..Walk::default()
        };
        let config = with_births(0.04, pruned(N, K, BASE));
        let mut forest = forest(config, vec![]);
        for detections in long_run() {
            let states = current_states(&forest).len();
            let clusters = forest.clusters().len();
            let solved = forest.solver.solutions();
            for counter in [&model.predictions, &model.misses, &model.births] {
                counter.set(0);
            }

            drop(forest.step(&model, &detections, GATE));

            assert_eq!(model.predictions.get(), states, "one per distinct state");
            assert!(model.misses.get() <= states);
            assert_eq!(model.births.get(), detections.len());
            // At most `K` parents per group with a cluster, and one for a lone
            // detection.
            let parents = K * clusters + detections.len();
            let solved = forest.solver.solutions() - solved;
            assert!(solved <= parents + K * detections.len(), "{solved}");
            assert_storage(&forest, &model, K * N);
        }
    }
}
