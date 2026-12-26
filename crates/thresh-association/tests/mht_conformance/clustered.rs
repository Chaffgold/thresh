//! Conformance of [`MhtForest`] with the exhaustive reference.

use super::support::mht_fixtures::{c7_two_separate_groups, c8_meeting_groups, c9_joining_birth};
use super::*;

// ---------------------------------------------------------------------------
// The global hypotheses that a forest represents
// ---------------------------------------------------------------------------

/// One hypothesis from every cluster, put together independently of the code
/// that merges clusters.
pub(super) struct Global<S> {
    pub(super) score: f64,
    pub(super) tracks: Vec<(TrackKey, Rc<S>)>,
    /// One record per scan of the window. Clusters can be younger than it, and
    /// a scene can have no cluster at all.
    pub(super) window: Vec<ScanRecord<S>>,
}

/// Every combination. The first one takes the first hypothesis of each cluster.
pub(super) fn combinations<S>(forest: &MhtForest<S>, committed: usize) -> Vec<Global<S>> {
    let mut picks: Vec<Vec<&Leaf<S>>> = vec![Vec::new()];
    for cluster in forest.clusters() {
        let extend = |pick: &Vec<_>, leaf| pick.iter().copied().chain([leaf]).collect();
        picks = picks
            .iter()
            .flat_map(|pick| cluster.leaves().iter().map(move |leaf| extend(pick, leaf)))
            .collect();
    }
    let scans = committed + 1..=forest.scan();
    let combine = |parts: &Vec<&Leaf<S>>| {
        let own: f64 = parts.iter().map(|leaf| leaf.score()).sum();
        let tracks = parts.iter().flat_map(|leaf| leaf.tracks());
        let mut tracks: Vec<_> = tracks.map(|(k, state)| (*k, Rc::clone(state))).collect();
        tracks.sort_by_key(|(key, _)| *key);
        Global {
            score: forest.committed_score() + own,
            tracks,
            window: scans.clone().map(|scan| joined(scan, parts)).collect(),
        }
    };
    picks.iter().map(combine).collect()
}

/// Everything that the parts decided in one scan.
fn joined<S>(scan: usize, parts: &[&Leaf<S>]) -> ScanRecord<S> {
    let records = parts.iter().flat_map(|leaf| leaf.window());
    let records: Vec<_> = records.filter(|record| record.scan == scan).collect();
    let mut tracks: Vec<_> = records
        .iter()
        .flat_map(|r| r.tracks.iter().cloned())
        .collect();
    tracks.sort_by_key(|track| track.key);
    let mut unassigned: Vec<_> = records.iter().flat_map(|r| r.unassigned.clone()).collect();
    unassigned.sort_by_key(|(detection, _)| *detection);
    ScanRecord {
        scan,
        tracks,
        unassigned,
    }
}

pub(super) fn list_lengths<S>(forest: &MhtForest<S>) -> Vec<usize> {
    let lists = forest.clusters().iter();
    lists.map(|cluster| cluster.leaves().len()).collect()
}

/// `config` with both limits. Zero means no limit.
pub(super) fn limited(n_scan: usize, k_best: usize, config: MhtTreeConfig) -> MhtTreeConfig {
    MhtTreeConfig {
        n_scan: NonZeroUsize::new(n_scan),
        k_best: NonZeroUsize::new(k_best),
        ..config
    }
}

// ---------------------------------------------------------------------------
// Against the exhaustive reference
// ---------------------------------------------------------------------------

/// Runs all scans of a fixture. `n_scan` and `k_best` are off when zero.
/// Returns the global hypotheses and the lengths of the lists after each scan.
pub(super) fn run_clustered<const N: usize, const M: usize>(
    scene: &Scene<N, M>,
    n_scan: usize,
    k_best: usize,
) -> Vec<(Outcome, Vec<usize>)> {
    let config = limited(n_scan, k_best, scene.config);
    let priors = scene.priors.iter();
    let priors = priors.map(|&(mean, covariance)| scene.filter.estimate(mean, covariance));
    let mut forest = MhtForest::new(config, priors.collect()).expect("valid configuration");
    let mut committed: Vec<String> = Vec::new();
    let steps = scene.scans.iter().map(|scan| {
        if let Some(record) = forest.step(&scene.filter, scan, scene.gate) {
            committed.push(scene.render_scan(&record));
            assert_eq!(record.scan, committed.len(), "scans are committed in order");
        }
        let outcome = clustered_outcome(scene, &forest, &committed);
        (outcome, list_lengths(&forest))
    });
    steps.collect()
}

fn clustered_outcome<const N: usize, const M: usize>(
    scene: &Scene<N, M>,
    forest: &MhtForest<Estimate<N>>,
    committed: &[String],
) -> Outcome {
    let globals = combinations(forest, committed.len());
    let best_tracks = globals[0].tracks.iter().map(|(key, _)| *key).collect();
    let best_score = globals[0].score;
    let mut kept: Vec<Kept> = globals
        .iter()
        .map(|global| {
            let window = global.window.iter().map(|record| scene.render_scan(record));
            let scans: Vec<String> = committed.iter().cloned().chain(window).collect();
            Kept {
                key: scans.join(SCAN_SEPARATOR),
                score: global.score,
            }
        })
        .collect();
    // The first hypotheses of the clusters are the best one of the scene. The
    // sort is stable, so it stays first even if another one scores the same.
    let highest = kept
        .iter()
        .map(|leaf| leaf.score)
        .fold(best_score, f64::max);
    assert!(highest - best_score <= 1e-12 * highest.abs(), "best first");
    kept[1..].sort_by(|a, b| b.score.total_cmp(&a.score));
    Outcome {
        kept,
        committed: committed.to_vec(),
        best_tracks,
    }
}

/// Compares every scan with the reference and pins the number of global
/// hypotheses. Returns the lengths of the lists, longest first.
fn assert_clusters_conform<const N: usize, const M: usize>(
    scene: &Scene<N, M>,
    n_scan: usize,
    counts: &[usize],
) -> Vec<Vec<usize>> {
    let depth = (n_scan > 0).then_some(n_scan);
    let native = run_clustered(scene, n_scan, 0);
    let reference = replay_n_scan(&scene.reference, depth);
    let single = scene.run(depth, None);
    assert_eq!(native.len(), reference.len());
    let mut worst: f64 = 0.0;
    let scans = native.iter().zip(&reference).zip(&single);
    for (index, (((native, _), reference), single)) in scans.enumerate() {
        let what = format!(
            "clustered {} at N = {depth:?}, scan {}",
            scene.name,
            index + 1
        );
        worst = worst.max(assert_scan_conforms(native, reference, &what));
        assert_eq!(native.best_tracks, single.best_tracks, "{what}: tracks");
    }
    let kept: Vec<usize> = native
        .iter()
        .map(|(outcome, _)| outcome.kept.len())
        .collect();
    assert_eq!(kept, counts, "{} at {depth:?}", scene.name);
    println!(
        "clustered {} at N = {depth:?}: maximum residual {worst:e}",
        scene.name
    );
    let lengths = native.into_iter().map(|(_, mut lengths)| {
        lengths.sort_unstable_by(|a, b| b.cmp(a));
        lengths
    });
    lengths.collect()
}

/// Scenario "Conformance with the exhaustive reference", with the counts that
/// the single list has.
#[test]
fn clusters_conform_for_c1_to_c5_at_each_depth() {
    let counts = [
        [[3, 9, 27], [3, 9, 51], [3, 7, 13], [6, 20, 185], [3, 9, 9]],
        [[3, 3, 3], [3, 3, 5], [3, 3, 2], [6, 3, 6], [3, 3, 1]],
        [[3, 9, 9], [3, 9, 17], [3, 7, 4], [6, 20, 30], [3, 9, 3]],
    ];
    let scenes = short_scenes();
    for (n_scan, counts) in counts.iter().enumerate() {
        for (scene, counts) in scenes.iter().zip(counts) {
            assert_clusters_conform(scene, n_scan, counts);
        }
    }
}

#[test]
fn clusters_conform_for_c6_at_each_depth() {
    let scene = scalar_scene(&c6_five_scans());
    for (n_scan, counts) in [
        [3, 9, 27, 81, 243],
        [3, 3, 3, 3, 3],
        [3, 9, 9, 9, 9],
        [3, 9, 27, 27, 27],
    ]
    .iter()
    .enumerate()
    {
        assert_clusters_conform(&scene, n_scan, counts);
    }
}

#[test]
fn clusters_conform_for_the_crossing_fixture_at_each_depth() {
    let scene = crossing_scene();
    for (n_scan, counts) in [
        [13, 169, 1183, 15_379],
        [13, 13, 7, 13],
        [13, 169, 91, 91],
        [13, 169, 1183, 1183],
    ]
    .iter()
    .enumerate()
    {
        assert_clusters_conform(&scene, n_scan, counts);
    }
}

/// Scenario "Two distant groups have separate lists".
#[test]
fn c7_groups_never_share_a_list() {
    let scene = scalar_scene(&c7_two_separate_groups());
    let lengths = assert_clusters_conform(&scene, 0, &[9, 63, 663]);
    assert_eq!(lengths, [[3, 3], [9, 7], [51, 13]]);
    let lengths = assert_clusters_conform(&scene, 1, &[9, 9, 10]);
    assert_eq!(lengths, [vec![3, 3], vec![3, 3], vec![5, 2, 1]]);
    let lengths = assert_clusters_conform(&scene, 2, &[9, 63, 68]);
    assert_eq!(lengths, [vec![3, 3], vec![9, 7], vec![17, 2, 2]]);
}

/// Scenarios "A rival hypothesis links two clusters" and "Groups separate once
/// their shared detection is committed".
#[test]
fn c8_groups_meet_and_separate() {
    let scene = scalar_scene(&c8_meeting_groups());
    let lengths = assert_clusters_conform(&scene, 0, &[4, 8, 32, 128]);
    assert_eq!(lengths, [vec![2, 2], vec![8], vec![32], vec![128]]);
    let lengths = assert_clusters_conform(&scene, 1, &[4, 1, 4, 4]);
    assert_eq!(lengths, [vec![2, 2], vec![1, 1, 1], vec![2, 2], vec![2, 2]]);
    let lengths = assert_clusters_conform(&scene, 2, &[4, 8, 4, 16]);
    assert_eq!(lengths, [vec![2, 2], vec![8], vec![2, 2, 1], vec![4, 4]]);
}

/// Scenario "Clusters of different age merge".
#[test]
fn c9_clusters_of_different_age_merge() {
    let scene = scalar_scene(&c9_joining_birth());
    let lengths = assert_clusters_conform(&scene, 0, &[3, 20, 84, 940, 14_447]);
    let expected = [vec![3], vec![10, 2], vec![84], vec![940], vec![14_447]];
    assert_eq!(lengths, expected);
    let lengths = assert_clusters_conform(&scene, 1, &[3, 6, 3, 6, 9]);
    assert_eq!(
        lengths,
        [vec![3], vec![3, 2], vec![3], vec![3, 2], vec![3, 3]]
    );
    let lengths = assert_clusters_conform(&scene, 2, &[3, 20, 23, 42, 115]);
    assert_eq!(
        lengths,
        [vec![3], vec![10, 2], vec![23], vec![42], vec![115]]
    );
}
