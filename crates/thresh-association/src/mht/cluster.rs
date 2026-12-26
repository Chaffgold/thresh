//! Merging and splitting hypothesis lists.
//!
//! A cluster is a list of hypotheses about a set of tracks and of detections
//! that are not committed yet. A hypothesis for the whole scene is one
//! hypothesis from every cluster. [`merge`] writes such combinations out as one
//! list, and [`split`] finds the smallest lists whose combinations contain
//! every hypothesis of a given one.
//!
//! Both rely on the scores being sums in which every term depends on the
//! history of one track or on the label of one detection.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::rc::Rc;

use super::tree::{DetectionLabel, Leaf, ScanRecord, TrackEvent, TrackKey};
use crate::jpda::{find_root, union_sets};

/// One independent group of tracks and detections of an
/// [`MhtForest`](super::MhtForest), with its own list of hypotheses.
#[derive(Debug)]
pub struct MhtCluster<S> {
    pub(super) leaves: Vec<Leaf<S>>,
}

impl<S> MhtCluster<S> {
    /// Hypotheses about the tracks and detections of this cluster, best first.
    /// Never empty.
    ///
    /// All of them have records of the same scans. A record can be empty: the
    /// cluster then had no track and no detection in that scan.
    pub fn leaves(&self) -> &[Leaf<S>] {
        &self.leaves
    }
}

// ---------------------------------------------------------------------------
// Merging
// ---------------------------------------------------------------------------

/// The `limit` best combinations of one hypothesis from each list, or all of
/// them, best first. The lists must be ranked, and no track or detection may be
/// in two of them.
///
/// Without lists there is one combination, the hypothesis without tracks.
pub(super) fn merge<S>(lists: &[&[Leaf<S>]], limit: Option<NonZeroUsize>) -> Vec<Leaf<S>> {
    let mut joined = JoinedRecords::default();
    let combinations = best_combinations(lists, limit).into_iter();
    combinations
        .map(|Combination { score, picks }| {
            let picked = picks.iter().zip(lists);
            let parts: Vec<&Leaf<S>> = picked.map(|(&pick, list)| &list[pick]).collect();
            let mut tracks: Vec<_> = parts
                .iter()
                .flat_map(|p| p.tracks.iter().cloned())
                .collect();
            tracks.sort_unstable_by_key(|(key, _)| *key);
            Leaf {
                score,
                tracks,
                window: joined.window(&parts),
            }
        })
        .collect()
}

/// One hypothesis from each of several lists, by position.
struct Combination {
    score: f64,
    picks: Vec<usize>,
}

/// Folds in one list after another. A combination that is not among the best of
/// the first lists cannot be completed to one of the best of all: the ones
/// ahead of it can be completed in the same way.
fn best_combinations<S>(lists: &[&[Leaf<S>]], limit: Option<NonZeroUsize>) -> Vec<Combination> {
    let limit = limit.map_or(usize::MAX, NonZeroUsize::get);
    let none = Combination {
        score: 0.0,
        picks: Vec::new(),
    };
    lists
        .iter()
        .fold(vec![none], |best, list| extend(&best, list, limit))
}

/// The `limit` best pairs of a combination and a hypothesis of the next list.
///
/// With both ranked and counted from 1, the i-th and the j-th have at least
/// `i * j - 1` pairs that score no lower, so pairs with `i * j > limit` are not
/// needed. A pair whose score is not finite is dropped. That never happens to
/// the best one, see [`Innovation::log_density`](super::Innovation).
fn extend<S>(best: &[Combination], list: &[Leaf<S>], limit: usize) -> Vec<Combination> {
    let mut pairs = Vec::new();
    for (i, combination) in best.iter().enumerate() {
        let partners = list.iter().enumerate().take(limit / (i + 1));
        pairs.extend(partners.map(|(j, leaf)| (combination.score + leaf.score, i, j)));
    }
    pairs.retain(|(score, ..)| score.is_finite());
    // Stable, so that equal scores keep the order of the lists.
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    pairs.truncate(limit);
    let extended = pairs.into_iter().map(|(score, i, j)| {
        let mut picks = Vec::with_capacity(best[i].picks.len() + 1);
        picks.extend_from_slice(&best[i].picks);
        picks.push(j);
        Combination { score, picks }
    });
    extended.collect()
}

/// Joins the records of merged hypotheses. Combinations that pick the same
/// records share the result.
struct JoinedRecords<S> {
    by_parts: HashMap<Vec<*const ScanRecord<S>>, Rc<ScanRecord<S>>>,
}

impl<S> Default for JoinedRecords<S> {
    fn default() -> Self {
        Self {
            by_parts: HashMap::new(),
        }
    }
}

impl<S> JoinedRecords<S> {
    /// The window of a combination. Every window ends with the last scan, but
    /// they can start at different ones.
    fn window(&mut self, parts: &[&Leaf<S>]) -> Vec<Rc<ScanRecord<S>>> {
        let longest = parts.iter().map(|part| part.window.len()).max();
        let ages = (1..=longest.unwrap_or(0)).rev();
        ages.map(|age| {
            let records = parts.iter().filter_map(|part| {
                let position = part.window.len().checked_sub(age)?;
                Some(&part.window[position])
            });
            self.join(&records.collect::<Vec<_>>())
        })
        .collect()
    }

    fn join(&mut self, records: &[&Rc<ScanRecord<S>>]) -> Rc<ScanRecord<S>> {
        if let [only] = records {
            return Rc::clone(only);
        }
        let parts = records.iter().map(|record| Rc::as_ptr(record)).collect();
        let joined = self
            .by_parts
            .entry(parts)
            .or_insert_with(|| Rc::new(join_records(records[0].scan, records)));
        Rc::clone(joined)
    }
}

/// One record of everything that several clusters decided in the same scan.
pub(super) fn join_records<S>(scan: usize, records: &[&Rc<ScanRecord<S>>]) -> ScanRecord<S> {
    debug_assert!(records.iter().all(|record| record.scan == scan));
    let tracks = records.iter().flat_map(|record| &record.tracks);
    let mut tracks: Vec<_> = tracks.cloned().collect();
    tracks.sort_unstable_by_key(|track| track.key);
    let unassigned = records.iter().flat_map(|record| &record.unassigned);
    let mut unassigned: Vec<_> = unassigned.copied().collect();
    unassigned.sort_unstable_by_key(|(detection, _)| *detection);
    ScanRecord {
        scan,
        tracks,
        unassigned,
    }
}

// ---------------------------------------------------------------------------
// Splitting
// ---------------------------------------------------------------------------

/// Divides a list into the groups of tracks and detections that its hypotheses
/// link, in the order in which the list mentions them. `birth` is the score of
/// a new track.
///
/// A detection is linked to the tracks that some hypothesis assigned it to and
/// to the track that some hypothesis started from it. Each group keeps every
/// distinct set of decisions about it, ranked by the score of its window. A
/// list that mentions no track and no detection gives nothing.
pub(super) fn split<S>(leaves: Vec<Leaf<S>>, birth: f64) -> Vec<MhtCluster<S>> {
    let records = DistinctRecords::of(&leaves);
    let groups = Groups::linked_by(&records);
    let lists = match groups.count {
        0 => Vec::new(),
        // Nothing to divide, so the records stay shared as they are.
        1 => vec![leaves],
        _ => project(&leaves, &records, &groups),
    };
    let ranked = lists.into_iter().map(|mut leaves| {
        rank_by_window(&mut leaves, birth);
        MhtCluster { leaves }
    });
    ranked.collect()
}

/// Scores each hypothesis by the records of its window, best first. Summing
/// them again after every scan keeps rounding errors from accumulating.
fn rank_by_window<S>(leaves: &mut [Leaf<S>], birth: f64) {
    for leaf in &mut *leaves {
        leaf.score = leaf.window.iter().map(|record| record.score(birth)).sum();
    }
    leaves.sort_by(|a, b| b.score.total_cmp(&a.score));
}

/// Connected components of tracks and detections, numbered in the order in
/// which the records first mention them.
///
/// The key of the track that a detection can start stands for both of them.
/// They always belong together: the track exists only in hypotheses that
/// started it from the detection.
struct Groups {
    group_of: HashMap<TrackKey, usize>,
    count: usize,
}

impl Groups {
    /// Every current track has an event or its birth in the newest record, so
    /// the records mention all of them.
    fn linked_by<S>(records: &DistinctRecords<S>) -> Self {
        let mut links = Links::default();
        for record in &records.records {
            for track in &record.tracks {
                let node = links.node(track.key);
                if let TrackEvent::Detected(detection) = track.event {
                    let detection = links.node(node_of(record, detection));
                    union_sets(&mut links.parent, node, detection);
                }
            }
            for &(detection, _) in &record.unassigned {
                links.node(node_of(record, detection));
            }
        }
        links.into_groups()
    }
}

/// The key that stands for a detection.
fn node_of<S>(record: &ScanRecord<S>, detection: usize) -> TrackKey {
    let scan = record.scan;
    TrackKey::Born { scan, detection }
}

/// A union-find forest over tracks and detections.
#[derive(Default)]
struct Links {
    index_of: HashMap<TrackKey, usize>,
    /// Keys in the order in which they were added.
    keys: Vec<TrackKey>,
    parent: Vec<usize>,
}

impl Links {
    fn node(&mut self, key: TrackKey) -> usize {
        let next = self.keys.len();
        let index = *self.index_of.entry(key).or_insert(next);
        if index == next {
            self.keys.push(key);
            self.parent.push(next);
        }
        index
    }

    fn into_groups(mut self) -> Groups {
        let mut number_of_root = vec![None; self.parent.len()];
        let mut count = 0;
        let mut group_of = self.index_of;
        for (index, key) in self.keys.iter().enumerate() {
            let root = find_root(&mut self.parent, index);
            let number = *number_of_root[root].get_or_insert_with(|| {
                count += 1;
                count - 1
            });
            group_of.insert(*key, number);
        }
        Groups { group_of, count }
    }
}

/// The records of all windows, each once. Hypotheses share most of them.
struct DistinctRecords<S> {
    /// In the order of first appearance.
    records: Vec<Rc<ScanRecord<S>>>,
    /// For each hypothesis, the positions of its records.
    windows: Vec<Vec<usize>>,
}

impl<S> DistinctRecords<S> {
    fn of(leaves: &[Leaf<S>]) -> Self {
        let mut records = Vec::new();
        let mut index_of = HashMap::new();
        let mut index = |record: &Rc<ScanRecord<S>>| {
            *index_of.entry(Rc::as_ptr(record)).or_insert_with(|| {
                records.push(Rc::clone(record));
                records.len() - 1
            })
        };
        let windows = leaves.iter();
        let windows = windows.map(|leaf| leaf.window.iter().map(&mut index).collect());
        let windows = windows.collect();
        Self { records, windows }
    }
}

/// One list per group, each with every distinct set of decisions about it.
fn project<S>(
    leaves: &[Leaf<S>],
    records: &DistinctRecords<S>,
    groups: &Groups,
) -> Vec<Vec<Leaf<S>>> {
    let mut numbering = Numbering::default();
    let distinct = records.records.iter();
    let pieces: Vec<Vec<Piece<S>>> = distinct
        .map(|record| divide(record, groups, &mut numbering))
        .collect();
    let list_of = |group: usize| {
        let mut seen = HashSet::new();
        let parts = leaves.iter().zip(&records.windows);
        let parts = parts.filter_map(|(leaf, window)| {
            let window = window.iter().map(|&record| &pieces[record][group]);
            let decisions: Vec<usize> = window.clone().map(|piece| piece.decisions).collect();
            seen.insert(decisions).then(|| Leaf {
                score: leaf.score,
                tracks: tracks_in(leaf, group, groups),
                window: window.map(|piece| Rc::clone(&piece.record)).collect(),
            })
        });
        parts.collect()
    };
    (0..groups.count).map(list_of).collect()
}

fn tracks_in<S>(leaf: &Leaf<S>, group: usize, groups: &Groups) -> Vec<(TrackKey, Rc<S>)> {
    let tracks = leaf.tracks.iter();
    tracks
        .filter(|(key, _)| groups.group_of[key] == group)
        .cloned()
        .collect()
}

/// The part of a record that concerns each group.
fn divide<S>(
    record: &Rc<ScanRecord<S>>,
    groups: &Groups,
    numbering: &mut Numbering,
) -> Vec<Piece<S>> {
    let empty = || ScanRecord {
        scan: record.scan,
        tracks: Vec::new(),
        unassigned: Vec::new(),
    };
    let nothing = Piece {
        record: Rc::new(empty()),
        decisions: Numbering::NOTHING,
    };
    let group_of_detection = |detection| groups.group_of[&node_of(record, detection)];
    let of_tracks = record
        .tracks
        .iter()
        .map(|track| groups.group_of[&track.key]);
    let labels = record.unassigned.iter();
    let of_detections = labels.map(|&(detection, _)| group_of_detection(detection));
    let mut concerned = of_tracks.chain(of_detections);
    let Some(first) = concerned.next() else {
        return vec![nothing; groups.count];
    };
    if concerned.all(|group| group == first) {
        let mut pieces = vec![nothing; groups.count];
        pieces[first] = numbering.piece(Rc::clone(record));
        return pieces;
    }

    let mut parts: Vec<Option<ScanRecord<S>>> = (0..groups.count).map(|_| None).collect();
    for track in &record.tracks {
        let part = parts[groups.group_of[&track.key]].get_or_insert_with(empty);
        part.tracks.push(track.clone());
    }
    for &(detection, label) in &record.unassigned {
        let part = parts[group_of_detection(detection)].get_or_insert_with(empty);
        part.unassigned.push((detection, label));
    }
    let pieces = parts.into_iter().map(|part| {
        let piece = part.map(|part| numbering.piece(Rc::new(part)));
        piece.unwrap_or_else(|| nothing.clone())
    });
    pieces.collect()
}

/// The part of a record that concerns one group.
struct Piece<S> {
    record: Rc<ScanRecord<S>>,
    /// Equal for pieces with the same decisions.
    decisions: usize,
}

impl<S> Clone for Piece<S> {
    fn clone(&self) -> Self {
        Self {
            record: Rc::clone(&self.record),
            ..*self
        }
    }
}

type Decisions = (Vec<(TrackKey, TrackEvent)>, Vec<(usize, DetectionLabel)>);

/// Numbers sets of decisions, so that windows can be compared cheaply.
///
/// The scan is not part of the key, because only pieces at the same position of
/// a window are compared.
#[derive(Default)]
struct Numbering {
    number_of: HashMap<Decisions, usize>,
}

impl Numbering {
    /// The number of no decisions at all.
    const NOTHING: usize = usize::MAX;

    /// `record` must not be empty.
    fn piece<S>(&mut self, record: Rc<ScanRecord<S>>) -> Piece<S> {
        let tracks = record.tracks.iter().map(|track| (track.key, track.event));
        let decisions = (tracks.collect(), record.unassigned.clone());
        let next = self.number_of.len();
        Piece {
            decisions: *self.number_of.entry(decisions).or_insert(next),
            record,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_model::assert_near;
    use super::super::tree::TrackRecord;
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::collections::BTreeSet;

    const MISS: f64 = -2.0;
    const HIT: f64 = 3.0;
    const BIRTH: f64 = -1.5;
    const A: TrackKey = TrackKey::Prior(0);
    const B: TrackKey = TrackKey::Prior(1);

    const fn born(scan: usize, detection: usize) -> TrackKey {
        TrackKey::Born { scan, detection }
    }

    fn limit(k: usize) -> Option<NonZeroUsize> {
        NonZeroUsize::new(k)
    }

    /// A record in short form: each track with its detection, if it had one,
    /// then the false alarms and the detections that started a track.
    fn record(
        scan: usize,
        tracks: &[(TrackKey, Option<usize>)],
        false_alarms: &[usize],
        births: &[usize],
    ) -> Rc<ScanRecord<()>> {
        let tracks = tracks.iter().map(|&(key, detection)| TrackRecord {
            key,
            event: detection.map_or(TrackEvent::Missed, TrackEvent::Detected),
            state: Rc::new(()),
            score: if detection.is_some() { HIT } else { MISS },
        });
        let alarms = false_alarms
            .iter()
            .map(|&j| (j, DetectionLabel::FalseAlarm));
        let births = births
            .iter()
            .map(|&j| (j, DetectionLabel::NewTrack(born(scan, j))));
        let mut unassigned: Vec<_> = alarms.chain(births).collect();
        unassigned.sort_unstable_by_key(|(j, _)| *j);
        Rc::new(ScanRecord {
            scan,
            tracks: tracks.collect(),
            unassigned,
        })
    }

    fn leaf(tracks: &[TrackKey], window: &[&Rc<ScanRecord<()>>]) -> Leaf<()> {
        Leaf {
            score: f64::NAN,
            tracks: tracks.iter().map(|&key| (key, Rc::new(()))).collect(),
            window: window.iter().map(|&record| Rc::clone(record)).collect(),
        }
    }

    /// Current tracks, records and score of every hypothesis of every cluster.
    type Summary = Vec<Vec<(Vec<TrackKey>, Vec<String>, f64)>>;

    fn decisions(record: &ScanRecord<()>) -> String {
        let tracks = record.tracks.iter().map(|track| match track.event {
            TrackEvent::Missed => format!("{:?} missed", track.key),
            TrackEvent::Detected(j) => format!("{:?} z{j}", track.key),
        });
        let labels = record.unassigned.iter().map(|(j, label)| match label {
            DetectionLabel::FalseAlarm => format!("z{j} alarm"),
            DetectionLabel::NewTrack(_) => format!("z{j} new"),
        });
        tracks.chain(labels).collect::<Vec<_>>().join(", ")
    }

    fn summary(clusters: &[MhtCluster<()>]) -> Summary {
        let hypothesis = |leaf: &Leaf<()>| {
            let tracks = leaf.tracks.iter().map(|(key, _)| *key).collect();
            let window = leaf.window.iter().map(|record| decisions(record)).collect();
            (tracks, window, leaf.score)
        };
        let lists = clusters.iter().map(|cluster| &cluster.leaves);
        lists
            .map(|list| list.iter().map(hypothesis).collect())
            .collect()
    }

    /// A hypothesis of a [`Summary`] as it is written in a test.
    type Row<'a> = (&'a [TrackKey], &'a [&'a str], f64);

    fn expected(clusters: &[&[Row]]) -> Summary {
        let hypothesis = |&(tracks, window, score): &Row| {
            let window = window.iter().map(|text| text.to_string()).collect();
            (tracks.to_vec(), window, score)
        };
        let lists = clusters.iter();
        lists
            .map(|list| list.iter().map(hypothesis).collect())
            .collect()
    }

    // -- merging ------------------------------------------------------------

    /// Ranked lists whose hypotheses can be recognised: number `j` of list `i`
    /// holds the track `Prior(i)` with the state `j`.
    fn random_lists(rng: &mut StdRng, tied: bool) -> Vec<Vec<Leaf<usize>>> {
        let score = |rng: &mut StdRng| {
            if tied {
                -f64::from(rng.random_range(0..4_u8))
            } else {
                rng.random_range(-20.0..5.0)
            }
        };
        (0..rng.random_range(1..=4))
            .map(|list| {
                let length = rng.random_range(1..=6);
                let mut scores: Vec<f64> = (0..length).map(|_| score(rng)).collect();
                scores.sort_by(|a, b| b.total_cmp(a));
                let leaves = scores.into_iter().enumerate().map(|(index, score)| Leaf {
                    score,
                    tracks: vec![(TrackKey::Prior(list), Rc::new(index))],
                    window: Vec::new(),
                });
                leaves.collect()
            })
            .collect()
    }

    /// Scores of all combinations, best first.
    fn every_sum(lists: &[Vec<Leaf<usize>>]) -> Vec<f64> {
        let mut sums = lists.iter().fold(vec![0.0], |sums: Vec<f64>, list| {
            let extended = sums
                .iter()
                .flat_map(|sum| list.iter().map(move |l| sum + l.score));
            extended.collect()
        });
        sums.sort_by(|a, b| b.total_cmp(a));
        sums
    }

    /// `mht-tracking` scenario "Merging under a limit is exact".
    #[test]
    fn a_merge_keeps_the_best_of_all_combinations() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut cut = 0;
        for case in 0..400 {
            let lists = random_lists(&mut rng, case % 2 == 0);
            let every_sum = every_sum(&lists);
            let slices: Vec<&[Leaf<usize>]> = lists.iter().map(Vec::as_slice).collect();
            for k in [1, 2, 3, 5, 8, 13, 50, 0] {
                let merged = merge(&slices, limit(k));
                let expected = if k == 0 {
                    every_sum.len()
                } else {
                    k.min(every_sum.len())
                };
                assert_eq!(merged.len(), expected, "case {case}, k = {k}");
                cut += usize::from(expected < every_sum.len());
                let mut picks = BTreeSet::new();
                for (leaf, &sum) in merged.iter().zip(&every_sum) {
                    assert_near(leaf.score, sum);
                    let picked = leaf.tracks.iter().zip(&lists);
                    let own = picked.map(|((_, pick), list)| list[**pick].score);
                    assert_near(leaf.score, own.sum());
                    let keys = leaf.tracks.iter().map(|(key, _)| *key);
                    assert!(keys.eq((0..lists.len()).map(TrackKey::Prior)));
                    picks.insert(
                        leaf.tracks
                            .iter()
                            .map(|(_, pick)| **pick)
                            .collect::<Vec<_>>(),
                    );
                }
                assert_eq!(picks.len(), merged.len(), "no combination occurs twice");
            }
        }
        assert!(cut > 1000, "the limit must matter: {cut}");
    }

    #[test]
    fn merging_nothing_gives_the_hypothesis_without_tracks() {
        let merged: Vec<Leaf<()>> = merge(&[], limit(5));
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].score, 0.0);
        assert!(merged[0].tracks.is_empty() && merged[0].window.is_empty());
    }

    #[test]
    fn merged_records_are_joined_by_scan_and_ordered_by_key() {
        let old = [
            record(3, &[(B, Some(1))], &[4], &[]),
            record(4, &[(B, None)], &[], &[2]),
        ];
        let young = [record(4, &[(A, Some(0))], &[1], &[])];
        let mut lists = [
            vec![leaf(&[B, born(4, 2)], &[&old[0], &old[1]])],
            vec![leaf(&[A], &[&young[0]]), leaf(&[], &[&young[0]])],
        ];
        for leaf in lists.iter_mut().flatten() {
            leaf.score = 1.0;
        }
        let merged = merge(&[&lists[0], &lists[1]], None);
        let clusters = [MhtCluster { leaves: merged }];
        let window: &[&str] = &[
            "Prior(1) z1, z4 alarm",
            "Prior(0) z0, Prior(1) missed, z1 alarm, z2 new",
        ];
        assert_eq!(
            summary(&clusters),
            expected(&[&[
                (&[A, B, born(4, 2)], window, 2.0),
                (&[B, born(4, 2)], window, 2.0),
            ]])
        );
        let [first, second] = clusters[0].leaves() else {
            panic!("two combinations");
        };
        assert!(Rc::ptr_eq(&first.window[0], &old[0]), "nothing to join");
        assert!(Rc::ptr_eq(&first.window[1], &second.window[1]), "shared");
    }

    #[test]
    fn a_combination_whose_score_overflows_is_dropped() {
        let list = |scores: [f64; 2]| {
            scores.map(|score| Leaf::<()> {
                score,
                tracks: Vec::new(),
                window: Vec::new(),
            })
        };
        let lists = [list([-1.0, -1.7e308]), list([-2.0, -1.7e308])];
        for k in [0, 1, 4] {
            let merged = merge(&[&lists[0], &lists[1]], limit(k));
            let scores: Vec<f64> = merged.iter().map(|leaf| leaf.score).collect();
            let expected = [-3.0, -1.7e308, -1.7e308];
            assert_eq!(scores, expected[..if k == 1 { 1 } else { 3 }]);
        }
    }

    // -- splitting ----------------------------------------------------------

    #[test]
    fn decisions_link_tracks_and_a_shared_gate_does_not() {
        // Both tracks could have had z0. No hypothesis gives it to B.
        let apart = [
            record(1, &[(A, Some(0)), (B, None)], &[], &[]),
            record(1, &[(A, None), (B, None)], &[0], &[]),
        ];
        let apart = [leaf(&[A, B], &[&apart[0]]), leaf(&[A, B], &[&apart[1]])];
        assert_eq!(
            summary(&split(apart.into(), BIRTH)),
            expected(&[
                &[
                    (&[A], &["Prior(0) z0"], HIT),
                    (&[A], &["Prior(0) missed, z0 alarm"], MISS),
                ],
                // The same decision in both hypotheses is kept once.
                &[(&[B], &["Prior(1) missed"], MISS)],
            ])
        );
        // Each hypothesis links one track, and together they link both.
        let linked = [
            record(1, &[(A, Some(0)), (B, None)], &[], &[]),
            record(1, &[(A, None), (B, Some(0))], &[], &[]),
        ];
        let linked = [leaf(&[A, B], &[&linked[0]]), leaf(&[A, B], &[&linked[1]])];
        assert_eq!(split(linked.into(), BIRTH).len(), 1);
    }

    #[test]
    fn a_false_alarm_in_every_hypothesis_becomes_a_part_of_its_own() {
        let records = [
            record(1, &[(A, Some(1))], &[0], &[]),
            record(1, &[(A, None)], &[0, 1], &[]),
        ];
        let leaves = [leaf(&[A], &[&records[0]]), leaf(&[A], &[&records[1]])];
        assert_eq!(
            summary(&split(leaves.into(), BIRTH)),
            expected(&[
                &[
                    (&[A], &["Prior(0) z1"], HIT),
                    (&[A], &["Prior(0) missed, z1 alarm"], MISS),
                ],
                &[(&[], &["z0 alarm"], 0.0)],
            ])
        );
    }

    #[test]
    fn a_birth_stays_with_its_detection_and_with_the_rivals_for_it() {
        let new = born(1, 0);
        let first = [
            record(1, &[(A, None), (B, None)], &[], &[0]),
            record(1, &[(A, Some(0)), (B, None)], &[], &[]),
            record(1, &[(A, None), (B, None)], &[0], &[]),
        ];
        let second = [
            record(2, &[(A, None), (B, None), (new, Some(0))], &[], &[]),
            record(2, &[(A, None), (B, None)], &[0], &[]),
            record(2, &[(A, None), (B, None)], &[0], &[]),
        ];
        let leaves = vec![
            leaf(&[A, B, new], &[&first[0], &second[0]]),
            leaf(&[A, B], &[&first[1], &second[1]]),
            leaf(&[A, B], &[&first[2], &second[2]]),
        ];
        assert_eq!(
            summary(&split(leaves, BIRTH)),
            expected(&[
                &[
                    (
                        &[A],
                        &["Prior(0) z0", "Prior(0) missed, z0 alarm"],
                        HIT + MISS
                    ),
                    (
                        &[A, new],
                        &[
                            "Prior(0) missed, z0 new",
                            "Prior(0) missed, Born { scan: 1, detection: 0 } z0",
                        ],
                        MISS + BIRTH + MISS + HIT,
                    ),
                    (
                        &[A],
                        &["Prior(0) missed, z0 alarm", "Prior(0) missed, z0 alarm"],
                        MISS + MISS,
                    ),
                ],
                &[(&[B], &["Prior(1) missed", "Prior(1) missed"], MISS + MISS)],
            ])
        );
    }

    #[test]
    fn a_track_that_retired_in_one_hypothesis_keeps_its_records() {
        let first = [
            record(1, &[(A, None), (B, None)], &[0], &[]),
            record(1, &[(A, Some(0)), (B, None)], &[], &[]),
        ];
        let second = [
            record(2, &[(B, None)], &[], &[]),
            record(2, &[(A, None), (B, None)], &[], &[]),
        ];
        let leaves = vec![
            leaf(&[B], &[&first[0], &second[0]]),
            leaf(&[A, B], &[&first[1], &second[1]]),
        ];
        assert_eq!(
            summary(&split(leaves, BIRTH)),
            expected(&[
                &[
                    (&[A], &["Prior(0) z0", "Prior(0) missed"], HIT + MISS),
                    (&[], &["Prior(0) missed, z0 alarm", ""], MISS),
                ],
                &[(&[B], &["Prior(1) missed", "Prior(1) missed"], MISS + MISS)],
            ])
        );
    }

    #[test]
    fn a_list_that_does_not_split_keeps_its_records() {
        let records = [
            record(1, &[(A, Some(0))], &[], &[]),
            record(1, &[(A, None)], &[0], &[]),
        ];
        // Not in the order of the scores.
        let leaves = vec![leaf(&[A], &[&records[1]]), leaf(&[A], &[&records[0]])];
        let clusters = split(leaves, BIRTH);
        let [cluster] = &clusters[..] else {
            panic!("one cluster");
        };
        for (leaf, record) in cluster.leaves.iter().zip(&records) {
            assert!(Rc::ptr_eq(&leaf.window[0], record));
        }
    }

    #[test]
    fn a_record_about_one_group_is_kept_as_it_is_when_the_list_splits() {
        let first = record(1, &[], &[0], &[]);
        let second = record(2, &[], &[0], &[]);
        let clusters = split(vec![leaf(&[], &[&first, &second])], BIRTH);
        assert_eq!(
            summary(&clusters),
            expected(&[
                &[(&[], &["z0 alarm", ""], 0.0)],
                &[(&[], &["", "z0 alarm"], 0.0)],
            ])
        );
        assert!(Rc::ptr_eq(&clusters[0].leaves[0].window[0], &first));
        assert!(Rc::ptr_eq(&clusters[1].leaves[0].window[1], &second));
    }

    #[test]
    fn a_list_without_tracks_and_detections_gives_no_cluster() {
        let empty = record(1, &[], &[], &[]);
        assert!(split(vec![leaf(&[], &[&empty])], BIRTH).is_empty());
    }
}
