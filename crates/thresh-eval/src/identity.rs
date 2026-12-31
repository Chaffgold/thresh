//! Overlap of ground-truth trajectories and tracks, the basis of IDF1.
//!
//! IDF1 asks how much of a sequence is covered if every target may keep only
//! one track. [`IdentityOverlap`] counts, for each pair of a target and a
//! track, the frames in which they are close to each other. The counts grow
//! with the identities that meet, not with the number of frames, so the batch
//! function and the incremental builder share them.
//!
//! The definition is that of Ristani et al., "Performance Measures and a Data
//! Set for Multi-Target, Multi-Camera Tracking" (2016), as computed by
//! TrackEval.

use std::collections::HashMap;

use thresh_association::hungarian::hungarian_assignment;

use crate::matching::FrameData;

/// Frames that each target and track spend close to each other.
///
/// Identities must be unique within a frame. If they are not, a pair still
/// counts at most once per frame, so IDF1 never exceeds 1.
#[derive(Debug, Clone, Default)]
pub(crate) struct IdentityOverlap {
    /// By `(gt_id, track_id)`. Pairs that never meet have no entry.
    pairs: HashMap<(u64, u64), PairOverlap>,
    frames: usize,
    gt_observations: usize,
    track_observations: usize,
}

#[derive(Debug, Clone, Copy)]
struct PairOverlap {
    /// Number of frames closer than the threshold.
    close: usize,
    /// The last frame counted.
    last_frame: usize,
}

#[cfg(test)]
thread_local! {
    /// How often this test thread solved the matching for IDF1.
    pub(crate) static IDTP_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One target, one track, and the number of frames they are close.
type Overlap = (u64, u64, usize);

impl IdentityOverlap {
    /// Count one frame. Every close pair counts, whichever pair a per-frame
    /// matching would choose. The distance must be strictly below the
    /// threshold, as in [`crate::matching::match_frame`].
    pub(crate) fn ingest(&mut self, frame: &FrameData, distance_threshold: f64) {
        self.frames += 1;
        self.gt_observations += frame.gt.len();
        self.track_observations += frame.tracks.len();
        for (gt_id, gt) in &frame.gt {
            for (track_id, track) in &frame.tracks {
                if distance(gt, track) < distance_threshold {
                    self.count_pair(*gt_id, *track_id);
                }
            }
        }
    }

    fn count_pair(&mut self, gt_id: u64, track_id: u64) {
        let pair = self.pairs.entry((gt_id, track_id)).or_insert(PairOverlap {
            close: 0,
            last_frame: 0,
        });
        if pair.last_frame != self.frames {
            pair.close += 1;
            pair.last_frame = self.frames;
        }
    }

    /// IDF1 = 2·IDTP / (2·IDTP + IDFP + IDFN); 0 without any observation.
    pub(crate) fn idf1(&self) -> f64 {
        // IDFN and IDFP are the observations that IDTP leaves, so the
        // denominator is the number of all observations.
        let observations = self.gt_observations + self.track_observations;
        if observations == 0 {
            return 0.0;
        }
        (2 * self.idtp()) as f64 / observations as f64
    }

    /// IDTP: the most frames that a one-to-one matching of targets to tracks
    /// can cover.
    ///
    /// Targets and tracks that are not linked by close pairs cannot affect
    /// each other, so each linked group is matched on its own. Joined scenes
    /// cost the sum of the scenes, not the square of all identities.
    pub(crate) fn idtp(&self) -> usize {
        #[cfg(test)]
        IDTP_CALLS.with(|calls| calls.set(calls.get() + 1));
        self.linked_groups().iter().map(|g| group_idtp(g)).sum()
    }

    /// Split the pairs into groups that share no target and no track.
    fn linked_groups(&self) -> Vec<Vec<Overlap>> {
        let mut by_gt: HashMap<u64, Vec<(u64, usize)>> = HashMap::new();
        let mut by_track: HashMap<u64, Vec<u64>> = HashMap::new();
        for (&(gt_id, track_id), pair) in &self.pairs {
            by_gt.entry(gt_id).or_default().push((track_id, pair.close));
            by_track.entry(track_id).or_default().push(gt_id);
        }
        // Each target and each track leaves its map when it is reached.
        let targets: Vec<u64> = by_gt.keys().copied().collect();
        let mut groups = Vec::new();
        for first in targets {
            let mut group = Vec::new();
            let mut open = vec![first];
            while let Some(gt_id) = open.pop() {
                for (track_id, close) in by_gt.remove(&gt_id).unwrap_or_default() {
                    group.push((gt_id, track_id, close));
                    open.extend(by_track.remove(&track_id).unwrap_or_default());
                }
            }
            if !group.is_empty() {
                groups.push(group);
            }
        }
        groups
    }
}

/// The largest total overlap of a one-to-one matching within one group.
fn group_idtp(group: &[Overlap]) -> usize {
    let longest = group.iter().map(|pair| pair.2).max().unwrap_or(0);
    let overlap = overlap_matrix(group);
    if overlap.len() == 1 || overlap.first().is_some_and(|row| row.len() == 1) {
        return longest;
    }
    // Minimise the overlap given up. The costs are whole numbers, so the
    // result is exact. Every cost is below the gate, so no pair is excluded; a
    // pair without overlap costs as much as no pair.
    let cost: Vec<Vec<f64>> = overlap
        .iter()
        .map(|row| row.iter().map(|&close| (longest - close) as f64).collect())
        .collect();
    hungarian_assignment(&cost, (longest + 1) as f64)
        .matches
        .iter()
        .map(|&(gt, track)| overlap[gt][track])
        .sum()
}

/// Overlaps as targets × tracks.
fn overlap_matrix(group: &[Overlap]) -> Vec<Vec<usize>> {
    let mut rows = HashMap::new();
    let mut cols = HashMap::new();
    for &(gt_id, track_id, _) in group {
        let next = rows.len();
        rows.entry(gt_id).or_insert(next);
        let next = cols.len();
        cols.entry(track_id).or_insert(next);
    }
    let mut overlap = vec![vec![0; cols.len()]; rows.len()];
    for (gt_id, track_id, close) in group {
        overlap[rows[gt_id]][cols[track_id]] = *close;
    }
    overlap
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;

    fn table(overlap: &[Vec<usize>]) -> IdentityOverlap {
        let mut out = IdentityOverlap::default();
        for (gt, row) in overlap.iter().enumerate() {
            for (track, &frames) in row.iter().enumerate() {
                if frames > 0 {
                    let pair = PairOverlap {
                        close: frames,
                        last_frame: 0,
                    };
                    out.pairs.insert((gt as u64, track as u64), pair);
                }
            }
        }
        out
    }

    /// The best total over every one-to-one matching, by trying them all.
    fn exhaustive(overlap: &[Vec<usize>], used: &mut [bool]) -> usize {
        let Some((row, rest)) = overlap.split_first() else {
            return 0;
        };
        let mut best = exhaustive(rest, used);
        for (track, &frames) in row.iter().enumerate() {
            if !used[track] {
                used[track] = true;
                best = best.max(frames + exhaustive(rest, used));
                used[track] = false;
            }
        }
        best
    }

    #[test]
    fn idtp_equals_exhaustive_matching() {
        let mut rng = StdRng::seed_from_u64(42);
        for case in 0..500 {
            let (rows, cols) = (rng.random_range(1..=5), rng.random_range(1..=6));
            let overlap: Vec<Vec<usize>> = (0..rows)
                .map(|_| {
                    (0..cols)
                        .map(|_| rng.random_range(0..=8usize).saturating_sub(3))
                        .collect()
                })
                .collect();
            let expected = exhaustive(&overlap, &mut vec![false; cols]);
            assert_eq!(table(&overlap).idtp(), expected, "case {case}: {overlap:?}");
        }
    }

    #[test]
    fn nothing_observed_and_nothing_close() {
        let mut overlap = IdentityOverlap::default();
        assert_eq!((overlap.idtp(), overlap.idf1()), (0, 0.0));
        overlap.ingest(
            &FrameData {
                gt: vec![(1, [0.0; 3])],
                tracks: vec![],
            },
            1.0,
        );
        assert_eq!((overlap.idtp(), overlap.idf1()), (0, 0.0));
    }

    #[test]
    fn pair_at_the_threshold_is_not_close() {
        let frame = FrameData {
            gt: vec![(1, [0.0; 3])],
            tracks: vec![(10, [1.0, 0.0, 0.0])],
        };
        let idtp = |threshold: f64| {
            let mut overlap = IdentityOverlap::default();
            overlap.ingest(&frame, threshold);
            overlap.idtp()
        };
        assert_eq!(idtp(1.0), 0);
        assert_eq!(idtp(1.0 + 1e-9), 1);
    }

    #[test]
    fn groups_share_no_target_and_no_track() {
        let overlap = vec![
            vec![5, 4, 0, 0, 0],
            vec![4, 0, 0, 0, 0],
            vec![0, 0, 7, 0, 0],
            vec![0, 0, 6, 0, 0],
            vec![0, 0, 0, 2, 3],
        ];
        let table = table(&overlap);
        let mut sizes: Vec<usize> = table.linked_groups().iter().map(Vec::len).collect();
        sizes.sort_unstable();
        assert_eq!(sizes, [2, 2, 3]);
        assert_eq!(table.idtp(), 8 + 7 + 3);
    }

    /// False tracks go on while the target is away: 5 frames of each.
    #[test]
    fn tracks_without_ground_truth_count() {
        let mut overlap = IdentityOverlap::default();
        for k in 0..10 {
            overlap.ingest(
                &FrameData {
                    gt: if k < 5 { vec![(1, [0.0; 3])] } else { vec![] },
                    tracks: vec![(10, [0.0; 3])],
                },
                1.0,
            );
        }
        assert_eq!(overlap.idf1(), 10.0 / 15.0);
    }

    /// Repeated identities are outside of the contract, but must not give a
    /// score above 1.
    #[test]
    fn a_pair_counts_once_per_frame() {
        let object = |id| (id, [0.0; 3]);
        let mut overlap = IdentityOverlap::default();
        for _ in 0..3 {
            overlap.ingest(
                &FrameData {
                    gt: vec![object(7), object(7)],
                    tracks: vec![object(7), object(7)],
                },
                1.0,
            );
        }
        assert_eq!((overlap.idtp(), overlap.idf1()), (3, 0.5));
    }

    /// 1000 joined scenes of 40 targets and 48 tracks. One matrix over all of
    /// them would need about 15 GB.
    #[test]
    fn joined_scenes_are_matched_scene_by_scene() {
        let mut joined = IdentityOverlap::default();
        for scene in 0..1000u64 {
            for k in 0..48u64 {
                // Neighbours are linked; the last 8 tracks are fragments.
                let gt = scene * 100 + k % 40;
                for (track, close) in [(k, 10 - k / 40), (k + 1, 1)] {
                    if track < 48 {
                        let pair = PairOverlap {
                            close: close as usize,
                            last_frame: 0,
                        };
                        joined.pairs.insert((gt, scene * 100 + track), pair);
                    }
                }
            }
        }
        assert_eq!(joined.linked_groups().len(), 1000);
        assert_eq!(joined.idtp(), 1000 * 40 * 10);
    }

    /// Reading IDF1 stays quick for 100 targets that each lose their track
    /// ten times. The limit is generous: it guards against a change of order,
    /// not against a slow machine.
    #[test]
    fn a_thousand_tracks_are_matched_quickly() {
        let overlap: Vec<Vec<usize>> = (0..100)
            .map(|gt| {
                (0..1000)
                    .map(|track| {
                        if track / 10 == gt {
                            (gt * 7 + track * 13) % 100 + 1
                        } else {
                            // One frame near a track of the next target links
                            // all of them into one group.
                            usize::from(track == 10 * (gt + 1))
                        }
                    })
                    .collect()
            })
            .collect();
        let expected: usize = overlap.iter().map(|row| row.iter().max().unwrap()).sum();
        let table = table(&overlap);
        assert_eq!(table.linked_groups().len(), 1);
        let start = std::time::Instant::now();
        assert_eq!(table.idtp(), expected);
        let elapsed = start.elapsed();
        println!("100 targets, 1000 tracks: {elapsed:?}");
        assert!(elapsed.as_secs() < 10, "matching took {elapsed:?}");
    }
}
