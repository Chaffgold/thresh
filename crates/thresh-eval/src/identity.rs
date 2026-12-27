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
/// Identities must be unique within a frame.
#[derive(Debug, Clone, Default)]
pub(crate) struct IdentityOverlap {
    /// `(gt_id, track_id)` to the number of frames closer than the threshold.
    /// Pairs that never meet have no entry.
    frames_close: HashMap<(u64, u64), usize>,
    gt_observations: usize,
    track_observations: usize,
}

impl IdentityOverlap {
    /// Count one frame. Every close pair counts, whichever pair a per-frame
    /// matching would choose. The distance must be strictly below the
    /// threshold, as in [`crate::matching::match_frame`].
    pub(crate) fn ingest(&mut self, frame: &FrameData, distance_threshold: f64) {
        self.gt_observations += frame.gt.len();
        self.track_observations += frame.tracks.len();
        for (gt_id, gt) in &frame.gt {
            for (track_id, track) in &frame.tracks {
                if distance(gt, track) < distance_threshold {
                    *self.frames_close.entry((*gt_id, *track_id)).or_insert(0) += 1;
                }
            }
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
    pub(crate) fn idtp(&self) -> usize {
        let Some(&longest) = self.frames_close.values().max() else {
            return 0;
        };
        let overlap = self.overlap_matrix();
        // Minimise the overlap given up. The costs are whole numbers, so the
        // result is exact. Every cost is below the gate, so no pair is
        // excluded; a pair without overlap costs as much as no pair.
        let cost: Vec<Vec<f64>> = overlap
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&frames| (longest - frames) as f64)
                    .collect()
            })
            .collect();
        hungarian_assignment(&cost, (longest + 1) as f64)
            .matches
            .iter()
            .map(|&(gt, track)| overlap[gt][track])
            .sum()
    }

    /// Overlaps as targets × tracks, without identities that never meet one.
    fn overlap_matrix(&self) -> Vec<Vec<usize>> {
        let mut rows = HashMap::new();
        let mut cols = HashMap::new();
        for &(gt_id, track_id) in self.frames_close.keys() {
            let next = rows.len();
            rows.entry(gt_id).or_insert(next);
            let next = cols.len();
            cols.entry(track_id).or_insert(next);
        }
        let mut overlap = vec![vec![0; cols.len()]; rows.len()];
        for ((gt_id, track_id), &frames) in &self.frames_close {
            overlap[rows[gt_id]][cols[track_id]] = frames;
        }
        overlap
    }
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
                    out.frames_close.insert((gt as u64, track as u64), frames);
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
                            0
                        }
                    })
                    .collect()
            })
            .collect();
        let expected: usize = overlap.iter().map(|row| row.iter().max().unwrap()).sum();
        let table = table(&overlap);
        let start = std::time::Instant::now();
        assert_eq!(table.idtp(), expected);
        let elapsed = start.elapsed();
        println!("100 targets, 1000 tracks: {elapsed:?}");
        assert!(elapsed.as_secs() < 10, "matching took {elapsed:?}");
    }
}
