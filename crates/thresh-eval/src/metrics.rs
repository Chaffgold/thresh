//! MOTA, MOTP and IDF1 computation. AMOTA is in [`crate::amota`].

use std::collections::HashMap;

use crate::identity::IdentityOverlap;
use crate::matching::{FrameData, match_frame};

/// Per-frame tracking statistics.
#[derive(Debug, Clone, Default)]
pub struct FrameStats {
    pub true_positives: usize,
    pub false_positives: usize,
    pub false_negatives: usize,
    pub id_switches: usize,
    pub total_distance: f64,
}

/// Compute MOTA, MOTP, and ID switches across all frames.
///
/// Each frame is matched anew, see [`match_frame`]. [`crate::amota`] keeps a
/// target on its previous track while that is close enough, so AMOTA can count
/// different matches in the same frames.
pub fn compute_mot_metrics(frames: &[FrameData], distance_threshold: f64) -> (f64, f64, usize) {
    let mut total_gt = 0usize;
    let mut total_fn = 0usize;
    let mut total_fp = 0usize;
    let mut total_idsw = 0usize;
    let mut total_dist = 0.0f64;
    let mut total_matches = 0usize;

    // Track gt_id -> last assigned track_id for ID switch detection
    let mut last_assignment: HashMap<u64, u64> = HashMap::new();

    for frame in frames {
        let fm = match_frame(frame, distance_threshold);
        total_gt += frame.gt.len();
        total_fn += fm.false_negatives.len();
        total_fp += fm.false_positives.len();

        for &(gt_id, track_id, dist) in &fm.matches {
            total_matches += 1;
            total_dist += dist;

            if let Some(&prev_track) = last_assignment.get(&gt_id)
                && prev_track != track_id
            {
                total_idsw += 1;
            }
            last_assignment.insert(gt_id, track_id);
        }
    }

    // MOTA = 1 - (FN + FP + IDSW) / total_GT
    let mota = if total_gt > 0 {
        1.0 - (total_fn + total_fp + total_idsw) as f64 / total_gt as f64
    } else {
        0.0
    };

    // MOTP = avg localization error for matched pairs
    let motp = if total_matches > 0 {
        total_dist / total_matches as f64
    } else {
        0.0
    };

    (mota, motp, total_idsw)
}

/// Compute IDF1 = 2·IDTP / (2·IDTP + IDFP + IDFN) over the whole sequence.
///
/// Every target is matched to at most one track and every track to at most one
/// target, once for all frames, so that the matched pairs are close to each
/// other in as many frames as possible. These frames are IDTP. The other
/// ground-truth and track observations are IDFN and IDFP. A target that changes
/// its track loses the frames of all tracks but one: covered by three tracks
/// for 40, 30 and 30 frames, it has an IDF1 of 0.4.
///
/// A pair is close if its distance is strictly below `distance_threshold`.
/// Identities must be unique within a frame, and across sequences that are
/// joined. The result is 0 for a sequence without observations.
pub fn compute_idf1(frames: &[FrameData], distance_threshold: f64) -> f64 {
    let mut overlap = IdentityOverlap::default();
    for frame in frames {
        overlap.ingest(frame, distance_threshold);
    }
    overlap.idf1()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perfect_frames() -> Vec<FrameData> {
        (0..10)
            .map(|t| FrameData {
                gt: vec![
                    (1, [t as f64 * 10.0, 0.0, 0.0]),
                    (2, [0.0, t as f64 * 10.0, 0.0]),
                ],
                tracks: vec![
                    (101, [t as f64 * 10.0, 0.0, 0.0]),
                    (102, [0.0, t as f64 * 10.0, 0.0]),
                ],
            })
            .collect()
    }

    #[test]
    fn perfect_tracking_mota_1() {
        let frames = perfect_frames();
        let (mota, motp, idsw) = compute_mot_metrics(&frames, 1.0);
        assert!((mota - 1.0).abs() < 1e-10, "MOTA = {mota}");
        assert!(motp < 1e-10, "MOTP = {motp}");
        assert_eq!(idsw, 0);
    }

    #[test]
    fn perfect_tracking_idf1_1() {
        let frames = perfect_frames();
        let idf1 = compute_idf1(&frames, 1.0);
        assert!((idf1 - 1.0).abs() < 1e-10, "IDF1 = {idf1}");
    }

    /// One target at the origin and the track that covers it in each frame.
    fn covered_by(tracks: impl IntoIterator<Item = u64>) -> Vec<FrameData> {
        tracks
            .into_iter()
            .map(|id| FrameData {
                gt: vec![(1, [0.0; 3])],
                tracks: vec![(id, [0.0; 3])],
            })
            .collect()
    }

    /// Spec "IDF1 with fragmented tracks".
    #[test]
    fn idf1_penalizes_fragments() {
        let frames = covered_by((0..100).map(|k| 10 + u64::from(k >= 40) + u64::from(k >= 70)));
        assert_eq!(compute_idf1(&frames, 1.0), 0.4);
    }

    /// Spec "Two tracks swap targets".
    #[test]
    fn idf1_of_a_swap_at_half_time() {
        let (a, b) = ([0.0; 3], [50.0, 0.0, 0.0]);
        let frames: Vec<FrameData> = (0..100)
            .map(|k| FrameData {
                gt: vec![(1, a), (2, b)],
                tracks: if k < 50 {
                    vec![(10, a), (11, b)]
                } else {
                    vec![(11, a), (10, b)]
                },
            })
            .collect();
        assert_eq!(compute_idf1(&frames, 1.0), 0.5);
        assert_eq!(compute_mot_metrics(&frames, 1.0).2, 2);
    }

    /// Spec "The matching is optimal over all trajectories".
    #[test]
    fn idf1_does_not_take_the_largest_overlap_first() {
        let (a, b) = ([0.0; 3], [50.0, 0.0, 0.0]);
        let mut frames = covered_by([10; 5]);
        frames.extend((0..4).map(|_| FrameData {
            gt: vec![(1, a), (2, b)],
            tracks: vec![(11, a), (10, b)],
        }));
        assert_eq!(compute_idf1(&frames, 1.0), 16.0 / 26.0);
    }

    /// Spec "No identity error": misses and false tracks alone give the F1
    /// score of the matches.
    #[test]
    fn idf1_without_identity_errors_is_the_detection_f1() {
        let mut frames = covered_by([10; 20]);
        for frame in &mut frames[..4] {
            frame.tracks.clear();
        }
        for frame in &mut frames[10..17] {
            frame.tracks.push((99, [30.0, 0.0, 0.0]));
        }
        // 16 matches, 4 misses, 7 false positives.
        assert_eq!(compute_idf1(&frames, 1.0), 32.0 / 43.0);
    }

    #[test]
    fn id_switch_detected() {
        let frames = vec![
            FrameData {
                gt: vec![(1, [0.0, 0.0, 0.0])],
                tracks: vec![(101, [0.0, 0.0, 0.0])],
            },
            FrameData {
                gt: vec![(1, [10.0, 0.0, 0.0])],
                tracks: vec![(102, [10.0, 0.0, 0.0])], // different track ID!
            },
        ];
        let (mota, _, idsw) = compute_mot_metrics(&frames, 1.0);
        assert_eq!(idsw, 1);
        assert!(mota < 1.0);
    }

    #[test]
    fn no_tracks_mota_zero() {
        let frames = vec![FrameData {
            gt: vec![(1, [0.0, 0.0, 0.0])],
            tracks: vec![],
        }];
        let (mota, _, _) = compute_mot_metrics(&frames, 10.0);
        assert!((mota - 0.0).abs() < 1e-10);
    }
}
