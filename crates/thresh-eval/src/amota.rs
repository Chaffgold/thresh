//! AMOTA and AMOTP as the nuScenes tracking benchmark computes them.
//!
//! MOTA describes a tracker at one operating point. AMOTA and AMOTP average
//! over many: for each of 40 recall points, only the tracks whose confidence
//! score reaches a threshold are kept, and a recall-normalised MOTA (MOTAR)
//! and the MOTP of these tracks are computed.
//!
//! The reference is the evaluation code of the nuScenes devkit
//! (`eval/tracking/algo.py` and `metrics.py`) with `motmetrics` 1.4.0. Where
//! the README of the devkit and its code differ, this module follows the code.
//!
//! # Rare ID switches count little
//!
//! The recall in MOTAR counts matches without ID switches, which makes MOTAR
//! equal to `max(0, 1 − FP / matches)`. An ID switch is not an error of its
//! own. It is one match less, which lowers the highest recall that is reached
//! and raises `FP / matches`. A target that is covered for 100 frames by ten
//! successive tracks of 10 frames still has an AMOTA of 0.9. Use
//! [`crate::metrics::compute_idf1`] to judge identities.
//!
//! # Difference from MOTA in this crate
//!
//! A target keeps its previous track while that track is close enough, and the
//! remaining pairs are matched with as many pairs as possible first.
//! [`crate::metrics::compute_mot_metrics`] matches each frame anew. The two
//! can therefore count different matches in the same frames.

use std::collections::{HashMap, HashSet};
use std::fmt;

use thresh_association::hungarian::hungarian_assignment;

use crate::matching::FrameData;

/// Parameters of [`compute_amota`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmotaParams {
    /// A pair can match if its distance is strictly below this value (metres).
    /// It is also the AMOTP of a recall point that is not reached.
    pub distance_threshold: f64,
    /// Measure the distance in x and y only.
    pub ground_plane: bool,
    /// The lowest recall point; the highest is 1.
    pub min_recall: f64,
    /// Number of evenly spaced recall points.
    pub recall_points: usize,
}

impl AmotaParams {
    /// The configuration of the nuScenes tracking challenge: 2 m in the ground
    /// plane, 40 recall points from 0.1 to 1.
    pub fn nuscenes() -> Self {
        Self {
            distance_threshold: 2.0,
            ground_plane: true,
            min_recall: 0.1,
            recall_points: 40,
        }
    }

    fn validate(&self) -> Result<(), AmotaError> {
        if !(self.distance_threshold.is_finite() && self.distance_threshold > 0.0) {
            return Err(AmotaError::InvalidParameter("distance_threshold"));
        }
        if !(self.min_recall > 0.0 && self.min_recall <= 1.0) {
            return Err(AmotaError::InvalidParameter("min_recall"));
        }
        if self.recall_points == 0 {
            return Err(AmotaError::InvalidParameter("recall_points"));
        }
        Ok(())
    }

    fn distance(&self, a: &[f64; 3], b: &[f64; 3]) -> f64 {
        let dz = if self.ground_plane { 0.0 } else { a[2] - b[2] };
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + dz.powi(2)).sqrt()
    }

    /// Evenly spaced recall points in ascending order, rounded to 12 decimals
    /// as in the devkit, so that a recall of exactly 0.7 reaches the point 0.7.
    fn recall_grid(&self) -> Vec<f64> {
        let step = (1.0 - self.min_recall) / (self.recall_points.max(2) - 1) as f64;
        (0..self.recall_points)
            .map(|i| ((self.min_recall + i as f64 * step) * 1e12).round_ties_even() / 1e12)
            .collect()
    }
}

/// Result of [`compute_amota`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Amota {
    /// Mean MOTAR over the recall points; 0 is the worst, 1 the best.
    pub amota: f64,
    /// Mean MOTP over the recall points in metres; lower is better.
    pub amotp: f64,
    /// Number of recall points averaged over.
    pub recall_points: usize,
    /// Recall points that the tracker reaches. The others count as the worst
    /// value.
    pub reached_points: usize,
    /// Different score thresholds among the reached points. With 1, the
    /// averages describe a single operating point. Equal scores give 1
    /// (0 if no point is reached), but 1 does not prove equal scores; see
    /// [`uniform_scores_note`].
    pub score_thresholds: usize,
}

/// Why [`compute_amota`] gives no value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AmotaError {
    /// A track in the sequence has no score.
    MissingScore { track_id: u64 },
    /// The score of a track is NaN or infinite.
    NonFiniteScore { track_id: u64, score: f64 },
    /// The named field of [`AmotaParams`] is out of range.
    InvalidParameter(&'static str),
}

impl fmt::Display for AmotaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingScore { track_id } => write!(f, "track {track_id} has no score"),
            Self::NonFiniteScore { track_id, score } => {
                write!(
                    f,
                    "track {track_id} has the score {score}, which is not finite"
                )
            }
            Self::InvalidParameter(name) => write!(f, "AMOTA parameter `{name}` is out of range"),
        }
    }
}

impl std::error::Error for AmotaError {}

/// Mean score of each track from `(track_id, score)` observations, which is
/// how nuScenes scores a track. Equal observations give exactly that score,
/// whatever their number, so that tracks with equal scores stay equal.
pub fn mean_track_scores(observations: impl IntoIterator<Item = (u64, f64)>) -> HashMap<u64, f64> {
    struct Scores {
        first: f64,
        all_equal: bool,
        sum: f64,
        count: usize,
    }
    let mut tracks: HashMap<u64, Scores> = HashMap::new();
    for (track_id, score) in observations {
        let scores = tracks.entry(track_id).or_insert(Scores {
            first: score,
            all_equal: true,
            sum: 0.0,
            count: 0,
        });
        scores.all_equal &= score == scores.first;
        scores.sum += score;
        scores.count += 1;
    }
    let mean = |s: Scores| match s.all_equal {
        true => s.first,
        false => s.sum / s.count as f64,
    };
    tracks.into_iter().map(|(id, s)| (id, mean(s))).collect()
}

/// What to say next to AMOTA when all tracks have the same score, or `None`
/// when they do not or there is no track.
///
/// AMOTA then describes a single operating point and cannot be compared with
/// published results.
pub fn uniform_scores_note(track_scores: &HashMap<u64, f64>) -> Option<&'static str> {
    let mut scores = track_scores.values();
    let first = scores.next()?;
    scores.all(|score| score == first).then_some(
        "AMOTA/AMOTP: all tracks have the same score, so these values are not comparable \
         with published detector-fed results.",
    )
}

/// Compute AMOTA and AMOTP of one class.
///
/// `track_scores` holds one confidence score per track; only their order and
/// spacing matter, not their scale. See [`mean_track_scores`]. Identities must
/// be unique within a frame, and across sequences that are joined.
///
/// The [module documentation](crate::amota) explains how the matching differs
/// from that of MOTA and why ID switches count little.
///
/// Returns `Ok(None)` when there is no ground truth, because AMOTA is not
/// defined then.
///
/// # Errors
///
/// A track without a finite score is an error. It is never replaced by a
/// default, because the result would look like a benchmark value.
pub fn compute_amota(
    frames: &[FrameData],
    track_scores: &HashMap<u64, f64>,
    params: &AmotaParams,
) -> Result<Option<Amota>, AmotaError> {
    params.validate()?;
    check_scores(frames, track_scores)?;
    let gt_count: usize = frames.iter().map(|frame| frame.gt.len()).sum();
    if gt_count == 0 {
        return Ok(None);
    }

    let thresholds = score_thresholds(frames, track_scores, params, gt_count);
    let mut sums = (0.0, 0.0);
    let mut distinct = 0;
    let mut previous: Option<(f64, (f64, f64))> = None;
    for &threshold in &thresholds {
        // Equal thresholds are neighbours, because recall points ascend.
        let values = match previous {
            Some((last, values)) if last == threshold => values,
            _ => {
                distinct += 1;
                let counts = count_events(frames, |id| track_scores[&id] >= threshold, params);
                (counts.motar(gt_count), counts.motp(params))
            }
        };
        previous = Some((threshold, values));
        sums.0 += values.0;
        sums.1 += values.1;
    }

    let missed = (params.recall_points - thresholds.len()) as f64;
    let points = params.recall_points as f64;
    Ok(Some(Amota {
        amota: sums.0 / points,
        amotp: (sums.1 + missed * params.distance_threshold) / points,
        recall_points: params.recall_points,
        reached_points: thresholds.len(),
        score_thresholds: distinct,
    }))
}

fn check_scores(frames: &[FrameData], track_scores: &HashMap<u64, f64>) -> Result<(), AmotaError> {
    for &(track_id, _) in frames.iter().flat_map(|frame| &frame.tracks) {
        match track_scores.get(&track_id) {
            None => return Err(AmotaError::MissingScore { track_id }),
            Some(&score) if !score.is_finite() => {
                return Err(AmotaError::NonFiniteScore { track_id, score });
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// Score threshold of each recall point that is reached, in the order of the
/// points.
///
/// With all tracks kept, the k-th best score among the matches gives the
/// recall `k / gt_count`. The thresholds between are interpolated linearly.
fn score_thresholds(
    frames: &[FrameData],
    track_scores: &HashMap<u64, f64>,
    params: &AmotaParams,
    gt_count: usize,
) -> Vec<f64> {
    let mut scores: Vec<f64> = count_events(frames, |_| true, params)
        .matched_tracks
        .iter()
        .map(|id| track_scores[id])
        .collect();
    scores.sort_by(|a, b| b.total_cmp(a));
    let recalls: Vec<f64> = (1..=scores.len())
        .map(|k| k as f64 / gt_count as f64)
        .collect();
    let Some(&highest) = recalls.last() else {
        return Vec::new();
    };
    params
        .recall_grid()
        .into_iter()
        .take_while(|&recall| recall <= highest)
        .map(|recall| interpolate(recall, &recalls, &scores))
        .collect()
}

/// Piecewise linear value at `x`, constant outside of the ascending `xs`.
fn interpolate(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let above = xs.partition_point(|&other| other <= x);
    if above == 0 {
        return ys[0];
    }
    let below = above - 1;
    // The slope may overflow for huge scores, and 0 · ∞ is not a number.
    if above == xs.len() || x == xs[below] {
        return ys[below];
    }
    let slope = (ys[above] - ys[below]) / (xs[above] - xs[below]);
    slope * (x - xs[below]) + ys[below]
}

/// CLEAR MOT events of a sequence.
#[derive(Debug, Default)]
struct EventCounts {
    /// The track of each match that is not an ID switch.
    matched_tracks: Vec<u64>,
    switches: usize,
    misses: usize,
    false_positives: usize,
    /// Summed distance of the matches and the ID switches.
    distance: f64,
}

impl EventCounts {
    fn motar(&self, gt_count: usize) -> f64 {
        let gt = gt_count as f64;
        let recall = self.matched_tracks.len() as f64 / gt;
        if recall == 0.0 {
            return 0.0;
        }
        let errors = (self.misses + self.switches + self.false_positives) as f64;
        (1.0 - (errors - (1.0 - recall) * gt) / (recall * gt)).max(0.0)
    }

    fn motp(&self, params: &AmotaParams) -> f64 {
        match self.matched_tracks.len() + self.switches {
            0 => params.distance_threshold,
            pairs => self.distance / pairs as f64,
        }
    }
}

/// Match the tracks that `keep` accepts, frame by frame.
fn count_events(
    frames: &[FrameData],
    keep: impl Fn(u64) -> bool,
    params: &AmotaParams,
) -> EventCounts {
    let mut counts = EventCounts::default();
    // Each target's most recent track. It outlives gaps.
    let mut last_track: HashMap<u64, u64> = HashMap::new();
    for frame in frames {
        let tracks: Vec<_> = frame.tracks.iter().filter(|t| keep(t.0)).copied().collect();
        let pairs = match_with_memory(&frame.gt, &tracks, &last_track, params);
        counts.misses += frame.gt.len() - pairs.len();
        counts.false_positives += tracks.len() - pairs.len();
        for (gt_id, track_id, distance) in pairs {
            counts.distance += distance;
            match last_track.insert(gt_id, track_id) {
                Some(previous) if previous != track_id => counts.switches += 1,
                _ => counts.matched_tracks.push(track_id),
            }
        }
    }
    counts
}

type Object = (u64, [f64; 3]);

/// Pairs `(gt_id, track_id, distance)` of one frame: first the targets that
/// keep their track, then the best matching of the rest.
fn match_with_memory(
    gt: &[Object],
    tracks: &[Object],
    last_track: &HashMap<u64, u64>,
    params: &AmotaParams,
) -> Vec<(u64, u64, f64)> {
    let mut pairs = Vec::new();
    let mut free_gt: Vec<Object> = Vec::new();
    let mut taken: HashSet<u64> = HashSet::new();
    for &(gt_id, position) in gt {
        let kept = last_track
            .get(&gt_id)
            .filter(|id| !taken.contains(id))
            .and_then(|id| tracks.iter().find(|track| track.0 == *id))
            .map(|track| (track.0, params.distance(&position, &track.1)))
            .filter(|&(_, distance)| distance < params.distance_threshold);
        match kept {
            Some((track_id, distance)) => {
                taken.insert(track_id);
                pairs.push((gt_id, track_id, distance));
            }
            None => free_gt.push((gt_id, position)),
        }
    }
    let free_tracks: Vec<Object> = tracks
        .iter()
        .filter(|track| !taken.contains(&track.0))
        .copied()
        .collect();
    pairs.extend(match_most_pairs(&free_gt, &free_tracks, params));
    pairs
}

/// The matching with the most pairs below the threshold, and among those the
/// one with the smallest total distance.
fn match_most_pairs(
    gt: &[Object],
    tracks: &[Object],
    params: &AmotaParams,
) -> Vec<(u64, u64, f64)> {
    // One pair more is worth more than any total distance.
    let excluded = params.distance_threshold * (2 * gt.len().min(tracks.len()) + 1) as f64;
    let cost: Vec<Vec<f64>> = gt
        .iter()
        .map(|(_, a)| {
            tracks
                .iter()
                .map(|(_, b)| params.distance(a, b))
                .map(|d| {
                    if d < params.distance_threshold {
                        d
                    } else {
                        excluded
                    }
                })
                .collect()
        })
        .collect();
    hungarian_assignment(&cost, excluded)
        .matches
        .iter()
        .map(|&(i, j)| (gt[i].0, tracks[j].0, cost[i][j]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(id: u64, x: f64, y: f64) -> Object {
        (id, [x, y, 0.0])
    }

    fn uniform(frames: &[FrameData]) -> HashMap<u64, f64> {
        let ids = frames.iter().flat_map(|f| &f.tracks);
        ids.map(|t| (t.0, 1.0)).collect()
    }

    fn nuscenes(frames: &[FrameData], scores: &HashMap<u64, f64>) -> Amota {
        compute_amota(frames, scores, &AmotaParams::nuscenes())
            .unwrap()
            .unwrap()
    }

    fn assert_near(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn a_target_keeps_its_track_while_it_is_close() {
        let last = HashMap::from([(1, 10)]);
        let tracks = [object(10, 1.5, 0.0), object(11, 0.1, 0.0)];
        let params = AmotaParams::nuscenes();
        let kept = match_with_memory(&[object(1, 0.0, 0.0)], &tracks, &last, &params);
        assert_eq!(kept, vec![(1, 10, 1.5)]);
        let anew = match_with_memory(&[object(1, 0.0, 0.0)], &tracks, &HashMap::new(), &params);
        assert_eq!(anew, vec![(1, 11, 0.1)]);
        let too_far = [object(10, 2.0, 0.0), object(11, 0.1, 0.0)];
        let changed = match_with_memory(&[object(1, 0.0, 0.0)], &too_far, &last, &params);
        assert_eq!(changed, vec![(1, 11, 0.1)]);
    }

    #[test]
    fn only_one_target_keeps_a_shared_track() {
        let last = HashMap::from([(1, 10), (2, 10)]);
        let gt = [object(1, 1.0, 0.0), object(2, 0.0, 0.0)];
        let pairs = match_with_memory(
            &gt,
            &[object(10, 0.0, 0.0)],
            &last,
            &AmotaParams::nuscenes(),
        );
        assert_eq!(pairs, vec![(1, 10, 1.0)]);
    }

    #[test]
    fn most_pairs_come_before_the_smallest_distance() {
        let gt = [object(1, 0.0, 0.0), object(2, 1.2, 0.0)];
        // Track 10 lies on target 2, but only target 2 is close to track 11.
        let tracks = [object(10, 1.2, 0.0), object(11, 1.0, 1.9)];
        let mut pairs = match_most_pairs(&gt, &tracks, &AmotaParams::nuscenes());
        pairs.sort_by_key(|pair| pair.0);
        let ids: Vec<_> = pairs.iter().map(|&(g, t, _)| (g, t)).collect();
        assert_eq!(ids, vec![(1, 10), (2, 11)]);
    }

    #[test]
    fn a_new_track_after_a_gap_is_an_id_switch() {
        let frame = |tracks: Vec<Object>| FrameData {
            gt: vec![object(1, 0.0, 0.0)],
            tracks,
        };
        let frames = [
            frame(vec![object(10, 0.0, 0.0)]),
            frame(vec![]),
            frame(vec![object(11, 0.5, 0.0)]),
            frame(vec![object(11, 0.5, 0.0)]),
        ];
        let counts = count_events(&frames, |_| true, &AmotaParams::nuscenes());
        assert_eq!(counts.matched_tracks, vec![10, 11]);
        assert_eq!((counts.switches, counts.misses), (1, 1));
        assert_near(counts.distance, 1.0);
    }

    #[test]
    fn interpolation_between_and_outside_the_points() {
        let (xs, ys) = ([0.2, 0.4, 0.8], [0.9, 0.5, 0.1]);
        assert_eq!(interpolate(0.1, &xs, &ys), 0.9);
        assert_eq!(interpolate(0.4, &xs, &ys), 0.5);
        assert_near(interpolate(0.3, &xs, &ys), 0.7);
        assert_near(interpolate(0.6, &xs, &ys), 0.3);
        assert_eq!(interpolate(0.8, &xs, &ys), 0.1);
    }

    #[test]
    fn recall_grid_ends_at_one() {
        let grid = AmotaParams::nuscenes().recall_grid();
        assert_eq!(grid.len(), 40);
        assert_eq!((grid[0], grid[39]), (0.1, 1.0));
        let single = AmotaParams {
            recall_points: 1,
            ..AmotaParams::nuscenes()
        };
        assert_eq!(single.recall_grid(), vec![0.1]);
    }

    /// Spec "A false track with a low score".
    #[test]
    fn low_scored_false_track_is_filtered_out() {
        let frames: Vec<FrameData> = (0..100)
            .map(|k| {
                let mut tracks = vec![object(9, 0.5, 0.0), object(7, 50.0, 0.0)];
                if k >= 20 {
                    tracks.push(object(8, 100.5, 0.0));
                }
                FrameData {
                    gt: vec![object(1, 0.0, 0.0), object(2, 100.0, 0.0)],
                    tracks,
                }
            })
            .collect();
        let result = nuscenes(&frames, &HashMap::from([(9, 0.9), (8, 0.6), (7, 0.2)]));
        // 180 of 200 are matched: 35 of 40 points are reached, without errors.
        assert_near(result.amota, 35.0 / 40.0);
        assert_near(result.amotp, (35.0 * 0.5 + 5.0 * 2.0) / 40.0);
        assert_eq!((result.reached_points, result.score_thresholds), (35, 2));
        let (mota, _, _) = crate::metrics::compute_mot_metrics(&frames, 2.0);
        assert_near(mota, 0.4);
    }

    /// Spec "Equal scores do not give MOTA" and "Uniform scores are visible".
    #[test]
    fn equal_scores_do_not_give_mota() {
        let frames: Vec<FrameData> = (0..100)
            .map(|k| FrameData {
                gt: vec![object(1, 0.0, 0.0)],
                tracks: if k < 5 {
                    vec![]
                } else {
                    vec![object(9, 0.5, 0.0)]
                },
            })
            .collect();
        let result = nuscenes(&frames, &uniform(&frames));
        assert_near(result.amota, 0.925);
        assert_near(result.amotp, 0.6125);
        assert_eq!((result.recall_points, result.score_thresholds), (40, 1));
        let (mota, _, _) = crate::metrics::compute_mot_metrics(&frames, 2.0);
        assert_near(mota, 0.95);
    }

    /// Spec "Distance-dependent recall": more misses at long range lower
    /// AMOTA although no point has a false track.
    #[test]
    fn misses_at_long_range_lower_amota() {
        let run = |missed_beyond: usize| {
            let frames: Vec<FrameData> = (0..100)
                .map(|k| FrameData {
                    gt: vec![object(1, k as f64 * 10.0, 0.0)],
                    tracks: if k < missed_beyond {
                        vec![object(9, k as f64 * 10.0, 0.0)]
                    } else {
                        vec![]
                    },
                })
                .collect();
            nuscenes(&frames, &uniform(&frames)).amota
        };
        assert_near(run(100), 1.0);
        assert!(run(80) < run(100) && run(50) < run(80));
    }

    #[test]
    fn a_track_without_a_finite_score_is_an_error() {
        let frames = [FrameData {
            gt: vec![object(1, 0.0, 0.0)],
            tracks: vec![object(9, 0.0, 0.0), object(8, 5.0, 0.0)],
        }];
        let run = |scores| compute_amota(&frames, &scores, &AmotaParams::nuscenes());
        let missing = run(HashMap::from([(9, 1.0)])).unwrap_err();
        assert_eq!(missing, AmotaError::MissingScore { track_id: 8 });
        assert!(missing.to_string().contains("track 8"));
        let nan = run(HashMap::from([(9, 1.0), (8, f64::NAN)])).unwrap_err();
        assert!(matches!(
            nan,
            AmotaError::NonFiniteScore { track_id: 8, .. }
        ));
        assert!(nan.to_string().contains("track 8"));
        let infinite = run(HashMap::from([(9, 1.0), (8, f64::INFINITY)])).unwrap_err();
        assert!(matches!(
            infinite,
            AmotaError::NonFiniteScore { track_id: 8, .. }
        ));
    }

    #[test]
    fn no_ground_truth_gives_no_value() {
        let frames = [FrameData {
            gt: vec![],
            tracks: vec![object(9, 0.0, 0.0)],
        }];
        let result = compute_amota(&frames, &uniform(&frames), &AmotaParams::nuscenes());
        assert_eq!(result, Ok(None));
        // A missing score is an error even then.
        let result = compute_amota(&frames, &HashMap::new(), &AmotaParams::nuscenes());
        assert_eq!(result, Err(AmotaError::MissingScore { track_id: 9 }));
    }

    #[test]
    fn nothing_tracked_gives_the_worst_values() {
        let gt = vec![object(1, 0.0, 0.0)];
        for tracks in [vec![], vec![object(9, 30.0, 0.0)]] {
            let frames = [FrameData {
                gt: gt.clone(),
                tracks,
            }];
            let result = nuscenes(&frames, &uniform(&frames));
            assert_eq!((result.amota, result.amotp), (0.0, 2.0));
            assert_eq!((result.reached_points, result.score_thresholds), (0, 0));
        }
    }

    #[test]
    fn parameters_are_checked() {
        let good = AmotaParams::nuscenes();
        let bad = [
            (
                "distance_threshold",
                AmotaParams {
                    distance_threshold: f64::NAN,
                    ..good
                },
            ),
            (
                "distance_threshold",
                AmotaParams {
                    distance_threshold: 0.0,
                    ..good
                },
            ),
            (
                "min_recall",
                AmotaParams {
                    min_recall: 0.0,
                    ..good
                },
            ),
            (
                "min_recall",
                AmotaParams {
                    min_recall: 1.1,
                    ..good
                },
            ),
            (
                "recall_points",
                AmotaParams {
                    recall_points: 0,
                    ..good
                },
            ),
        ];
        for (name, params) in bad {
            let error = compute_amota(&[], &HashMap::new(), &params).unwrap_err();
            assert_eq!(error, AmotaError::InvalidParameter(name));
            assert!(error.to_string().contains(name));
        }
    }

    #[test]
    fn height_counts_unless_the_ground_plane_is_used() {
        let frames = [FrameData {
            gt: vec![(1, [0.0; 3])],
            tracks: vec![(9, [0.5, 0.0, 5.0])],
        }];
        let params = AmotaParams {
            ground_plane: false,
            ..AmotaParams::nuscenes()
        };
        assert_eq!(nuscenes(&frames, &uniform(&frames)).amota, 1.0);
        let result = compute_amota(&frames, &uniform(&frames), &params);
        assert_eq!(result.unwrap().unwrap().amota, 0.0);
    }

    #[test]
    fn track_scores_are_means_of_their_observations() {
        let scores = mean_track_scores([(1, 0.5), (2, 0.9), (1, 1.0)]);
        assert_eq!(scores, HashMap::from([(1, 0.75), (2, 0.9)]));
        assert_eq!(uniform_scores_note(&scores), None);
        assert_eq!(uniform_scores_note(&HashMap::new()), None);
        for uniform in [vec![(1, 0.5)], vec![(1, 1.0), (2, 1.0)]] {
            let note = uniform_scores_note(&uniform.into_iter().collect()).unwrap();
            assert!(note.contains("AMOTA") && note.contains("same score"));
            assert!(note.contains("not comparable"));
        }
    }

    /// A plain sum of 0.7 gives different means for 60 and for 100 boxes, and
    /// the false track would drop out although all scores are equal.
    #[test]
    fn equal_scores_give_equal_means() {
        for score in [0.1, 0.3, 0.7, 0.8, 0.9, 0.95] {
            let boxes = |id: u64, n: usize| std::iter::repeat_n((id, score), n);
            let scores = mean_track_scores(boxes(1, 100).chain(boxes(3, 60)));
            assert_eq!(scores, HashMap::from([(1, score), (3, score)]));
            assert!(uniform_scores_note(&scores).is_some());
            let frames: Vec<FrameData> = (0..100)
                .map(|k| {
                    let mut tracks = vec![object(1, 0.0, 0.0)];
                    if k < 60 {
                        tracks.push(object(3, 80.0, 0.0));
                    }
                    FrameData {
                        gt: vec![object(1, 0.0, 0.0)],
                        tracks,
                    }
                })
                .collect();
            assert_near(nuscenes(&frames, &scores).amota, 0.4);
        }
    }

    /// Hand-derived with a recall of 0.5: the points 0.2 to 0.5 are reached,
    /// the points 0.6 to 1 are not. A track 3 m off is too far for nuScenes.
    #[test]
    fn every_parameter_is_used() {
        let params = AmotaParams {
            distance_threshold: 4.0,
            ground_plane: true,
            min_recall: 0.2,
            recall_points: 9,
        };
        let frames: Vec<FrameData> = (0..100)
            .map(|k| FrameData {
                gt: vec![object(1, 0.0, 0.0)],
                tracks: if k < 50 {
                    vec![]
                } else {
                    vec![object(9, 3.0, 0.0)]
                },
            })
            .collect();
        let result = compute_amota(&frames, &uniform(&frames), &params)
            .unwrap()
            .unwrap();
        assert_near(result.amota, 4.0 / 9.0);
        assert_near(result.amotp, (4.0 * 3.0 + 5.0 * 4.0) / 9.0);
        assert_eq!((result.recall_points, result.reached_points), (9, 4));

        let kept = HashMap::from([(1, 9)]);
        let tracks = [object(9, 3.0, 0.0), object(8, 0.1, 0.0)];
        let pairs = match_with_memory(&[object(1, 0.0, 0.0)], &tracks, &kept, &params);
        assert_eq!(pairs, vec![(1, 9, 3.0)]);
    }

    #[test]
    fn motar_is_never_negative() {
        let frames = [FrameData {
            gt: vec![object(1, 0.0, 0.0)],
            tracks: (0..4)
                .map(|k| object(9 + k, 50.0 * k as f64, 0.0))
                .collect(),
        }];
        assert_eq!(nuscenes(&frames, &uniform(&frames)).amota, 0.0);
    }

    #[test]
    fn a_track_at_the_threshold_does_not_match() {
        let frames = [FrameData {
            gt: vec![object(1, 0.0, 0.0)],
            tracks: vec![object(9, 2.0, 0.0)],
        }];
        let result = nuscenes(&frames, &uniform(&frames));
        assert_eq!((result.amota, result.amotp), (0.0, 2.0));
    }

    /// The devkit gives 0.975 and 0.05 m. The recall point 0.1 lies exactly on
    /// the 13th match, where the slope to the next score overflows.
    #[test]
    fn huge_scores_do_not_lose_a_recall_point() {
        let frames: Vec<FrameData> = (0..130)
            .map(|k| FrameData {
                gt: vec![object(1, 0.0, 0.0)],
                tracks: vec![object(if k < 13 { 5 } else { 6 }, 0.0, 0.0)],
            })
            .collect();
        for score in [0.5, 1e308] {
            let result = nuscenes(&frames, &HashMap::from([(5, score), (6, -score)]));
            assert_near(result.amota, 0.975);
            assert_near(result.amotp, 0.05);
        }
    }
}
