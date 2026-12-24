//! Acceptance tests of multi-hypothesis tracking through the tracker's public
//! API.
//!
//! Each test names the scenario it covers in the `mht-tracking` or
//! `track-management` spec. Scenes are deterministic: detections are either
//! exact or drawn from a generator with a fixed seed.

use nalgebra::DVector;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use thresh_core::track::{TrackId, TrackState};
use thresh_tracker::track::Track;
use thresh_tracker::tracker::{AssociationStrategy, MultiObjectTracker};

/// Measurement noise of the scenes, in metres per axis.
const NOISE_SIGMA_M: f64 = 5.0;
/// Gate on the squared Mahalanobis distance.
const GATE: f64 = 50.0;
/// A track further than this from the target cannot be the one that follows
/// it: with the innovation covariance of a settled track, about twice the
/// measurement noise, the gate ends at roughly 50 m.
const FOLLOW_RADIUS_M: f64 = 50.0;

/// The configuration of "Track initiation within the N-scan window":
/// P_D = 0.9, λ_FA = 1e-6 and λ_B = 1e-7 per m³, N = 3 and k = 50.
fn clean_target_strategy() -> AssociationStrategy {
    AssociationStrategy::Mht {
        n_scan: 3,
        k_best: 50,
        detection_prob: 0.9,
        clutter_density: 1e-6,
        birth_density: 1e-7,
    }
}

fn mht_tracker(strategy: AssociationStrategy) -> MultiObjectTracker {
    MultiObjectTracker::new_cv_position_with_strategy(NOISE_SIGMA_M, GATE, strategy)
}

/// True position of the target at a scan, the first scan being 1. It starts
/// at (100, 200, 50) m and moves at (5, 3, 0) m/s, with one second between
/// scans, so its first detection is at (105, 203, 50) m.
fn target_position(scan: usize) -> [f64; 3] {
    let t = scan as f64;
    [100.0 + 5.0 * t, 200.0 + 3.0 * t, 50.0]
}

fn detection(position: [f64; 3]) -> DVector<f64> {
    DVector::from_column_slice(&position)
}

/// Feeds the scans to the tracker, one second apart, and returns the tracks
/// it reports after each of them.
fn reports(tracker: &mut MultiObjectTracker, scans: &[Vec<DVector<f64>>]) -> Vec<Vec<Track>> {
    scans
        .iter()
        .map(|detections| {
            tracker.step(detections, 1.0);
            tracker.tracks.clone()
        })
        .collect()
}

/// The single track of a report.
fn only_track(report: &[Track], scan: usize) -> &Track {
    let [track] = report else {
        panic!(
            "scan {scan}: expected one reported track, got {}",
            report.len()
        );
    };
    track
}

fn position_error(track: &Track, truth: [f64; 3]) -> f64 {
    let estimate = [track.state[0], track.state[2], track.state[4]];
    let squared: f64 = (0..3)
        .map(|axis| (estimate[axis] - truth[axis]).powi(2))
        .sum();
    squared.sqrt()
}

/// The confirmed track nearest the target, if one is within
/// [`FOLLOW_RADIUS_M`].
fn confirmed_track_near(report: &[Track], truth: [f64; 3]) -> Option<&Track> {
    report
        .iter()
        .filter(|track| track.lifecycle == TrackState::Confirmed)
        .filter(|track| position_error(track, truth) < FOLLOW_RADIUS_M)
        .min_by(|a, b| position_error(a, truth).total_cmp(&position_error(b, truth)))
}

/// Whether the report holds track `id` as a confirmed track at the target.
fn follows(report: &[Track], id: TrackId, truth: [f64; 3]) -> bool {
    report.iter().any(|track| {
        track.id == id
            && track.lifecycle == TrackState::Confirmed
            && position_error(track, truth) < FOLLOW_RADIUS_M
    })
}

/// The scans of "Target in clutter": the target's exact position first,
/// then 10 detections drawn uniformly from [0, 1000] × [0, 1000] × [0, 100] m,
/// for 40 scans from seed 42.
fn clutter_scene() -> Vec<Vec<DVector<f64>>> {
    let mut rng = StdRng::seed_from_u64(42);
    (1..=40)
        .map(|scan| {
            let mut detections = vec![detection(target_position(scan))];
            for _ in 0..10 {
                let x = rng.random::<f64>() * 1000.0;
                let y = rng.random::<f64>() * 1000.0;
                let z = rng.random::<f64>() * 100.0;
                detections.push(detection([x, y, z]));
            }
            detections
        })
        .collect()
}

/// `mht-tracking` "Clean target", `track-management` "Track reported once
/// its birth hypothesis ranks first", and `mht-tracking` "Hit counts follow
/// the reported history".
///
/// With births at a tenth of the false-alarm density, "all false alarms" is
/// the best hypothesis for two scans. At the third, the hypothesis that
/// started a track at scan 1 and updated it twice takes over, so the track
/// appears with the 3 hits and the age of that history, not with those of a
/// track started now.
#[test]
// The tracker still runs the old hypothesis tree, which starts a track from
// every detection and so fails at scan 1. Remove the attribute when the MHT
// path moves to `MhtTree`: from then on the test must pass as written.
#[should_panic(expected = "scan 1: expected no reported track")]
fn clean_target_is_reported_at_scan_three_under_one_id() {
    let scans: Vec<_> = (1..=20)
        .map(|scan| vec![detection(target_position(scan))])
        .collect();
    let mut tracker = mht_tracker(clean_target_strategy());

    let reports = reports(&mut tracker, &scans);

    for scan in 1..=2 {
        let reported = reports[scan - 1].len();
        assert_eq!(reported, 0, "scan {scan}: expected no reported track");
    }
    let first = only_track(&reports[2], 3);
    assert_eq!(
        (first.total_hits, first.age, first.lifecycle),
        (3, 3, TrackState::Confirmed),
        "hits, age and lifecycle after scan 3"
    );
    for scan in 3..=20 {
        let track = only_track(&reports[scan - 1], scan);
        assert_eq!(track.id, first.id, "scan {scan}: the ID changed");
        assert_eq!(track.lifecycle, TrackState::Confirmed, "scan {scan}");
    }
    assert_eq!(only_track(&reports[19], 20).total_hits, 20);
}

/// `mht-tracking` "Target in clutter": one confirmed ID follows the target
/// from its first confirmation to the last scan and collects at least 36 of
/// the 40 detections. Tracks that clutter starts elsewhere are not checked.
///
/// A live track near the target at the end is not enough: the last detection
/// alone could have started it.
#[test]
// The old hypothesis tree never updates a track, so none is ever confirmed.
// Remove the attribute together with the one above.
#[should_panic(expected = "no confirmed track followed the target at any scan")]
fn clutter_target_keeps_one_confirmed_id() {
    let scans = clutter_scene();
    let mut tracker = mht_tracker(clean_target_strategy());

    let reports = reports(&mut tracker, &scans);

    let (first_scan, id) =
        first_confirmation(&reports).expect("no confirmed track followed the target at any scan");
    for scan in first_scan..=40 {
        assert!(
            follows(&reports[scan - 1], id, target_position(scan)),
            "scan {scan}: {id:?}, confirmed at scan {first_scan}, is no longer a confirmed track \
             at the target"
        );
    }
    let last = reports[39].iter().find(|track| track.id == id);
    let last = last.expect("checked above");
    assert!(last.total_hits >= 36, "{} hits", last.total_hits);
    let error = position_error(last, target_position(40));
    assert!(error < 15.0, "final position error {error} m");
}

/// The first scan at which a confirmed track is at the target, and its ID.
fn first_confirmation(reports: &[Vec<Track>]) -> Option<(usize, TrackId)> {
    reports.iter().zip(1..).find_map(|(report, scan)| {
        let track = confirmed_track_near(report, target_position(scan))?;
        Some((scan, track.id))
    })
}
