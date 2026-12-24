//! Acceptance tests of multi-hypothesis tracking through the tracker's public
//! API.
//!
//! Each test names the scenario it covers in the `mht-tracking` or
//! `track-management` spec. Scenes are deterministic: detections are either
//! exact or drawn from a generator with a fixed seed.

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use thresh_core::ego::{EgoMotion, EgoPose};
use thresh_core::track::{TargetClass, TrackId, TrackState};
use thresh_tracker::heads::TrackHead;
use thresh_tracker::track::Track;
use thresh_tracker::tracker::{AssociationStrategy, MultiObjectTracker, NisStats};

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

/// The clean-target configuration with other densities and another window.
fn strategy(n_scan: usize, clutter_density: f64, birth_density: f64) -> AssociationStrategy {
    AssociationStrategy::Mht {
        n_scan,
        k_best: 50,
        detection_prob: 0.9,
        clutter_density,
        birth_density,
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

/// `count` scans of the clean target. `seen` gives the detection of a scan,
/// or `None` if the target is not detected at it.
fn target_scans(count: usize, seen: impl Fn(usize) -> Option<[f64; 3]>) -> Vec<Vec<DVector<f64>>> {
    (1..=count)
        .map(|scan| seen(scan).map(detection).into_iter().collect())
        .collect()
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

/// Hits, age and lifecycle of every reported track.
fn lifecycles(report: &[Track]) -> Vec<(usize, usize, TrackState)> {
    report
        .iter()
        .map(|track| (track.total_hits, track.age, track.lifecycle))
        .collect()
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
fn clean_target_is_reported_at_scan_three_under_one_id() {
    let scans = target_scans(20, |scan| Some(target_position(scan)));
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

/// `mht-tracking` "A reported track is withdrawn and restored by the
/// tracker", and with it "Track identity across hypotheses" as the tracker
/// reports it.
///
/// Births are twice as likely as false alarms here, so the first detection is
/// reported as a track at once. The empty scan 2 makes "false alarm" the
/// better explanation, because the miss costs more than the birth gained, and
/// the track is withdrawn. The window still holds the decision of scan 1 when
/// scans 3 and 4 bring the evidence, so the same track returns, with the hits
/// and the age of its own history.
#[test]
fn uncommitted_birth_is_withdrawn_and_restored_under_its_id() {
    let scans = target_scans(4, |scan| (scan != 2).then(|| target_position(scan)));
    let mut tracker = mht_tracker(strategy(3, 1e-8, 2e-8));

    let reports = reports(&mut tracker, &scans);

    let per_scan: Vec<_> = reports.iter().map(|report| lifecycles(report)).collect();
    assert_eq!(
        per_scan,
        [
            vec![(1, 1, TrackState::Tentative)],
            vec![],
            vec![(2, 3, TrackState::Tentative)],
            vec![(3, 4, TrackState::Confirmed)],
        ],
        "hits, age and lifecycle after scans 1 to 4"
    );
    let id = only_track(&reports[0], 1).id;
    for scan in 3..=4 {
        let restored = only_track(&reports[scan - 1], scan).id;
        assert_eq!(restored, id, "scan {scan}: the track returned as another");
    }
}

/// `mht-tracking` "A deleted track is restored by a rival hypothesis".
///
/// The Unknown head deletes a track at its fifth missed scan in a row. The
/// target is missed four times and then detected 80 m above its track. At
/// that scan, 13, "the detection is a false alarm", which deletes the track,
/// is slightly ahead of "the detection is the track's". The second detection
/// at that height decides for the rival, which never deleted the track. Its
/// ID was not retired while that hypothesis held it, so the track returns as
/// itself, with the 8 hits before the gap and the 2 after it.
#[test]
fn deleted_track_is_restored_by_a_rival_hypothesis() {
    let scans = target_scans(16, |scan| match scan {
        1..=8 => Some(target_position(scan)),
        9..=12 => None,
        _ => {
            let [x, y, z] = target_position(scan);
            Some([x, y, z + 80.0])
        }
    });
    let mut tracker = mht_tracker(clean_target_strategy());

    let reports = reports(&mut tracker, &scans);

    let id = only_track(&reports[2], 3).id;
    for scan in 3..=12 {
        assert_eq!(only_track(&reports[scan - 1], scan).id, id, "scan {scan}");
    }
    assert_eq!(
        lifecycles(&reports[11]),
        [(8, 12, TrackState::Coasting)],
        "scan 12: one miss short of deletion"
    );
    assert_eq!(
        lifecycles(&reports[12]),
        [],
        "scan 13: the best hypothesis has deleted the track"
    );
    assert_eq!(
        lifecycles(&reports[13]),
        [(10, 14, TrackState::Confirmed)],
        "scan 14: hits, age and lifecycle of the restored track"
    );
    for scan in 14..=16 {
        let track = only_track(&reports[scan - 1], scan);
        assert_eq!(track.id, id, "scan {scan}: restored under another ID");
        let [x, y, z] = target_position(scan);
        let error = position_error(track, [x, y, z + 80.0]);
        assert!(error < 15.0, "scan {scan}: {error} m from the target");
    }
}

/// Everything a report says about a track, with the ID replaced by the order
/// in which IDs first appeared in the run. ID values come from a counter that
/// all trackers of the process share, so they differ between runs.
#[derive(Debug, PartialEq)]
struct ReportedTrack {
    appearance: usize,
    class: TargetClass,
    lifecycle: TrackState,
    counters: [usize; 4],
    state: DVector<f64>,
    covariance: DMatrix<f64>,
    history: Vec<DVector<f64>>,
}

/// The reports of one run of the clutter scene in comparable form, and the
/// innovation statistics after each scan.
fn clutter_run() -> (Vec<Vec<ReportedTrack>>, Vec<NisStats>) {
    let mut tracker = mht_tracker(clean_target_strategy());
    let mut seen: Vec<TrackId> = Vec::new();
    let mut reports = Vec::new();
    let mut statistics = Vec::new();
    for detections in clutter_scene() {
        tracker.step(&detections, 1.0);
        let report = tracker.tracks.iter().map(|track| {
            let known = seen.iter().position(|id| *id == track.id);
            let appearance = known.unwrap_or_else(|| {
                seen.push(track.id);
                seen.len() - 1
            });
            ReportedTrack {
                appearance,
                class: track.class,
                lifecycle: track.lifecycle,
                counters: [
                    track.total_hits,
                    track.hit_streak,
                    track.coast_count,
                    track.age,
                ],
                state: track.state.clone(),
                covariance: track.covariance.clone(),
                history: track.history.clone(),
            }
        });
        reports.push(report.collect());
        statistics.push(tracker.nis_stats());
    }
    (reports, statistics)
}

/// `mht-tracking` "Repeated runs agree", for what the tracker reports: the
/// same scans give the same tracks after every scan, bit for bit, apart from
/// the values of the IDs.
///
/// The scene has hypotheses with equal scores at every scan: each of the
/// eleven detections of a scan can start a track alone, at the same score.
#[test]
fn clutter_scene_is_repeatable_apart_from_id_values() {
    let (first, first_statistics) = clutter_run();
    let (second, second_statistics) = clutter_run();

    assert_eq!(first.len(), 40);
    for (scan, (a, b)) in first.iter().zip(&second).enumerate() {
        assert_eq!(a, b, "the reports differ after scan {}", scan + 1);
    }
    assert_eq!(first_statistics, second_statistics);
    let reported: usize = first.iter().map(Vec::len).sum();
    assert!(
        reported >= 38,
        "the comparison must not be of empty reports"
    );
}

/// `mht-tracking` "Window too short to start a track".
///
/// With a window of one scan, a detection is committed at the next scan. By
/// then its track has one update, through the wide velocity prior of a birth,
/// which does not outweigh births being ten times rarer than false alarms.
/// Every detection is therefore committed as a false alarm, although the
/// scene is the clean target.
#[test]
fn one_scan_window_never_reports_a_track() {
    let scans = target_scans(20, |scan| Some(target_position(scan)));
    let mut tracker = mht_tracker(strategy(1, 1e-6, 1e-7));

    let reports = reports(&mut tracker, &scans);

    for (scan, report) in reports.iter().enumerate() {
        assert!(report.is_empty(), "a track after scan {}", scan + 1);
    }
    assert_eq!(tracker.nis_stats(), NisStats::default());
}

/// `track-management` "Identity preservation through occlusion", under
/// multi-hypothesis tracking: a confirmed track that is missed for three
/// scans coasts and then continues under its ID.
#[test]
fn confirmed_track_keeps_its_id_through_a_three_scan_gap() {
    let scans = target_scans(16, |scan| {
        (!(9..=11).contains(&scan)).then(|| target_position(scan))
    });
    let mut tracker = mht_tracker(clean_target_strategy());

    let reports = reports(&mut tracker, &scans);

    let id = only_track(&reports[2], 3).id;
    for scan in 3..=16 {
        assert_eq!(only_track(&reports[scan - 1], scan).id, id, "scan {scan}");
    }
    let during_the_gap: Vec<_> = (9..=11)
        .map(|scan| lifecycles(&reports[scan - 1]))
        .collect();
    assert_eq!(
        during_the_gap,
        [
            [(8, 9, TrackState::Coasting)],
            [(8, 10, TrackState::Coasting)],
            [(8, 11, TrackState::Coasting)],
        ]
    );
    assert_eq!(lifecycles(&reports[11]), [(9, 12, TrackState::Confirmed)]);
    assert_eq!(lifecycles(&reports[15]), [(13, 16, TrackState::Confirmed)]);
}

/// `mht-tracking` "Track lifecycle within a hypothesis", for a target that
/// vanishes from a scene without clutter: its track coasts and ends at the
/// scan at which the head's deletion policy ends it, not later, and nothing
/// brings it back.
#[test]
fn vanished_target_track_ends_at_the_coast_limit() {
    let coast_limit = TrackHead::unknown().deletion.max_coast_age;
    let last_detection = 8;
    let scans = target_scans(20, |scan| {
        (scan <= last_detection).then(|| target_position(scan))
    });
    let mut tracker = mht_tracker(clean_target_strategy());

    let reports = reports(&mut tracker, &scans);

    let id = only_track(&reports[last_detection - 1], last_detection).id;
    for missed in 1..coast_limit {
        let scan = last_detection + missed;
        let track = only_track(&reports[scan - 1], scan);
        assert_eq!(
            (track.id, track.lifecycle, track.coast_count),
            (id, TrackState::Coasting, missed),
            "scan {scan}"
        );
    }
    for scan in last_detection + coast_limit..=20 {
        assert!(reports[scan - 1].is_empty(), "scan {scan}: a track remains");
    }
}

/// `mht-tracking` "Birth state under multi-hypothesis tracking" through
/// `step_classed`: a track takes the class of the detection that starts it,
/// and with it the head's prior for what is not measured and the head's
/// confirmation policy.
///
/// Births are more likely than false alarms here, so that the scan of the
/// birth already reports the track.
#[test]
fn classed_detections_start_tracks_of_their_class() {
    let noise_sigma = 0.5;
    let strategy = strategy(3, 1e-4, 2e-4);
    let mut tracker =
        MultiObjectTracker::new_cv_position_with_strategy(noise_sigma, 16.0, strategy);
    let scan = |step: f64| {
        vec![
            (detection([10.0 + step, 5.0, 0.0]), TargetClass::Car),
            (
                detection([-20.0, 8.0 + 0.1 * step, 0.0]),
                TargetClass::Pedestrian,
            ),
        ]
    };

    tracker.step_classed(&scan(0.0), 0.1);

    let classes: Vec<_> = tracker.tracks.iter().map(|track| track.class).collect();
    assert_eq!(classes, [TargetClass::Car, TargetClass::Pedestrian]);
    for (track, head) in tracker
        .tracks
        .iter()
        .zip([TrackHead::car(), TrackHead::pedestrian()])
    {
        let variances: Vec<f64> = track.covariance.diagonal().iter().copied().collect();
        let prior = &head.initial_covariance;
        let measured = noise_sigma * noise_sigma;
        assert_eq!(
            variances,
            [measured, prior[1], measured, prior[3], measured, prior[5]],
            "{:?}: measurement noise on the position, the head's prior on the velocity",
            head.class
        );
        assert_eq!(track.lifecycle, TrackState::Tentative);
    }

    // Two hits confirm a car (2 of 3) and a pedestrian (2 of 2). A track of
    // unknown class would need three.
    tracker.step_classed(&scan(1.0), 0.1);
    let confirmed: Vec<_> = tracker
        .tracks
        .iter()
        .map(|track| (track.class, track.total_hits, track.lifecycle))
        .collect();
    assert_eq!(
        confirmed,
        [
            (TargetClass::Car, 2, TrackState::Confirmed),
            (TargetClass::Pedestrian, 2, TrackState::Confirmed),
        ]
    );
}

/// A ballistic detection starts a 7-D track, which is then predicted by the
/// reentry model of its head inside every hypothesis: the tree carries
/// states of any dimension through the observation matrix padded for β.
///
/// The target follows that model above the atmosphere. Its first two
/// detections are 825 m apart, and the head's velocity prior of 1e7 m²/s²
/// spreads the predicted measurement so thinly that the density there is
/// about 2e-12 per m³. A false-alarm density of 1e-12 per m³ is low enough
/// for the track to start; 1e-10 per m³ already delays it.
#[test]
fn ballistic_track_is_held_through_the_reentry_model() {
    let earth_radius = 6_378_137.0;
    let model = TrackHead::ballistic().build_model();
    let mut truth = DVector::from_column_slice(&[
        earth_radius + 1_200_000.0,
        0.0,
        0.0,
        800.0,
        0.0,
        -200.0,
        2_000.0,
    ]);
    let strategy = strategy(3, 1e-12, 1e-13);
    let mut tracker = MultiObjectTracker::new_cv_position_with_strategy(50.0, GATE, strategy);

    let mut reports = Vec::new();
    for _ in 0..12 {
        let position = detection([truth[0], truth[2], truth[4]]);
        tracker.step_classed(&[(position, TargetClass::Ballistic)], 1.0);
        reports.push((tracker.tracks.clone(), [truth[0], truth[2], truth[4]]));
        truth = model.predict(&truth, 1.0);
    }

    assert!(reports[0].0.is_empty() && reports[1].0.is_empty());
    let id = only_track(&reports[2].0, 3).id;
    for (scan, (report, truth)) in reports.iter().enumerate().skip(2) {
        let scan = scan + 1;
        let track = only_track(report, scan);
        assert_eq!(track.id, id, "scan {scan}");
        assert_eq!(
            (track.class, track.state.len(), track.covariance.shape()),
            (TargetClass::Ballistic, 7, (7, 7)),
            "scan {scan}"
        );
        assert_eq!(track.lifecycle, TrackState::Confirmed, "scan {scan}");
        let error = position_error(track, *truth);
        assert!(error < 1.0, "scan {scan}: {error} m from the arc");
    }
    let last = only_track(&reports[11].0, 12);
    assert_eq!(last.total_hits, 12);
    assert!(
        last.state[3] > 700.0 && last.state[5] < -150.0,
        "the velocity was learned from the positions: {}",
        last.state
    );
}

/// A pose at `(x, y, 0)` with heading `yaw` and a nose-up `pitch`.
fn ego_pose(x: f64, y: f64, yaw: f64, pitch: f64, time_s: f64) -> EgoPose {
    let (yaw_w, yaw_z) = ((yaw / 2.0).cos(), (yaw / 2.0).sin());
    let (pitch_w, pitch_y) = ((pitch / 2.0).cos(), (pitch / 2.0).sin());
    // The product of the yaw quaternion (w, 0, 0, z) and the pitch quaternion
    // (w, 0, y, 0).
    EgoPose {
        translation_m: [x, y, 0.0],
        rotation_wxyz: [
            yaw_w * pitch_w,
            -yaw_z * pitch_y,
            yaw_w * pitch_y,
            yaw_z * pitch_w,
        ],
        time_s,
    }
}

/// A world point as the platform sees it: the inverse of
/// `EgoPose::transform_to_world`.
fn seen_from(pose: &EgoPose, world: [f64; 3]) -> DVector<f64> {
    let offset: Vec<f64> = (0..3)
        .map(|axis| world[axis] - pose.translation_m[axis])
        .collect();
    let [w, x, y, z] = pose.rotation_wxyz;
    let inverse = EgoPose {
        translation_m: [0.0; 3],
        rotation_wxyz: [w, -x, -y, -z],
        time_s: pose.time_s,
    };
    detection(inverse.rotate_to_world([offset[0], offset[1], offset[2]]))
}

/// `step_with_ego` under multi-hypothesis tracking: a parked car seen from a
/// platform that drives, turns and pitches is one track under one ID, at
/// rest in the world frame.
#[test]
fn stationary_object_keeps_one_id_from_a_moving_platform() {
    let parked_car = [40.0, 12.0, 0.0];
    let dt = 0.1;
    let mut tracker =
        MultiObjectTracker::new_cv_position_with_strategy(0.5, 16.0, strategy(3, 1e-4, 1e-5));

    let mut reports = Vec::new();
    let mut previous: Option<EgoPose> = None;
    for step in 0..30 {
        let time = f64::from(step) * dt;
        let pose = ego_pose(10.0 * time, 0.0, 0.02 * time, 0.03, time);
        let motion = previous
            .and_then(|previous| EgoMotion::from_pose_pair(&previous, &pose))
            .unwrap_or_else(|| EgoMotion::stationary(pose));
        let seen = seen_from(&pose, parked_car);
        tracker.step_with_ego(&[(seen, TargetClass::Car)], dt, &motion);
        reports.push(tracker.tracks.clone());
        previous = Some(pose);
    }

    let first = reports.iter().position(|report| !report.is_empty());
    let first = first.expect("the car is never reported") + 1;
    assert!(first <= 3, "first reported after scan {first}");
    let id = only_track(&reports[first - 1], first).id;
    for scan in first..=30 {
        let track = only_track(&reports[scan - 1], scan);
        assert_eq!(track.id, id, "scan {scan}");
        assert_eq!(track.class, TargetClass::Car, "scan {scan}");
    }
    let last = only_track(&reports[29], 30);
    assert_eq!(
        (last.total_hits, last.lifecycle),
        (30, TrackState::Confirmed)
    );
    let error = position_error(last, parked_car);
    assert!(error < 0.5, "the car drifted by {error} m");
    let speed = last.state[1].hypot(last.state[3]);
    assert!(speed < 1.0, "a parked car moves at {speed} m/s");
}

/// An empty first scan, and then several targets that appear in the same
/// scan: each starts its own track, and the report lists them by ID, which
/// is the order of their first detections.
#[test]
fn empty_first_scan_then_several_births_in_one_scan() {
    let starts = [[0.0, 0.0, 50.0], [300.0, 0.0, 50.0], [0.0, 300.0, 50.0]];
    let position = |target: usize, scan: usize| {
        let [x, y, z] = starts[target];
        let t = scan as f64;
        [x + 5.0 * t, y + 3.0 * t, z]
    };
    let scans: Vec<Vec<_>> = (1..=8)
        .map(|scan| match scan {
            1 => Vec::new(),
            _ => (0..3)
                .map(|target| detection(position(target, scan)))
                .collect(),
        })
        .collect();
    let mut tracker = mht_tracker(clean_target_strategy());

    let reports = reports(&mut tracker, &scans);

    assert!(reports[0].is_empty(), "a track after an empty first scan");
    let last = &reports[7];
    assert_eq!(last.len(), 3, "one track for each target");
    for (target, track) in last.iter().enumerate() {
        let error = position_error(track, position(target, 8));
        assert!(
            error < 1.0,
            "track {target} is {error} m from target {target}"
        );
        assert_eq!(
            (track.total_hits, track.lifecycle),
            (7, TrackState::Confirmed),
            "track {target}: every detection since scan 2"
        );
    }
    assert!(
        last.windows(2).all(|pair| pair[0].id.0 < pair[1].id.0),
        "the report is sorted by ID"
    );
}
