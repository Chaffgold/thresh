//! Class-tagged births in an IMM tracker (`track-management`, "IMM tracker
//! class births").
//!
//! An IMM bank is seeded, mixed and read in the common state
//! `[x, vx, y, vy, z, vz]`, so a track of any class carries that state: the
//! class head's birth moments restricted to it. These tests drive every
//! class through every stock bank and check the tracking result, not only
//! that the birth succeeds. The learned-IMM test needs
//! `cargo test -p thresh-tracker --features learned-imm`.

use std::collections::HashSet;

use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use thresh_core::orbital::GravityModel;
use thresh_core::track::{TargetClass, TrackId, TrackState};
use thresh_filter::imm::{CaMapping, ImmConfig, Reentry7Mapping};
use thresh_filter::models::ballistic_reentry::BallisticReentry;
use thresh_filter::models::ca::ConstantAcceleration;
use thresh_tracker::heads::{HeadRegistry, TrackHead};
use thresh_tracker::track::Track;
use thresh_tracker::tracker::MultiObjectTracker;

/// Dimension of the IMM common state `[x, vx, y, vy, z, vz]`.
const COMMON_DIM: usize = 6;

const ALL_CLASSES: [TargetClass; 11] = [
    TargetClass::Aircraft,
    TargetClass::Ballistic,
    TargetClass::Uav,
    TargetClass::Orbital,
    TargetClass::Car,
    TargetClass::Truck,
    TargetClass::Bus,
    TargetClass::Motorcycle,
    TargetClass::Bicycle,
    TargetClass::Pedestrian,
    TargetClass::Unknown,
];

fn cv_ca() -> ImmConfig {
    ImmConfig::cv_ca(5.0, 1.0)
}

fn cv_ctrv() -> ImmConfig {
    ImmConfig::cv_ctrv(5.0, 2.0, 0.1)
}

fn cv_ca_ctrv_ct() -> ImmConfig {
    ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1)
}

/// One of the library's stock banks.
struct StockBank {
    name: &'static str,
    config: fn() -> ImmConfig,
    /// Number of modes the bank runs.
    modes: usize,
}

const STOCK_BANKS: [StockBank; 3] = [
    StockBank {
        name: "cv_ca",
        config: cv_ca,
        modes: 2,
    },
    StockBank {
        name: "cv_ctrv",
        config: cv_ctrv,
        modes: 2,
    },
    StockBank {
        name: "cv_ca_ctrv_ct",
        config: cv_ca_ctrv_ct,
        modes: 4,
    },
];

/// A two-mode constant-acceleration + ballistic-reentry bank: the way to run
/// reentry dynamics inside an IMM tracker, since no stock bank models drag.
fn ca_reentry() -> ImmConfig {
    ImmConfig {
        models: vec![
            Box::new(ConstantAcceleration::new(1.0)),
            Box::new(BallisticReentry::new(GravityModel::EARTH_WGS84, 50.0)),
        ],
        mappings: vec![Box::new(CaMapping), Box::new(Reentry7Mapping::default())],
        transition_matrix: DMatrix::from_row_slice(2, 2, &[0.95, 0.05, 0.05, 0.95]),
        initial_mode_probabilities: DVector::from_column_slice(&[0.5, 0.5]),
    }
}

/// Ratio of the largest to the smallest eigenvalue of a covariance, or
/// `None` unless the matrix is finite, of the common-state shape and
/// positive definite.
fn condition_number(cov: &DMatrix<f64>) -> Option<f64> {
    if cov.shape() != (COMMON_DIM, COMMON_DIM) || cov.iter().any(|v| !v.is_finite()) {
        return None;
    }
    cov.clone().cholesky()?;
    let eigenvalues = cov.clone().symmetric_eigen().eigenvalues;
    let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    let largest = eigenvalues.iter().copied().fold(0.0, f64::max);
    (smallest > 0.0).then_some(largest / smallest)
}

/// Assert that a track carries a usable common-state estimate.
fn assert_common_state(track: &Track, context: &str) {
    assert_eq!(track.state.len(), COMMON_DIM, "{context}: state length");
    assert!(
        track.state.iter().all(|v| v.is_finite()),
        "{context}: state must be finite, got {}",
        track.state
    );
    assert!(
        condition_number(&track.covariance).is_some(),
        "{context}: covariance must be finite, 6x6 and positive definite, got {}",
        track.covariance
    );
}

fn position(state: &DVector<f64>) -> [f64; 3] {
    [state[0], state[2], state[4]]
}

fn velocity(state: &DVector<f64>) -> [f64; 3] {
    [state[1], state[3], state[5]]
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Classes whose default head births at least the common state. A shorter
/// head is rejected at birth (see
/// `head_shorter_than_common_state_is_rejected_at_birth`), so it is left
/// out here by dimension, not by name: the set grows by itself when a head
/// is widened.
fn classes_with_common_state() -> Vec<TargetClass> {
    let heads = HeadRegistry::default();
    ALL_CLASSES
        .into_iter()
        .filter(|&class| heads.get(class).state_dim >= COMMON_DIM)
        .collect()
}

/// True position of the slow constant-velocity test target at scan `k`.
fn slow_target(k: usize) -> [f64; 3] {
    let t = k as f64;
    [1_000.0 + 3.0 * t, 2_000.0 - 2.0 * t, 100.0 + 0.5 * t]
}

// --- Every class through every stock bank ----------------------------------

/// Feed `tracker` the slow target, observed without noise and tagged
/// `class`, for `scans` scans. Returns the last true position.
fn track_slow_target(
    tracker: &mut MultiObjectTracker,
    class: TargetClass,
    scans: usize,
) -> [f64; 3] {
    for k in 0..scans {
        let detection = DVector::from_column_slice(&slow_target(k));
        tracker.step_classed(&[(detection, class)], 1.0);
    }
    slow_target(scans - 1)
}

/// One confirmed track of `class`, updated at every scan, with a usable
/// common-state estimate near `truth` and one probability per bank mode.
fn assert_tracked(
    tracker: &MultiObjectTracker,
    class: TargetClass,
    scans: usize,
    modes: usize,
    truth: [f64; 3],
    context: &str,
) {
    assert_eq!(tracker.tracks.len(), 1, "{context}: one track");
    let track = &tracker.tracks[0];
    assert_eq!(track.class, class, "{context}: class tag");
    assert_eq!(track.lifecycle, TrackState::Confirmed, "{context}");
    assert_eq!(
        track.total_hits, scans,
        "{context}: every scan after the birth must update the track"
    );
    assert_common_state(track, context);

    let error = distance(position(&track.state), truth);
    assert!(error < 2.0, "{context}: position error {error} m");
    let probabilities = track
        .mode_probabilities
        .as_ref()
        .unwrap_or_else(|| panic!("{context}: the bank must have updated the track"));
    assert_eq!(probabilities.len(), modes, "{context}: one per mode");
    assert!(
        (probabilities.sum() - 1.0).abs() < 1e-9,
        "{context}: mode probabilities {probabilities}"
    );
}

#[test]
fn every_class_tracks_through_every_stock_bank() {
    const SCANS: usize = 12;
    let classes = classes_with_common_state();
    assert!(
        classes.contains(&TargetClass::Ballistic) && classes.len() >= ALL_CLASSES.len() - 1,
        "the 7-D ballistic head and all 6-D heads must be exercised, got {classes:?}"
    );
    for bank in &STOCK_BANKS {
        for &class in &classes {
            let mut tracker = MultiObjectTracker::new_imm_position(bank.config, 2.0, 50.0);
            let truth = track_slow_target(&mut tracker, class, SCANS);
            let context = format!("{} bank, {class:?}", bank.name);
            assert_tracked(&tracker, class, SCANS, bank.modes, truth, &context);
        }
    }
}

// --- Birth moments ---------------------------------------------------------

/// One classed detection through a single-model tracker and through an IMM
/// tracker; returns both newborn tracks.
fn birth_both_ways(detection: [f64; 3], class: TargetClass) -> (Track, Track) {
    let classed = [(DVector::from_column_slice(&detection), class)];
    let mut single = MultiObjectTracker::new_cv_position(10.0, 100.0);
    single.step_classed(&classed, 1.0);
    let mut imm = MultiObjectTracker::new_imm_position(cv_ca_ctrv_ct, 10.0, 100.0);
    imm.step_classed(&classed, 1.0);
    (single.tracks[0].clone(), imm.tracks[0].clone())
}

#[test]
fn birth_takes_the_head_moments_restricted_to_the_common_state() {
    // A GEO radius, so the orbital head's measured-radius velocity prior is
    // in play and must survive the restriction as well.
    let detection = [42_164_000.0, 1_000.0, -2_000.0];
    for class in classes_with_common_state() {
        let (single, imm) = birth_both_ways(detection, class);
        assert_eq!(
            imm.state,
            single.state.rows(0, COMMON_DIM).into_owned(),
            "{class:?}: birth state is the head's leading six components"
        );
        assert_eq!(
            imm.covariance,
            single
                .covariance
                .view((0, 0), (COMMON_DIM, COMMON_DIM))
                .into_owned(),
            "{class:?}: birth covariance is the head's leading 6x6 block"
        );
    }
}

#[test]
fn ballistic_birth_keeps_the_wide_velocity_prior_and_drops_beta() {
    let (single, imm) = birth_both_ways([7_000_000.0, 0.0, 0.0], TargetClass::Ballistic);
    assert_eq!(single.state.len(), 7, "the single-model head stays 7-D");
    assert_eq!(
        imm.state.as_slice(),
        &[7_000_000.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
    let prior = TrackHead::ballistic().initial_covariance;
    assert_eq!(
        imm.covariance,
        DMatrix::from_diagonal(&DVector::from_column_slice(&prior[..COMMON_DIM]))
    );
}

// --- Ballistic targets -----------------------------------------------------

/// What a tracker did over one noisy ballistic arc.
struct ArcOutcome {
    /// Distinct track identities seen over the run.
    ids: HashSet<TrackId>,
    /// Scan (1-based) at which a track was first confirmed.
    confirmed_at: Option<usize>,
    /// Hits of the surviving track.
    hits: usize,
    /// RMS position error from scan 11 on (m).
    rms_position: f64,
    /// RMS velocity error from scan 11 on (m/s).
    rms_velocity: f64,
    /// Largest covariance condition number from scan 3 on.
    worst_condition: f64,
}

const ARC_SCANS: usize = 40;
/// Scans left out of the RMS errors: the velocity is learned from a
/// zero-velocity birth during the first few.
const ARC_SETTLE_SCANS: usize = 10;
const ARC_NOISE_SIGMA: f64 = 50.0;

/// Exo-atmospheric arc: 400 km up at about 3 km/s, gravity only.
fn exoatmospheric_start() -> [f64; 7] {
    let radius = GravityModel::EARTH_WGS84.equatorial_radius + 400_000.0;
    [radius, -1_500.0, 0.0, 2_500.0, 0.0, -800.0, 2_000.0]
}

/// Reentry arc: 60 km up, descending at about 3 km/s; drag grows to several
/// g within the run.
fn reentry_start() -> [f64; 7] {
    let radius = GravityModel::EARTH_WGS84.equatorial_radius + 60_000.0;
    [radius, -2_600.0, 0.0, 1_400.0, 0.0, -300.0, 2_000.0]
}

/// Drive `tracker` with one ballistic-tagged detection per second along the
/// truth arc of the ballistic head's own reentry model, with seeded Gaussian
/// position noise.
fn follow_ballistic_arc(mut tracker: MultiObjectTracker, start: [f64; 7]) -> ArcOutcome {
    let truth_model = TrackHead::ballistic().build_model();
    let mut truth = DVector::from_column_slice(&start);
    let mut rng = StdRng::seed_from_u64(7);
    let noise = Normal::new(0.0, ARC_NOISE_SIGMA).expect("valid sigma");
    let mut outcome = ArcOutcome {
        ids: HashSet::new(),
        confirmed_at: None,
        hits: 0,
        rms_position: 0.0,
        rms_velocity: 0.0,
        worst_condition: 0.0,
    };
    for scan in 1..=ARC_SCANS {
        let noisy = position(&truth).map(|p| p + noise.sample(&mut rng));
        let detection = DVector::from_column_slice(&noisy);
        tracker.step_classed(&[(detection, TargetClass::Ballistic)], 1.0);
        record_arc_scan(&mut outcome, &tracker, &truth, scan);
        truth = truth_model.predict(&truth, 1.0);
    }
    let settled = (ARC_SCANS - ARC_SETTLE_SCANS) as f64;
    outcome.rms_position = (outcome.rms_position / settled).sqrt();
    outcome.rms_velocity = (outcome.rms_velocity / settled).sqrt();
    outcome
}

/// Fold one scan's tracker state into the running outcome. The squared
/// errors accumulate in the RMS fields until the caller normalises them.
fn record_arc_scan(
    outcome: &mut ArcOutcome,
    tracker: &MultiObjectTracker,
    truth: &DVector<f64>,
    scan: usize,
) {
    outcome.ids.extend(tracker.tracks.iter().map(|t| t.id));
    if outcome.confirmed_at.is_none() && tracker.confirmed_count() > 0 {
        outcome.confirmed_at = Some(scan);
    }
    let track = &tracker.tracks[0];
    assert_common_state(track, &format!("scan {scan}"));
    outcome.hits = track.total_hits;
    if scan >= 3 {
        let condition = condition_number(&track.covariance).expect("checked above");
        outcome.worst_condition = outcome.worst_condition.max(condition);
    }
    if scan > ARC_SETTLE_SCANS {
        outcome.rms_position += distance(position(&track.state), position(truth)).powi(2);
        outcome.rms_velocity += distance(velocity(&track.state), velocity(truth)).powi(2);
    }
}

/// One identity, confirmed by the ballistic head's 2-of-3 rule, updated at
/// every scan.
fn assert_arc_held(outcome: &ArcOutcome, context: &str) {
    assert_eq!(outcome.ids.len(), 1, "{context}: one track identity");
    assert_eq!(outcome.confirmed_at, Some(2), "{context}: 2-of-3");
    assert_eq!(outcome.hits, ARC_SCANS, "{context}: no missed scan");
}

#[test]
fn ballistic_track_follows_an_exoatmospheric_arc_in_every_stock_bank() {
    for bank in &STOCK_BANKS {
        let name = bank.name;
        let tracker = MultiObjectTracker::new_imm_position(bank.config, ARC_NOISE_SIGMA, 500.0);
        let outcome = follow_ballistic_arc(tracker, exoatmospheric_start());
        assert_arc_held(&outcome, name);
        // Measured 53-61 m and 19-32 m/s over the three banks, against 47 m
        // and 9 m/s for the single-model 7-D reentry head on the same data:
        // the bank has no gravity model, so it follows the 8.7 m/s² fall
        // through its acceleration mode and process noise.
        assert!(
            outcome.rms_position < 2.0 * ARC_NOISE_SIGMA,
            "{name}: RMS position error {} m",
            outcome.rms_position
        );
        assert!(
            outcome.rms_velocity < 60.0,
            "{name}: RMS velocity error {} m/s",
            outcome.rms_velocity
        );
        // The (1 km)² / (3.2 km/s)² birth prior is forgotten within two
        // updates: the measured condition numbers stay below 200.
        assert!(
            outcome.worst_condition < 1_000.0,
            "{name}: covariance condition number {}",
            outcome.worst_condition
        );
    }
}

#[test]
fn stock_bank_holds_a_ballistic_track_through_reentry() {
    // No stock mode models drag, so the estimate lags while the target
    // decelerates (measured: 0.7 km off at scan 24, 357 m RMS). The track
    // must still be the same one throughout, with a usable covariance.
    let tracker = MultiObjectTracker::new_imm_position(cv_ca, ARC_NOISE_SIGMA, 500.0);
    let outcome = follow_ballistic_arc(tracker, reentry_start());
    assert_arc_held(&outcome, "cv_ca through reentry");
    assert!(
        outcome.rms_position < 1_000.0,
        "RMS position error {} m",
        outcome.rms_position
    );
}

#[test]
fn reentry_bank_follows_a_ballistic_birth_through_reentry() {
    // A bank with a reentry mode estimates the ballistic coefficient inside
    // that mode, from the mapping's own prior; the track still reports the
    // common state. Measured 49 m and 21 m/s, level with the single-model
    // 7-D head (42 m, 21 m/s).
    let tracker = MultiObjectTracker::new_imm_position(ca_reentry, ARC_NOISE_SIGMA, 500.0);
    let outcome = follow_ballistic_arc(tracker, reentry_start());
    assert_arc_held(&outcome, "ca_reentry through reentry");
    assert!(
        outcome.rms_position < 2.0 * ARC_NOISE_SIGMA,
        "RMS position error {} m",
        outcome.rms_position
    );
    assert!(
        outcome.rms_velocity < 60.0,
        "RMS velocity error {} m/s",
        outcome.rms_velocity
    );
}

// --- Reclassification ------------------------------------------------------

/// True position of the reclassification test target at scan `k`.
fn level_target(k: usize) -> [f64; 3] {
    let t = k as f64;
    [500.0 + 20.0 * t, -300.0 + 5.0 * t, 1_000.0]
}

#[test]
fn reclassified_imm_track_keeps_the_common_state_and_its_identity() {
    let mut tracker = MultiObjectTracker::new_imm_position(cv_ca, 2.0, 50.0);
    // The class tag of a detection only matters at a birth, so the same tag
    // serves throughout.
    let scan = |tracker: &mut MultiObjectTracker, k: usize| {
        let detection = DVector::from_column_slice(&level_target(k));
        tracker.step_classed(&[(detection, TargetClass::Aircraft)], 1.0);
    };
    (0..5).for_each(|k| scan(&mut tracker, k));
    let id = tracker.tracks[0].id;

    for (first, class) in [(5, TargetClass::Ballistic), (10, TargetClass::Aircraft)] {
        assert!(tracker.reclassify(id, class));
        assert_common_state(&tracker.tracks[0], &format!("reclassified {class:?}"));
        (first..first + 5).for_each(|k| scan(&mut tracker, k));

        let context = format!("five scans after reclassifying to {class:?}");
        assert_eq!(tracker.tracks.len(), 1, "{context}: no second track");
        let track = &tracker.tracks[0];
        assert_eq!(track.id, id, "{context}: identity kept");
        assert_eq!(track.class, class, "{context}: class tag");
        assert_eq!(track.total_hits, first + 5, "{context}: no missed scan");
        assert_common_state(track, &context);
        let error = distance(position(&track.state), level_target(first + 4));
        assert!(error < 5.0, "{context}: position error {error} m");
    }
}

#[test]
fn reclassified_imm_track_follows_the_new_class_deletion_policy() {
    // Born ballistic (deleted after 3 missed scans), then reclassified to
    // aircraft (5): the track must outlive the ballistic limit.
    let mut tracker = MultiObjectTracker::new_imm_position(cv_ca, 2.0, 50.0);
    let detection = DVector::from_column_slice(&[100.0, 200.0, 50.0]);
    for _ in 0..4 {
        tracker.step_classed(&[(detection.clone(), TargetClass::Ballistic)], 1.0);
    }
    let id = tracker.tracks[0].id;
    assert!(tracker.reclassify(id, TargetClass::Aircraft));
    for _ in 0..4 {
        tracker.step_classed(&[], 1.0);
    }
    assert_eq!(tracker.alive_count(), 1, "aircraft policy allows 4 misses");
    assert_common_state(&tracker.tracks[0], "coasting after reclassification");
    tracker.step_classed(&[], 1.0);
    assert_eq!(tracker.alive_count(), 0, "deleted at the fifth miss");
}

/// Birth one stationary target tagged `born`, reclassify the one-hit track to
/// `then`, and feed it `more` further scans. Returns the track's lifecycle
/// state and hit count.
fn reclassify_after_first_hit(
    born: TargetClass,
    then: TargetClass,
    more: usize,
) -> (TrackState, usize) {
    let mut tracker = MultiObjectTracker::new_imm_position(cv_ca, 2.0, 50.0);
    let detection = DVector::from_column_slice(&[100.0, 200.0, 50.0]);
    tracker.step_classed(&[(detection.clone(), born)], 1.0);
    let id = tracker.tracks[0].id;
    assert!(tracker.reclassify(id, then));
    for _ in 0..more {
        tracker.step_classed(&[(detection.clone(), born)], 1.0);
    }
    assert_eq!(tracker.tracks.len(), 1, "{born:?} to {then:?}: one track");
    let track = &tracker.tracks[0];
    (track.lifecycle, track.total_hits)
}

#[test]
fn reclassified_imm_track_follows_the_new_class_confirmation_policy() {
    use TargetClass::{Aircraft, Ballistic};
    // Aircraft confirms at 3 of 5, ballistic at 2 of 3. Each track is
    // reclassified while tentative, so the scan at which it confirms shows
    // which policy is in force.
    assert_eq!(
        reclassify_after_first_hit(Aircraft, Ballistic, 1),
        (TrackState::Confirmed, 2),
        "born aircraft, now ballistic: confirmed at the second hit"
    );
    assert_eq!(
        reclassify_after_first_hit(Ballistic, Aircraft, 1),
        (TrackState::Tentative, 2),
        "born ballistic, now aircraft: two hits no longer confirm"
    );
    assert_eq!(
        reclassify_after_first_hit(Ballistic, Aircraft, 2),
        (TrackState::Confirmed, 3),
        "born ballistic, now aircraft: confirmed at the third hit"
    );
}

// --- Head motion model -----------------------------------------------------

/// Birth a track of `class` at rest 7000 km from the Earth's centre, coast
/// it for ten seconds without a detection, and return its state.
fn coast_from_rest(mut tracker: MultiObjectTracker, class: TargetClass) -> DVector<f64> {
    let detection = DVector::from_column_slice(&[7_000_000.0, 0.0, 0.0]);
    tracker.step_classed(&[(detection, class)], 1.0);
    tracker.step_classed(&[], 10.0);
    assert_eq!(tracker.tracks.len(), 1, "{class:?}: the track coasts");
    tracker.tracks[0].state.clone()
}

#[test]
fn imm_track_is_propagated_by_the_bank_not_by_the_head_model() {
    // The reentry and Kepler+J2 heads pull a body at rest some 400 m towards
    // the Earth in ten seconds. No stock mode has gravity, so a track the
    // bank propagates stays where it was born.
    for class in [TargetClass::Ballistic, TargetClass::Orbital] {
        let single = coast_from_rest(MultiObjectTracker::new_cv_position(10.0, 100.0), class);
        assert!(
            7_000_000.0 - single[0] > 300.0,
            "{class:?}: the single-model head must fall, got x = {}",
            single[0]
        );
        for bank in &STOCK_BANKS {
            let tracker = MultiObjectTracker::new_imm_position(bank.config, 10.0, 100.0);
            let state = coast_from_rest(tracker, class);
            assert_eq!(
                state.as_slice(),
                &[7_000_000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "{} bank, {class:?}: propagated by the bank's modes only",
                bank.name
            );
        }
    }
}

// --- Custom head registries ------------------------------------------------

/// The default registry with the aircraft head resized to `dim` components,
/// component `i` having variance `100 + i`.
fn registry_with_aircraft_dim(dim: usize) -> HeadRegistry {
    let mut heads = HeadRegistry::default();
    let aircraft = heads
        .heads
        .iter_mut()
        .find(|h| h.class == TargetClass::Aircraft)
        .expect("default registry has an aircraft head");
    aircraft.state_dim = dim;
    aircraft.initial_covariance = (0..dim).map(|i| 100.0 + i as f64).collect();
    heads
}

#[test]
fn custom_head_longer_than_common_state_is_restricted_at_birth() {
    let mut tracker = MultiObjectTracker::new_imm_position(cv_ca_ctrv_ct, 2.0, 50.0);
    tracker.heads = registry_with_aircraft_dim(8);
    let detection = |k: usize| DVector::from_column_slice(&[10.0 * k as f64, 0.0, 300.0]);

    tracker.step_classed(&[(detection(0), TargetClass::Aircraft)], 1.0);
    let prior: Vec<f64> = (0..COMMON_DIM).map(|i| 100.0 + i as f64).collect();
    assert_eq!(
        tracker.tracks[0].covariance,
        DMatrix::from_diagonal(&DVector::from_column_slice(&prior))
    );

    for k in 1..6 {
        tracker.step_classed(&[(detection(k), TargetClass::Aircraft)], 1.0);
    }
    assert_eq!(tracker.tracks.len(), 1);
    assert_eq!(tracker.tracks[0].total_hits, 6);
    assert_common_state(&tracker.tracks[0], "8-D custom head");
}

#[test]
#[should_panic(expected = "IMM tracker cannot birth a track of class Aircraft")]
fn head_shorter_than_common_state_is_rejected_at_birth() {
    let mut tracker = MultiObjectTracker::new_imm_position(cv_ca, 2.0, 50.0);
    tracker.heads = registry_with_aircraft_dim(5);
    let detection = DVector::from_column_slice(&[0.0, 0.0, 300.0]);
    tracker.step_classed(&[(detection, TargetClass::Aircraft)], 1.0);
}

// --- Learned-IMM tracker (feature `learned-imm`) ----------------------------

/// The committed random-weight stub classifier: it exercises the wiring, not
/// classification accuracy.
#[cfg(feature = "learned-imm")]
const STUB_CLASSIFIER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test-data/models/imm_mode_classifier.onnx"
);

#[cfg(feature = "learned-imm")]
#[test]
fn learned_imm_tracker_births_and_follows_every_class() {
    // Past the classifier's warm-up window, so both the analytic fallback
    // and the learned mode update have run on each track.
    let scans = thresh_filter::imm_adapter::WINDOW_LEN + 5;
    for class in classes_with_common_state() {
        let mut tracker =
            MultiObjectTracker::new_imm_position_learned(cv_ca_ctrv_ct, STUB_CLASSIFIER, 2.0, 50.0)
                .expect("stub classifier loads");
        let truth = track_slow_target(&mut tracker, class, scans);

        let context = format!("learned IMM, {class:?}");
        assert_eq!(tracker.tracks.len(), 1, "{context}: one track");
        let track = &tracker.tracks[0];
        assert_eq!(track.total_hits, scans, "{context}: no missed scan");
        assert_common_state(track, &context);
        let error = distance(position(&track.state), truth);
        assert!(error < 5.0, "{context}: position error {error} m");
    }
}
