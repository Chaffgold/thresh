//! The committed fixtures of the exhaustive MHT reference.
//!
//! C1–C5 come from design.md Decision 6 of the
//! `resolve-stonesoup-mht-imm-claims` change. C6 and the crossing fixture
//! come from Decision 10 of `rebuild-native-mht-hypothesis-history`.

use super::mht_crossing::{PlanarFixture, PlanarPrior};
use super::mht_oracle::{Fixture, Prior};

const DETECTION_PROBABILITY: f64 = 0.9;
const PROCESS_VARIANCE: f64 = 0.5;
const MEASUREMENT_VARIANCE: f64 = 0.5;
const FALSE_ALARM_DENSITY: f64 = 0.05;
const GATE: f64 = 9.0;

const TRACK_A: Prior = Prior {
    name: "A",
    mean: 0.0,
    variance: 1.0,
};
const TRACK_B: Prior = Prior {
    name: "B",
    mean: 4.0,
    variance: 1.0,
};

fn two_track_fixture(name: &'static str, scans: &[&[f64]], gate: Option<f64>) -> Fixture {
    Fixture {
        name,
        priors: vec![TRACK_A, TRACK_B],
        scans: scans.iter().map(|scan| scan.to_vec()).collect(),
        detection_probability: DETECTION_PROBABILITY,
        process_variance: PROCESS_VARIANCE,
        measurement_variance: MEASUREMENT_VARIANCE,
        false_alarm_density: FALSE_ALARM_DENSITY,
        birth_density: 0.0,
        gate,
    }
}

pub fn c1_deferred_resolution() -> Fixture {
    two_track_fixture("C1 deferred resolution", &[&[2.1], &[3.0], &[5.0]], None)
}

pub fn c2_two_target_confirmation() -> Fixture {
    two_track_fixture(
        "C2 two-target confirmation",
        &[&[2.5], &[0.5], &[2.5, 5.0]],
        Some(GATE),
    )
}

pub fn c3_recent_agreement() -> Fixture {
    two_track_fixture(
        "C3 recent agreement",
        &[&[2.5], &[5.0], &[-2.0]],
        Some(GATE),
    )
}

pub fn c4_birth_across_a_miss() -> Fixture {
    Fixture {
        name: "C4 birth across a miss",
        priors: vec![Prior {
            name: "A",
            mean: 0.0,
            variance: 0.25,
        }],
        scans: vec![vec![0.1, 5.0], vec![-0.1], vec![0.0, 5.2]],
        detection_probability: DETECTION_PROBABILITY,
        process_variance: PROCESS_VARIANCE,
        measurement_variance: MEASUREMENT_VARIANCE,
        false_alarm_density: 0.01,
        birth_density: 0.02,
        gate: Some(GATE),
    }
}

pub fn c5_empty_final_scan() -> Fixture {
    two_track_fixture("C5 empty final scan", &[&[2.1], &[3.0], &[]], None)
}

/// C1's model over five scans, long enough for N = 1, 2 and 3 to end with
/// three different sets of hypotheses.
pub fn c6_five_scans() -> Fixture {
    two_track_fixture(
        "C6 five scans",
        &[&[2.1], &[3.0], &[5.0], &[4.4], &[0.3]],
        None,
    )
}

/// Two tracks whose paths cross at scan 2, with one detection
/// more than there are tracks in three of the four scans.
pub fn crossing() -> PlanarFixture {
    PlanarFixture {
        name: "crossing",
        priors: vec![
            PlanarPrior {
                name: "A",
                position: [0.0, 0.0],
                velocity: [1.0, 1.0],
            },
            PlanarPrior {
                name: "B",
                position: [0.0, 4.0],
                velocity: [1.0, -1.0],
            },
        ],
        prior_position_variance: 1.0,
        prior_velocity_variance: 0.25,
        process_intensity: 0.05,
        measurement_variance: 0.25,
        detection_probability: 0.9,
        false_alarm_density: 0.01,
        scans: vec![
            vec![[1.2, 0.9], [0.9, 3.1], [2.5, 2.2]],
            vec![[2.3, 1.9], [1.8, 2.2], [2.6, 2.8]],
            vec![[3.1, 2.7], [3.4, 1.5]],
            vec![[4.2, 3.9], [3.9, 0.3], [6.0, 6.0]],
        ],
    }
}
