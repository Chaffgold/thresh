//! IDF1, AMOTA and AMOTP against TrackEval and the nuScenes devkit.
//!
//! `python/scripts/gen_identity_amota_fixtures.py` wrote the expected values with the
//! original Python code; the fixture names the versions.

use std::collections::HashMap;

use serde::Deserialize;
use thresh_eval::matching::FrameData;
use thresh_eval::metrics::compute_idf1;
use thresh_eval::{AmotaParams, MotMetricsBuilder, compute_amota};

#[derive(Deserialize)]
struct Fixture {
    distance_threshold_m: f64,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    frames: Vec<Frame>,
    scores: Vec<(u64, f64)>,
    identity: Identity,
    nuscenes: Nuscenes,
}

#[derive(Deserialize)]
struct Frame {
    gt: Vec<(u64, f64, f64, f64)>,
    tracks: Vec<(u64, f64, f64, f64)>,
}

#[derive(Deserialize)]
struct Identity {
    idtp: usize,
    idfn: usize,
    idfp: usize,
    idf1: f64,
}

#[derive(Deserialize)]
struct Nuscenes {
    amota: f64,
    amotp: f64,
    reached_points: usize,
    score_thresholds: usize,
}

fn fixture() -> Fixture {
    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../test-data/golden/evaluation/identity-amota.json"
    ))
    .unwrap();
    assert_eq!(fixture.cases.len(), 24);
    fixture
}

fn frames(case: &Case) -> Vec<FrameData> {
    let objects = |list: &[(u64, f64, f64, f64)]| {
        list.iter()
            .map(|&(id, x, y, z)| (id, [x, y, z]))
            .collect::<Vec<_>>()
    };
    case.frames
        .iter()
        .map(|frame| FrameData {
            gt: objects(&frame.gt),
            tracks: objects(&frame.tracks),
        })
        .collect()
}

#[test]
fn idf1_agrees_with_trackeval() {
    let fixture = fixture();
    for case in &fixture.cases {
        let frames = frames(case);
        let idf1 = compute_idf1(&frames, fixture.distance_threshold_m);
        let expected = &case.identity;
        assert!(
            (idf1 - expected.idf1).abs() < 1e-12,
            "{}: {idf1} != {}",
            case.name,
            expected.idf1
        );
        // The counts behind the score, from the observations.
        let observations: usize = frames.iter().map(|f| f.gt.len() + f.tracks.len()).sum();
        assert_eq!(
            2 * expected.idtp + expected.idfn + expected.idfp,
            observations
        );

        let mut builder = MotMetricsBuilder::new(fixture.distance_threshold_m);
        frames.iter().for_each(|frame| builder.ingest(frame));
        assert_eq!(builder.snapshot().idf1, idf1, "{}", case.name);
    }
}

#[test]
fn amota_agrees_with_the_nuscenes_devkit() {
    for case in &fixture().cases {
        let scores: HashMap<u64, f64> = case.scores.iter().copied().collect();
        let actual = compute_amota(&frames(case), &scores, &AmotaParams::nuscenes())
            .unwrap()
            .unwrap();
        let expected = &case.nuscenes;
        for (name, a, b) in [
            ("AMOTA", actual.amota, expected.amota),
            ("AMOTP", actual.amotp, expected.amotp),
        ] {
            assert!((a - b).abs() < 1e-9, "{} {name}: {a} != {b}", case.name);
        }
        assert_eq!(
            (actual.reached_points, actual.score_thresholds),
            (expected.reached_points, expected.score_thresholds),
            "{}",
            case.name
        );
    }
}
