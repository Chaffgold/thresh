//! Synthetic ADS-B flights for the `adsb-*` benchmark scenarios.
//!
//! The committed `scenarios/adsb-single-flight.json` and
//! `scenarios/adsb-tracon.json` are the output of [`single_flight`] and
//! [`tracon`], written by the `gen-adsb-fixtures` binary:
//!
//! ```text
//! cargo run -p thresh-data --features adsb --bin gen-adsb-fixtures
//! ```
//!
//! The flights are [`Trajectory`] segments in the local ENU frame of
//! [`REF_LAT_DEG`], [`REF_LON_DEG`] (height 0), reported once per second
//! without noise; the benchmark runner adds the noise. Stated velocity,
//! track and climb rate come from the same trajectory as the position, so a
//! report never contradicts itself.

use thresh_core::measurement::Measurement;
use thresh_synth::measurement_gen::{AdsBConfig, generate_adsb};
use thresh_synth::trajectory::{Segment, SegmentType, Trajectory, Waypoint};

use crate::adsb::StateVector;

/// Latitude of the flights' ENU origin in degrees (`ref_lat_deg` of the
/// scenario manifests).
pub const REF_LAT_DEG: f64 = 40.6413;
/// Longitude of the flights' ENU origin in degrees (`ref_lon_deg` of the
/// scenario manifests).
pub const REF_LON_DEG: f64 = -73.7781;

/// Unix time of the first report.
const START_TIME: f64 = 1_700_000_000.0;
/// Metres per nautical mile.
const NAUTICAL_MILE: f64 = 1852.0;
/// Ground speed on approach: 140 kt.
const APPROACH_SPEED: f64 = 72.0;
/// Ground speed of the transits: 250 kt.
const TRANSIT_SPEED: f64 = 128.0;
/// Inbound track of both runways in degrees.
const FINAL_TRACK_DEG: f64 = 224.0;
/// Distance between the parallel runways: 3000 ft.
const RUNWAY_SPACING: f64 = 914.0;
/// Glide slope in degrees.
const GLIDE_SLOPE_DEG: f64 = 3.0;
/// Height above the runway at the threshold.
const THRESHOLD_HEIGHT: f64 = 15.0;
/// Turn rate from base to final, in degrees per second.
const TURN_RATE_DEG: f64 = 3.0;
/// Time a 90 degree turn takes at [`TURN_RATE_DEG`].
const TURN_TIME: f64 = 30.0;
/// Height of a transit above the arrival it crosses: 1000 ft.
const VERTICAL_SEPARATION: f64 = 304.8;

/// East and north components of a horizontal velocity.
fn horizontal(speed: f64, track_deg: f64) -> [f64; 2] {
    let (sin, cos) = track_deg.to_radians().sin_cos();
    [speed * sin, speed * cos]
}

fn trajectory(
    id: u32,
    position: [f64; 3],
    velocity: [f64; 3],
    segments: Vec<Segment>,
) -> Trajectory {
    Trajectory {
        target_id: id,
        initial_position: position,
        initial_velocity: velocity,
        segments,
        dt: 1.0,
    }
}

fn straight(duration: f64) -> Segment {
    Segment {
        segment_type: SegmentType::Cv,
        duration,
    }
}

/// Position on the glide path, `distance` metres before the threshold of the
/// runway `offset` metres to the right of the reference runway.
fn on_final(distance: f64, offset: f64) -> [f64; 3] {
    let [along_e, along_n] = horizontal(1.0, FINAL_TRACK_DEG);
    [
        -distance * along_e + offset * along_n,
        -distance * along_n - offset * along_e,
        THRESHOLD_HEIGHT + distance * GLIDE_SLOPE_DEG.to_radians().tan(),
    ]
}

/// Approach velocity on a track, descending on the glide slope.
fn approach_velocity(track_deg: f64) -> [f64; 3] {
    let [east, north] = horizontal(APPROACH_SPEED, track_deg);
    let down = APPROACH_SPEED * GLIDE_SLOPE_DEG.to_radians().tan();
    [east, north, -down]
}

/// An aircraft established on final for `duration` seconds, `end_distance`
/// metres before the threshold at the end.
fn established(id: u32, end_distance: f64, offset: f64, duration: f64) -> Trajectory {
    trajectory(
        id,
        on_final(end_distance + duration * APPROACH_SPEED, offset),
        approach_velocity(FINAL_TRACK_DEG),
        vec![straight(duration)],
    )
}

/// Which way an aircraft turns from base onto final.
#[derive(Clone, Copy)]
enum Turn {
    Left,
    Right,
}

/// An aircraft that flies `base_time` seconds on base, turns 90 degrees and
/// ends on final, `end_distance` metres before the threshold.
fn base_to_final(
    id: u32,
    end_distance: f64,
    offset: f64,
    turn: Turn,
    base_time: f64,
    duration: f64,
) -> Trajectory {
    // `Ctrv` turn rates are counter-clockwise; tracks are clockwise.
    let (base_track, turn_rate) = match turn {
        Turn::Right => (FINAL_TRACK_DEG - 90.0, -TURN_RATE_DEG),
        Turn::Left => (FINAL_TRACK_DEG + 90.0, TURN_RATE_DEG),
    };
    let segments = vec![
        straight(base_time),
        Segment {
            segment_type: SegmentType::Ctrv {
                turn_rate: turn_rate.to_radians(),
            },
            duration: TURN_TIME,
        },
        straight(duration - base_time - TURN_TIME),
    ];
    // Fly it from the origin once, then shift it so that it ends on final.
    let velocity = approach_velocity(base_track);
    let flown = last_position(&trajectory(id, [0.0; 3], velocity, segments.clone()));
    let end = on_final(end_distance, offset);
    let start = std::array::from_fn(|axis| end[axis] - flown[axis]);
    trajectory(id, start, velocity, segments)
}

fn last_position(trajectory: &Trajectory) -> [f64; 3] {
    trajectory
        .generate()
        .last()
        .expect("a trajectory has at least its initial waypoint")
        .position
}

/// A level transit that passes [`VERTICAL_SEPARATION`] above `below` at second
/// `crossing`.
fn transit_above(
    id: u32,
    below: &Trajectory,
    crossing: usize,
    track_deg: f64,
    duration: f64,
) -> Trajectory {
    let [east, north] = horizontal(TRANSIT_SPEED, track_deg);
    let at = below.generate()[crossing].position;
    let elapsed = crossing as f64;
    trajectory(
        id,
        [
            at[0] - east * elapsed,
            at[1] - north * elapsed,
            at[2] + VERTICAL_SEPARATION,
        ],
        [east, north, 0.0],
        vec![straight(duration)],
    )
}

/// Round to `decimals` places, so that the last digits of trigonometric
/// functions, which differ between platforms, do not reach the files.
fn round_to(value: f64, decimals: i32) -> f64 {
    let scale = 10f64.powi(decimals);
    (value * scale).round() / scale
}

/// The noise-free ADS-B report of an aircraft at a waypoint.
fn report(id: u32, waypoint: &Waypoint) -> StateVector {
    let config = AdsBConfig {
        position_sigma: 0.0,
        dropout_rate: 0.0,
        origin_lat_deg: REF_LAT_DEG,
        origin_lon_deg: REF_LON_DEG,
        origin_alt_m: 0.0,
    };
    // `generate_adsb` draws random numbers for noise and dropout. Both are off,
    // so the draws have no effect and need no seed.
    let mut rng = rand::rng();
    let Some(Measurement::AdsB {
        lat,
        lon,
        alt,
        velocity: Some([east, north, up]),
        time,
    }) = generate_adsb(waypoint, &config, &mut rng)
    else {
        unreachable!("generate_adsb without dropout returns a report with velocity");
    };
    StateVector {
        icao24: format!("{:06x}", 0x00a0_0000 + id),
        callsign: Some(format!("TEST{id}")),
        origin_country: "Synthetic".to_string(),
        time_position: Some(START_TIME + time),
        last_contact: START_TIME + time,
        longitude: Some(round_to(lon, 8)),
        latitude: Some(round_to(lat, 8)),
        baro_altitude: Some(round_to(alt, 3)),
        on_ground: false,
        velocity: Some(round_to(east.hypot(north), 3)),
        true_track: Some(round_to(
            east.atan2(north).to_degrees().rem_euclid(360.0),
            4,
        )),
        vertical_rate: Some(round_to(up, 3)),
        geo_altitude: Some(round_to(alt, 3)),
    }
}

/// Reports of all aircraft, ordered by time and then by aircraft.
fn reports(trajectories: &[Trajectory]) -> Vec<StateVector> {
    let flights: Vec<(u32, Vec<Waypoint>)> = trajectories
        .iter()
        .map(|t| (t.target_id, t.generate()))
        .collect();
    let seconds = flights.iter().map(|(_, w)| w.len()).max().unwrap_or(0);
    (0..seconds)
        .flat_map(|k| {
            flights
                .iter()
                .filter_map(move |(id, waypoints)| waypoints.get(k).map(|w| report(*id, w)))
        })
        .collect()
}

/// One aircraft for 60 s: base leg, 3°/s turn onto final, glide slope.
pub fn single_flight() -> Vec<StateVector> {
    reports(&[base_to_final(
        1,
        3.0 * NAUTICAL_MILE,
        0.0,
        Turn::Right,
        15.0,
        59.0,
    )])
}

/// Six aircraft for 90 s around two parallel runways.
///
/// Two are established on final, two turn onto final from opposite sides,
/// and two level transits each cross one arrival 1000 ft above it. The turns
/// make process noise matter and the crossings make association matter.
pub fn tracon() -> Vec<StateVector> {
    let duration = 89.0;
    let mut flights = vec![
        established(1, NAUTICAL_MILE, 0.0, duration),
        established(2, 1.5 * NAUTICAL_MILE, RUNWAY_SPACING, duration),
        base_to_final(3, 4.5 * NAUTICAL_MILE, 0.0, Turn::Left, 25.0, duration),
        base_to_final(
            4,
            5.0 * NAUTICAL_MILE,
            RUNWAY_SPACING,
            Turn::Right,
            35.0,
            duration,
        ),
    ];
    flights.push(transit_above(5, &flights[0], 45, 314.0, duration));
    flights.push(transit_above(6, &flights[2], 70, 134.0, duration));
    reports(&flights)
}

/// JSON array of the reports with one report per line.
pub fn to_json(states: &[StateVector]) -> serde_json::Result<String> {
    let lines: Vec<String> = states
        .iter()
        .map(serde_json::to_string)
        .collect::<serde_json::Result<_>>()?;
    Ok(format!("[\n{}\n]\n", lines.join(",\n")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::Path;
    use thresh_core::geodetic::wgs84_to_enu;

    fn committed(file: &str) -> Vec<StateVector> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("scenarios")
            .join(file);
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn enu(state: &StateVector) -> [f64; 3] {
        let p = wgs84_to_enu(
            state.latitude.unwrap().to_radians(),
            state.longitude.unwrap().to_radians(),
            state.geo_altitude.unwrap(),
            REF_LAT_DEG.to_radians(),
            REF_LON_DEG.to_radians(),
            0.0,
        );
        [p.x, p.y, p.z]
    }

    fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
        (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
    }

    /// ENU positions per aircraft, in time order.
    fn tracks(states: &[StateVector]) -> BTreeMap<String, Vec<[f64; 3]>> {
        let mut tracks: BTreeMap<String, Vec<[f64; 3]>> = BTreeMap::new();
        for state in states {
            tracks
                .entry(state.icao24.clone())
                .or_default()
                .push(enu(state));
        }
        tracks
    }

    #[test]
    fn generator_output_is_repeatable() {
        assert_eq!(to_json(&tracon()).unwrap(), to_json(&tracon()).unwrap());
    }

    #[test]
    fn committed_files_are_the_generated_flights() {
        for (file, generated) in [
            ("adsb-single-flight.json", single_flight()),
            ("adsb-tracon.json", tracon()),
        ] {
            let committed = committed(file);
            assert_eq!(committed.len(), generated.len(), "{file}");
            for (a, b) in committed.iter().zip(&generated) {
                assert_eq!(a.icao24, b.icao24, "{file}");
                assert_eq!(a.time_position, b.time_position, "{file}");
                assert!(distance(enu(a), enu(b)) < 0.01, "{file}: {a:?} {b:?}");
                for (x, y) in [
                    (a.velocity, b.velocity),
                    (a.true_track, b.true_track),
                    (a.vertical_rate, b.vertical_rate),
                ] {
                    assert!((x.unwrap() - y.unwrap()).abs() < 0.01, "{file}: {a:?}");
                }
            }
        }
    }

    /// The first fixtures stated 180 m/s and moved at more than 1000 m/s.
    #[test]
    fn stated_velocity_matches_the_positions() {
        for states in [
            committed("adsb-single-flight.json"),
            committed("adsb-tracon.json"),
        ] {
            let mut previous: BTreeMap<&str, &StateVector> = BTreeMap::new();
            for state in &states {
                if let Some(before) = previous.insert(&state.icao24, state) {
                    let (a, b) = (enu(before), enu(state));
                    let stated = |s: &StateVector| {
                        let [e, n] = horizontal(s.velocity.unwrap(), s.true_track.unwrap());
                        [e, n, s.vertical_rate.unwrap()]
                    };
                    let (u, v) = (stated(before), stated(state));
                    let moved: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
                    let mean: [f64; 3] = std::array::from_fn(|i| (u[i] + v[i]) / 2.0);
                    // A 3 degree turn per second and the Earth's curvature
                    // over some 20 km leave a small difference.
                    assert!(distance(moved, mean) < 1.0, "{moved:?} {mean:?}");
                }
                assert!(state.velocity.unwrap() <= TRANSIT_SPEED + 0.01);
            }
        }
    }

    /// No two aircraft meet, and both transits cross close enough above an
    /// arrival to fall into its gate.
    #[test]
    fn tracon_aircraft_are_separated_and_cross() {
        let tracks: Vec<_> = tracks(&tracon()).into_values().collect();
        assert_eq!(tracks.len(), 6);
        let closest = |a: usize, b: usize| {
            tracks[a]
                .iter()
                .zip(&tracks[b])
                .map(|(p, q)| distance(*p, *q))
                .fold(f64::INFINITY, f64::min)
        };
        for a in 0..6 {
            for b in 0..a {
                assert!(closest(a, b) > 300.0, "{a} {b}: {}", closest(a, b));
            }
        }
        assert!((closest(0, 4) - VERTICAL_SEPARATION).abs() < 5.0);
        assert!((closest(2, 5) - VERTICAL_SEPARATION).abs() < 5.0);
    }
}
