//! Exhaustive enumeration of a planar fixture with vector track states.
//!
//! The scalar oracle covers births, gates and empty scans. This enumeration
//! covers what it cannot: a state with an unmeasured component and a
//! two-component measurement. It has no births and no gate.
//!
//! # Model
//!
//! - Each track moves at constant velocity over unit time steps. The two axes
//!   share no noise, so each axis is its own two-state Kalman filter with
//!   state `(position, velocity)`:
//!   - predict `m⁻ = F m`, `P⁻ = F P Fᵀ + q [[1/3, 1/2], [1/2, 1]]`, with
//!     `F = [[1, 1], [0, 1]]`;
//!   - innovation variance `S = P⁻_pp + r` and gain
//!     `K = (P⁻_pp / S, P⁻_pv / S)`;
//!   - update `m⁺ = m⁻ + K (z − m⁻_p)`, `P⁺ = P⁻ − K S Kᵀ`.
//! - Priors hold before the first scan, which starts with a prediction.
//! - Scores are those of the scalar oracle, with the product of the two axis
//!   densities as the measurement density and `λ_FA` per unit area.
//!
//! Phases per scan: `predict → recurse over the tracks → score → extend`.
//! Histories use the notation of the scalar oracle's module docs.

use std::f64::consts::PI;

use super::mht_n_scan::Leaf;
use super::mht_oracle::{ScanRecord, TrackEvent, label_remaining_detections};

/// A prior track: independent axes with the fixture's common variances.
#[derive(Clone, Copy, Debug)]
pub struct PlanarPrior {
    pub name: &'static str,
    pub position: [f64; 2],
    pub velocity: [f64; 2],
}

/// A planar fixture without births or a gate.
#[derive(Clone, Debug)]
pub struct PlanarFixture {
    pub name: &'static str,
    pub priors: Vec<PlanarPrior>,
    pub prior_position_variance: f64,
    pub prior_velocity_variance: f64,
    /// Scale `q` of the process covariance on each axis.
    pub process_intensity: f64,
    /// Variance of each measured component.
    pub measurement_variance: f64,
    pub detection_probability: f64,
    /// Per unit area.
    pub false_alarm_density: f64,
    pub scans: Vec<Vec<[f64; 2]>>,
}

impl PlanarFixture {
    /// The same fixture, ending after its first `scans` scans.
    pub fn truncated(&self, scans: usize) -> Self {
        let mut fixture = self.clone();
        fixture.scans.truncate(scans);
        fixture
    }
}

/// The estimate of one axis of one track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisState {
    pub position: f64,
    pub velocity: f64,
    pub position_variance: f64,
    pub covariance: f64,
    pub velocity_variance: f64,
}

impl AxisState {
    /// One unit time step of constant velocity.
    pub fn predict(&self, process_intensity: f64) -> Self {
        Self {
            position: self.position + self.velocity,
            velocity: self.velocity,
            position_variance: self.position_variance
                + 2.0 * self.covariance
                + self.velocity_variance
                + process_intensity / 3.0,
            covariance: self.covariance + self.velocity_variance + process_intensity / 2.0,
            velocity_variance: self.velocity_variance + process_intensity,
        }
    }

    /// The Kalman update with a position measurement.
    pub fn update(&self, z: f64, measurement_variance: f64) -> Self {
        let s = self.position_variance + measurement_variance;
        let position_gain = self.position_variance / s;
        let velocity_gain = self.covariance / s;
        let residual = z - self.position;
        Self {
            position: self.position + position_gain * residual,
            velocity: self.velocity + velocity_gain * residual,
            position_variance: (1.0 - position_gain) * self.position_variance,
            covariance: (1.0 - position_gain) * self.covariance,
            velocity_variance: self.velocity_variance - velocity_gain * self.covariance,
        }
    }

    /// `N(z; position, position variance + r)`.
    fn density(&self, z: f64, measurement_variance: f64) -> f64 {
        let s = self.position_variance + measurement_variance;
        (-(z - self.position).powi(2) / (2.0 * s)).exp() / (2.0 * PI * s).sqrt()
    }
}

type PlanarState = [AxisState; 2];

#[derive(Clone, Debug)]
struct Branch {
    states: Vec<PlanarState>,
    scans: Vec<ScanRecord>,
    scan_scores: Vec<f64>,
}

/// Enumerates every global hypothesis of the fixture, without pruning.
pub fn enumerate(fixture: &PlanarFixture) -> Vec<Leaf> {
    let mut branches = vec![root(fixture)];
    for detections in &fixture.scans {
        branches = branches
            .iter()
            .flat_map(|branch| expand(branch, detections, fixture))
            .collect();
    }
    branches.iter().map(finish).collect()
}

fn root(fixture: &PlanarFixture) -> Branch {
    let axis = |prior: &PlanarPrior, axis: usize| AxisState {
        position: prior.position[axis],
        velocity: prior.velocity[axis],
        position_variance: fixture.prior_position_variance,
        covariance: 0.0,
        velocity_variance: fixture.prior_velocity_variance,
    };
    Branch {
        states: fixture
            .priors
            .iter()
            .map(|prior| [axis(prior, 0), axis(prior, 1)])
            .collect(),
        scans: Vec::new(),
        scan_scores: Vec::new(),
    }
}

fn expand(parent: &Branch, detections: &[[f64; 2]], fixture: &PlanarFixture) -> Vec<Branch> {
    let predicted: Vec<PlanarState> = parent
        .states
        .iter()
        .map(|state| state.map(|axis| axis.predict(fixture.process_intensity)))
        .collect();
    let mut joint_events = Vec::new();
    recurse_tracks(
        predicted.len(),
        detections.len(),
        &mut Vec::new(),
        &mut joint_events,
    );
    joint_events
        .into_iter()
        .map(|events| extend(parent, &predicted, events, detections, fixture))
        .collect()
}

/// Every choice of a miss or an unused detection for each remaining track.
fn recurse_tracks(
    remaining: usize,
    detections: usize,
    chosen: &mut Vec<TrackEvent>,
    out: &mut Vec<Vec<TrackEvent>>,
) {
    if remaining == 0 {
        out.push(chosen.clone());
        return;
    }
    let options = std::iter::once(TrackEvent::Missed)
        .chain((0..detections).map(TrackEvent::Detected))
        .filter(|event| *event == TrackEvent::Missed || !chosen.contains(event))
        .collect::<Vec<_>>();
    for event in options {
        chosen.push(event);
        recurse_tracks(remaining - 1, detections, chosen, out);
        chosen.pop();
    }
}

fn extend(
    parent: &Branch,
    predicted: &[PlanarState],
    events: Vec<TrackEvent>,
    detections: &[[f64; 2]],
    fixture: &PlanarFixture,
) -> Branch {
    let mut child = parent.clone();
    let mut score = 0.0;
    child.states.clear();
    for (state, &event) in predicted.iter().zip(&events) {
        score += event_score(state, event, detections, fixture);
        child
            .states
            .push(posterior(state, event, detections, fixture));
    }
    child.scan_scores.push(score);
    child.scans.push(record(events, detections.len(), fixture));
    child
}

fn event_score(
    predicted: &PlanarState,
    event: TrackEvent,
    detections: &[[f64; 2]],
    fixture: &PlanarFixture,
) -> f64 {
    let p_d = fixture.detection_probability;
    let TrackEvent::Detected(j) = event else {
        return (1.0 - p_d).ln();
    };
    let r = fixture.measurement_variance;
    let density =
        predicted[0].density(detections[j][0], r) * predicted[1].density(detections[j][1], r);
    (p_d * density / fixture.false_alarm_density).ln()
}

fn posterior(
    predicted: &PlanarState,
    event: TrackEvent,
    detections: &[[f64; 2]],
    fixture: &PlanarFixture,
) -> PlanarState {
    let TrackEvent::Detected(j) = event else {
        return *predicted;
    };
    let r = fixture.measurement_variance;
    [
        predicted[0].update(detections[j][0], r),
        predicted[1].update(detections[j][1], r),
    ]
}

fn record(events: Vec<TrackEvent>, detections: usize, fixture: &PlanarFixture) -> ScanRecord {
    // Without births there is exactly one labelling: all false alarms.
    let unassigned = label_remaining_detections(&events, detections, false).remove(0);
    let names = fixture.priors.iter().map(|prior| prior.name.to_string());
    ScanRecord {
        detections,
        track_events: names.zip(events).collect(),
        unassigned,
    }
}

fn finish(branch: &Branch) -> Leaf {
    let scans: Vec<String> = branch.scans.iter().map(ScanRecord::render).collect();
    Leaf {
        key: scans.join(" / "),
        scan_scores: branch.scan_scores.clone(),
        score: branch.scan_scores.iter().sum(),
    }
}
