//! CURRENT-POLICY CHARACTERISATION — not specified behaviour.
//!
//! These tests pin what the native IMM does where the `imm-estimation`
//! capability leaves a mode policy unspecified, or where a policy is still
//! scheduled to change in `correct-native-imm-mode-policies`. They are not
//! evidence for any `imm-estimation` requirement and must not be cited as
//! such. Specified behaviour is verified in `imm_reference.rs`, which
//! references none of these tests.
//!
//! Every test name starts with `current_policy_`:
//!
//! - **F7** — the transition matrix held at its configured value whatever
//!   the elapsed time;
//! - **shared components** — components outside the common state that two
//!   modes share in meaning are not mixed across modes;
//! - **low-speed CTRV** — the speed-and-heading moments at and below an
//!   unidentifiable speed (design Decision 10's rule), including birth;
//! - **preset maneuvering response** — the `cv_ctrv` preset's turn response,
//!   whose maneuvering-detection performance is unspecified.
//!
//! The F5 and F6 tests run on CV+CV banks, so that they do not depend on the
//! carrying of components outside the common state, and emulate the declared
//! current policy through the oracle's current-policy layer
//! (`CurrentPolicy::current`), recording the exact or textbook value beside
//! the pinned value. Characterisation setup: the worked CV+CV bank holds the
//! worked common estimates with σ_a = 1 and 3, dt = 1 s, `R = 4I` and
//! `z = [11, 6, 100.5]`. Pinned decimals quoted to ten places round below
//! the 1e-10 absolute tolerance.

#[allow(dead_code)]
mod support;

use nalgebra::{DMatrix, DVector};
use thresh_filter::imm::{
    CaMapping, CtrvVerticalMapping, CvMapping, ImmConfig, ImmFilter, StateMapping,
};
use thresh_filter::models::ca::ConstantAcceleration;
use thresh_filter::models::ctrv::Ctrv;
use thresh_filter::models::cv::ConstantVelocity;
use thresh_filter::models::vertical_cv::VerticalCv;
use thresh_filter::traits::MotionModel;

use support::imm_fixtures::{
    ELAPSED_TIMES, END_TO_END_CYCLES, Residual, assert_close, assert_gaussian_close,
    assert_slice_close, assert_vector_close, measurement_sequence, mu_worked, native_cv_bank,
    native_leaf, native_step, pi_asymmetric, pi_symmetric, position_observation,
    run_cv_cv_end_to_end, set_native_leaves, worked_ca_leaf, worked_cv_leaf,
};
use support::imm_oracle::{
    CA_ACCEL_INDICES, Gaussian, LinearMode, carry_extras, mix_destination, mixing_weights,
    predicted_mode_probabilities,
};

// ---------------------------------------------------------------------------
// Pinned values and their exact or textbook counterparts
// ---------------------------------------------------------------------------

/// Shared components: mode 1's carried acceleration and var(ax) after the
/// asymmetric interaction of the CA(1) + CA(3) bank.
const SHARED_ACCEL_PINNED: [f64; 3] = [1.4705069124, 0.5, 0.0];
const SHARED_VAR_AX_PINNED: f64 = 0.9998148187;
/// Shared components, textbook: full-state IMM mixing of the two 9-D
/// estimates for destination 1.
const SHARED_ACCEL_FULL_STATE: [f64; 3] = [1.2419354839, 0.5645161290, 0.0258064516];
const SHARED_VAR_AX_FULL_STATE: f64 = 1.5785639958;

/// F7: predicted probabilities `c = Πᵀμ` for the asymmetric Π at every dt.
const C_ASYMMETRIC_HELD: [f64; 2] = [0.62, 0.38];

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Both native and the oracle under the declared policy reproduce a pinned
/// value.
fn assert_pinned(label: &str, native: &[f64], oracle: &[f64], pinned: &[f64]) {
    assert_slice_close(Residual::NativeVsPinned, label, native, pinned);
    assert_slice_close(Residual::OracleVsPinned, label, oracle, pinned);
}

/// `c₁` under the rate-consistent `Π(dt) = Π^dt` of a 2 x 2 stochastic `Π`:
/// with `a = π₁₂`, `b = π₂₁`, `λ = 1 − a − b` and stationary `s₁ = b/(a + b)`,
/// `c₁(dt) = s₁ + λ^dt (μ₁ − s₁)`.
fn rate_consistent_c1(pi: &DMatrix<f64>, mu: &DVector<f64>, dt: f64) -> f64 {
    let (a, b) = (pi[(0, 1)], pi[(1, 0)]);
    let s1 = b / (a + b);
    s1 + (1.0 - a - b).powf(dt) * (mu[0] - s1)
}

// ---------------------------------------------------------------------------
// F7: transition matrix and elapsed time
// ---------------------------------------------------------------------------

#[test]
fn current_policy_f7_predicted_probabilities_ignore_elapsed_time() {
    // Policy: Π is applied as configured for every elapsed time. Two
    // identical CV modes holding the same estimate have equal likelihoods,
    // so with floor 0 the posterior equals c and exposes it natively.
    let pi = pi_asymmetric();
    let leaves = [worked_cv_leaf(), worked_cv_leaf()];
    for dt in ELAPSED_TIMES {
        let mut bank = native_cv_bank(&[1.0, 1.0], &pi, &mu_worked(), &leaves, 0.0);
        let z = measurement_sequence(dt).remove(0);
        let mu = native_step(&mut bank, dt, &z).mode_probabilities;
        let label = format!("c at dt {dt}");
        assert_slice_close(
            Residual::NativeVsPinned,
            &label,
            mu.as_slice(),
            &C_ASYMMETRIC_HELD,
        );
        // Textbook: the rate-consistent Π(dt) = Π^dt gives c₁ = 2/3 − 0.7^dt/15,
        // which equals the held value only at dt = 1.
        let rate = rate_consistent_c1(&pi, &mu_worked(), dt);
        let agrees = (rate - C_ASYMMETRIC_HELD[0]).abs() < 1e-12;
        assert_eq!(
            agrees,
            (dt - 1.0).abs() < 1e-12,
            "{label}: rate-consistent c₁ {rate}"
        );
    }
}

/// CV+CV end-to-end runs at dt 0.1 and 2.3 match the oracle with Π held at
/// its configured value; the rate-consistent `c₁` of the first cycle differs.
fn check_off_unit_dt_runs(label: &str, pi: &DMatrix<f64>) {
    let held = predicted_mode_probabilities(pi, &mu_worked());
    for dt in [0.1, 2.3] {
        let run = format!("{label} dt {dt}");
        let records = run_cv_cv_end_to_end(&run, pi, dt, &measurement_sequence(dt));
        assert_eq!(records.len(), END_TO_END_CYCLES);
        assert_vector_close(
            Residual::OracleVsPinned,
            &format!("{run} held c"),
            &records[0].oracle.c,
            &held,
        );
        let rate = rate_consistent_c1(pi, &mu_worked(), dt);
        assert!(
            (rate - held[0]).abs() > 1e-3,
            "{run}: rate-consistent c₁ {rate} vs held {}",
            held[0]
        );
    }
}

#[test]
fn current_policy_f7_cv_cv_symmetric_runs_off_unit_dt() {
    check_off_unit_dt_runs("symmetric", &pi_symmetric());
}

#[test]
fn current_policy_f7_cv_cv_asymmetric_runs_off_unit_dt() {
    check_off_unit_dt_runs("asymmetric", &pi_asymmetric());
}

// ---------------------------------------------------------------------------
// Shared components outside the common state
// ---------------------------------------------------------------------------

/// Second CA estimate of the shared-component bank: the worked CV common
/// estimate with acceleration `[−0.5, 1, 0.2]`, variance 2 on each
/// acceleration and a vx–ax covariance of 0.3.
fn second_ca_leaf() -> Gaussian {
    let cv = worked_cv_leaf();
    let mut mean = DVector::zeros(9);
    let mut cov = DMatrix::zeros(9, 9);
    let common_idx = [0, 1, 3, 4, 6, 7];
    for (r, &i) in common_idx.iter().enumerate() {
        mean[i] = cv.mean[r];
        for (c, &j) in common_idx.iter().enumerate() {
            cov[(i, j)] = cv.cov[(r, c)];
        }
    }
    for (&k, a) in CA_ACCEL_INDICES.iter().zip([-0.5, 1.0, 0.2]) {
        mean[k] = a;
        cov[(k, k)] = 2.0;
    }
    cov[(1, 2)] = 0.3;
    cov[(2, 1)] = 0.3;
    Gaussian { mean, cov }
}

/// Full-state IMM mixing of same-layout estimates for destination `j`:
/// `x0 = Σ_i μ_i|j x_i`, `P0 = Σ_i μ_i|j [P_i + (x_i − x0)(x_i − x0)ᵀ]`.
fn mix_full_state(leaves: &[Gaussian], weights: &DMatrix<f64>, j: usize) -> Gaussian {
    let n = leaves[0].mean.len();
    let mut mean = DVector::zeros(n);
    for (i, g) in leaves.iter().enumerate() {
        mean += &g.mean * weights[(i, j)];
    }
    let mut cov = DMatrix::zeros(n, n);
    for (i, g) in leaves.iter().enumerate() {
        let d = &g.mean - &mean;
        cov += (&g.cov + &d * d.transpose()) * weights[(i, j)];
    }
    Gaussian { mean, cov }
}

#[test]
fn current_policy_shared_acceleration_is_not_mixed_across_modes() {
    // Policy: each mode carries its own acceleration by the conditional
    // regression on its own prior; the two CA modes' accelerations are not
    // mixed with each other (unspecified in `imm-estimation`).
    let leaves = [worked_ca_leaf(), second_ca_leaf()];
    let (pi, mu) = (pi_asymmetric(), mu_worked());
    let config = ImmConfig {
        models: vec![
            Box::new(ConstantAcceleration::new(1.0)),
            Box::new(ConstantAcceleration::new(3.0)),
        ],
        mappings: vec![Box::new(CaMapping), Box::new(CaMapping)],
        transition_matrix: pi.clone(),
        initial_mode_probabilities: mu.clone(),
    };
    let mut bank = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
    set_native_leaves(&mut bank, &leaves);
    bank.interaction_step();
    let leaf = native_leaf(&bank, 0);
    // Oracle: destination 1's mixed common moments, then mode 1's own carry.
    let (ca1, ca3) = (LinearMode::ca(1.0, 1.0), LinearMode::ca(1.0, 3.0));
    let commons = [ca1.marginal(&leaves[0]), ca3.marginal(&leaves[1])];
    let c = predicted_mode_probabilities(&pi, &mu);
    let weights = mixing_weights(&pi, &mu, &c);
    let mixed = mix_destination(&commons, &weights, 0).estimate;
    let carried = carry_extras(&ca1, &leaves[0], &mixed);
    assert_gaussian_close(Residual::NativeVsOracle, "mode 1 leaf", &leaf, &carried);
    let accel = |g: &Gaussian| CA_ACCEL_INDICES.map(|k| g.mean[k]);
    assert_pinned(
        "accel",
        &accel(&leaf),
        &accel(&carried),
        &SHARED_ACCEL_PINNED,
    );
    let var_ax = [SHARED_VAR_AX_PINNED];
    assert_pinned(
        "var ax",
        &[leaf.cov[(2, 2)]],
        &[carried.cov[(2, 2)]],
        &var_ax,
    );
    // Textbook: a full-state IMM mixes the accelerations themselves.
    let full = mix_full_state(&leaves, &weights, 0);
    assert_slice_close(
        Residual::OracleVsHand,
        "full-state accel",
        &accel(&full),
        &SHARED_ACCEL_FULL_STATE,
    );
    assert_close(
        Residual::OracleVsHand,
        "full-state var ax",
        full.cov[(2, 2)],
        SHARED_VAR_AX_FULL_STATE,
    );
    assert!(
        (full.cov[(2, 2)] - leaf.cov[(2, 2)]).abs() > 1e-2,
        "carrying without cross-mode mixing should differ from the full-state IMM"
    );
}

// ---------------------------------------------------------------------------
// Preset maneuvering response
// ---------------------------------------------------------------------------

/// Single-mode bank (Π = [1]) of one model and mapping.
fn single_mode_bank(
    model: Box<dyn MotionModel>,
    mapping: Box<dyn StateMapping>,
    x0: &DVector<f64>,
    p0: &DMatrix<f64>,
) -> ImmFilter {
    let config = ImmConfig {
        models: vec![model],
        mappings: vec![mapping],
        transition_matrix: DMatrix::from_row_slice(1, 1, &[1.0]),
        initial_mode_probabilities: DVector::from_column_slice(&[1.0]),
    };
    ImmFilter::new(config, x0, p0)
}

/// Squared horizontal position error of a combined estimate against the
/// CTRV truth `[x, y, θ, v, ω]`.
fn horizontal_sq_error(state: &DVector<f64>, truth: &DVector<f64>) -> f64 {
    (state[0] - truth[0]).powi(2) + (state[2] - truth[1]).powi(2)
}

/// What the maneuver run records.
struct ManeuverRun {
    /// CTRV mode probability after each straight-phase scan.
    straight_ctrv_mu: Vec<f64>,
    /// CTRV mode probability after each turn-phase scan.
    turn_ctrv_mu: Vec<f64>,
    /// Horizontal RMSE of the preset IMM, a CV-only and a CTRV-only filter.
    rmse: [f64; 3],
}

/// `cv_ctrv(1, 5, 0.5)` on 15 straight scans at 100 m/s and then 40 scans
/// of a 0.15 rad/s turn, noise-free position measurements at altitude 0
/// with R = 10 I, against single-mode CV and vertical-CTRV references.
fn run_cv_ctrv_maneuver() -> ManeuverRun {
    let x0 = DVector::from_column_slice(&[0.0, 100.0, 0.0, 0.0, 0.0, 0.0]);
    let p0 = DMatrix::identity(6, 6) * 100.0;
    let mut banks = [
        ImmFilter::new(ImmConfig::cv_ctrv(1.0, 5.0, 0.5), &x0, &p0),
        single_mode_bank(
            Box::new(ConstantVelocity::new(1.0)),
            Box::new(CvMapping),
            &x0,
            &p0,
        ),
        single_mode_bank(
            Box::new(VerticalCv::new(Ctrv::new(5.0, 0.5), 1.0)),
            Box::new(CtrvVerticalMapping),
            &x0,
            &p0,
        ),
    ];
    let (h, r) = (position_observation(), DMatrix::identity(3, 3) * 10.0);
    let truth_model = Ctrv::new(0.0, 0.0);
    let mut truth = DVector::from_column_slice(&[0.0, 0.0, 0.0, 100.0, 0.0]);
    let mut run = ManeuverRun {
        straight_ctrv_mu: Vec::new(),
        turn_ctrv_mu: Vec::new(),
        rmse: [0.0; 3],
    };
    let scans = 55;
    for k in 0..scans {
        if k == 15 {
            truth[4] = 0.15;
        }
        truth = truth_model.predict(&truth, 1.0);
        let z = DVector::from_column_slice(&[truth[0], truth[1], 0.0]);
        for (b, bank) in banks.iter_mut().enumerate() {
            let res = bank.step(1.0, &z, &h, &r);
            run.rmse[b] += horizontal_sq_error(&res.state, &truth);
            if b == 0 && k < 15 {
                run.straight_ctrv_mu.push(res.mode_probabilities[1]);
            } else if b == 0 {
                run.turn_ctrv_mu.push(res.mode_probabilities[1]);
            }
        }
    }
    run.rmse = run.rmse.map(|sse| (sse / scans as f64).sqrt());
    run
}

#[test]
fn current_policy_cv_ctrv_turn_raises_ctrv_probability() {
    // Characterises the `cv_ctrv(1, 5, 0.5)` preset's maneuvering response,
    // which `imm-estimation` lists as unspecified ("Unspecified
    // maneuvering-detection performance"). Moved from `imm::tests`
    // (`cv_ctrv_mode_switching_on_maneuver`), which sampled μ only at the
    // final scan of a trace that oscillates with a 3–4 scan period; this
    // version compares the CTRV probability's maximum over each phase. The
    // CTRV reference is the vertical CTRV, as in the preset.
    let run = run_cv_ctrv_maneuver();
    let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (straight, turn) = (max(&run.straight_ctrv_mu), max(&run.turn_ctrv_mu));
    assert!(
        turn > straight,
        "CTRV μ should peak higher in the turn ({turn}) than in the straight phase ({straight})"
    );
    let [imm, cv, ctrv] = run.rmse;
    let worst_single = cv.max(ctrv);
    assert!(
        imm < worst_single * 1.5,
        "IMM RMSE ({imm:.2}) should not be much worse than the worst single model ({worst_single:.2})"
    );
}

// ---------------------------------------------------------------------------
// Low-speed CTRV (design Decision 10 of correct-native-imm-mode-policies)
// ---------------------------------------------------------------------------

/// Hover-scenario turn rate after 30 scans, per target speed (0, 0.5 and
/// 2 m/s): final ω, var ω and the largest |ω| over the run, with the rule.
const HOVER_OMEGA_WITH_RULE: [[f64; 3]; 3] = [[0.0, 8.5, 0.0], [0.0, 8.5, 0.0], [0.0, 8.5, 0.0]];
/// The same scenario measured before the rule existed (recorded, not
/// asserted): ω drifted to 1.4–1.5 rad/s at 0 and 0.5 m/s because the
/// regression gain on the turn rate scales like 1/v.
#[allow(dead_code)]
const HOVER_OMEGA_BEFORE_RULE: [[f64; 3]; 3] = [
    [1.441469, 1.144710, 1.485609],
    [1.506999, 1.055108, 1.594974],
    [0.165483, 1.218365, 0.404087],
];

#[test]
fn current_policy_ctrv_zero_speed_birth_moments() {
    // Policy: a CTRV mode born from a common estimate whose speed is not
    // identifiable takes isotropic polar moments: heading 0 with variance
    // π²/3, speed 0 with variance tr P_h, both uncorrelated, and the
    // turn-rate birth prior (0, 1).
    let x = DVector::from_column_slice(&[10.0, 0.0, 20.0, 0.0, 1000.0, 0.5]);
    let p = DMatrix::from_diagonal(&DVector::from_column_slice(&[
        100.0, 25.0, 100.0, 25.0, 100.0, 4.0,
    ]));
    let (ms, mc) = CtrvVerticalMapping.from_common(&x, &p);
    let pi = std::f64::consts::PI;
    assert_slice_close(
        Residual::NativeVsPinned,
        "birth mean",
        ms.as_slice(),
        &[10.0, 20.0, 0.0, 0.0, 0.0, 1000.0, 0.5],
    );
    let diag: Vec<f64> = (0..7).map(|k| mc[(k, k)]).collect();
    assert_slice_close(
        Residual::NativeVsPinned,
        "birth variances",
        &diag,
        &[100.0, 100.0, pi * pi / 3.0, 50.0, 1.0, 100.0, 4.0],
    );
    for k in [2, 3, 4] {
        assert!(
            (0..7).filter(|&o| o != k).all(|o| mc[(k, o)] == 0.0),
            "row {k}"
        );
    }
}

/// The hover scenario: `cv_ctrv(1, 5, 0.5)` with EKF leaves, born at zero
/// velocity (velocity variance 25) at 1 km, then 30 scans of a target at
/// `speed` along heading atan2(0.6, 0.8), with deterministic measurement
/// offsets and R = 100 I. Returns the CTRV leaf's final ω, var ω and the
/// largest |ω| over the run.
fn hover_turn_rate(speed: f64) -> [f64; 3] {
    let x0 = DVector::from_column_slice(&[0.0, 0.0, 0.0, 0.0, 1000.0, 0.0]);
    let p0 = DMatrix::from_diagonal(&DVector::from_column_slice(&[
        100.0, 25.0, 100.0, 25.0, 100.0, 25.0,
    ]));
    let mut bank = ImmFilter::new(ImmConfig::cv_ctrv(1.0, 5.0, 0.5), &x0, &p0);
    let (h, r) = (position_observation(), DMatrix::identity(3, 3) * 100.0);
    let mut omega_max: f64 = 0.0;
    for k in 1..=30 {
        let t = k as f64;
        let z = DVector::from_column_slice(&[
            speed * t * 0.8 + 7.0 * (1.3 * t).sin(),
            speed * t * 0.6 - 6.0 * (0.7 * t + 0.4).cos(),
            1000.0 + 5.0 * (2.1 * t).sin(),
        ]);
        bank.step(1.0, &z, &h, &r);
        omega_max = omega_max.max(native_leaf(&bank, 1).mean[4].abs());
    }
    let leaf = native_leaf(&bank, 1);
    [leaf.mean[4], leaf.cov[(4, 4)], omega_max]
}

#[test]
fn current_policy_ctrv_low_speed_turn_rate() {
    // Policy: below an identifiable speed the turn-rate regression is
    // dropped, so a hovering or slow target's CTRV turn rate keeps its own
    // marginal: mean 0, variance growing by the process noise
    // (1 + 30 × 0.25 = 8.5). HOVER_OMEGA_BEFORE_RULE records the drift the
    // rule removed.
    for (speed, pinned) in [0.0, 0.5, 2.0].iter().zip(HOVER_OMEGA_WITH_RULE) {
        let measured = hover_turn_rate(*speed);
        assert_slice_close(
            Residual::NativeVsPinned,
            &format!("hover ω at {speed} m/s"),
            &measured,
            &pinned,
        );
    }
}
