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
//! - **F3** — the default mode-probability floor 0.01 and its
//!   renormalisation;
//! - **F4** — the small-probability thresholds: mixing treats `c_j ≤ 1e-30`
//!   as zero (mixed state and covariance zero), and the mode update clamps
//!   `c_j` at 1e-300 before its logarithm;
//! - **F5** — mode probabilities left stale when a prediction is not
//!   followed by an update;
//! - **F6** — the predicted (pre-update) combined estimate weighted by the
//!   prior mode probabilities;
//! - **F7** — the transition matrix held at its configured value whatever
//!   the elapsed time;
//! - **shared components** — components outside the common state that two
//!   modes share in meaning are not mixed across modes;
//! - **preset maneuvering response** — the `cv_ctrv` preset's turn response,
//!   whose maneuvering-detection performance is unspecified.
//!
//! The F3–F6 tests run on CV+CV banks, so that they do not depend on the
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
    CaMapping, CtrvVerticalMapping, CvMapping, ImmConfig, ImmFilter, ImmStepResult, StateMapping,
};
use thresh_filter::models::ca::ConstantAcceleration;
use thresh_filter::models::ctrv::Ctrv;
use thresh_filter::models::cv::ConstantVelocity;
use thresh_filter::models::vertical_cv::VerticalCv;
use thresh_filter::traits::MotionModel;

use support::imm_fixtures::{
    ELAPSED_TIMES, END_TO_END_CYCLES, Residual, assert_close, assert_gaussian_close,
    assert_slice_close, assert_vector_close, measurement_sequence, mu_worked, native_cv_bank,
    native_cv_cv_bank, native_leaf, native_step, oracle_cv_cv_modes, pi_asymmetric, pi_identity,
    pi_symmetric, pi_zero_destination, position_measurement, position_observation, rational_vector,
    run_cv_cv_end_to_end, set_native_leaves, worked_ca_leaf, worked_cv_cv_leaves, worked_cv_leaf,
    worked_measurement, zero_destination_exact_mean,
};
use support::imm_oracle::{
    CA_ACCEL_INDICES, CoastPolicy, CurrentPolicy, Gaussian, LinearMode, PolicyCycle,
    PredictedOutputWeighting, carry_extras, mix_destination, mixing_weights, policy_cycle,
    predicted_mode_probabilities, specified_cycle,
};

// ---------------------------------------------------------------------------
// Pinned values and their exact or textbook counterparts
// ---------------------------------------------------------------------------

/// F3: posterior, vz and var(vz) at the zero-probability destination with
/// the default floor.
const MU_DEFAULT_FLOOR_PINNED: [f64; 2] = [0.9900990099, 0.0099009901];
const VZ_DEFAULT_FLOOR_PINNED: f64 = 0.7550923905;
const VAR_VZ_DEFAULT_FLOOR_PINNED: f64 = 53.9262919549;
/// F3 exact (floor 0, zero-probability mode excluded): var(vz).
const VAR_VZ_EXACT: f64 = 2.6226006573;

/// F5: posterior after one coasted prediction, then an update.
const MU_COAST_PINNED: [f64; 2] = [0.7126558786, 0.2873441214];
/// F5 textbook: propagating `μ ← Πᵀμ` on the coast.
const MU_COAST_PROPAGATED: [f64; 2] = [0.7219396908, 0.2780603092];

/// F6: μ-weighted predicted x.
const PREDICTED_X_PINNED: f64 = 11.65704584040747;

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

/// One worked CV+CV cycle in the oracle under `policy`.
fn worked_policy_cycle(pi: &DMatrix<f64>, policy: &CurrentPolicy) -> PolicyCycle {
    policy_cycle(
        &oracle_cv_cv_modes(1.0),
        &worked_cv_cv_leaves(),
        &mu_worked(),
        pi,
        Some(&worked_measurement()),
        policy,
    )
}

/// One worked native CV+CV step.
fn native_worked_step(pi: &DMatrix<f64>, floor: f64) -> (ImmFilter, ImmStepResult) {
    let mut bank = native_cv_cv_bank(pi, &mu_worked(), floor);
    let result = native_step(&mut bank, 1.0, &worked_measurement());
    (bank, result)
}

fn combined_of(result: &ImmStepResult) -> Gaussian {
    Gaussian {
        mean: result.state.clone(),
        cov: result.covariance.clone(),
    }
}

/// Native posterior, every leaf (model space) and the combined moments equal
/// the oracle under the declared current policy.
fn assert_native_matches_policy(
    label: &str,
    bank: &ImmFilter,
    result: &ImmStepResult,
    oracle: &PolicyCycle,
) {
    let kind = Residual::NativeVsOracle;
    assert_vector_close(
        kind,
        &format!("{label} μ⁺"),
        &result.mode_probabilities,
        &oracle.mode_probabilities,
    );
    for (j, expected) in oracle.leaves.iter().enumerate() {
        assert_gaussian_close(
            kind,
            &format!("{label} leaf {j}"),
            &native_leaf(bank, j),
            expected,
        );
    }
    let expected = oracle.combined.as_ref().expect("cycle updated");
    assert_gaussian_close(
        kind,
        &format!("{label} combined"),
        &combined_of(result),
        expected,
    );
}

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
// F3 and F4: floor and small-probability thresholds
// ---------------------------------------------------------------------------

#[test]
fn current_policy_f3_default_floor_at_zero_probability_destination() {
    // Policy: default floor 0.01 with renormalisation, plus the F4
    // zero-destination assignment; Π = [[1, 0], [1, 0]].
    let default_bank = ImmFilter::new(
        ImmConfig::cv_ca(1.0, 1.0),
        &DVector::zeros(6),
        &DMatrix::identity(6, 6),
    );
    assert_eq!(
        default_bank.mode_probability_floor,
        CurrentPolicy::DEFAULT_FLOOR
    );
    let pi = pi_zero_destination();
    let floor = CurrentPolicy::DEFAULT_FLOOR;
    let oracle = worked_policy_cycle(&pi, &CurrentPolicy::current(floor));
    let (bank, result) = native_worked_step(&pi, floor);
    assert_native_matches_policy("default floor", &bank, &result, &oracle);
    let combined = oracle.combined.as_ref().expect("cycle updated");
    let (mu, mu_oracle) = (&result.mode_probabilities, &oracle.mode_probabilities);
    assert_pinned(
        "μ⁺",
        mu.as_slice(),
        mu_oracle.as_slice(),
        &MU_DEFAULT_FLOOR_PINNED,
    );
    let vz = [VZ_DEFAULT_FLOOR_PINNED];
    assert_pinned("vz", &[result.state[5]], &[combined.mean[5]], &vz);
    let var_vz = [VAR_VZ_DEFAULT_FLOOR_PINNED];
    let (p, p_oracle) = (&result.covariance, &combined.cov);
    assert_pinned("var vz", &[p[(5, 5)]], &[p_oracle[(5, 5)]], &var_vz);
    // Exact: floor 0 with the zero-probability mode excluded.
    let exact = specified_cycle(
        &oracle_cv_cv_modes(1.0),
        &worked_cv_cv_leaves(),
        &mu_worked(),
        &pi,
        &worked_measurement(),
    );
    let kind = Residual::OracleVsHand;
    assert_close(
        kind,
        "exact vz",
        exact.combined.mean[5],
        zero_destination_exact_mean()[5],
    );
    assert_close(
        kind,
        "exact var vz",
        exact.combined.cov[(5, 5)],
        VAR_VZ_EXACT,
    );
}

#[test]
fn current_policy_f4_mixing_threshold_zeroes_negligible_destination() {
    // Policy: mixing computes μ_i|j only for c_j > 1e-30; Π = I and
    // μ = [1, 1e-40] give c_2 = 1e-40, so mode 2's mixed moments are zero.
    let common = Gaussian::new(&[50.0, 1.0, 20.0, 2.0, 300.0, 0.0], DMatrix::identity(6, 6));
    let leaves = vec![common.clone(), common.clone()];
    let mu = DVector::from_column_slice(&[1.0, 1e-40]);
    let mut bank = native_cv_cv_bank(&pi_identity(), &mu_worked(), 0.0);
    set_native_leaves(&mut bank, &leaves);
    bank.mode_probabilities = mu.clone();
    bank.interaction_step();
    let mode_2 = native_leaf(&bank, 1);
    let zero = Gaussian::new(&[0.0; 6], DMatrix::zeros(6, 6));
    assert_gaussian_close(Residual::NativeVsPinned, "mode 2 mixed", &mode_2, &zero);
    let policy = CurrentPolicy::current(0.0);
    let oracle = policy_cycle(
        &oracle_cv_cv_modes(1.0),
        &leaves,
        &mu,
        &pi_identity(),
        None,
        &policy,
    );
    assert_gaussian_close(
        Residual::OracleVsPinned,
        "oracle mode 2 mixed",
        &oracle.mixed_common[1],
        &zero,
    );
    assert_gaussian_close(
        Residual::NativeVsOracle,
        "mode 2 leaf",
        &native_leaf(&bank, 1),
        &oracle.mixed_native[1],
    );
    // Exact formula: μ_2|2 = 1, so x0_2 is mode 2's own common estimate.
    let c = predicted_mode_probabilities(&pi_identity(), &mu);
    let weights = mixing_weights(&pi_identity(), &mu, &c);
    let commons = [common.clone(), common.clone()];
    let formula = mix_destination(&commons, &weights, 1).estimate;
    assert_gaussian_close(
        Residual::OracleVsHand,
        "formula mode 2 mixed",
        &formula,
        &common,
    );
}

#[test]
fn current_policy_f4_far_measurement_zero_destination_takes_posterior() {
    // Policy: zero-destination assignment (mode 2's mixed moments zero) and
    // the 1e-300 clamp; floor 0. Mode 2's zeroed estimate sits at the
    // origin next to the measurement, so its log-likelihood exceeds mode 1's
    // by more than −ln(1e-300) ≈ 690.8 nats and it captures the posterior.
    let far = Gaussian::new(
        &[10000.0, 0.0, 0.0, 0.0, 1000.0, 0.0],
        DMatrix::identity(6, 6),
    );
    let leaves = vec![far.clone(), far];
    let (pi, m) = (
        pi_zero_destination(),
        position_measurement(&[0.0, 0.0, 0.0]),
    );
    let mut bank = native_cv_cv_bank(&pi, &mu_worked(), 0.0);
    set_native_leaves(&mut bank, &leaves);
    let result = native_step(&mut bank, 1.0, &m);
    let policy = CurrentPolicy::current(0.0);
    let oracle = policy_cycle(
        &oracle_cv_cv_modes(1.0),
        &leaves,
        &mu_worked(),
        &pi,
        Some(&m),
        &policy,
    );
    assert_native_matches_policy("far measurement", &bank, &result, &oracle);
    let mu = result.mode_probabilities.as_slice();
    assert_pinned(
        "far μ⁺",
        mu,
        oracle.mode_probabilities.as_slice(),
        &[0.0, 1.0],
    );
    let lls = oracle.log_likelihoods();
    assert!(
        lls[1] - lls[0] > -(1e-300_f64).ln(),
        "log-likelihood gap {}",
        lls[1] - lls[0]
    );
    // Exact: the zero-probability mode gets zero posterior weight.
    let exact = specified_cycle(&oracle_cv_cv_modes(1.0), &leaves, &mu_worked(), &pi, &m);
    assert_eq!(exact.posterior_mu.as_slice(), &[1.0, 0.0]);
}

// ---------------------------------------------------------------------------
// F5: coasting
// ---------------------------------------------------------------------------

/// Oracle: one coasted cycle, then an updated cycle, under `policy`.
fn coast_then_update(policy: &CurrentPolicy) -> PolicyCycle {
    let modes = oracle_cv_cv_modes(1.0);
    let pi = pi_asymmetric();
    let first = policy_cycle(
        &modes,
        &worked_cv_cv_leaves(),
        &mu_worked(),
        &pi,
        None,
        policy,
    );
    let m = worked_measurement();
    policy_cycle(
        &modes,
        &first.leaves,
        &first.mode_probabilities,
        &pi,
        Some(&m),
        policy,
    )
}

#[test]
fn current_policy_f5_coast_keeps_stale_mode_probabilities() {
    // Policy: a prediction without an update leaves μ unchanged; floor 0.
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    bank.predict(1.0);
    let stale = bank.mode_probabilities.clone();
    assert_vector_close(
        Residual::NativeVsPinned,
        "μ after coast",
        &stale,
        &mu_worked(),
    );
    bank.predict(1.0);
    let m = worked_measurement();
    let result = bank.update_with_measurement(&m.z, &m.h, &m.r);
    let oracle = coast_then_update(&CurrentPolicy::current(0.0));
    assert_native_matches_policy("coast", &bank, &result, &oracle);
    let mu = result.mode_probabilities.as_slice();
    let mu_oracle = oracle.mode_probabilities.as_slice();
    assert_pinned("coast μ⁺", mu, mu_oracle, &MU_COAST_PINNED);
    // Textbook: propagate μ ← Πᵀμ on the coast.
    let propagate = CurrentPolicy {
        coast: CoastPolicy::PropagateModeProbabilities,
        ..CurrentPolicy::current(0.0)
    };
    let textbook = coast_then_update(&propagate).mode_probabilities;
    assert_slice_close(
        Residual::OracleVsHand,
        "propagated μ⁺",
        textbook.as_slice(),
        &MU_COAST_PROPAGATED,
    );
}

// ---------------------------------------------------------------------------
// F6: predicted output
// ---------------------------------------------------------------------------

#[test]
fn current_policy_f6_predicted_output_uses_prior_mode_probabilities() {
    // Policy: `predict()` returns the μ-weighted predicted combination.
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    let (mean, cov) = bank.predict(1.0);
    let modes = oracle_cv_cv_modes(1.0);
    let policy = CurrentPolicy::current(0.0);
    let prior = policy_cycle(
        &modes,
        &worked_cv_cv_leaves(),
        &mu_worked(),
        &pi_asymmetric(),
        None,
        &policy,
    );
    let x = [PREDICTED_X_PINNED];
    assert_pinned(
        "predicted x",
        &[mean[0]],
        &[prior.predicted_output.mean[0]],
        &x,
    );
    let predicted = Gaussian { mean, cov };
    assert_gaussian_close(
        Residual::NativeVsOracle,
        "predicted output",
        &predicted,
        &prior.predicted_output,
    );
    // Textbook: c-weighted output, exactly [58/5, 54/5, 21/5, 23/5, 502/5, 0].
    let c_weighted = CurrentPolicy {
        predicted_output: PredictedOutputWeighting::PredictedModeProbabilities,
        ..policy
    };
    let textbook = policy_cycle(
        &modes,
        &worked_cv_cv_leaves(),
        &mu_worked(),
        &pi_asymmetric(),
        None,
        &c_weighted,
    );
    let exact = rational_vector(&[58, 54, 21, 23, 502, 0], 5);
    assert_vector_close(
        Residual::OracleVsHand,
        "c-weighted predicted mean",
        &textbook.predicted_output.mean,
        &exact,
    );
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
