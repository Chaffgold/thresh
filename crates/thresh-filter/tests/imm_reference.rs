//! Specified-behaviour verification of the native IMM (`imm-estimation`).
//!
//! Evidence, in order:
//! 1. the oracle's phase unit tests and its source-independence check;
//! 2. hand-derived exact rationals, reproduced by the oracle;
//! 3. posteriors, combinations and elapsed-time log-likelihoods from given
//!    inputs and closed forms;
//! 4. native conformance against the oracle and the hand-derived values;
//! 5. configuration validation (V);
//! 6. native property tests of the preset turn modes' vertical channel and
//!    of the presets' parameters, which the oracle does not reimplement;
//! 7. carried components outside the common state;
//! 8. zero-probability exclusion and the exact posterior;
//! 9. the mode-probability floor;
//! 10. prediction, coasting and the predicted combined estimate;
//! 11. innovation-covariance and numerical failures.
//!
//! Scope: every native test here uses a configuration whose outputs depend on
//! no policy the capability leaves unspecified. Components outside the common
//! state are carried by the specified conditional regression (CA), and a
//! speed-and-heading mode appears only through the clauses that hold for any
//! moment approximation, at identifiable speeds. The transition matrix
//! differs from the identity only at dt = 1, and no predicted probability is
//! subnormal. Behaviour under the unspecified policies is pinned in the
//! separate characterisation targets, which this target never references.
//!
//! Tolerances: absolute 1e-10 plus relative 1e-9; probability sums within
//! 1e-12.

#[allow(dead_code)]
mod support;

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use thresh_core::orbital::GravityModel;
use thresh_filter::imm::{
    CaMapping, ImmConfig, ImmFilter, ImmLeafKind, ImmStepResult, Reentry7Mapping, StateMapping,
    analytic_mode_posterior, innovation_log_likelihood,
};
use thresh_filter::models::ballistic_reentry::BallisticReentry;
use thresh_filter::models::ca::ConstantAcceleration;

use support::imm_fixtures::{
    ATOL, CycleRecord, ELAPSED_TIMES, END_TO_END_CYCLES, PROBABILITY_SUM_TOL, RTOL, Residual,
    SIGMA_A_MODE_1, SIGMA_A_MODE_2, SIGMA_J, assert_close, assert_gaussian_close,
    assert_matrix_close, assert_predicted_probabilities_above_bound,
    assert_probabilities_sum_to_one, assert_slice_close, assert_vector_close, measurement_sequence,
    mu_worked, native_cv_bank, native_cv_ca_bank, native_cv_cv_bank, native_leaf, native_step,
    oracle_cv_ca_modes, oracle_cv_cv_modes, pi_asymmetric, pi_identity, pi_symmetric,
    pi_zero_destination, position_measurement, position_observation, ratio, rational_vector,
    run_cv_cv_end_to_end, set_native_leaves, underflow_sequence, worked_ca_common, worked_ca_leaf,
    worked_cv_ca_leaves, worked_cv_cv_leaves, worked_cv_leaf, worked_measurement,
    zero_destination_exact_mean,
};
use support::imm_oracle::{
    CA_ACCEL_INDICES, Gaussian, LinearMode, Measurement, MixedEstimate, SpecifiedCycle,
    SpecifiedUpdate, ca_common_selector, ca_process_noise, ca_transition, carry_extras, combine,
    common_marginals, condition_on_common, cv_process_noise, cv_transition,
    gaussian_log_likelihood, joseph_update, log_det_spd, measurement_usable, mix_common,
    mix_destination, mixing_weights, mode_posterior, predict_common, predicted_mode_probabilities,
    specified_cycle, specified_predict, specified_update, strict_floor, try_joseph_update,
};

/// Worked CV log-likelihood ℓ_CV (`imm-estimation`, worked constant-velocity mode).
const LL_CV_WORKED: f64 = -6.461143273565262;
/// Worked second-mode log-likelihood used by the given-likelihood posterior scenario.
const LL_MODE_2_WORKED: f64 = -8.519306179549595;
/// Worked posterior `μ⁺` from `c = [0.62, 0.38]` and the worked log-likelihoods.
const MU_POSTERIOR_WORKED: [f64; 2] = [0.9274195958363679, 0.07258040416363172];
/// Underflow log-likelihoods (`z_x = 2011`); both linear likelihoods underflow.
const LL_UNDERFLOW: [f64; 2] = [-163428.31075105123, -44784.431767829774];

// ---------------------------------------------------------------------------
// Shared expectations
// ---------------------------------------------------------------------------

/// A two-mode mixing case with exact-rational `c` and `μ_i|j`.
struct TwoModeMixing {
    pi: DMatrix<f64>,
    c: [f64; 2],
    /// `weights[i][j] = μ_i|j`.
    weights: [[f64; 2]; 2],
}

fn asymmetric_mixing() -> TwoModeMixing {
    TwoModeMixing {
        pi: pi_asymmetric(),
        c: [ratio(31, 50), ratio(19, 50)],
        weights: [[ratio(27, 31), ratio(3, 19)], [ratio(4, 31), ratio(16, 19)]],
    }
}

fn identity_mixing() -> TwoModeMixing {
    TwoModeMixing {
        pi: pi_identity(),
        c: [ratio(3, 5), ratio(2, 5)],
        weights: [[1.0, 0.0], [0.0, 1.0]],
    }
}

fn symmetric_mixing() -> TwoModeMixing {
    TwoModeMixing {
        pi: pi_symmetric(),
        c: [ratio(59, 100), ratio(41, 100)],
        weights: [[ratio(57, 59), ratio(3, 41)], [ratio(2, 59), ratio(38, 41)]],
    }
}

/// Closed-form two-mode mixing of the worked common estimates for
/// destination `j`: `x0 = w₁x₁ + w₂x₂`, spread `w₁w₂ΔΔᵀ` with `Δ = x₂ − x₁`,
/// and `P0 = w₁P₁ + w₂P₂ + spread`.
fn exact_mixed(case: &TwoModeMixing, j: usize) -> MixedEstimate {
    let (a, b) = (worked_cv_leaf(), worked_ca_common());
    let (w1, w2) = (case.weights[0][j], case.weights[1][j]);
    let delta = &b.mean - &a.mean;
    let spread = (&delta * delta.transpose()) * (w1 * w2);
    MixedEstimate {
        estimate: Gaussian {
            mean: &a.mean * w1 + &b.mean * w2,
            cov: &a.cov * w1 + &b.cov * w2 + &spread,
        },
        spread,
    }
}

fn assert_mixed_close(
    kind: Residual,
    label: &str,
    actual: &MixedEstimate,
    expected: &MixedEstimate,
) {
    assert_gaussian_close(kind, label, &actual.estimate, &expected.estimate);
    assert_matrix_close(
        kind,
        &format!("{label} spread"),
        &actual.spread,
        &expected.spread,
    );
}

/// Oracle `c`, `μ_i|j` and mixed moments for the worked CV+CA estimates
/// (the CA mode contributes its common marginal).
fn oracle_worked_mixing(pi: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>, Vec<MixedEstimate>) {
    let commons = common_marginals(&oracle_cv_ca_modes(1.0), &worked_cv_ca_leaves());
    let c = predicted_mode_probabilities(pi, &mu_worked());
    let weights = mixing_weights(pi, &mu_worked(), &c);
    let mixed = (0..2)
        .map(|j| mix_destination(&commons, &weights, j))
        .collect();
    (c, weights, mixed)
}

fn check_oracle_two_mode_mixing(label: &str, case: &TwoModeMixing) {
    let kind = Residual::OracleVsHand;
    let (c, weights, mixed) = oracle_worked_mixing(&case.pi);
    assert_slice_close(kind, &format!("{label} c"), c.as_slice(), &case.c);
    let expected_weights = DMatrix::from_fn(2, 2, |i, j| case.weights[i][j]);
    assert_matrix_close(kind, &format!("{label} μ_i|j"), &weights, &expected_weights);
    for (j, m) in mixed.iter().enumerate() {
        assert_mixed_close(
            kind,
            &format!("{label} mixed {j}"),
            m,
            &exact_mixed(case, j),
        );
    }
}

/// Closed-form CV log-likelihood for an axis-separable estimate and diagonal
/// `R`, from the DWNA matrices: per axis
/// `S_a = P_pp + 2 dt P_pv + dt² P_vv + σ_a² dt⁴/4 + r_a` and
/// `y_a = z_a − (x_p + dt x_v)`, so `ℓ = −½ Σ_a (ln 2π + ln S_a + y_a²/S_a)`.
fn closed_form_cv_log_likelihood(est: &Gaussian, sigma_a: f64, dt: f64, m: &Measurement) -> f64 {
    let axis_of = |k: usize| k / 2;
    for (r, c) in (0..6).flat_map(|r| (0..6).map(move |c| (r, c))) {
        assert!(
            axis_of(r) == axis_of(c) || est.cov[(r, c)] == 0.0,
            "closed form needs an axis-separable estimate"
        );
    }
    (0..3)
        .map(|a| {
            let (p, v) = (2 * a, 2 * a + 1);
            let s = est.cov[(p, p)]
                + 2.0 * dt * est.cov[(p, v)]
                + dt * dt * est.cov[(v, v)]
                + sigma_a * sigma_a * dt.powi(4) / 4.0
                + m.r[(a, a)];
            let y = m.z[a] - (est.mean[p] + dt * est.mean[v]);
            -0.5 * ((2.0 * std::f64::consts::PI).ln() + s.ln() + y * y / s)
        })
        .sum()
}

/// Expected per-axis matrix: `block` on each axis, zero across axes.
fn per_axis_expected(block: &[f64], b: usize) -> DMatrix<f64> {
    DMatrix::from_fn(3 * b, 3 * b, |r, c| {
        if r / b == c / b {
            block[(r % b) * b + c % b]
        } else {
            0.0
        }
    })
}

/// The 1-D estimate `N(mean, var)`.
fn scalar(mean: f64, var: f64) -> Gaussian {
    Gaussian::new(&[mean], DMatrix::from_element(1, 1, var))
}

// ---------------------------------------------------------------------------
// 1. Oracle independence and phase unit tests
// ---------------------------------------------------------------------------

#[test]
fn oracle_source_imports_only_nalgebra_and_std() {
    let src = include_str!("support/imm_oracle.rs");
    for crate_path in ["thresh_", "thresh-", "thresh::"] {
        assert!(
            !src.contains(crate_path),
            "the oracle must not name a production crate ({crate_path})"
        );
    }
    assert!(!src.contains("crate::") && !src.contains("super::") && !src.contains("extern crate"));
    for line in src
        .lines()
        .map(str::trim_start)
        .filter(|l| l.starts_with("use "))
    {
        assert!(
            line.starts_with("use nalgebra::") || line.starts_with("use std::"),
            "oracle import outside nalgebra/std: {line}"
        );
    }
}

#[test]
fn oracle_phase_cv_model_matches_closed_form() {
    // dt = 2, σ_a = 3: F per axis [[1, 2], [0, 1]]; Q per axis
    // 9 · [[16/4, 8/2], [8/2, 4]] = [[36, 36], [36, 36]].
    let kind = Residual::OracleVsHand;
    let f = per_axis_expected(&[1.0, 2.0, 0.0, 1.0], 2);
    let q = per_axis_expected(&[36.0, 36.0, 36.0, 36.0], 2);
    assert_matrix_close(kind, "CV F", &cv_transition(2.0), &f);
    assert_matrix_close(kind, "CV Q", &cv_process_noise(2.0, 3.0), &q);
    assert!(LinearMode::cv(2.0, 3.0).is_common());
}

#[test]
fn oracle_phase_ca_model_matches_closed_form() {
    // dt = 2, σ_j = 1: F per axis [[1, 2, 2], [0, 1, 2], [0, 0, 1]]; Q per axis
    // [[32/20, 16/8, 8/6], [16/8, 8/3, 4/2], [8/6, 4/2, 2]].
    let kind = Residual::OracleVsHand;
    let f = per_axis_expected(&[1.0, 2.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0], 3);
    #[rustfmt::skip]
    let q = per_axis_expected(&[
        1.6, 2.0, ratio(4, 3),
        2.0, ratio(8, 3), 2.0,
        ratio(4, 3), 2.0, 2.0,
    ], 3);
    assert_matrix_close(kind, "CA F", &ca_transition(2.0), &f);
    assert_matrix_close(kind, "CA Q", &ca_process_noise(2.0, 1.0), &q);
    assert!(!LinearMode::ca(2.0, 1.0).is_common());
}

#[test]
fn oracle_phase_ca_marginal_selects_common_components() {
    // Selector [0, 1, 3, 4, 6, 7]: the acceleration entries and the vx–ax
    // covariance 0.5 are dropped; the x–vx covariance 1 survives.
    let selector = ca_common_selector();
    for (row, col) in [(0, 0), (1, 1), (2, 3), (3, 4), (4, 6), (5, 7)] {
        assert_eq!(selector[(row, col)], 1.0);
    }
    assert_eq!(selector.sum(), 6.0);
    let marginal = LinearMode::ca(1.0, 1.0).marginal(&worked_ca_leaf());
    assert_gaussian_close(
        Residual::OracleVsHand,
        "CA marginal",
        &marginal,
        &worked_ca_common(),
    );
}

#[test]
fn oracle_phase_joseph_update_matches_scalar_kalman() {
    // Prior N(0, 4), z = 2, R = 4: S = 8, K = 1/2, x⁺ = 1, P⁺ = 2.
    let kind = Residual::OracleVsHand;
    let m = Measurement {
        z: DVector::from_element(1, 2.0),
        h: DMatrix::from_element(1, 1, 1.0),
        r: DMatrix::from_element(1, 1, 4.0),
    };
    let u = joseph_update(&scalar(0.0, 4.0), &m);
    assert_close(kind, "scalar x⁺", u.posterior.mean[0], 1.0);
    assert_close(kind, "scalar P⁺", u.posterior.cov[(0, 0)], 2.0);
    assert_close(kind, "scalar S", u.innovation_cov[(0, 0)], 8.0);
    let ll = -0.5 * ((2.0 * std::f64::consts::PI).ln() + 8.0_f64.ln() + 0.5);
    assert_close(kind, "scalar ℓ", u.log_likelihood, ll);
}

#[test]
fn oracle_phase_joseph_update_matches_correlated_closed_form() {
    // Prior x = [0, 0], P = [[4, 1], [1, 2]], H = [1, 0], R = 1, z = 5:
    // S = 5, K = [4/5, 1/5], x⁺ = [4, 1], P⁺ = P − K S Kᵀ = [[4/5, 1/5], [1/5, 9/5]].
    let kind = Residual::OracleVsHand;
    let prior = Gaussian::new(
        &[0.0, 0.0],
        DMatrix::from_row_slice(2, 2, &[4.0, 1.0, 1.0, 2.0]),
    );
    let m = Measurement {
        z: DVector::from_element(1, 5.0),
        h: DMatrix::from_row_slice(1, 2, &[1.0, 0.0]),
        r: DMatrix::from_element(1, 1, 1.0),
    };
    let u = joseph_update(&prior, &m);
    let expected = Gaussian::new(
        &[4.0, 1.0],
        DMatrix::from_row_slice(2, 2, &[0.8, 0.2, 0.2, 1.8]),
    );
    assert_gaussian_close(kind, "correlated posterior", &u.posterior, &expected);
}

#[test]
fn oracle_phase_log_likelihood_matches_diagonal_closed_form() {
    // y = [1, 2, 3], S = diag(2, 4, 8): ℓ = −½ (3 ln 2π + ln 64 + 1/2 + 1 + 9/8).
    let y = DVector::from_column_slice(&[1.0, 2.0, 3.0]);
    let s = DMatrix::from_diagonal(&DVector::from_column_slice(&[2.0, 4.0, 8.0]));
    let expected = -0.5 * (3.0 * (2.0 * std::f64::consts::PI).ln() + 64.0_f64.ln() + 2.625);
    let kind = Residual::OracleVsHand;
    assert_close(
        kind,
        "diagonal ℓ",
        gaussian_log_likelihood(&y, &s),
        expected,
    );
    assert_close(kind, "diagonal ln det", log_det_spd(&s), 64.0_f64.ln());
}

#[test]
fn oracle_phase_posterior_gives_zero_probability_mode_exact_zero() {
    // The exact posterior ignores a zero-probability mode's likelihood,
    // however large, with no clamp.
    let c = DVector::from_column_slice(&[1.0, 0.0]);
    let mu = mode_posterior(&c, &[-10.0, 1000.0]);
    assert_eq!(mu.as_slice(), &[1.0, 0.0]);
}

// ---------------------------------------------------------------------------
// 2. Hand-derived exact rationals (oracle)
// ---------------------------------------------------------------------------

#[test]
fn oracle_asymmetric_mixing_matches_exact_rationals() {
    let case = asymmetric_mixing();
    check_oracle_two_mode_mixing("asymmetric", &case);
    // The spec's explicit fractions.
    let kind = Residual::OracleVsHand;
    let (_, _, mixed) = oracle_worked_mixing(&case.pi);
    let x01 = rational_vector(&[8, 318, -4, 151, 3104, 0], 31);
    let x02 = rational_vector(&[32, 222, -16, 79, 1916, 0], 19);
    assert_vector_close(kind, "x0_1", &mixed[0].estimate.mean, &x01);
    assert_vector_close(kind, "x0_2", &mixed[1].estimate.mean, &x02);
    let delta = DVector::from_column_slice(&[2.0, 2.0, -1.0, -1.0, 1.0, 0.0]);
    let ddt = &delta * delta.transpose();
    assert_matrix_close(
        kind,
        "spread 1",
        &mixed[0].spread,
        &(&ddt * ratio(108, 961)),
    );
    assert_matrix_close(kind, "spread 2", &mixed[1].spread, &(&ddt * ratio(48, 361)));
    let (p01, p02) = (&mixed[0].estimate.cov, &mixed[1].estimate.cov);
    assert_close(kind, "P0_1[x,x]", p01[(0, 0)], ratio(4896, 961));
    assert_close(kind, "P0_1[x,vx]", p01[(0, 1)], ratio(556, 961));
    assert_close(kind, "P0_2[x,x]", p02[(0, 0)], ratio(3156, 361));
    assert_close(kind, "P0_2[x,vx]", p02[(0, 1)], ratio(496, 361));
}

#[test]
fn oracle_identity_mixing_matches_exact_rationals() {
    let case = identity_mixing();
    check_oracle_two_mode_mixing("identity", &case);
    // Each mixed estimate is the mode's own estimate, with zero spread.
    let (_, _, mixed) = oracle_worked_mixing(&case.pi);
    let kind = Residual::OracleVsHand;
    assert_gaussian_close(
        kind,
        "identity own 1",
        &mixed[0].estimate,
        &worked_cv_leaf(),
    );
    assert_gaussian_close(
        kind,
        "identity own 2",
        &mixed[1].estimate,
        &worked_ca_common(),
    );
    assert_eq!(mixed[0].spread.abs().max(), 0.0);
    assert_eq!(mixed[1].spread.abs().max(), 0.0);
}

#[test]
fn oracle_symmetric_mixing_matches_exact_rationals() {
    check_oracle_two_mode_mixing("symmetric", &symmetric_mixing());
}

#[test]
fn oracle_worked_cv_prediction_matches_exact_rationals() {
    let kind = Residual::OracleVsHand;
    let (_, _, mixed) = oracle_worked_mixing(&pi_asymmetric());
    let predicted = predict_common(&LinearMode::cv(1.0, SIGMA_A_MODE_1), &mixed[0].estimate);
    let expected_mean = rational_vector(&[326, 318, 147, 151, 3104, 0], 31);
    assert_vector_close(kind, "predicted mean", &predicted.mean, &expected_mean);
    let u = joseph_update(&predicted, &worked_measurement());
    let innovation = DVector::from_column_slice(&[ratio(15, 31), ratio(39, 31), ratio(23, 62)]);
    assert_vector_close(kind, "innovation", &u.innovation, &innovation);
    let det_s = log_det_spd(&u.innovation_cov).exp();
    assert_close(kind, "det S", det_s, ratio(80701246125, 59105344));
    assert_close(kind, "ℓ_CV", u.log_likelihood, LL_CV_WORKED);
}

#[test]
fn oracle_zero_destination_combined_mean_matches_exact_rationals() {
    let kind = Residual::OracleVsHand;
    let cycle = specified_cycle(
        &oracle_cv_ca_modes(1.0),
        &worked_cv_ca_leaves(),
        &mu_worked(),
        &pi_zero_destination(),
        &worked_measurement(),
    );
    assert_eq!(cycle.c.as_slice(), &[1.0, 0.0]);
    assert!(
        cycle.mixed[1].is_none(),
        "zero-probability mode is excluded"
    );
    assert_eq!(cycle.posterior_mu.as_slice(), &[1.0, 0.0]);
    let expected = zero_destination_exact_mean();
    assert_vector_close(
        kind,
        "zero-destination combined mean",
        &cycle.combined.mean,
        &expected,
    );
    let mode_1 = &cycle.updates[0].as_ref().expect("mode 1 active").posterior;
    assert_gaussian_close(kind, "combined = mode 1 posterior", &cycle.combined, mode_1);
}

// ---------------------------------------------------------------------------
// 3. Given log-likelihoods, given moments and elapsed time (oracle)
// ---------------------------------------------------------------------------

#[test]
fn oracle_worked_posterior_matches_given_log_likelihoods() {
    let c = DVector::from_column_slice(&[0.62, 0.38]);
    let mu = mode_posterior(&c, &[LL_CV_WORKED, LL_MODE_2_WORKED]);
    assert_probabilities_sum_to_one("worked μ⁺", &mu);
    assert_slice_close(
        Residual::OracleVsHand,
        "worked μ⁺",
        mu.as_slice(),
        &MU_POSTERIOR_WORKED,
    );
}

#[test]
fn oracle_posterior_is_exact_for_extreme_log_likelihoods() {
    // Float64 spacing near 1e16 is 2, so adding ln c_j directly to ℓ_j would
    // round the priors away. The exact posterior is ∝ [0.6, 0.4 e^-2].
    let c = DVector::from_column_slice(&[0.6, 0.4]);
    let mu = mode_posterior(&c, &[-1e16, -1e16 - 2.0]);
    let w2 = 0.4 * (-2.0_f64).exp();
    let expected = [0.6 / (0.6 + w2), w2 / (0.6 + w2)];
    assert_probabilities_sum_to_one("extreme-ℓ μ⁺", &mu);
    assert_slice_close(
        Residual::OracleVsHand,
        "extreme-ℓ μ⁺",
        mu.as_slice(),
        &expected,
    );
}

#[test]
fn oracle_log_space_underflow_gives_zero_and_one() {
    assert!(
        LL_UNDERFLOW.iter().all(|ll| ll.exp() == 0.0),
        "both linear likelihoods must underflow"
    );
    let c = DVector::from_column_slice(&[0.62, 0.38]);
    let mu = mode_posterior(&c, &LL_UNDERFLOW);
    assert_eq!(
        mu.as_slice(),
        &[0.0, 1.0],
        "no NaN, no uniform, no reversion to c"
    );
}

#[test]
fn oracle_worked_combination_matches_given_moments() {
    let a = scalar(10.812892420810806, 2.6933736334545353);
    let b = scalar(11.206007753504345, 3.6409686692927807);
    let combined = combine(&[&a, &b], &MU_POSTERIOR_WORKED);
    let kind = Residual::OracleVsHand;
    assert_close(kind, "combined x", combined.mean[0], 10.84142489054062);
    assert_close(
        kind,
        "combined var x",
        combined.cov[(0, 0)],
        2.7725529136406477,
    );
}

#[test]
fn oracle_elapsed_time_log_likelihoods_match_closed_form() {
    // One fixed mixed estimate (mode 2's identity-mixed common estimate),
    // predicted by each CV mode over 0.1 s, 1 s and 2.3 s.
    let fixed = worked_ca_common();
    let m = worked_measurement();
    for dt in ELAPSED_TIMES {
        for sigma in [SIGMA_A_MODE_1, SIGMA_A_MODE_2] {
            let predicted = predict_common(&LinearMode::cv(dt, sigma), &fixed);
            let ll = joseph_update(&predicted, &m).log_likelihood;
            let expected = closed_form_cv_log_likelihood(&fixed, sigma, dt, &m);
            assert_close(
                Residual::OracleVsHand,
                &format!("ℓ dt {dt} σ {sigma}"),
                ll,
                expected,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Mixing invariants (shared by the oracle and native checks)
// ---------------------------------------------------------------------------

/// A three-mode CV bank. Row 2 of `Π` sums to 1 + 4e-7, inside the 1e-6
/// validation tolerance, so the general form of the mean invariant is used.
struct ThreeModeCase {
    sigmas: [f64; 3],
    pi: DMatrix<f64>,
    mu: DVector<f64>,
    leaves: Vec<Gaussian>,
}

fn three_mode_case() -> ThreeModeCase {
    let mut p3 =
        DMatrix::from_diagonal(&DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    p3[(0, 2)] = 0.5;
    p3[(2, 0)] = 0.5;
    #[rustfmt::skip]
    let pi = DMatrix::from_row_slice(3, 3, &[
        0.8, 0.15, 0.05,
        0.1, 0.7, 0.2000004,
        0.25, 0.25, 0.5,
    ]);
    ThreeModeCase {
        sigmas: [1.0, 2.0, 3.0],
        pi,
        mu: DVector::from_column_slice(&[0.5, 0.3, 0.2]),
        leaves: vec![
            worked_cv_leaf(),
            worked_ca_common(),
            Gaussian::new(&[-1.0, 9.0, 2.0, 6.0, 99.0, 1.0], p3),
        ],
    }
}

/// Each column of `μ_i|j` sums to one within 1e-12.
fn assert_mixing_columns_sum_to_one(label: &str, weights: &DMatrix<f64>) {
    for (j, col) in weights.column_iter().enumerate() {
        let sum = col.sum();
        assert!(
            (sum - 1.0).abs() <= PROBABILITY_SUM_TOL,
            "{label}: column {j} sums to {sum:e}"
        );
    }
}

/// `Σ_j c_j x0_j = Σ_i (Σ_j π_ij) μ_i x_i`, componentwise within
/// `ATOL + RTOL · Σ_i (Σ_j π_ij) μ_i |x_i|`. The relative term scales with
/// the magnitude of the summed terms, not with the result, so cancellation
/// cannot shrink the bound (spec scenario "Mixing invariants").
fn assert_mean_invariant(
    label: &str,
    pi: &DMatrix<f64>,
    mu: &DVector<f64>,
    commons: &[Gaussian],
    mixed_means: &[DVector<f64>],
) {
    let c = predicted_mode_probabilities(pi, mu);
    let lhs = mixed_means
        .iter()
        .enumerate()
        .fold(DVector::zeros(6), |acc, (j, x)| acc + x * c[j]);
    let (rhs, magnitude) = commons.iter().enumerate().fold(
        (DVector::zeros(6), DVector::zeros(6)),
        |(sum, mag), (i, g)| {
            let w = pi.row(i).sum() * mu[i];
            (sum + &g.mean * w, mag + g.mean.abs() * w)
        },
    );
    for k in 0..6 {
        let diff = (lhs[k] - rhs[k]).abs();
        assert!(
            diff.is_finite() && diff <= ATOL + RTOL * magnitude[k],
            "{label} Σ c x0 component {k}: |Δ| = {diff:e}, scale {:e}",
            magnitude[k]
        );
    }
}

/// The spread `P0_j − Σ_i μ_i|j P_i` is positive semidefinite within tolerance.
fn assert_spread_psd(
    label: &str,
    mixed_cov: &DMatrix<f64>,
    commons: &[Gaussian],
    weights: &DMatrix<f64>,
    j: usize,
) {
    let own = commons
        .iter()
        .enumerate()
        .fold(DMatrix::zeros(6, 6), |acc, (i, g)| {
            acc + &g.cov * weights[(i, j)]
        });
    let spread = mixed_cov - own;
    let eig = SymmetricEigen::new(&spread + spread.transpose()).eigenvalues / 2.0;
    let scale = eig.abs().max();
    assert!(
        eig.min() >= -(ATOL + RTOL * scale),
        "{label}: spread of mode {j} has eigenvalue {:e}",
        eig.min()
    );
}

/// All three mixing invariants for one set of mixed estimates.
fn assert_mixing_invariants(
    label: &str,
    pi: &DMatrix<f64>,
    mu: &DVector<f64>,
    commons: &[Gaussian],
    mixed: &[Gaussian],
) {
    let c = predicted_mode_probabilities(pi, mu);
    assert_predicted_probabilities_above_bound(label, &c);
    let weights = mixing_weights(pi, mu, &c);
    assert_mixing_columns_sum_to_one(label, &weights);
    let means: Vec<DVector<f64>> = mixed.iter().map(|g| g.mean.clone()).collect();
    assert_mean_invariant(label, pi, mu, commons, &means);
    for (j, g) in mixed.iter().enumerate() {
        assert_spread_psd(label, &g.cov, commons, &weights, j);
    }
}

fn oracle_mixed(pi: &DMatrix<f64>, mu: &DVector<f64>, commons: &[Gaussian]) -> Vec<Gaussian> {
    let c = predicted_mode_probabilities(pi, mu);
    let weights = mixing_weights(pi, mu, &c);
    mix_common(commons, &weights, &c)
        .into_iter()
        .map(|m| m.expect("every c_j > 0").estimate)
        .collect()
}

#[test]
fn oracle_mixing_invariants_hold() {
    let commons = worked_cv_cv_leaves();
    for (label, pi) in [
        ("identity", pi_identity()),
        ("symmetric", pi_symmetric()),
        ("asymmetric", pi_asymmetric()),
    ] {
        let mixed = oracle_mixed(&pi, &mu_worked(), &commons);
        assert_mixing_invariants(label, &pi, &mu_worked(), &commons, &mixed);
    }
    let case = three_mode_case();
    let mixed = oracle_mixed(&case.pi, &case.mu, &case.leaves);
    assert_mixing_invariants("three-mode", &case.pi, &case.mu, &case.leaves, &mixed);
}

// ---------------------------------------------------------------------------
// 4. Native conformance
// ---------------------------------------------------------------------------

/// `interaction_step()` on a CV+CV bank: both leaves equal the oracle's and
/// the closed-form mixed moments.
fn check_native_cv_cv_interaction(label: &str, case: &TwoModeMixing) {
    let mut bank = native_cv_cv_bank(&case.pi, &mu_worked(), 0.0);
    bank.interaction_step();
    let (_, _, mixed) = oracle_worked_mixing(&case.pi);
    for (j, m) in mixed.iter().enumerate() {
        let leaf = native_leaf(&bank, j);
        let what = format!("{label} CV+CV leaf {j}");
        assert_gaussian_close(Residual::NativeVsOracle, &what, &leaf, &m.estimate);
        assert_gaussian_close(
            Residual::NativeVsHand,
            &what,
            &leaf,
            &exact_mixed(case, j).estimate,
        );
    }
}

/// `interaction_step()` on a CV+CA bank: the CV leaf equals `(x0_1, P0_1)`.
fn check_native_cv_ca_interaction(label: &str, case: &TwoModeMixing) {
    let mut bank = native_cv_ca_bank(&case.pi, &mu_worked(), 0.0);
    bank.interaction_step();
    let (_, _, mixed) = oracle_worked_mixing(&case.pi);
    let leaf = native_leaf(&bank, 0);
    let what = format!("{label} CV+CA CV leaf");
    assert_gaussian_close(Residual::NativeVsOracle, &what, &leaf, &mixed[0].estimate);
    assert_gaussian_close(
        Residual::NativeVsHand,
        &what,
        &leaf,
        &exact_mixed(case, 0).estimate,
    );
}

#[test]
fn native_interaction_cv_cv_identity_matches_mixed_moments() {
    check_native_cv_cv_interaction("identity", &identity_mixing());
}

#[test]
fn native_interaction_cv_cv_symmetric_matches_mixed_moments() {
    check_native_cv_cv_interaction("symmetric", &symmetric_mixing());
}

#[test]
fn native_interaction_cv_cv_asymmetric_matches_mixed_moments() {
    check_native_cv_cv_interaction("asymmetric", &asymmetric_mixing());
}

#[test]
fn native_interaction_cv_ca_identity_cv_leaf_matches_mixed_moments() {
    check_native_cv_ca_interaction("identity", &identity_mixing());
}

#[test]
fn native_interaction_cv_ca_symmetric_cv_leaf_matches_mixed_moments() {
    check_native_cv_ca_interaction("symmetric", &symmetric_mixing());
}

#[test]
fn native_interaction_cv_ca_asymmetric_cv_leaf_matches_mixed_moments() {
    check_native_cv_ca_interaction("asymmetric", &asymmetric_mixing());
}

/// With `Π = I`, `ln(μ⁺₁/μ⁺₂) − ln(μ₁/μ₂) = ℓ₁ − ℓ₂`: the native posterior
/// ratio checks each mode's elapsed-time log-likelihood difference against
/// the closed form.
fn assert_identity_posterior_ratio(label: &str, first: &CycleRecord, dt: f64) {
    let z = measurement_sequence(dt).remove(0);
    let ll_1 = closed_form_cv_log_likelihood(&worked_cv_leaf(), SIGMA_A_MODE_1, dt, &z);
    let ll_2 = closed_form_cv_log_likelihood(&worked_ca_common(), SIGMA_A_MODE_2, dt, &z);
    let native = (first.native_mu[0] / first.native_mu[1]).ln()
        - (first.mu_prior[0] / first.mu_prior[1]).ln();
    assert_close(
        Residual::NativeVsHand,
        &format!("{label} ℓ₁ − ℓ₂"),
        native,
        ll_1 - ll_2,
    );
}

fn run_identity(label: &str, dt: f64) {
    let records = run_cv_cv_end_to_end(label, &pi_identity(), dt, &measurement_sequence(dt));
    assert_eq!(records.len(), END_TO_END_CYCLES);
    assert_identity_posterior_ratio(label, &records[0], dt);
}

#[test]
fn native_cv_cv_identity_run_dt_1_matches_oracle() {
    run_identity("identity dt 1", 1.0);
}

#[test]
fn native_cv_cv_identity_run_dt_0p1_matches_oracle() {
    run_identity("identity dt 0.1", 0.1);
}

#[test]
fn native_cv_cv_identity_run_dt_2p3_matches_oracle() {
    run_identity("identity dt 2.3", 2.3);
}

#[test]
fn native_cv_cv_symmetric_run_dt_1_matches_oracle() {
    let records = run_cv_cv_end_to_end(
        "symmetric dt 1",
        &pi_symmetric(),
        1.0,
        &measurement_sequence(1.0),
    );
    assert_eq!(records.len(), END_TO_END_CYCLES);
}

#[test]
fn native_cv_cv_asymmetric_run_dt_1_matches_oracle() {
    let records = run_cv_cv_end_to_end(
        "asymmetric dt 1",
        &pi_asymmetric(),
        1.0,
        &measurement_sequence(1.0),
    );
    assert_eq!(records.len(), END_TO_END_CYCLES);
}

#[test]
fn native_cv_cv_underflow_run_matches_oracle() {
    let records = run_cv_cv_end_to_end("underflow", &pi_asymmetric(), 1.0, &underflow_sequence());
    assert_eq!(records.len(), 2);
    let first = &records[0];
    assert!(
        first
            .oracle
            .log_likelihoods()
            .iter()
            .all(|ll| ll.exp() == 0.0),
        "both linear likelihoods must underflow in the first cycle"
    );
    assert_slice_close(
        Residual::NativeVsHand,
        "underflow μ⁺",
        first.native_mu.as_slice(),
        &[0.0, 1.0],
    );
}

#[test]
fn native_cv_ca_zero_destination_floor_zero_gives_exact_posterior() {
    // Declared zero-destination case: c = [1, 0]. Mode 2 is excluded: it
    // keeps its own estimate and gets posterior zero whatever its
    // log-likelihood ("Zero-probability posterior"); the case with a larger
    // excluded log-likelihood is native_far_measurement_zero_destination_*.
    let (pi, m) = (pi_zero_destination(), worked_measurement());
    let mut bank = native_cv_ca_bank(&pi, &mu_worked(), 0.0);
    let result = native_step(&mut bank, 1.0, &m);
    let oracle = specified_cycle(
        &oracle_cv_ca_modes(1.0),
        &worked_cv_ca_leaves(),
        &mu_worked(),
        &pi,
        &m,
    );
    assert_probabilities_sum_to_one("zero-destination μ⁺", &result.mode_probabilities);
    let mu = result.mode_probabilities.as_slice();
    assert_slice_close(
        Residual::NativeVsHand,
        "zero-destination μ⁺",
        mu,
        &[1.0, 0.0],
    );
    assert_vector_close(
        Residual::NativeVsOracle,
        "zero-destination μ⁺",
        &result.mode_probabilities,
        &oracle.posterior_mu,
    );
    let combined = Gaussian {
        mean: result.state,
        cov: result.covariance,
    };
    assert_gaussian_close(
        Residual::NativeVsOracle,
        "zero-destination combined",
        &combined,
        &oracle.combined,
    );
    let cv_post = &oracle.updates[0].as_ref().expect("mode 1 active").posterior;
    assert_gaussian_close(
        Residual::NativeVsOracle,
        "zero-destination CV leaf",
        &native_leaf(&bank, 0),
        cv_post,
    );
    assert_vector_close(
        Residual::NativeVsHand,
        "zero-destination combined mean",
        &combined.mean,
        &zero_destination_exact_mean(),
    );
}

/// Overwrite the public mode probabilities, call `combine()`, and compare
/// with the oracle's moment match of the leaves' common estimates.
fn check_supplied_combination(
    label: &str,
    bank: &mut ImmFilter,
    modes: &[LinearMode],
    supplied: &[f64],
) {
    bank.mode_probabilities = DVector::from_column_slice(supplied);
    let (x, p) = bank.combine();
    let leaves: Vec<Gaussian> = (0..modes.len()).map(|j| native_leaf(bank, j)).collect();
    let commons = common_marginals(modes, &leaves);
    let refs: Vec<&Gaussian> = commons.iter().collect();
    let expected = combine(&refs, supplied);
    let actual = Gaussian { mean: x, cov: p };
    assert_gaussian_close(Residual::NativeVsOracle, label, &actual, &expected);
}

#[test]
fn native_combine_with_supplied_probabilities_matches_moment_match() {
    // CV+CA worked leaves: the CA leaf contributes its common marginal.
    let mut bank = native_cv_ca_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    check_supplied_combination(
        "CV+CA supplied",
        &mut bank,
        &oracle_cv_ca_modes(1.0),
        &[0.25, 0.75],
    );
    // CV+CV posterior leaves after one specified step.
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    native_step(&mut bank, 1.0, &worked_measurement());
    let modes = oracle_cv_cv_modes(1.0);
    check_supplied_combination("CV+CV supplied", &mut bank, &modes, &[0.7, 0.3]);
    check_supplied_combination("CV+CV one-hot", &mut bank, &modes, &[0.0, 1.0]);
}

#[test]
fn native_combine_reproduces_worked_combination() {
    let mut a = worked_cv_leaf();
    a.mean[0] = 10.812892420810806;
    a.cov[(0, 0)] = 2.6933736334545353;
    let mut b = worked_ca_common();
    b.mean[0] = 11.206007753504345;
    b.cov[(0, 0)] = 3.6409686692927807;
    let mut bank = native_cv_bank(
        &[SIGMA_A_MODE_1, SIGMA_A_MODE_2],
        &pi_asymmetric(),
        &mu_worked(),
        &[a, b],
        0.0,
    );
    bank.mode_probabilities = DVector::from_column_slice(&MU_POSTERIOR_WORKED);
    let (x, p) = bank.combine();
    assert_close(
        Residual::NativeVsHand,
        "worked combined x",
        x[0],
        10.84142489054062,
    );
    assert_close(
        Residual::NativeVsHand,
        "worked combined var x",
        p[(0, 0)],
        2.7725529136406477,
    );
}

#[test]
fn native_mixing_and_posterior_invariants_hold() {
    let case = three_mode_case();
    let mut bank = native_cv_bank(&case.sigmas, &case.pi, &case.mu, &case.leaves, 0.0);
    bank.interaction_step();
    let mixed: Vec<Gaussian> = (0..3).map(|j| native_leaf(&bank, j)).collect();
    let expected = oracle_mixed(&case.pi, &case.mu, &case.leaves);
    for (j, (n, o)) in mixed.iter().zip(&expected).enumerate() {
        assert_gaussian_close(
            Residual::NativeVsOracle,
            &format!("three-mode leaf {j}"),
            n,
            o,
        );
    }
    assert_mixing_invariants(
        "three-mode native",
        &case.pi,
        &case.mu,
        &case.leaves,
        &mixed,
    );
    // Posterior: a fresh bank through one step.
    let mut bank = native_cv_bank(&case.sigmas, &case.pi, &case.mu, &case.leaves, 0.0);
    let m = worked_measurement();
    let result = native_step(&mut bank, 1.0, &m);
    let modes: Vec<LinearMode> = case
        .sigmas
        .iter()
        .map(|&s| LinearMode::cv(1.0, s))
        .collect();
    let oracle = specified_cycle(&modes, &case.leaves, &case.mu, &case.pi, &m);
    assert_probabilities_sum_to_one("three-mode native μ⁺", &result.mode_probabilities);
    assert_vector_close(
        Residual::NativeVsOracle,
        "three-mode μ⁺",
        &result.mode_probabilities,
        &oracle.posterior_mu,
    );
}

// ---------------------------------------------------------------------------
// 5. Configuration validation (V)
// ---------------------------------------------------------------------------

/// `ImmConfig::cv_ca(1, 1)` with the given transition matrix (row-major) and
/// initial mode probabilities.
fn cv_ca_config_with(pi: [f64; 4], mu: [f64; 2]) -> ImmConfig {
    let mut config = ImmConfig::cv_ca(1.0, 1.0);
    config.transition_matrix = DMatrix::from_row_slice(2, 2, &pi);
    config.initial_mode_probabilities = DVector::from_column_slice(&mu);
    config
}

fn assert_rejected(config: &ImmConfig, needle: &str) {
    match config.validate() {
        Ok(()) => panic!("configuration should be rejected ({needle})"),
        Err(e) => assert!(e.contains(needle), "error {e:?} should mention {needle:?}"),
    }
}

#[test]
fn validate_rejects_nan_transition_entry() {
    assert_rejected(
        &cv_ca_config_with([0.9, f64::NAN, 0.2, 0.8], [0.6, 0.4]),
        "transition matrix entry (0, 1)",
    );
}

#[test]
fn validate_rejects_positive_infinite_transition_entry() {
    assert_rejected(
        &cv_ca_config_with([0.9, 0.1, f64::INFINITY, 0.8], [0.6, 0.4]),
        "transition matrix entry (1, 0)",
    );
}

#[test]
fn validate_rejects_negative_infinite_transition_entry() {
    assert_rejected(
        &cv_ca_config_with([0.9, 0.1, 0.2, f64::NEG_INFINITY], [0.6, 0.4]),
        "transition matrix entry (1, 1)",
    );
}

#[test]
fn validate_rejects_negative_transition_entry_in_row_summing_to_one() {
    assert_rejected(
        &cv_ca_config_with([1.2, -0.2, 0.05, 0.95], [0.6, 0.4]),
        "transition matrix entry (0, 1)",
    );
}

#[test]
fn validate_rejects_nan_initial_probability() {
    assert_rejected(
        &cv_ca_config_with([0.95, 0.05, 0.05, 0.95], [f64::NAN, 0.4]),
        "initial mode probability 0",
    );
}

#[test]
fn validate_rejects_infinite_initial_probability() {
    assert_rejected(
        &cv_ca_config_with([0.95, 0.05, 0.05, 0.95], [0.6, f64::INFINITY]),
        "initial mode probability 1",
    );
}

#[test]
fn validate_rejects_negative_initial_probability_summing_to_one() {
    assert_rejected(
        &cv_ca_config_with([0.95, 0.05, 0.05, 0.95], [1.5, -0.5]),
        "initial mode probability 1",
    );
}

#[test]
fn validate_accepts_library_presets() {
    let presets = [
        ImmConfig::cv_ca(1.0, 1.0),
        ImmConfig::cv_ca(5.0, 1.0),
        ImmConfig::cv_ctrv(1.0, 5.0, 0.5),
        ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
    ];
    for (k, preset) in presets.iter().enumerate() {
        assert_eq!(preset.validate(), Ok(()), "preset {k}");
    }
}

#[test]
#[should_panic(expected = "transition matrix entry (0, 1)")]
fn imm_filter_new_panics_on_nan_transition_entry() {
    let config = cv_ca_config_with([0.9, f64::NAN, 0.2, 0.8], [0.6, 0.4]);
    let _ = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
}

#[test]
#[should_panic(expected = "initial mode probability 1")]
fn imm_filter_new_panics_on_negative_initial_probability() {
    let config = cv_ca_config_with([0.95, 0.05, 0.05, 0.95], [1.5, -0.5]);
    let _ = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
}

#[test]
#[should_panic(expected = "transition matrix entry (0, 1)")]
fn imm_filter_with_leaf_kind_panics_on_negative_transition_entry() {
    let config = cv_ca_config_with([1.2, -0.2, 0.05, 0.95], [0.6, 0.4]);
    let _ = ImmFilter::with_leaf_kind(
        config,
        ImmLeafKind::Ckf,
        &DVector::zeros(6),
        &DMatrix::identity(6, 6),
    );
}

// ---------------------------------------------------------------------------
// 6. Preset turn modes and preset parameters (native property tests)
// ---------------------------------------------------------------------------

/// Altitude h of the shifted runs (m).
const PRESET_ALTITUDE: f64 = 10_000.0;

/// The library presets that include turn modes, at the parameters the eval
/// harness and the maneuvering criterion use.
fn turn_presets() -> [(&'static str, ImmConfig); 2] {
    [
        ("cv_ctrv", ImmConfig::cv_ctrv(1.0, 5.0, 0.5)),
        (
            "cv_ca_ctrv_ct",
            ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
        ),
    ]
}

/// Common-state birth estimate at altitude `z0`: 100 m/s on a heading that is
/// not axis-aligned, vertical variances 100 m² and 25 (m/s)².
fn preset_initial(z0: f64) -> (DVector<f64>, DMatrix<f64>) {
    let x = DVector::from_column_slice(&[0.0, 80.0, 0.0, 60.0, z0, 0.0]);
    let p = DMatrix::from_diagonal(&DVector::from_column_slice(&[
        100.0, 25.0, 100.0, 25.0, 100.0, 25.0,
    ]));
    (x, p)
}

#[test]
fn native_preset_turn_modes_report_own_altitude() {
    for (name, config) in turn_presets() {
        let (x0, p0) = preset_initial(PRESET_ALTITUDE);
        let bank = ImmFilter::new(config, &x0, &p0);
        for (j, f) in bank.filters.iter().enumerate() {
            let (xc, pc) = f.mapping.to_common(f.leaf.x(), f.leaf.p());
            let label = format!("{name} mode {j}");
            assert_slice_close(
                Residual::NativeVsHand,
                &format!("{label} [z, vz]"),
                &[xc[4], xc[5]],
                &[PRESET_ALTITUDE, 0.0],
            );
            assert_slice_close(
                Residual::NativeVsHand,
                &format!("{label} [var z, var vz]"),
                &[pc[(4, 4)], pc[(5, 5)]],
                &[100.0, 25.0],
            );
        }
    }
}

/// Truth position at time `t` (s): 100 m/s straight for 10 s, then a
/// 0.1 rad/s counter-clockwise turn, climbing at 3 m/s from altitude `z0`.
fn translation_truth(t: f64, z0: f64) -> [f64; 3] {
    let (v, theta0, omega, t_turn) = (100.0, 0.6_f64.atan2(0.8), 0.1, 10.0);
    let straight = t.min(t_turn);
    let (mut x, mut y) = (v * straight * theta0.cos(), v * straight * theta0.sin());
    if t > t_turn {
        let theta = theta0 + omega * (t - t_turn);
        x += v / omega * (theta.sin() - theta0.sin());
        y += v / omega * (theta0.cos() - theta.cos());
    }
    [x, y, z0 + 3.0 * t]
}

/// Deterministic, noise-like measurement offsets (m) for scan `k`.
fn translation_offset(k: usize) -> [f64; 3] {
    let t = k as f64;
    [
        7.0 * (1.3 * t).sin(),
        -6.0 * (0.7 * t + 0.4).cos(),
        5.0 * (2.1 * t).sin(),
    ]
}

/// Number of 1 s scans in each translation run.
const TRANSLATION_SCANS: usize = 25;

/// Run `config` from the birth estimate at `z0` over the translation
/// trajectory, with position measurements and R = 100 I, returning every
/// step's mode probabilities, combined state and combined covariance.
fn run_translation(config: ImmConfig, z0: f64) -> Vec<(DVector<f64>, DVector<f64>, DMatrix<f64>)> {
    let (x0, p0) = preset_initial(z0);
    let mut bank = ImmFilter::new(config, &x0, &p0);
    let (h, r) = (position_observation(), DMatrix::identity(3, 3) * 100.0);
    (1..=TRANSLATION_SCANS)
        .map(|k| {
            let truth = translation_truth(k as f64, z0);
            let offset = translation_offset(k);
            let z = DVector::from_fn(3, |i, _| truth[i] + offset[i]);
            let res = bank.step(1.0, &z, &h, &r);
            (res.mode_probabilities, res.state, res.covariance)
        })
        .collect()
}

/// Shifting the initial estimate, truth and measurements by `h` in z leaves
/// the mode probabilities and the horizontal estimate unchanged and shifts
/// the combined z by `h` (`imm-estimation`, "Vertical-translation invariance").
fn check_vertical_translation_invariance(name: &str, make: impl Fn() -> ImmConfig) {
    let ground = run_translation(make(), 0.0);
    let shifted = run_translation(make(), PRESET_ALTITUDE);
    let z_tol = ATOL + RTOL * PRESET_ALTITUDE;
    for (k, (g, s)) in ground.iter().zip(&shifted).enumerate() {
        let label = format!("{name} scan {}", k + 1);
        assert_vector_close(Residual::NativeVsNative, &format!("{label} μ"), &s.0, &g.0);
        assert_slice_close(
            Residual::NativeVsNative,
            &format!("{label} horizontal mean"),
            &s.1.as_slice()[..4],
            &g.1.as_slice()[..4],
        );
        assert_matrix_close(
            Residual::NativeVsNative,
            &format!("{label} horizontal covariance"),
            &s.2.view((0, 0), (4, 4)).clone_owned(),
            &g.2.view((0, 0), (4, 4)).clone_owned(),
        );
        let dz = (s.1[4] - PRESET_ALTITUDE) - g.1[4];
        assert!(
            dz.abs() <= z_tol,
            "{label}: combined z − h differs from the ground run by {dz:e} (tolerance {z_tol:e})"
        );
    }
}

#[test]
fn native_vertical_translation_invariance_cv_ctrv() {
    check_vertical_translation_invariance("cv_ctrv", || ImmConfig::cv_ctrv(1.0, 5.0, 0.5));
}

#[test]
fn native_vertical_translation_invariance_cv_ca_ctrv_ct() {
    check_vertical_translation_invariance("cv_ca_ctrv_ct", || {
        ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1)
    });
}

/// Common state a mapping reports for the probe state
/// `[1, 2, 0, 3, 0, 4, 5, 0, 0]` truncated to its model dimension. The probe
/// tells the mode layouts apart: CTRV reads `[x, y, θ, v]`, CT reads
/// `[x, vx, y, vy]`.
fn probe_common(mapping: &dyn StateMapping) -> Vec<f64> {
    let probe = [1.0, 2.0, 0.0, 3.0, 0.0, 4.0, 5.0, 0.0, 0.0];
    let n = mapping.model_dim();
    let x = DVector::from_column_slice(&probe[..n]);
    let p = DMatrix::identity(n, n);
    mapping.to_common(&x, &p).0.as_slice().to_vec()
}

#[test]
fn native_presets_keep_parameters_and_mode_order() {
    let two_mode_pi = DMatrix::from_row_slice(2, 2, &[0.95, 0.05, 0.05, 0.95]);
    for config in [
        ImmConfig::cv_ca(1.0, 1.0),
        ImmConfig::cv_ctrv(1.0, 5.0, 0.5),
    ] {
        assert_eq!(config.transition_matrix, two_mode_pi);
        assert_eq!(config.initial_mode_probabilities.as_slice(), &[0.5, 0.5]);
    }
    let config = ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1);
    let cross = (1.0 - 0.90) / 3.0;
    let four_mode_pi = DMatrix::from_fn(4, 4, |i, j| if i == j { 0.90 } else { cross });
    assert_eq!(config.transition_matrix, four_mode_pi);
    assert_eq!(config.initial_mode_probabilities.as_slice(), &[0.25; 4]);
    // Mode order CV, CA, vertical CTRV, vertical CT: state dimensions and
    // the layout each mapping reads from the probe.
    let dims: Vec<usize> = config.models.iter().map(|m| m.state_dim()).collect();
    assert_eq!(dims, [6, 9, 7, 7]);
    let commons: Vec<Vec<f64>> = config
        .mappings
        .iter()
        .map(|m| probe_common(m.as_ref()))
        .collect();
    assert_eq!(commons[0], [1.0, 2.0, 0.0, 3.0, 0.0, 4.0]); // CV: identity
    assert_eq!(commons[1], [1.0, 2.0, 3.0, 0.0, 5.0, 0.0]); // CA: [x, vx, y, vy, z, vz] of 9-D
    assert_eq!(commons[2], [1.0, 3.0, 2.0, 0.0, 4.0, 5.0]); // CTRV: v = 3 at θ = 0
    assert_eq!(commons[3], [1.0, 2.0, 0.0, 3.0, 4.0, 5.0]); // CT: [x, vx, y, vy] then z, vz
    let ctrv_preset = ImmConfig::cv_ctrv(1.0, 5.0, 0.5);
    let dims: Vec<usize> = ctrv_preset.models.iter().map(|m| m.state_dim()).collect();
    assert_eq!(dims, [6, 7]);
    assert_eq!(probe_common(ctrv_preset.mappings[1].as_ref()), commons[2]);
}

// ---------------------------------------------------------------------------
// 7. Carried components outside the common state (F1)
// ---------------------------------------------------------------------------

/// Posterior of two independent single-model filters on the worked CV and
/// CA estimates (Π = I): the CA mode predicted from its own 9-D estimate.
const MU_IDENTITY_OWN_STATE: [f64; 2] = [0.866616032108139, 0.13338396789186124];

#[test]
fn oracle_phase_conditional_regression_matches_hand_case() {
    // 2 + 1 dimensions: common components 0 and 1, other component 2.
    // A_cc = diag(4, 1) and A_ec = [2, 1/2], so K = [1/2, 1/2].
    let mut cov = DMatrix::from_diagonal(&DVector::from_column_slice(&[4.0, 1.0, 3.0]));
    for (i, j, v) in [(0, 2, 2.0), (1, 2, 0.5)] {
        cov[(i, j)] = v;
        cov[(j, i)] = v;
    }
    let prior = Gaussian::new(&[1.0, 2.0, 3.0], cov);
    let p0 = DMatrix::from_diagonal(&DVector::from_column_slice(&[2.0, 0.5]));
    let common = Gaussian::new(&[3.0, 1.0], p0);
    let got = condition_on_common(&prior, &[0, 1], &[2], &common);
    // e0 = 3 + (3 − 1)/2 + (1 − 2)/2 = 7/2; cross = K P0 = [1, 1/4];
    // var = 3 + K (P0 − A_cc) Kᵀ = 3 − 1/2 − 1/8 = 19/8.
    let mut expected =
        DMatrix::from_diagonal(&DVector::from_column_slice(&[2.0, 0.5, ratio(19, 8)]));
    for (i, j, v) in [(0, 2, 1.0), (1, 2, 0.25)] {
        expected[(i, j)] = v;
        expected[(j, i)] = v;
    }
    let expected = Gaussian::new(&[3.0, 1.0, 3.5], expected);
    assert_gaussian_close(Residual::OracleVsHand, "2+1 regression", &got, &expected);
}

#[test]
fn oracle_phase_conditional_regression_drops_gain_for_singular_common_block() {
    // A_cc = diag(4, 0) is not positive definite, so K = 0: the other
    // component keeps its prior marginal, with zero cross-covariance.
    let mut cov = DMatrix::from_diagonal(&DVector::from_column_slice(&[4.0, 0.0, 3.0]));
    cov[(0, 2)] = 2.0;
    cov[(2, 0)] = 2.0;
    let prior = Gaussian::new(&[1.0, 2.0, 3.0], cov);
    let common = Gaussian::new(&[3.0, 1.0], DMatrix::identity(2, 2));
    let got = condition_on_common(&prior, &[0, 1], &[2], &common);
    let mut expected = DMatrix::identity(3, 3);
    expected[(2, 2)] = 3.0;
    let expected = Gaussian::new(&[3.0, 1.0, 3.0], expected);
    assert_gaussian_close(Residual::OracleVsHand, "singular A_cc", &got, &expected);
}

/// The worked measurement expressed in the CA state: `H·S` with the CA
/// common selector `S`.
fn worked_measurement_in_ca_state() -> Measurement {
    let w = worked_measurement();
    Measurement {
        h: &w.h * ca_common_selector(),
        ..w
    }
}

/// One native worked CV+CA step under `pi`, checked against the specified
/// oracle cycle: posterior, every leaf in its own state, and the combined
/// estimate.
fn check_native_worked_cv_ca_cycle(
    label: &str,
    pi: &DMatrix<f64>,
) -> (ImmFilter, ImmStepResult, SpecifiedCycle) {
    let m = worked_measurement();
    let oracle = specified_cycle(
        &oracle_cv_ca_modes(1.0),
        &worked_cv_ca_leaves(),
        &mu_worked(),
        pi,
        &m,
    );
    assert_predicted_probabilities_above_bound(label, &oracle.c);
    let mut bank = native_cv_ca_bank(pi, &mu_worked(), 0.0);
    let result = native_step(&mut bank, 1.0, &m);
    assert_probabilities_sum_to_one(&format!("{label} μ⁺"), &result.mode_probabilities);
    let kind = Residual::NativeVsOracle;
    assert_vector_close(
        kind,
        &format!("{label} μ⁺"),
        &result.mode_probabilities,
        &oracle.posterior_mu,
    );
    for (j, expected) in oracle.posterior_leaves().iter().enumerate() {
        let leaf = native_leaf(&bank, j);
        assert_gaussian_close(kind, &format!("{label} leaf {j}"), &leaf, expected);
    }
    let combined = Gaussian {
        mean: result.state.clone(),
        cov: result.covariance.clone(),
    };
    assert_gaussian_close(
        kind,
        &format!("{label} combined"),
        &combined,
        &oracle.combined,
    );
    (bank, result, oracle)
}

#[test]
fn native_worked_cv_ca_cycle_asymmetric_matches_oracle() {
    check_native_worked_cv_ca_cycle("asymmetric", &pi_asymmetric());
}

#[test]
fn native_worked_cv_ca_cycle_symmetric_matches_oracle() {
    check_native_worked_cv_ca_cycle("symmetric", &pi_symmetric());
}

#[test]
fn native_worked_cv_ca_cycle_identity_equals_independent_filters() {
    let (bank, result, _) = check_native_worked_cv_ca_cycle("identity", &pi_identity());
    assert_slice_close(
        Residual::NativeVsHand,
        "identity μ⁺",
        result.mode_probabilities.as_slice(),
        &MU_IDENTITY_OWN_STATE,
    );
    // The CA leaf is the Kalman posterior of its full state, predicted from
    // its own 9-D estimate.
    let ca = LinearMode::ca(1.0, SIGMA_J);
    let predicted = ca.predict(&worked_ca_leaf());
    let full = joseph_update(&predicted, &worked_measurement_in_ca_state()).posterior;
    assert_gaussian_close(
        Residual::NativeVsOracle,
        "identity CA leaf",
        &native_leaf(&bank, 1),
        &full,
    );
}

#[test]
fn native_ca_leaf_update_equals_full_state_kalman_update() {
    let (bank, _, oracle) = check_native_worked_cv_ca_cycle("update", &pi_asymmetric());
    let predicted = oracle.predicted_native[1].as_ref().expect("CA mode active");
    let full = joseph_update(predicted, &worked_measurement_in_ca_state()).posterior;
    let leaf = native_leaf(&bank, 1);
    assert_gaussian_close(
        Residual::NativeVsOracle,
        "CA leaf vs full-state update",
        &leaf,
        &full,
    );
    // The update informs the acceleration through its correlations.
    let moved = CA_ACCEL_INDICES
        .iter()
        .any(|&k| (leaf.mean[k] - predicted.mean[k]).abs() > 1e-3);
    assert!(moved, "acceleration should move in the update");
}

#[test]
fn native_interaction_cv_ca_identity_ca_leaf_keeps_own_estimate() {
    let mut bank = native_cv_ca_bank(&pi_identity(), &mu_worked(), 0.0);
    bank.interaction_step();
    let kind = Residual::NativeVsHand;
    assert_gaussian_close(kind, "CV leaf", &native_leaf(&bank, 0), &worked_cv_leaf());
    assert_gaussian_close(kind, "CA leaf", &native_leaf(&bank, 1), &worked_ca_leaf());
}

#[test]
fn native_interaction_cv_ca_asymmetric_ca_leaf_follows_conditional_rule() {
    let mut bank = native_cv_ca_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    bank.interaction_step();
    let leaf = native_leaf(&bank, 1);
    let ca = LinearMode::ca(1.0, SIGMA_J);
    let exact = exact_mixed(&asymmetric_mixing(), 1).estimate;
    assert_gaussian_close(
        Residual::NativeVsHand,
        "CA common block",
        &ca.marginal(&leaf),
        &exact,
    );
    let expected = carry_extras(&ca, &worked_ca_leaf(), &exact);
    assert_gaussian_close(Residual::NativeVsOracle, "CA leaf", &leaf, &expected);
}

/// Overwrite component `k` of leaf `j` with `mean` and `var`, uncorrelated
/// with every other component.
fn overwrite_uncorrelated(bank: &mut ImmFilter, j: usize, k: usize, mean: f64, var: f64) {
    let leaf = &mut bank.filters[j].leaf;
    let mut x = leaf.x().clone();
    let mut p = leaf.p().clone();
    x[k] = mean;
    p.row_mut(k).fill(0.0);
    p.column_mut(k).fill(0.0);
    p[(k, k)] = var;
    leaf.set_x(x);
    leaf.set_p(p);
}

/// Assert component `k` of leaf `j` has mean `mean` and variance `var`.
fn assert_component(label: &str, bank: &ImmFilter, j: usize, k: usize, mean: f64, var: f64) {
    let leaf = native_leaf(bank, j);
    assert_slice_close(
        Residual::NativeVsHand,
        label,
        &[leaf.mean[k], leaf.cov[(k, k)]],
        &[mean, var],
    );
}

#[test]
fn native_ctrv_uncorrelated_turn_rate_kept_by_interaction_and_update() {
    // cv_ctrv's vertical CTRV leaf [x, y, θ, v, ω, z, vz] at 100 m/s with
    // small speed and heading variances, so its speed is identifiable, and
    // ω = 0.1 with variance 0.01, uncorrelated with every other component.
    let x0 = DVector::from_column_slice(&[0.0, 80.0, 0.0, 60.0, 1000.0, 0.0]);
    let p0 = DMatrix::identity(6, 6) * 25.0;
    let mut bank = ImmFilter::new(ImmConfig::cv_ctrv(1.0, 5.0, 0.5), &x0, &p0);
    let theta = 0.6_f64.atan2(0.8);
    let x = DVector::from_column_slice(&[0.0, 0.0, theta, 100.0, 0.1, 1000.0, 0.0]);
    let p = DMatrix::from_diagonal(&DVector::from_column_slice(&[
        25.0, 25.0, 1e-3, 1.0, 0.01, 25.0, 4.0,
    ]));
    bank.filters[1].leaf.set_x(x);
    bank.filters[1].leaf.set_p(p);
    bank.interaction_step();
    assert_component("ω after interaction", &bank, 1, 4, 0.1, 0.01);
    let m = position_measurement(&[3.0, -2.0, 1002.0]);
    bank.update_with_measurement(&m.z, &m.h, &m.r);
    assert_component("ω after update", &bank, 1, 4, 0.1, 0.01);
}

/// Caller-assembled CA + Reentry7 bank (Π = I) from a common estimate.
fn ca_reentry_bank(x0: &DVector<f64>, p0: &DMatrix<f64>) -> ImmFilter {
    let config = ImmConfig {
        models: vec![
            Box::new(ConstantAcceleration::new(1.0)),
            Box::new(BallisticReentry::new(GravityModel::EARTH_WGS84, 1.0)),
        ],
        mappings: vec![
            Box::new(CaMapping),
            Box::new(Reentry7Mapping::new(1000.0, 1.0e6)),
        ],
        transition_matrix: DMatrix::identity(2, 2),
        initial_mode_probabilities: DVector::from_column_slice(&[0.5, 0.5]),
    };
    ImmFilter::new(config, x0, p0)
}

#[test]
fn native_construction_is_the_only_reset() {
    let x0 = DVector::from_column_slice(&[0.0, 80.0, 0.0, 60.0, 1000.0, 2.0]);
    let p0 = DMatrix::identity(6, 6) * 25.0;
    let mut four = ImmFilter::new(ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1), &x0, &p0);
    let mut reentry = ca_reentry_bank(&x0, &p0);
    // 1. Birth values from the mappings' fixed initial values.
    for &k in &CA_ACCEL_INDICES {
        assert_component("birth CA acceleration", &four, 1, k, 0.0, 100.0);
        assert_component(
            "birth CA acceleration (reentry bank)",
            &reentry,
            0,
            k,
            0.0,
            100.0,
        );
    }
    assert_component("birth CTRV ω", &four, 2, 4, 0.0, 1.0);
    assert_component("birth CT ω", &four, 3, 4, 0.0, 1.0);
    assert_component("birth β", &reentry, 1, 6, 1000.0, 1.0e6);
    // 2. Overwrite every extra with non-birth values, uncorrelated, then run
    //    a Π = I interaction and an update with no prediction: a re-creation
    //    would reinstall the birth values.
    four.transition_matrix = DMatrix::identity(4, 4);
    for (&k, a) in CA_ACCEL_INDICES.iter().zip([1.5, 0.5, 0.0]) {
        overwrite_uncorrelated(&mut four, 1, k, a, 0.3);
        overwrite_uncorrelated(&mut reentry, 0, k, a, 0.3);
    }
    overwrite_uncorrelated(&mut four, 2, 4, 0.1, 0.01);
    overwrite_uncorrelated(&mut four, 3, 4, 0.1, 0.01);
    overwrite_uncorrelated(&mut reentry, 1, 6, 1500.0, 2500.0);
    let m = position_measurement(&[3.0, -2.0, 1002.0]);
    for bank in [&mut four, &mut reentry] {
        bank.interaction_step();
        bank.update_with_measurement(&m.z, &m.h, &m.r);
    }
    for (&k, a) in CA_ACCEL_INDICES.iter().zip([1.5, 0.5, 0.0]) {
        assert_component("carried CA acceleration", &four, 1, k, a, 0.3);
        assert_component(
            "carried CA acceleration (reentry bank)",
            &reentry,
            0,
            k,
            a,
            0.3,
        );
    }
    assert_component("carried CTRV ω", &four, 2, 4, 0.1, 0.01);
    assert_component("carried CT ω", &four, 3, 4, 0.1, 0.01);
    assert_component("carried β", &reentry, 1, 6, 1500.0, 2500.0);
}

// ---------------------------------------------------------------------------
// 8. Zero-probability exclusion and the exact posterior (F4, LL-SHIFT)
// ---------------------------------------------------------------------------

/// CV+CA leaves (common moments `[10000, 0, 0, 0, 1000, 0]`, unit
/// covariance) with the CA leaf's common block moved to `ca_common`.
fn far_leaves(ca_common: [f64; 6]) -> Vec<Gaussian> {
    let mut ca = [0.0; 9];
    for (r, &i) in [0, 1, 3, 4, 6, 7].iter().enumerate() {
        ca[i] = ca_common[r];
    }
    vec![
        Gaussian::new(
            &[10000.0, 0.0, 0.0, 0.0, 1000.0, 0.0],
            DMatrix::identity(6, 6),
        ),
        Gaussian::new(&ca, DMatrix::identity(9, 9)),
    ]
}

/// One native zero-destination CV+CA step on `leaves` under `mu`, with the
/// measurement at the origin, checked against the specified oracle cycle.
fn check_far_zero_destination(
    label: &str,
    leaves: &[Gaussian],
    mu: &DVector<f64>,
) -> SpecifiedCycle {
    let (pi, m) = (
        pi_zero_destination(),
        position_measurement(&[0.0, 0.0, 0.0]),
    );
    let mut bank = native_cv_ca_bank(&pi, mu, 0.0);
    set_native_leaves(&mut bank, leaves);
    let result = native_step(&mut bank, 1.0, &m);
    let oracle = specified_cycle(&oracle_cv_ca_modes(1.0), leaves, mu, &pi, &m);
    assert_eq!(
        oracle.posterior_mu.as_slice(),
        &[1.0, 0.0],
        "{label}: oracle μ⁺"
    );
    assert_eq!(
        result.mode_probabilities.as_slice(),
        &[1.0, 0.0],
        "{label}: μ⁺"
    );
    let combined = Gaussian {
        mean: result.state,
        cov: result.covariance,
    };
    assert_gaussian_close(
        Residual::NativeVsOracle,
        &format!("{label} combined"),
        &combined,
        &oracle.combined,
    );
    for (j, expected) in oracle.posterior_leaves().iter().enumerate() {
        let leaf = native_leaf(&bank, j);
        assert_gaussian_close(
            Residual::NativeVsOracle,
            &format!("{label} leaf {j}"),
            &leaf,
            expected,
        );
    }
    oracle
}

#[test]
fn native_far_measurement_zero_destination_gives_exact_posterior() {
    // As specified: both modes far from the measurement, μ = [0.6, 0.4].
    let far = far_leaves([10000.0, 0.0, 0.0, 0.0, 1000.0, 0.0]);
    check_far_zero_destination("far", &far, &mu_worked());
    // The excluded CA mode's own estimate sits at the measurement, so its
    // log-likelihood is the larger one; it still gets exactly zero. With
    // μ = [1, 0], c = [1, 0] as before and the CV mode mixes only itself.
    let mu = DVector::from_column_slice(&[1.0, 0.0]);
    let near = check_far_zero_destination("excluded nearer", &far_leaves([0.0; 6]), &mu);
    let lls = near.log_likelihoods();
    assert!(
        lls[1] > lls[0],
        "excluded log-likelihood {} should exceed {}",
        lls[1],
        lls[0]
    );
}

#[test]
fn native_negligible_destination_mixes_own_estimate() {
    // Π = I and μ = [1, 1e-40]: c = [1, 1e-40], μ_i|j = I, and each mode,
    // including the negligible one, is mixed from its own estimate.
    let mu = DVector::from_column_slice(&[1.0, 1e-40]);
    let c = predicted_mode_probabilities(&pi_identity(), &mu);
    assert_eq!(c.as_slice(), &[1.0, 1e-40]);
    let weights = mixing_weights(&pi_identity(), &mu, &c);
    assert_eq!(weights, DMatrix::identity(2, 2));
    let mut bank = native_cv_ca_bank(&pi_identity(), &mu_worked(), 0.0);
    bank.mode_probabilities = mu;
    bank.interaction_step();
    let kind = Residual::NativeVsHand;
    assert_gaussian_close(kind, "mode 1", &native_leaf(&bank, 0), &worked_cv_leaf());
    assert_gaussian_close(kind, "mode 2", &native_leaf(&bank, 1), &worked_ca_leaf());
}

#[test]
fn native_posterior_keeps_priors_at_extreme_log_likelihoods() {
    let c = DVector::from_column_slice(&[0.6, 0.4]);
    let mu = analytic_mode_posterior(&c, &[-1e16, -1e16 - 2.0]).expect("active modes");
    assert_slice_close(
        Residual::NativeVsHand,
        "ℓ gap 2 at −1e16",
        mu.as_slice(),
        &[0.9172430971043682, 0.08275690289563169],
    );
    assert_probabilities_sum_to_one("ℓ gap 2 at −1e16", &mu);
    let mu = analytic_mode_posterior(&c, &[-1e16, -1e16]).expect("active modes");
    assert_slice_close(
        Residual::NativeVsHand,
        "equal ℓ",
        mu.as_slice(),
        &[0.6, 0.4],
    );
    // The oracle agrees on the same given log-likelihoods.
    let oracle = mode_posterior(&c, &[-1e16, -1e16 - 2.0]);
    let mu = analytic_mode_posterior(&c, &[-1e16, -1e16 - 2.0]).expect("active modes");
    assert_vector_close(Residual::NativeVsOracle, "extreme ℓ", &mu, &oracle);
}

#[test]
fn native_excluded_mode_keeps_own_estimate() {
    let pi = pi_zero_destination();
    let mut bank = native_cv_ca_bank(&pi, &mu_worked(), 0.0);
    bank.interaction_step();
    // Not mixed: bit-identical to its own pre-interaction estimate.
    let leaf = native_leaf(&bank, 1);
    let own = worked_ca_leaf();
    assert_eq!((&leaf.mean, &leaf.cov), (&own.mean, &own.cov));
    // After a full cycle its posterior is exactly zero and the combined
    // estimate is the CV mode's posterior.
    let mut bank = native_cv_ca_bank(&pi, &mu_worked(), 0.0);
    let result = native_step(&mut bank, 1.0, &worked_measurement());
    assert_eq!(result.mode_probabilities[1], 0.0);
    let cv_posterior = native_leaf(&bank, 0);
    let combined = Gaussian {
        mean: result.state,
        cov: result.covariance,
    };
    assert_gaussian_close(Residual::NativeVsHand, "combined", &combined, &cv_posterior);
}

#[test]
fn native_excluded_mode_re_enters_from_time_aligned_estimate() {
    // Cycle 1: Π = [[1, 0], [1, 0]] excludes the CA mode, which is still
    // predicted and updated from its own estimate.
    let (m, modes) = (worked_measurement(), oracle_cv_ca_modes(1.0));
    let mut bank = native_cv_ca_bank(&pi_zero_destination(), &mu_worked(), 0.0);
    native_step(&mut bank, 1.0, &m);
    let first = specified_cycle(
        &modes,
        &worked_cv_ca_leaves(),
        &mu_worked(),
        &pi_zero_destination(),
        &m,
    );
    let leaves = first.posterior_leaves();
    for (j, expected) in leaves.iter().enumerate() {
        let leaf = native_leaf(&bank, j);
        assert_gaussian_close(
            Residual::NativeVsOracle,
            &format!("cycle 1 leaf {j}"),
            &leaf,
            expected,
        );
    }
    // Cycle 2: the asymmetric Π gives it c = [0.9, 0.1]; it re-enters,
    // mixed from its own time-aligned estimate.
    bank.transition_matrix = pi_asymmetric();
    let second_m = position_measurement(&[22.0, 12.0, 101.0]);
    let result = native_step(&mut bank, 1.0, &second_m);
    let second = specified_cycle(
        &modes,
        &leaves,
        &first.posterior_mu,
        &pi_asymmetric(),
        &second_m,
    );
    assert_eq!(second.c.as_slice(), &[0.9, 0.1]);
    let kind = Residual::NativeVsOracle;
    assert_vector_close(
        kind,
        "cycle 2 μ⁺",
        &result.mode_probabilities,
        &second.posterior_mu,
    );
    for (j, expected) in second.posterior_leaves().iter().enumerate() {
        let leaf = native_leaf(&bank, j);
        assert_gaussian_close(kind, &format!("cycle 2 leaf {j}"), &leaf, expected);
    }
    let combined = Gaussian {
        mean: result.state,
        cov: result.covariance,
    };
    assert_gaussian_close(kind, "cycle 2 combined", &combined, &second.combined);
}

// ---------------------------------------------------------------------------
// 9. Mode-probability floor (F3)
// ---------------------------------------------------------------------------

/// var(vz) of mode 1's posterior in the worked zero-destination case.
const VAR_VZ_ZERO_DESTINATION: f64 = 2.6226006573;

#[test]
fn oracle_phase_strict_floor_matches_hand_cases() {
    let kind = Residual::OracleVsHand;
    let mu = DVector::from_column_slice(&[0.7, 0.21, 0.05, 0.04]);
    let floored = strict_floor(&mu, &[true; 4], 0.2);
    assert_slice_close(
        kind,
        "lowest raised",
        floored.as_slice(),
        &[0.4, 0.2, 0.2, 0.2],
    );
    let mu = DVector::from_column_slice(&[0.0, 1.0]);
    let floored = strict_floor(&mu, &[true, true], 0.01);
    assert_slice_close(
        kind,
        "underflowed raised",
        floored.as_slice(),
        &[0.01, 0.99],
    );
    let mu = DVector::from_column_slice(&[1.0, 0.0]);
    let floored = strict_floor(&mu, &[true, false], 0.01);
    assert_slice_close(kind, "inactive stays zero", floored.as_slice(), &[1.0, 0.0]);
}

#[test]
fn native_default_bank_floor_is_zero() {
    for config in [
        ImmConfig::cv_ca(1.0, 1.0),
        ImmConfig::cv_ctrv(1.0, 5.0, 0.5),
        ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
    ] {
        let bank = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
        assert_eq!(bank.mode_probability_floor, 0.0);
    }
}

#[test]
fn native_default_floor_zero_destination_gives_exact_posterior() {
    // "Zero-probability destination" with the library default floor.
    let mut config = ImmConfig::cv_ca(SIGMA_A_MODE_1, SIGMA_J);
    config.transition_matrix = pi_zero_destination();
    config.initial_mode_probabilities = mu_worked();
    let mut bank = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
    set_native_leaves(&mut bank, &worked_cv_ca_leaves());
    let result = native_step(&mut bank, 1.0, &worked_measurement());
    assert_eq!(result.mode_probabilities.as_slice(), &[1.0, 0.0]);
    let kind = Residual::NativeVsHand;
    assert_vector_close(
        kind,
        "combined mean",
        &result.state,
        &zero_destination_exact_mean(),
    );
    assert_close(
        kind,
        "combined var vz",
        result.covariance[(5, 5)],
        VAR_VZ_ZERO_DESTINATION,
    );
}

/// Four CV modes (σ_a 0.5, 1, 2 and 4) holding the worked CV estimate
/// shifted by 2 m per mode in x, under a 0.85-diagonal Π.
fn four_mode_floor_case() -> (Vec<LinearMode>, Vec<Gaussian>, DMatrix<f64>) {
    let sigmas = [0.5, 1.0, 2.0, 4.0];
    let modes = sigmas.iter().map(|&s| LinearMode::cv(1.0, s)).collect();
    let leaves = (0..4)
        .map(|k| {
            let mut g = worked_cv_leaf();
            g.mean[0] += 2.0 * k as f64;
            g
        })
        .collect();
    let pi = DMatrix::from_fn(4, 4, |i, j| if i == j { 0.85 } else { 0.05 });
    (modes, leaves, pi)
}

#[test]
fn native_strict_floor_matches_oracle() {
    // Four active modes with floor 0.2: the floor binds.
    let (modes, leaves, pi) = four_mode_floor_case();
    let mu = DVector::from_element(4, 0.25);
    let m = worked_measurement();
    let exact = specified_cycle(&modes, &leaves, &mu, &pi, &m);
    assert!(
        exact.posterior_mu.min() < 0.2,
        "floor should bind: {:?}",
        exact.posterior_mu
    );
    let floored = strict_floor(&exact.posterior_mu, &[true; 4], 0.2);
    let mut bank = native_cv_bank(&[0.5, 1.0, 2.0, 4.0], &pi, &mu, &leaves, 0.2);
    let result = native_step(&mut bank, 1.0, &m);
    let kind = Residual::NativeVsOracle;
    assert_vector_close(kind, "floored μ⁺", &result.mode_probabilities, &floored);
    assert_probabilities_sum_to_one("floored μ⁺", &result.mode_probabilities);
    let posteriors: Vec<&Gaussian> = exact
        .updates
        .iter()
        .map(|u| &u.as_ref().expect("active").posterior)
        .collect();
    let combined = combine(&posteriors, floored.as_slice());
    let actual = Gaussian {
        mean: result.state,
        cov: result.covariance,
    };
    assert_gaussian_close(kind, "floored combined", &actual, &combined);
    // An active mode whose exact posterior underflows is raised to the floor.
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), 0.01);
    let result = native_step(&mut bank, 1.0, &underflow_sequence()[0]);
    assert_slice_close(
        Residual::NativeVsHand,
        "underflowed floored μ⁺",
        result.mode_probabilities.as_slice(),
        &[0.01, 0.99],
    );
}

/// A worked CV+CV bank with `floor`, updated once.
fn update_with_floor(floor: f64) {
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), floor);
    native_step(&mut bank, 1.0, &worked_measurement());
}

#[test]
#[should_panic(expected = "mode_probability_floor")]
fn native_floor_at_one_over_n_panics() {
    update_with_floor(0.5);
}

#[test]
#[should_panic(expected = "mode_probability_floor")]
fn native_negative_floor_panics() {
    update_with_floor(-0.1);
}

#[test]
#[should_panic(expected = "mode_probability_floor")]
fn native_nan_floor_panics() {
    update_with_floor(f64::NAN);
}

// ---------------------------------------------------------------------------
// 10. Prediction, coasting and the predicted combined estimate (F5, F6)
// ---------------------------------------------------------------------------

/// Native leaves, μ in effect and combined estimate agree with an oracle
/// update phase.
fn assert_native_matches_update(
    label: &str,
    bank: &ImmFilter,
    result: &ImmStepResult,
    oracle: &SpecifiedUpdate,
) {
    let kind = Residual::NativeVsOracle;
    assert_vector_close(
        kind,
        &format!("{label} μ⁺"),
        &result.mode_probabilities,
        &oracle.posterior_mu,
    );
    for (j, expected) in oracle.posterior_native.iter().enumerate() {
        let expected = expected.as_ref().expect("every mode updated");
        let leaf = native_leaf(bank, j);
        assert_gaussian_close(kind, &format!("{label} leaf {j}"), &leaf, expected);
    }
    let combined = Gaussian {
        mean: result.state.clone(),
        cov: result.covariance.clone(),
    };
    assert_gaussian_close(
        kind,
        &format!("{label} combined"),
        &combined,
        &oracle.combined,
    );
}

#[test]
fn native_predicted_output_uses_predicted_mode_probabilities() {
    let (pi, modes) = (pi_asymmetric(), oracle_cv_cv_modes(1.0));
    let mut bank = native_cv_cv_bank(&pi, &mu_worked(), 0.0);
    let (mean, cov) = bank.predict(1.0);
    let kind = Residual::NativeVsHand;
    assert_slice_close(
        kind,
        "c in effect",
        bank.mode_probabilities.as_slice(),
        &[ratio(31, 50), ratio(19, 50)],
    );
    assert_vector_close(
        kind,
        "predicted mean",
        &mean,
        &rational_vector(&[58, 54, 21, 23, 502, 0], 5),
    );
    let oracle = specified_predict(&modes, &worked_cv_cv_leaves(), &mu_worked(), &pi);
    let predicted = Gaussian { mean, cov };
    assert_gaussian_close(
        Residual::NativeVsOracle,
        "predicted output",
        &predicted,
        &oracle.predicted_output,
    );
}

#[test]
fn native_coast_propagates_mode_probabilities() {
    let (pi, modes, m) = (
        pi_asymmetric(),
        oracle_cv_cv_modes(1.0),
        worked_measurement(),
    );
    let mut bank = native_cv_cv_bank(&pi, &mu_worked(), 0.0);
    bank.predict(1.0);
    bank.predict(1.0);
    assert_slice_close(
        Residual::NativeVsHand,
        "(Πᵀ)² μ",
        bank.mode_probabilities.as_slice(),
        &[0.634, 0.366],
    );
    let first = specified_predict(&modes, &worked_cv_cv_leaves(), &mu_worked(), &pi);
    let second = specified_predict(&modes, &first.predicted_leaves(), &first.c, &pi);
    for (j, expected) in second.predicted_leaves().iter().enumerate() {
        let leaf = native_leaf(&bank, j);
        assert_gaussian_close(
            Residual::NativeVsOracle,
            &format!("coasted leaf {j}"),
            &leaf,
            expected,
        );
    }
    let result = bank.update_with_measurement(&m.z, &m.h, &m.r);
    let oracle = specified_update(&modes, &second.predicted_leaves(), &second.c, &m);
    assert_native_matches_update("after coast", &bank, &result, &oracle);
}

/// Run `steps` as full cycles on one bank and as prediction + update on a
/// second bank built the same way, asserting bit-identity after each cycle.
fn assert_step_equals_predict_then_update(
    label: &str,
    make: impl Fn() -> ImmFilter,
    steps: &[Measurement],
) {
    let (mut a, mut b) = (make(), make());
    for (k, m) in steps.iter().enumerate() {
        let ra = a.step(1.0, &m.z, &m.h, &m.r);
        b.predict(1.0);
        let rb = b.update_with_measurement(&m.z, &m.h, &m.r);
        let cycle = format!("{label} cycle {k}");
        assert_eq!(ra.mode_probabilities, rb.mode_probabilities, "{cycle}: μ");
        assert_eq!(ra.state, rb.state, "{cycle}: combined state");
        assert_eq!(ra.covariance, rb.covariance, "{cycle}: combined covariance");
        for j in 0..a.num_models() {
            let (la, lb) = (native_leaf(&a, j), native_leaf(&b, j));
            assert_eq!((la.mean, la.cov), (lb.mean, lb.cov), "{cycle}: leaf {j}");
        }
    }
}

#[test]
fn native_predict_then_update_equals_step() {
    let steps = measurement_sequence(1.0);
    assert_step_equals_predict_then_update(
        "worked CV+CA",
        || native_cv_ca_bank(&pi_asymmetric(), &mu_worked(), 0.0),
        &steps,
    );
    let x0 = DVector::from_column_slice(&[0.0, 10.0, 0.0, 5.0, 100.0, 0.0]);
    let p0 = DMatrix::identity(6, 6) * 25.0;
    assert_step_equals_predict_then_update(
        "four-mode preset",
        || ImmFilter::new(ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1), &x0, &p0),
        &steps,
    );
}

#[test]
fn native_update_without_prediction_applies_no_transition() {
    let (modes, steps) = (oracle_cv_cv_modes(1.0), measurement_sequence(1.0));
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    bank.update_with_measurement(&steps[0].z, &steps[0].h, &steps[0].r);
    let result = bank.update_with_measurement(&steps[1].z, &steps[1].h, &steps[1].r);
    let first = specified_update(&modes, &worked_cv_cv_leaves(), &mu_worked(), &steps[0]);
    let leaves: Vec<Gaussian> = first
        .posterior_native
        .iter()
        .map(|g| g.clone().expect("every mode updated"))
        .collect();
    let second = specified_update(&modes, &leaves, &first.posterior_mu, &steps[1]);
    assert_native_matches_update("second update", &bank, &result, &second);
    // Applying the transition again would have given a different posterior.
    let shifted = predicted_mode_probabilities(&pi_asymmetric(), &first.posterior_mu);
    let with_transition = specified_update(&modes, &leaves, &shifted, &steps[1]);
    let gap = (&with_transition.posterior_mu - &second.posterior_mu).amax();
    assert!(
        gap > 1e-6,
        "transition would change the posterior by {gap:e}"
    );
}

// ---------------------------------------------------------------------------
// 11. Innovation-covariance and numerical failures (F8)
// ---------------------------------------------------------------------------

/// The worked CV+CV leaves with mode `j`'s x variance replaced by `var`, so
/// that a negative value makes its innovation covariance indefinite.
fn leaves_with_x_variance(j: usize, var: f64) -> Vec<Gaussian> {
    let mut leaves = worked_cv_cv_leaves();
    leaves[j].cov[(0, 0)] = var;
    leaves
}

#[test]
fn oracle_phase_fallible_update_rejects_indefinite_innovation_covariance() {
    let leaves = leaves_with_x_variance(1, -100.0);
    let m = worked_measurement();
    assert!(try_joseph_update(&leaves[1], &m).is_none());
    let usable = try_joseph_update(&leaves[0], &m).expect("positive definite S");
    let reference = joseph_update(&leaves[0], &m);
    assert_eq!(usable.log_likelihood, reference.log_likelihood);
    assert_eq!(usable.posterior.mean, reference.posterior.mean);
}

#[test]
fn oracle_phase_measurement_usability() {
    let mut m = worked_measurement();
    assert!(measurement_usable(&m));
    m.z[1] = f64::NAN;
    assert!(!measurement_usable(&m));
    let mut m = worked_measurement();
    m.r = -DMatrix::identity(3, 3);
    assert!(!measurement_usable(&m));
    let mut m = worked_measurement();
    m.r[(2, 2)] = f64::INFINITY;
    assert!(!measurement_usable(&m));
}

/// Native leaves, μ in effect and the returned combined estimate agree with
/// the oracle's specified update of `leaves` under `c`.
fn check_native_update_against_oracle(
    label: &str,
    bank: &mut ImmFilter,
    leaves: &[Gaussian],
    c: &DVector<f64>,
    m: &Measurement,
) -> ImmStepResult {
    let result = bank.update_with_measurement(&m.z, &m.h, &m.r);
    let oracle = specified_update(&oracle_cv_cv_modes(1.0), leaves, c, m);
    assert_native_matches_update(label, bank, &result, &oracle);
    result
}

#[test]
fn native_indefinite_innovation_covariance_excludes_mode() {
    let leaves = leaves_with_x_variance(1, -100.0);
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    set_native_leaves(&mut bank, &leaves);
    let m = worked_measurement();
    let result =
        check_native_update_against_oracle("indefinite S", &mut bank, &leaves, &mu_worked(), &m);
    assert_eq!(result.mode_probabilities.as_slice(), &[1.0, 0.0]);
    let kept = native_leaf(&bank, 1);
    assert_eq!((&kept.mean, &kept.cov), (&leaves[1].mean, &leaves[1].cov));
}

/// Predict the worked CV+CV bank once, then apply `m`: the bank must stay
/// at its prediction with c in effect and return the predicted estimate.
fn check_unusable_measurement_leaves_prediction(label: &str, m: &Measurement) {
    let (pi, modes) = (pi_asymmetric(), oracle_cv_cv_modes(1.0));
    let mut bank = native_cv_cv_bank(&pi, &mu_worked(), 0.0);
    let (predicted_mean, predicted_cov) = bank.predict(1.0);
    let before: Vec<Gaussian> = (0..2).map(|j| native_leaf(&bank, j)).collect();
    let c = bank.mode_probabilities.clone();
    let result = bank.update_with_measurement(&m.z, &m.h, &m.r);
    for (j, leaf) in before.iter().enumerate() {
        let after = native_leaf(&bank, j);
        assert_eq!(
            (&after.mean, &after.cov),
            (&leaf.mean, &leaf.cov),
            "{label}: leaf {j}"
        );
    }
    assert_eq!(result.mode_probabilities, c, "{label}: c stays in effect");
    assert_eq!(result.state, predicted_mean, "{label}: predicted mean");
    assert_eq!(
        result.covariance, predicted_cov,
        "{label}: predicted covariance"
    );
    let prediction = specified_predict(&modes, &worked_cv_cv_leaves(), &mu_worked(), &pi);
    let oracle = specified_update(&modes, &prediction.predicted_leaves(), &prediction.c, m);
    assert_native_matches_update(label, &bank, &result, &oracle);
}

#[test]
fn native_non_finite_measurement_leaves_bank_at_prediction() {
    let mut m = worked_measurement();
    m.z[1] = f64::NAN;
    check_unusable_measurement_leaves_prediction("NaN measurement", &m);
}

#[test]
fn native_non_positive_definite_r_leaves_bank_at_prediction() {
    // R = −I: with predicted position variances above 1, H P Hᵀ + R would
    // still be positive definite, so only the measurement check rejects it.
    let mut m = worked_measurement();
    m.r = -DMatrix::identity(3, 3);
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    bank.predict(1.0);
    for j in 0..2 {
        let p = native_leaf(&bank, j).cov;
        assert!(
            [0, 2, 4].iter().all(|&k| p[(k, k)] > 1.0),
            "mode {j} position variances"
        );
    }
    check_unusable_measurement_leaves_prediction("R = −I", &m);
}

#[test]
fn native_no_usable_active_mode_leaves_excluded_mode_at_prediction() {
    // c = [1, 0]: the active mode's S is indefinite, the excluded mode would
    // be usable; the update changes nothing.
    let leaves = leaves_with_x_variance(0, -100.0);
    let c = DVector::from_column_slice(&[1.0, 0.0]);
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &c, 0.0);
    set_native_leaves(&mut bank, &leaves);
    let m = worked_measurement();
    assert!(
        try_joseph_update(&leaves[1], &m).is_some(),
        "excluded mode is usable"
    );
    let result = check_native_update_against_oracle("no usable active", &mut bank, &leaves, &c, &m);
    for (j, leaf) in leaves.iter().enumerate() {
        let after = native_leaf(&bank, j);
        assert_eq!(
            (&after.mean, &after.cov),
            (&leaf.mean, &leaf.cov),
            "leaf {j}"
        );
    }
    assert_eq!(result.mode_probabilities, c);
    assert_eq!(result.state, leaves[0].mean);
    assert_eq!(result.covariance, leaves[0].cov);
}

#[test]
fn native_non_finite_mode_probabilities_propagate_through_combine() {
    let mut bank = native_cv_cv_bank(&pi_asymmetric(), &mu_worked(), 0.0);
    for supplied in [[f64::NAN, 1.0], [f64::NAN, f64::NAN], [0.5, f64::INFINITY]] {
        bank.mode_probabilities = DVector::from_column_slice(&supplied);
        let (x, p) = bank.combine();
        assert!(
            x.iter().any(|v| !v.is_finite()) && p.iter().any(|v| !v.is_finite()),
            "{supplied:?}: combine returned a finite estimate"
        );
    }
}

#[test]
fn native_log_likelihood_below_float_determinant_range() {
    let s = DMatrix::identity(3, 3) * 1e-110;
    let y = DVector::zeros(3);
    let expected = -0.5 * (3.0 * (2.0 * std::f64::consts::PI).ln() - 330.0 * 10f64.ln());
    let ll = innovation_log_likelihood(&y, &s).expect("positive definite S");
    assert_close(
        Residual::NativeVsHand,
        "ℓ for S = 1e-110 I",
        ll,
        377.16972474440354,
    );
    assert_close(
        Residual::OracleVsHand,
        "closed form",
        expected,
        377.16972474440354,
    );
    assert_close(
        Residual::NativeVsOracle,
        "ℓ vs oracle",
        ll,
        gaussian_log_likelihood(&y, &s),
    );
    assert!(innovation_log_likelihood(&y, &(-DMatrix::identity(3, 3))).is_none());
}

#[test]
fn native_update_succeeds_when_the_determinant_leaves_the_float_range() {
    // The whole update, not only the likelihood: S = 2p I is perfectly
    // conditioned, but det S underflows (p = 5e-111) or overflows
    // (p = 5e109). Both modes start from the same common estimate, so each
    // position posterior is z/2 with variance p/2, compared relatively
    // because the absolute tolerance would hide values this small.
    for (p, z) in [(5e-111, 1e-55), (5e109, 1e55)] {
        let config = ImmConfig::cv_ca(SIGMA_A_MODE_1, SIGMA_J);
        let p0 = DMatrix::identity(6, 6) * p;
        let mut bank = ImmFilter::new(config, &DVector::zeros(6), &p0);
        let mut m = position_measurement(&[z, -z, z]);
        m.r = DMatrix::identity(3, 3) * p;
        let result = bank.update_with_measurement(&m.z, &m.h, &m.r);
        assert_slice_close(
            Residual::NativeVsHand,
            "equal modes μ⁺",
            result.mode_probabilities.as_slice(),
            &[0.5, 0.5],
        );
        for (axis, k) in [0, 2, 4].into_iter().enumerate() {
            let mean_ratio = result.state[k] / (0.5 * m.z[axis]);
            let var_ratio = result.covariance[(k, k)] / (0.5 * p);
            assert!(
                (mean_ratio - 1.0).abs() < RTOL,
                "p {p:e} axis {axis}: mean {mean_ratio}"
            );
            assert!(
                (var_ratio - 1.0).abs() < RTOL,
                "p {p:e} axis {axis}: var {var_ratio}"
            );
        }
    }
}
