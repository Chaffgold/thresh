//! Interacting Multiple Model (IMM) filter.
//!
//! Maintains a bank of model-conditioned leaf filters with different motion
//! models and blends their outputs using Bayesian mode probabilities. The
//! leaf kind (EKF / UKF / CKF) is selectable at construction; EKF is the
//! default. Handles heterogeneous state dimensions via explicit state
//! mapping to a common 6D representation `[x, vx, y, vy, z, vz]`.

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

use crate::UpdateOutcome;
use crate::ckf::CubatureKalmanFilter;
use crate::ekf::ExtendedKalmanFilter;
use crate::models::ca::ConstantAcceleration;
use crate::models::coordinated_turn::CoordinatedTurn;
use crate::models::ctrv::Ctrv;
use crate::models::cv::ConstantVelocity;
use crate::models::vertical_cv::VerticalCv;
use crate::traits::MotionModel;
use crate::ukf::{UkfParams, UnscentedKalmanFilter};

// ---------------------------------------------------------------------------
// State mapping trait and implementations
// ---------------------------------------------------------------------------

/// Maps between a model's native state representation and the common 6D
/// representation `[x, vx, y, vy, z, vz]`.
pub trait StateMapping: Send + Sync {
    /// Project model state/covariance into common 6D space.
    fn to_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>);

    /// Project common 6D state/covariance into model-native space.
    ///
    /// Components outside the common state (CA acceleration, a turn rate, a
    /// ballistic coefficient) are re-created from a fixed initial value: the
    /// common moments carry no information about them. The IMM bank uses
    /// this only to initialise a mode at construction; after mixing and
    /// after the measurement update it uses
    /// [`from_common_with_prior`](Self::from_common_with_prior).
    #[allow(clippy::wrong_self_convention)]
    fn from_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>)
    -> (DVector<f64>, DMatrix<f64>);

    /// Reconstruct a model-native estimate from new common-state moments
    /// `(state, cov)`, keeping what the mode's own model-space estimate
    /// `(prior_state, prior_cov)` knows about the components outside the
    /// common state.
    ///
    /// The IMM bank calls this after mixing (the prior is the mode's own
    /// estimate before mixing) and after the common-space measurement update
    /// (the prior is the mode's predicted estimate). Every library mapping
    /// implements the same **conditional rule**: write the prior as
    /// `[c_p; e_p]` with covariance `[[A_cc, A_ce], [A_ec, A_ee]]`, where `c`
    /// are the common components and `e` the extra ones (linearised at the
    /// prior's mean for a nonlinear mapping such as CTRV's speed and
    /// heading). With the regression `K = A_ec A_cc⁻¹` and the new common
    /// moments `(c0, P0)`, the reconstructed estimate is
    /// `e0 = e_p + K (c0 − c_p)`, `cov(c, c) = P0`, `cov(e, c) = K P0` and
    /// `cov(e, e) = A_ee + K (P0 − A_cc) Kᵀ` — the Gaussian
    /// `N(c0, P0) · p_prior(e | c)`. The common block is therefore exactly
    /// the mixed (or updated) common moments, and
    ///
    /// - when the common moments equal the prior's own, the prior is
    ///   returned unchanged (no information is lost on a round trip); and
    /// - after a measurement update that observes only common components,
    ///   the result is the Kalman update of the full model state (for a
    ///   linear mapping; to first order for a nonlinear one).
    ///
    /// For a mapping whose state contains every common component (CA, the
    /// vertical CT, Reentry7), the regression is exact; with the default
    /// extended-Kalman leaf the update result then equals, within rounding,
    /// the Kalman update of the full model state. For CTRV's speed and
    /// heading the regression is linearised, as described above.
    ///
    /// The default implementation ignores the prior and calls
    /// [`from_common`](Self::from_common): a caller-supplied mapping that
    /// does not override this method keeps the reset behaviour it had before
    /// this method existed.
    #[allow(clippy::wrong_self_convention)]
    fn from_common_with_prior(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
        _prior_state: &DVector<f64>,
        _prior_cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        self.from_common(state, cov)
    }

    /// Dimension of the common representation (always 6).
    fn common_dim(&self) -> usize {
        6
    }

    /// Dimension of the model-native state.
    fn model_dim(&self) -> usize;
}

// ---------------------------------------------------------------------------
// Reconstruction of components outside the common state (F1)
// ---------------------------------------------------------------------------

/// Common state dimension `[x, vx, y, vy, z, vz]` (private alias used by
/// the reconstruction helpers).
const COMMON: usize = 6;

/// Reconstruct the extra components of an augmented `[common; extra]`
/// estimate from new common moments, keeping the prior's conditional
/// distribution of the extras given the common components.
///
/// With the prior `a = [c_p; e_p]`, `A = [[A_cc, A_ce], [A_ec, A_ee]]` and
/// the new common moments `(c0, P0)`, the regression `K = A_ec A_cc⁻¹` gives
///
/// - `e0 = e_p + K (c0 − c_p)`;
/// - `cov(c, c) = P0`, `cov(e, c) = K P0`;
/// - `cov(e, e) = A_ee + K (P0 − A_cc) Kᵀ`
///   (the Schur complement `A_ee − K A_ce` plus `K P0 Kᵀ`).
///
/// The result is the Gaussian `N(c0, P0) · p_prior(e | c)`: its common block
/// is exactly `(c0, P0)`, it returns the prior unchanged when
/// `(c0, P0) = (c_p, A_cc)`, and when `(c0, P0)` is a Kalman posterior of a
/// measurement of `c` alone it is the exact posterior of the whole
/// augmented state (the measurement is conditionally independent of `e`
/// given `c`). If `A_cc` is not positive definite the regression is dropped
/// (`K = 0`): the extras keep the prior's marginal with no cross-covariance.
fn condition_extras_on_common(
    prior_state: &DVector<f64>,
    prior_cov: &DMatrix<f64>,
    common_state: &DVector<f64>,
    common_cov: &DMatrix<f64>,
) -> (DVector<f64>, DMatrix<f64>) {
    let n = prior_state.len();
    let k = n - COMMON;
    let a_cc = prior_cov.view((0, 0), (COMMON, COMMON)).clone_owned();
    let a_ce = prior_cov.view((0, COMMON), (COMMON, k)).clone_owned();
    let a_ee = prior_cov.view((COMMON, COMMON), (k, k)).clone_owned();
    // Kᵀ = A_cc⁻¹ A_ce (k columns).
    let gain_t = nalgebra::Cholesky::new(a_cc.clone())
        .map(|ch| ch.solve(&a_ce))
        .unwrap_or_else(|| DMatrix::zeros(COMMON, k));
    let gain = gain_t.transpose();

    let dc = common_state - prior_state.rows(0, COMMON);
    let mut state = DVector::zeros(n);
    state.rows_mut(0, COMMON).copy_from(common_state);
    let extra: DVector<f64> = prior_state.rows(COMMON, k) + &gain * dc;
    state.rows_mut(COMMON, k).copy_from(&extra);

    let cross: DMatrix<f64> = common_cov * &gain_t; // cov(c, e), 6 x k
    let extra_cov: DMatrix<f64> = &a_ee + &gain * (common_cov - &a_cc) * &gain_t;
    let mut cov = DMatrix::zeros(n, n);
    cov.view_mut((0, 0), (COMMON, COMMON)).copy_from(common_cov);
    cov.view_mut((0, COMMON), (COMMON, k)).copy_from(&cross);
    cov.view_mut((COMMON, 0), (k, COMMON))
        .copy_from(&cross.transpose());
    cov.view_mut((COMMON, COMMON), (k, k)).copy_from(&extra_cov);
    (state, cov)
}

/// A mapping whose model state can be re-parameterised as `[common; extra]`:
/// the six common components followed by the model's components outside the
/// common state. Linear mappings are permutations; a nonlinear mapping
/// (CTRV's speed and heading) is linearised at the estimate's mean.
trait AugmentedForm {
    /// Model estimate → `[common; extra]` moments.
    fn to_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>);
    /// `[common; extra]` moments → model estimate.
    #[allow(clippy::wrong_self_convention)]
    fn from_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>);
}

/// [`StateMapping::from_common_with_prior`] for every library mapping:
/// augment the prior, apply [`condition_extras_on_common`], map back.
fn reconstruct_with_prior<M: AugmentedForm>(
    mapping: &M,
    common_state: &DVector<f64>,
    common_cov: &DMatrix<f64>,
    prior_state: &DVector<f64>,
    prior_cov: &DMatrix<f64>,
) -> (DVector<f64>, DMatrix<f64>) {
    let (a, a_cov) = mapping.to_augmented(prior_state, prior_cov);
    let (aug, aug_cov) = condition_extras_on_common(&a, &a_cov, common_state, common_cov);
    mapping.from_augmented(&aug, &aug_cov)
}

/// Whether a common-state estimate's horizontal speed is identifiable: its
/// mean speed exceeds one standard deviation from zero,
/// `vx² + vy² > tr P_h`, with `P_h` the horizontal velocity covariance
/// (design Decision 10 of `correct-native-imm-mode-policies`).
fn speed_identifiable(state: &DVector<f64>, cov: &DMatrix<f64>) -> bool {
    state[1] * state[1] + state[3] * state[3] > cov[(1, 1)] + cov[(3, 3)]
}

/// The augmented `[common; extra]` estimate with the new common moments and
/// the prior's own marginal of the extra components, uncorrelated with the
/// common block: the conditional rule with its gain dropped (`K = 0`).
fn keep_extras_marginal(
    prior_state: &DVector<f64>,
    prior_cov: &DMatrix<f64>,
    common_state: &DVector<f64>,
    common_cov: &DMatrix<f64>,
) -> (DVector<f64>, DMatrix<f64>) {
    let n = prior_state.len();
    let k = n - COMMON;
    let mut state = prior_state.clone();
    state.rows_mut(0, COMMON).copy_from(common_state);
    let mut cov = DMatrix::zeros(n, n);
    cov.view_mut((0, 0), (COMMON, COMMON)).copy_from(common_cov);
    cov.view_mut((COMMON, COMMON), (k, k))
        .copy_from(&prior_cov.view((COMMON, COMMON), (k, k)));
    (state, cov)
}

/// Common → CTRV-layout conversion of an augmented `[common; ω]` estimate
/// whose horizontal speed is not identifiable (design Decision 10 (ii)):
/// isotropic polar moments, heading `atan2(vy, vx)` (0 at zero velocity)
/// with variance π²/3, the variance of a heading uniform on a full turn,
/// and speed `√(vx² + vy²)` with variance `tr P_h`, both uncorrelated with
/// each other and with every other component. Position, ω and the vertical
/// channel map by identity.
fn ctrv_isotropic_from_augmented(
    aug: &DVector<f64>,
    aug_cov: &DMatrix<f64>,
    vertical: bool,
) -> (DVector<f64>, DMatrix<f64>) {
    let dim = if vertical { 7 } else { 5 };
    let mut pairs = vec![(0, 0), (1, 2), (CTRV_OMEGA_INDEX, COMMON)];
    if vertical {
        pairs.extend([(5, 4), (6, 5)]);
    }
    let mut ms = DVector::zeros(dim);
    let mut mc = DMatrix::zeros(dim, dim);
    for &(mi, ai) in &pairs {
        ms[mi] = aug[ai];
        for &(mj, aj) in &pairs {
            mc[(mi, mj)] = aug_cov[(ai, aj)];
        }
    }
    let (vx, vy) = (aug[1], aug[3]);
    ms[2] = if vx == 0.0 && vy == 0.0 {
        0.0
    } else {
        vy.atan2(vx)
    };
    ms[3] = (vx * vx + vy * vy).sqrt();
    mc[(2, 2)] = std::f64::consts::PI * std::f64::consts::PI / 3.0;
    mc[(3, 3)] = aug_cov[(1, 1)] + aug_cov[(3, 3)];
    (ms, mc)
}

/// [`StateMapping::from_common_with_prior`] for the CTRV mappings, with the
/// low-speed rule of design Decision 10: (i) the turn-rate regression,
/// linearised at the prior with a gain that scales like `1/v`, is dropped
/// when the speed of either the prior or the new common moments is not
/// identifiable; (ii) the new moments are converted isotropically only when
/// their own speed is not identifiable. At identifiable speeds this is
/// exactly [`reconstruct_with_prior`].
fn ctrv_reconstruct_with_prior<M: AugmentedForm>(
    mapping: &M,
    vertical: bool,
    common_state: &DVector<f64>,
    common_cov: &DMatrix<f64>,
    prior_state: &DVector<f64>,
    prior_cov: &DMatrix<f64>,
) -> (DVector<f64>, DMatrix<f64>) {
    let (a, a_cov) = mapping.to_augmented(prior_state, prior_cov);
    let prior_common = a.rows(0, COMMON).clone_owned();
    let prior_common_cov = a_cov.view((0, 0), (COMMON, COMMON)).clone_owned();
    let new_identifiable = speed_identifiable(common_state, common_cov);
    let regress = new_identifiable && speed_identifiable(&prior_common, &prior_common_cov);
    let (aug, aug_cov) = if regress {
        condition_extras_on_common(&a, &a_cov, common_state, common_cov)
    } else {
        keep_extras_marginal(&a, &a_cov, common_state, common_cov)
    };
    if new_identifiable {
        mapping.from_augmented(&aug, &aug_cov)
    } else {
        ctrv_isotropic_from_augmented(&aug, &aug_cov, vertical)
    }
}

/// CTRV birth from a common estimate whose speed is not identifiable:
/// isotropic polar moments and the turn-rate birth prior `(0, 1)`.
fn ctrv_isotropic_birth(
    state: &DVector<f64>,
    cov: &DMatrix<f64>,
    vertical: bool,
) -> (DVector<f64>, DMatrix<f64>) {
    let mut aug = DVector::zeros(COMMON + 1);
    aug.rows_mut(0, COMMON).copy_from(state);
    let mut aug_cov = DMatrix::zeros(COMMON + 1, COMMON + 1);
    aug_cov.view_mut((0, 0), (COMMON, COMMON)).copy_from(cov);
    aug_cov[(COMMON, COMMON)] = TURN_RATE_RESET_VARIANCE;
    ctrv_isotropic_from_augmented(&aug, &aug_cov, vertical)
}

/// `(J x, J P Jᵀ)` for a linear(ised) map `J`.
fn linear_map(
    j: &DMatrix<f64>,
    state: &DVector<f64>,
    cov: &DMatrix<f64>,
) -> (DVector<f64>, DMatrix<f64>) {
    (j * state, j * cov * j.transpose())
}

/// Identity mapping for ConstantVelocity (6D <-> 6D).
pub struct CvMapping;

impl StateMapping for CvMapping {
    fn to_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
        (state.clone(), cov.clone())
    }

    fn from_common(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        (state.clone(), cov.clone())
    }

    fn model_dim(&self) -> usize {
        6
    }

    /// The CV state is the common state, so there is nothing outside it to
    /// carry: the reconstruction is the new common moments themselves.
    fn from_common_with_prior(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
        _prior_state: &DVector<f64>,
        _prior_cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        self.from_common(state, cov)
    }
}

/// Mapping for ConstantAcceleration (9D <-> 6D).
///
/// CA state: `[x, vx, ax, y, vy, ay, z, vz, az]`
/// Common:   `[x, vx, y, vy, z, vz]`
///
/// `to_common` drops acceleration components.
/// `from_common` zero-initializes acceleration components (initialisation
/// only). `from_common_with_prior` carries the mode's own acceleration
/// through mixing and the measurement update by the conditional rule of
/// [`StateMapping::from_common_with_prior`].
pub struct CaMapping;

/// CA model components in `[common; extra]` order: the common selector
/// `[0, 1, 3, 4, 6, 7]` followed by the accelerations `[2, 5, 8]`.
const CA_AUGMENTED_ORDER: [usize; 9] = [0, 1, 3, 4, 6, 7, 2, 5, 8];

impl AugmentedForm for CaMapping {
    fn to_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        gather_components(state, cov, &CA_AUGMENTED_ORDER)
    }

    fn from_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        scatter_components(state, cov, &CA_AUGMENTED_ORDER, 9)
    }
}

impl StateMapping for CaMapping {
    fn from_common_with_prior(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
        prior_state: &DVector<f64>,
        prior_cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        reconstruct_with_prior(self, state, cov, prior_state, prior_cov)
    }

    fn to_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
        // Index mapping: CA[0,1,3,4,6,7] -> Common[0,1,2,3,4,5]
        let ca_to_common = [0, 1, 3, 4, 6, 7];
        let mut cs = DVector::zeros(6);
        let mut cc = DMatrix::zeros(6, 6);
        for (ci, &si) in ca_to_common.iter().enumerate() {
            cs[ci] = state[si];
            for (cj, &sj) in ca_to_common.iter().enumerate() {
                cc[(ci, cj)] = cov[(si, sj)];
            }
        }
        (cs, cc)
    }

    fn from_common(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let ca_to_common = [0, 1, 3, 4, 6, 7];
        let mut ms = DVector::zeros(9);
        let mut mc = DMatrix::zeros(9, 9);
        for (ci, &si) in ca_to_common.iter().enumerate() {
            ms[si] = state[ci];
            for (cj, &sj) in ca_to_common.iter().enumerate() {
                mc[(si, sj)] = cov[(ci, cj)];
            }
        }
        // Acceleration components stay zero; give them some initial covariance
        // so the filter isn't degenerate.
        mc[(2, 2)] = 100.0;
        mc[(5, 5)] = 100.0;
        mc[(8, 8)] = 100.0;
        (ms, mc)
    }

    fn model_dim(&self) -> usize {
        9
    }
}

/// Variance installed on a turn rate ω re-created from common-state moments,
/// which carry no turn-rate information (rad²/s²).
const TURN_RATE_RESET_VARIANCE: f64 = 1.0;

/// Variance the planar mappings write on the common `z` and `vz` they cannot
/// represent (m², m²/s²).
const PLANAR_VERTICAL_PLACEHOLDER_VARIANCE: f64 = 100.0;

/// Horizontal part of a CTRV-layout → common projection.
///
/// Reads `[x, y, θ, v]` from the first four model components and returns the
/// common state with `[x, v·cos θ, y, v·sin θ]` filled and `z = vz = 0`,
/// together with the `6 × model_dim` Jacobian with only its horizontal
/// entries set. Shared by [`CtrvMapping`] and [`CtrvVerticalMapping`], which
/// add their own vertical entries.
fn ctrv_horizontal_to_common(
    state: &DVector<f64>,
    model_dim: usize,
) -> (DVector<f64>, DMatrix<f64>) {
    let x = state[0];
    let y = state[1];
    let theta = state[2];
    let v = state[3];
    // omega (state[4]) does not appear in the common state

    let cos_t = theta.cos();
    let sin_t = theta.sin();

    let cs = DVector::from_column_slice(&[x, v * cos_t, y, v * sin_t, 0.0, 0.0]);

    // Jacobian J of [x, v*cos(theta), y, v*sin(theta)] w.r.t. the model state
    let mut j = DMatrix::zeros(6, model_dim);
    j[(0, 0)] = 1.0; // dx/dx
    j[(1, 2)] = -v * sin_t; // d(vx)/d(theta)
    j[(1, 3)] = cos_t; // d(vx)/dv
    j[(2, 1)] = 1.0; // dy/dy
    j[(3, 2)] = v * cos_t; // d(vy)/d(theta)
    j[(3, 3)] = sin_t; // d(vy)/dv
    (cs, j)
}

/// Horizontal part of a common → CTRV-layout projection.
///
/// Returns the model state with `[x, y, atan2(vy, vx), |v|]` in its first
/// four components and every other component (ω and any vertical channel)
/// zero, together with the `model_dim × 6` Jacobian with only its horizontal
/// entries set (the ω row stays zero: the common state carries no turn-rate
/// information).
fn ctrv_horizontal_from_common(
    state: &DVector<f64>,
    model_dim: usize,
) -> (DVector<f64>, DMatrix<f64>) {
    let x = state[0];
    let vx = state[1];
    let y = state[2];
    let vy = state[3];

    let v = (vx * vx + vy * vy).sqrt().max(1e-10);
    let theta = vy.atan2(vx);

    let mut ms = DVector::zeros(model_dim);
    ms[0] = x;
    ms[1] = y;
    ms[2] = theta;
    ms[3] = v;

    // Jacobian J of [x, y, atan2(vy,vx), sqrt(vx^2+vy^2)] w.r.t. the common state
    let mut j = DMatrix::zeros(model_dim, 6);
    j[(0, 0)] = 1.0; // dx/dx
    j[(1, 2)] = 1.0; // dy/dy
    // d(theta)/d(vx) = -vy / (vx^2 + vy^2)
    let v2 = vx * vx + vy * vy;
    let v2_safe = v2.max(1e-20);
    j[(2, 1)] = -vy / v2_safe;
    j[(2, 3)] = vx / v2_safe;
    // d(v)/d(vx) = vx / v, d(v)/d(vy) = vy / v
    j[(3, 1)] = vx / v;
    j[(3, 3)] = vy / v;
    (ms, j)
}

/// Augmented-form Jacobian of a turn-rate mapping: the `6 × dim` common
/// Jacobian `j` with one extra row selecting ω at `omega_index`.
fn with_omega_row(j: &DMatrix<f64>, omega_index: usize) -> DMatrix<f64> {
    let dim = j.ncols();
    let mut aug = DMatrix::zeros(COMMON + 1, dim);
    aug.view_mut((0, 0), (COMMON, dim)).copy_from(j);
    aug[(COMMON, omega_index)] = 1.0;
    aug
}

/// Inverse-direction counterpart of [`with_omega_row`]: the `dim × 6`
/// back-projection `j` with one extra column carrying the augmented ω into
/// model component `omega_index`.
fn with_omega_column(j: &DMatrix<f64>, omega_index: usize) -> DMatrix<f64> {
    let dim = j.nrows();
    let mut aug = DMatrix::zeros(dim, COMMON + 1);
    aug.view_mut((0, 0), (dim, COMMON)).copy_from(j);
    aug[(omega_index, COMMON)] = 1.0;
    aug
}

/// Index of ω in the CTRV layouts (planar and vertical).
const CTRV_OMEGA_INDEX: usize = 4;

/// Mapping for planar CTRV (5D <-> 6D).
///
/// CTRV state: `[x, y, theta, v, omega]`
/// Common:     `[x, vx, y, vy, z, vz]`
///
/// `to_common`: `vx = v*cos(theta)`, `vy = v*sin(theta)`, `z = vz = 0`.
/// `from_common`: `theta = atan2(vy, vx)`, `v = sqrt(vx^2 + vy^2)`, `omega = 0`
/// (initialisation only; `from_common_with_prior` carries the mode's own
/// ω by the conditional rule of
/// [`StateMapping::from_common_with_prior`], linearised at the prior).
///
/// Covariance transformation uses the Jacobian of the nonlinear mapping.
///
/// **Planar only.** The model has no vertical channel, so `to_common`
/// writes `z = vz = 0` with variance 100 whatever the target's altitude. In
/// a bank whose measurements observe `z` that pins this mode's likelihood
/// and biases the combined altitude (defect F2 of
/// `correct-native-imm-mode-policies`). The library presets use
/// [`CtrvVerticalMapping`] with a [`VerticalCv`]-extended CTRV instead.
pub struct CtrvMapping;

impl AugmentedForm for CtrvMapping {
    fn to_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let (cs, j) = ctrv_horizontal_to_common(state, 5);
        let ja = with_omega_row(&j, CTRV_OMEGA_INDEX);
        let mut aug = DVector::zeros(COMMON + 1);
        aug.rows_mut(0, COMMON).copy_from(&cs);
        aug[COMMON] = state[CTRV_OMEGA_INDEX];
        let mut aug_cov = &ja * cov * ja.transpose();
        aug_cov[(4, 4)] = PLANAR_VERTICAL_PLACEHOLDER_VARIANCE;
        aug_cov[(5, 5)] = PLANAR_VERTICAL_PLACEHOLDER_VARIANCE;
        (aug, aug_cov)
    }

    fn from_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let common = state.rows(0, COMMON).clone_owned();
        let (mut ms, j) = ctrv_horizontal_from_common(&common, 5);
        ms[CTRV_OMEGA_INDEX] = state[COMMON];
        let jb = with_omega_column(&j, CTRV_OMEGA_INDEX);
        (ms, &jb * cov * jb.transpose())
    }
}

impl StateMapping for CtrvMapping {
    fn from_common_with_prior(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
        prior_state: &DVector<f64>,
        prior_cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        ctrv_reconstruct_with_prior(self, false, state, cov, prior_state, prior_cov)
    }

    fn to_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
        let (cs, j) = ctrv_horizontal_to_common(state, 5);
        let mut cc = &j * cov * j.transpose();
        // Ensure z-axis entries have some variance
        cc[(4, 4)] = PLANAR_VERTICAL_PLACEHOLDER_VARIANCE;
        cc[(5, 5)] = PLANAR_VERTICAL_PLACEHOLDER_VARIANCE;
        (cs, cc)
    }

    fn from_common(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        if !speed_identifiable(state, cov) {
            return ctrv_isotropic_birth(state, cov, false);
        }
        let (ms, j) = ctrv_horizontal_from_common(state, 5);
        let mut mc = &j * cov * j.transpose();
        // Give omega some initial covariance
        mc[(4, 4)] = TURN_RATE_RESET_VARIANCE;
        (ms, mc)
    }

    fn model_dim(&self) -> usize {
        5
    }
}

/// Mapping for CoordinatedTurn (5D <-> 6D).
///
/// CT state: `[x, vx, y, vy, omega]`
/// Common:   `[x, vx, y, vy, z, vz]`
///
/// `to_common`: copies x,vx,y,vy, sets z=vz=0.
/// `from_common`: copies x,vx,y,vy, sets omega=0 (initialisation only;
/// `from_common_with_prior` carries the mode's own ω by
/// the conditional rule of
/// [`StateMapping::from_common_with_prior`]).
///
/// **Planar only**, for the same reason as [`CtrvMapping`]: the library
/// presets use [`CtVerticalMapping`] with a [`VerticalCv`]-extended
/// coordinated turn instead.
pub struct CtMapping;

/// Index of ω in the planar CT layout `[x, vx, y, vy, omega]`.
const CT_PLANAR_OMEGA_INDEX: usize = 4;

/// `6 × 5` selector of the planar CT state's horizontal common components
/// (rows `z` and `vz` zero: the planar model cannot represent them).
fn ct_planar_common_selector() -> DMatrix<f64> {
    let mut j = DMatrix::zeros(COMMON, 5);
    for i in 0..4 {
        j[(i, i)] = 1.0;
    }
    j
}

impl AugmentedForm for CtMapping {
    fn to_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let ja = with_omega_row(&ct_planar_common_selector(), CT_PLANAR_OMEGA_INDEX);
        let (aug, mut aug_cov) = linear_map(&ja, state, cov);
        aug_cov[(4, 4)] = PLANAR_VERTICAL_PLACEHOLDER_VARIANCE;
        aug_cov[(5, 5)] = PLANAR_VERTICAL_PLACEHOLDER_VARIANCE;
        (aug, aug_cov)
    }

    fn from_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let back = ct_planar_common_selector().transpose();
        let jb = with_omega_column(&back, CT_PLANAR_OMEGA_INDEX);
        linear_map(&jb, state, cov)
    }
}

impl StateMapping for CtMapping {
    fn from_common_with_prior(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
        prior_state: &DVector<f64>,
        prior_cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        reconstruct_with_prior(self, state, cov, prior_state, prior_cov)
    }

    fn to_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
        // CT[0,1,2,3] -> Common[0,1,2,3], z/vz = 0
        let ct_to_common = [0, 1, 2, 3];
        let mut cs = DVector::zeros(6);
        let mut cc = DMatrix::zeros(6, 6);
        for (ci, &si) in ct_to_common.iter().enumerate() {
            cs[ci] = state[si];
            for (cj, &sj) in ct_to_common.iter().enumerate() {
                cc[(ci, cj)] = cov[(si, sj)];
            }
        }
        // z-axis covariance
        cc[(4, 4)] = PLANAR_VERTICAL_PLACEHOLDER_VARIANCE;
        cc[(5, 5)] = PLANAR_VERTICAL_PLACEHOLDER_VARIANCE;
        (cs, cc)
    }

    fn from_common(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let ct_to_common = [0, 1, 2, 3];
        let mut ms = DVector::zeros(5);
        let mut mc = DMatrix::zeros(5, 5);
        for (ci, &si) in ct_to_common.iter().enumerate() {
            ms[si] = state[ci];
            for (cj, &sj) in ct_to_common.iter().enumerate() {
                mc[(si, sj)] = cov[(ci, cj)];
            }
        }
        // omega gets some initial covariance
        mc[(4, 4)] = TURN_RATE_RESET_VARIANCE;
        (ms, mc)
    }

    fn model_dim(&self) -> usize {
        5
    }
}

/// Mapping for CTRV with a vertical channel (7D <-> 6D), the turn mode of the
/// library presets.
///
/// Model state: `[x, y, theta, v, omega, z, vz]` — the planar CTRV state
/// followed by the [`VerticalCv`] channel.
/// Common:      `[x, vx, y, vy, z, vz]`
///
/// The horizontal components map exactly as in [`CtrvMapping`]; `z` and `vz`
/// are carried through unchanged in both directions, with their variances
/// and their cross-covariances with the horizontal components propagated by
/// the same Jacobian. `from_common` re-creates `omega = 0` with variance 1
/// (initialisation only); `from_common_with_prior` carries the mode's own ω
/// by the conditional rule of
/// [`StateMapping::from_common_with_prior`], linearised at the prior.
pub struct CtrvVerticalMapping;

/// Common state and `6 × 7` Jacobian of a vertical-CTRV estimate.
fn ctrv_vertical_to_common(state: &DVector<f64>) -> (DVector<f64>, DMatrix<f64>) {
    let (mut cs, mut j) = ctrv_horizontal_to_common(state, 7);
    cs[4] = state[5];
    cs[5] = state[6];
    j[(4, 5)] = 1.0;
    j[(5, 6)] = 1.0;
    (cs, j)
}

/// Vertical-CTRV state (ω zero) and `7 × 6` Jacobian of a common estimate.
fn ctrv_vertical_from_common(state: &DVector<f64>) -> (DVector<f64>, DMatrix<f64>) {
    let (mut ms, mut j) = ctrv_horizontal_from_common(state, 7);
    ms[5] = state[4];
    ms[6] = state[5];
    j[(5, 4)] = 1.0;
    j[(6, 5)] = 1.0;
    (ms, j)
}

impl AugmentedForm for CtrvVerticalMapping {
    fn to_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let (cs, j) = ctrv_vertical_to_common(state);
        let ja = with_omega_row(&j, CTRV_OMEGA_INDEX);
        let mut aug = DVector::zeros(COMMON + 1);
        aug.rows_mut(0, COMMON).copy_from(&cs);
        aug[COMMON] = state[CTRV_OMEGA_INDEX];
        (aug, &ja * cov * ja.transpose())
    }

    fn from_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let common = state.rows(0, COMMON).clone_owned();
        let (mut ms, j) = ctrv_vertical_from_common(&common);
        ms[CTRV_OMEGA_INDEX] = state[COMMON];
        let jb = with_omega_column(&j, CTRV_OMEGA_INDEX);
        (ms, &jb * cov * jb.transpose())
    }
}

impl StateMapping for CtrvVerticalMapping {
    fn to_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
        let (cs, j) = ctrv_vertical_to_common(state);
        let cc = &j * cov * j.transpose();
        (cs, cc)
    }

    fn from_common(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        if !speed_identifiable(state, cov) {
            return ctrv_isotropic_birth(state, cov, true);
        }
        let (ms, j) = ctrv_vertical_from_common(state);
        let mut mc = &j * cov * j.transpose();
        mc[(4, 4)] = TURN_RATE_RESET_VARIANCE;
        (ms, mc)
    }

    fn from_common_with_prior(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
        prior_state: &DVector<f64>,
        prior_cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        ctrv_reconstruct_with_prior(self, true, state, cov, prior_state, prior_cov)
    }

    fn model_dim(&self) -> usize {
        7
    }
}

/// Model components of [`CtVerticalMapping`]'s state that form the common
/// state, in common order: `[x, vx, y, vy, z, vz]` ← model `[0, 1, 2, 3, 5, 6]`.
const CT_VERTICAL_COMMON_INDICES: [usize; 6] = [0, 1, 2, 3, 5, 6];

/// Index of ω in [`CtVerticalMapping`]'s state.
const CT_VERTICAL_OMEGA_INDEX: usize = 4;

/// Marginal of the listed model components: `out[i] = state[idx[i]]`, with
/// the matching covariance block.
fn gather_components(
    state: &DVector<f64>,
    cov: &DMatrix<f64>,
    idx: &[usize],
) -> (DVector<f64>, DMatrix<f64>) {
    let n = idx.len();
    let s = DVector::from_iterator(n, idx.iter().map(|&i| state[i]));
    let c = DMatrix::from_fn(n, n, |r, k| cov[(idx[r], idx[k])]);
    (s, c)
}

/// Inverse of [`gather_components`] into a `dim`-dimensional state:
/// `out[idx[i]] = state[i]`, every other component and covariance entry zero.
fn scatter_components(
    state: &DVector<f64>,
    cov: &DMatrix<f64>,
    idx: &[usize],
    dim: usize,
) -> (DVector<f64>, DMatrix<f64>) {
    let mut s = DVector::zeros(dim);
    let mut c = DMatrix::zeros(dim, dim);
    for (ci, &si) in idx.iter().enumerate() {
        s[si] = state[ci];
        for (cj, &sj) in idx.iter().enumerate() {
            c[(si, sj)] = cov[(ci, cj)];
        }
    }
    (s, c)
}

/// Mapping for the coordinated turn with a vertical channel (7D <-> 6D), the
/// CT mode of the four-mode preset.
///
/// Model state: `[x, vx, y, vy, omega, z, vz]` — the planar CT state followed
/// by the [`VerticalCv`] channel.
/// Common:      `[x, vx, y, vy, z, vz]`
///
/// The model state contains every common component, so `to_common` is the
/// exact marginal and `from_common` places the common moments back
/// unchanged. `from_common` re-creates `omega = 0` with variance 1 and zero
/// cross-covariance (initialisation only); `from_common_with_prior` carries
/// the mode's own ω by the conditional rule of
/// [`StateMapping::from_common_with_prior`].
pub struct CtVerticalMapping;

/// CT-vertical model components in `[common; extra]` order.
const CT_VERTICAL_AUGMENTED_ORDER: [usize; 7] = [0, 1, 2, 3, 5, 6, 4];

impl AugmentedForm for CtVerticalMapping {
    fn to_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        gather_components(state, cov, &CT_VERTICAL_AUGMENTED_ORDER)
    }

    fn from_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        scatter_components(state, cov, &CT_VERTICAL_AUGMENTED_ORDER, 7)
    }
}

impl StateMapping for CtVerticalMapping {
    fn from_common_with_prior(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
        prior_state: &DVector<f64>,
        prior_cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        reconstruct_with_prior(self, state, cov, prior_state, prior_cov)
    }

    fn to_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
        gather_components(state, cov, &CT_VERTICAL_COMMON_INDICES)
    }

    fn from_common(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let (ms, mut mc) = scatter_components(state, cov, &CT_VERTICAL_COMMON_INDICES, 7);
        mc[(CT_VERTICAL_OMEGA_INDEX, CT_VERTICAL_OMEGA_INDEX)] = TURN_RATE_RESET_VARIANCE;
        (ms, mc)
    }

    fn model_dim(&self) -> usize {
        7
    }
}

/// Mapping for BallisticReentry (7D <-> 6D).
///
/// Reentry state: `[x, vx, y, vy, z, vz, beta]`
/// Common:        `[x, vx, y, vy, z, vz]`
///
/// The reentry layout is the common 6D layout with β appended, so
/// `to_common` drops the β row/column and `from_common` appends β — the
/// [`CaMapping`] drop/append pattern, except the appended component gets a
/// configurable physical value instead of zero (a zero β would sit below
/// any sensible `beta_floor`) and a wide prior variance.
///
/// Shipped so a boost(CA)/reentry two-mode bank is composable through the
/// public [`ImmConfig`] today (design Decision 6 of the
/// `orbital-ballistic-filter-models` change); the built-in presets are
/// deliberately not extended — see [`ImmConfig::cv_ca_ctrv_ct`].
pub struct Reentry7Mapping {
    /// β installed when projecting common → model space (kg/m²).
    pub beta_init: f64,
    /// Variance installed on the appended β row/col ((kg/m²)²).
    pub beta_var: f64,
}

impl Reentry7Mapping {
    /// Create a mapping with the given β initialization and prior variance.
    pub fn new(beta_init: f64, beta_var: f64) -> Self {
        Self {
            beta_init,
            beta_var,
        }
    }
}

impl Default for Reentry7Mapping {
    /// β = 1000 kg/m² with a (1000 kg/m²)² prior variance — wide over the
    /// ~[50, 10000] kg/m² a-priori band of design Decision 6.
    fn default() -> Self {
        Self::new(1000.0, 1.0e6)
    }
}

/// The reentry layout is already `[common; β]`.
impl AugmentedForm for Reentry7Mapping {
    fn to_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        (state.clone(), cov.clone())
    }

    fn from_augmented(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        (state.clone(), cov.clone())
    }
}

impl StateMapping for Reentry7Mapping {
    /// Carries the mode's own β by the conditional rule of
    /// [`StateMapping::from_common_with_prior`];
    /// `from_common` re-creates `beta_init` (initialisation only).
    fn from_common_with_prior(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
        prior_state: &DVector<f64>,
        prior_cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        reconstruct_with_prior(self, state, cov, prior_state, prior_cov)
    }

    fn to_common(&self, state: &DVector<f64>, cov: &DMatrix<f64>) -> (DVector<f64>, DMatrix<f64>) {
        // The first six model components ARE the common layout: truncate β.
        let cs = DVector::from_column_slice(&state.as_slice()[..6]);
        let cc = cov.view((0, 0), (6, 6)).clone_owned();
        (cs, cc)
    }

    fn from_common(
        &self,
        state: &DVector<f64>,
        cov: &DMatrix<f64>,
    ) -> (DVector<f64>, DMatrix<f64>) {
        let mut ms = DVector::zeros(7);
        let mut mc = DMatrix::zeros(7, 7);
        ms.rows_mut(0, 6).copy_from(state);
        mc.view_mut((0, 0), (6, 6)).copy_from(cov);
        // Appended β: configured init with a wide prior so the appended mode
        // isn't degenerate (CaMapping pattern).
        ms[6] = self.beta_init;
        mc[(6, 6)] = self.beta_var;
        (ms, mc)
    }

    fn model_dim(&self) -> usize {
        7
    }
}

// ---------------------------------------------------------------------------
// Leaf filter abstraction
// ---------------------------------------------------------------------------

/// The predict/update contract plus state accessors **and mutators** that the
/// IMM bank requires of a model-conditioned leaf filter.
///
/// Implemented for [`ExtendedKalmanFilter`], [`UnscentedKalmanFilter`], and
/// [`CubatureKalmanFilter`] — the three already share this surface, so the
/// impls are pure delegation. Mutators are mandatory, not optional: the
/// interaction step mixes states across modes and writes the result back
/// into each leaf.
pub trait LeafFilter: Send + Sync {
    /// Model-conditioned predict step.
    fn predict(&mut self, model: &dyn MotionModel, dt: f64);
    /// Linear measurement update.
    ///
    /// Returns the same [`UpdateOutcome`] diagnostics as the inherent
    /// `update_linear` methods, keeping the leaf trait signature-parallel
    /// with them (per-mode NIS stays reachable through the trait). The IMM's
    /// own likelihood math does not consume it.
    fn update_linear(
        &mut self,
        z: &DVector<f64>,
        h: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) -> UpdateOutcome;
    /// Current state estimate.
    fn x(&self) -> &DVector<f64>;
    /// Current covariance estimate.
    fn p(&self) -> &DMatrix<f64>;
    /// Overwrite the state estimate (interaction mix-back).
    fn set_x(&mut self, x: DVector<f64>);
    /// Overwrite the covariance estimate (interaction mix-back).
    fn set_p(&mut self, p: DMatrix<f64>);
}

impl LeafFilter for ExtendedKalmanFilter {
    fn predict(&mut self, model: &dyn MotionModel, dt: f64) {
        ExtendedKalmanFilter::predict(self, model, dt)
    }
    fn update_linear(
        &mut self,
        z: &DVector<f64>,
        h: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) -> UpdateOutcome {
        ExtendedKalmanFilter::update_linear(self, z, h, r)
    }
    fn x(&self) -> &DVector<f64> {
        &self.x
    }
    fn p(&self) -> &DMatrix<f64> {
        &self.p
    }
    fn set_x(&mut self, x: DVector<f64>) {
        self.x = x;
    }
    fn set_p(&mut self, p: DMatrix<f64>) {
        self.p = p;
    }
}

impl LeafFilter for UnscentedKalmanFilter {
    fn predict(&mut self, model: &dyn MotionModel, dt: f64) {
        UnscentedKalmanFilter::predict(self, model, dt)
    }
    fn update_linear(
        &mut self,
        z: &DVector<f64>,
        h: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) -> UpdateOutcome {
        UnscentedKalmanFilter::update_linear(self, z, h, r)
    }
    fn x(&self) -> &DVector<f64> {
        &self.x
    }
    fn p(&self) -> &DMatrix<f64> {
        &self.p
    }
    fn set_x(&mut self, x: DVector<f64>) {
        self.x = x;
    }
    fn set_p(&mut self, p: DMatrix<f64>) {
        self.p = p;
    }
}

impl LeafFilter for CubatureKalmanFilter {
    fn predict(&mut self, model: &dyn MotionModel, dt: f64) {
        CubatureKalmanFilter::predict(self, model, dt)
    }
    fn update_linear(
        &mut self,
        z: &DVector<f64>,
        h: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) -> UpdateOutcome {
        CubatureKalmanFilter::update_linear(self, z, h, r)
    }
    fn x(&self) -> &DVector<f64> {
        &self.x
    }
    fn p(&self) -> &DMatrix<f64> {
        &self.p
    }
    fn set_x(&mut self, x: DVector<f64>) {
        self.x = x;
    }
    fn set_p(&mut self, p: DMatrix<f64>) {
        self.p = p;
    }
}

/// Selects which concrete filter the IMM bank instantiates for every mode.
///
/// `Ekf` is the default: an `ImmFilter` built via [`ImmFilter::new`] is
/// bit-identical to one built via [`ImmFilter::with_leaf_kind`] with
/// `ImmLeafKind::Ekf` from the same configuration and initial estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImmLeafKind {
    /// Extended Kalman Filter (Jacobian linearization). Default.
    #[default]
    Ekf,
    /// Unscented Kalman Filter (constructed with [`UkfParams::default`]).
    Ukf,
    /// Cubature Kalman Filter (parameter-free).
    Ckf,
}

/// Construct a boxed leaf of the requested kind from a common `(x, p)`.
///
/// `Ukf` uses [`UkfParams::default`]; UKF tuning is intentionally not
/// surfaced through the IMM API (CKF, the motivating leaf, is
/// parameter-free).
fn make_leaf(kind: ImmLeafKind, x: DVector<f64>, p: DMatrix<f64>) -> Box<dyn LeafFilter> {
    match kind {
        ImmLeafKind::Ekf => Box::new(ExtendedKalmanFilter::new(x, p)),
        ImmLeafKind::Ukf => Box::new(UnscentedKalmanFilter::new(x, p, UkfParams::default())),
        ImmLeafKind::Ckf => Box::new(CubatureKalmanFilter::new(x, p)),
    }
}

// ---------------------------------------------------------------------------
// IMM Configuration
// ---------------------------------------------------------------------------

/// Configuration for an Interacting Multiple Model filter.
pub struct ImmConfig {
    /// Motion models (one per mode).
    pub models: Vec<Box<dyn MotionModel>>,
    /// State mappings (one per mode, model <-> common space).
    pub mappings: Vec<Box<dyn StateMapping>>,
    /// Markov transition probability matrix (N x N, rows sum to 1): entry
    /// `π_ij` is the probability of switching from mode `i` to mode `j`
    /// during one prediction. It is applied once per prediction, whatever
    /// the elapsed time `dt`, and a measurement update applies none. How the
    /// matrix should depend on `dt` is left unspecified by `imm-estimation`
    /// (to be decided with the preset and process-noise study).
    pub transition_matrix: DMatrix<f64>,
    /// Initial mode probabilities (N-vector, sums to 1).
    pub initial_mode_probabilities: DVector<f64>,
}

impl ImmConfig {
    /// Validate the configuration. Returns an error message if invalid.
    ///
    /// A configuration is rejected when any of the following holds:
    ///
    /// - it has no models;
    /// - the number of mappings, the length of the initial mode-probability
    ///   vector, or the transition-matrix shape (`N x N`) disagrees with the
    ///   number of models;
    /// - any transition-matrix entry is non-finite (NaN or ±∞) or negative —
    ///   the error names the offending row and column;
    /// - any transition-matrix row does not sum to one within `1e-6`;
    /// - any initial mode probability is non-finite or negative — the error
    ///   names the offending index;
    /// - the initial mode probabilities do not sum to one within `1e-6`;
    /// - a model's state dimension disagrees with its mapping's model
    ///   dimension.
    ///
    /// The entry checks run before the sum checks, so a NaN entry (which
    /// fails every comparison) or negative mass in a row that still sums to
    /// one is rejected. Every library preset passes validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use nalgebra::DMatrix;
    /// use thresh_filter::imm::ImmConfig;
    ///
    /// let mut config = ImmConfig::cv_ca(1.0, 1.0);
    /// assert!(config.validate().is_ok());
    ///
    /// // Row 0 sums to one but carries negative probability mass.
    /// config.transition_matrix = DMatrix::from_row_slice(2, 2, &[1.2, -0.2, 0.05, 0.95]);
    /// let err = config.validate().unwrap_err();
    /// assert!(err.contains("transition matrix entry (0, 1)"));
    /// ```
    pub fn validate(&self) -> Result<(), String> {
        let n = self.models.len();
        if n == 0 {
            return Err("No models provided".into());
        }
        if self.mappings.len() != n {
            return Err(format!(
                "Number of mappings ({}) must match number of models ({n})",
                self.mappings.len()
            ));
        }
        if self.initial_mode_probabilities.len() != n {
            return Err(format!(
                "Mode probability vector length ({}) must match number of models ({n})",
                self.initial_mode_probabilities.len()
            ));
        }
        if self.transition_matrix.nrows() != n || self.transition_matrix.ncols() != n {
            return Err(format!(
                "TPM dimensions ({}x{}) must be {n}x{n}",
                self.transition_matrix.nrows(),
                self.transition_matrix.ncols()
            ));
        }

        // Reject non-finite or negative probabilities before the sum checks:
        // NaN fails every comparison, and negative mass can still sum to one.
        // The half-open range [0, ∞) excludes NaN and both infinities.
        let is_probability = |v: f64| (0.0..f64::INFINITY).contains(&v);
        if let Some((i, j)) = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .find(|&(i, j)| !is_probability(self.transition_matrix[(i, j)]))
        {
            return Err(format!(
                "transition matrix entry ({i}, {j}) is {}; entries must be finite and non-negative",
                self.transition_matrix[(i, j)]
            ));
        }
        if let Some(i) = self
            .initial_mode_probabilities
            .iter()
            .position(|&p| !is_probability(p))
        {
            return Err(format!(
                "initial mode probability {i} is {}; probabilities must be finite and non-negative",
                self.initial_mode_probabilities[i]
            ));
        }

        // Check TPM rows sum to 1
        for i in 0..n {
            let row_sum: f64 = (0..n).map(|j| self.transition_matrix[(i, j)]).sum();
            if (row_sum - 1.0).abs() > 1e-6 {
                return Err(format!("TPM row {i} sums to {row_sum}, expected 1.0"));
            }
        }

        // Check mode probabilities sum to 1
        let prob_sum: f64 = self.initial_mode_probabilities.iter().copied().sum();
        if (prob_sum - 1.0).abs() > 1e-6 {
            return Err(format!(
                "Initial mode probabilities sum to {prob_sum}, expected 1.0"
            ));
        }

        // Check model dims match mapping dims
        for (i, (model, mapping)) in self.models.iter().zip(self.mappings.iter()).enumerate() {
            if model.state_dim() != mapping.model_dim() {
                return Err(format!(
                    "Model {i} state_dim ({}) doesn't match mapping model_dim ({})",
                    model.state_dim(),
                    mapping.model_dim()
                ));
            }
        }

        Ok(())
    }

    /// 2-model CV + CA configuration.
    ///
    /// TPM: `[[0.95, 0.05], [0.05, 0.95]]`, uniform initial mode probabilities.
    pub fn cv_ca(sigma_a: f64, sigma_j: f64) -> Self {
        Self {
            models: vec![
                Box::new(ConstantVelocity::new(sigma_a)),
                Box::new(ConstantAcceleration::new(sigma_j)),
            ],
            mappings: vec![Box::new(CvMapping), Box::new(CaMapping)],
            transition_matrix: DMatrix::from_row_slice(2, 2, &[0.95, 0.05, 0.05, 0.95]),
            initial_mode_probabilities: DVector::from_column_slice(&[0.5, 0.5]),
        }
    }

    /// 2-model CV + CTRV configuration.
    ///
    /// The CTRV mode is the 3-D turn model: planar CTRV plus a vertical
    /// nearly-constant-velocity channel ([`VerticalCv`]), mapped by
    /// [`CtrvVerticalMapping`] so the mode carries its own altitude and climb
    /// rate into the common state. The vertical white-noise acceleration σ_z
    /// equals the CV mode's `sigma_a`, so both modes share identical vertical
    /// dynamics and vertical data cannot create spurious evidence between
    /// them.
    ///
    /// TPM: `[[0.95, 0.05], [0.05, 0.95]]`, uniform initial mode probabilities.
    pub fn cv_ctrv(sigma_a: f64, sigma_v: f64, sigma_omega: f64) -> Self {
        Self {
            models: vec![
                Box::new(ConstantVelocity::new(sigma_a)),
                Box::new(VerticalCv::new(Ctrv::new(sigma_v, sigma_omega), sigma_a)),
            ],
            mappings: vec![Box::new(CvMapping), Box::new(CtrvVerticalMapping)],
            transition_matrix: DMatrix::from_row_slice(2, 2, &[0.95, 0.05, 0.05, 0.95]),
            initial_mode_probabilities: DVector::from_column_slice(&[0.5, 0.5]),
        }
    }

    /// 4-model CV + CA + CTRV + CT configuration.
    ///
    /// The CTRV and CT modes are the 3-D turn models: each planar model plus
    /// a vertical nearly-constant-velocity channel ([`VerticalCv`]), mapped by
    /// [`CtrvVerticalMapping`] and [`CtVerticalMapping`]. Their vertical
    /// white-noise acceleration σ_z equals the CV mode's `sigma_a`, so the CV
    /// and turn modes share identical vertical dynamics. The CA mode keeps its
    /// own constant-acceleration vertical model.
    ///
    /// TPM: 0.90 self-transition, ~0.033 cross-transition.
    ///
    /// Decision 6 deferral (`orbital-ballistic-filter-models`): this bank is
    /// deliberately **not** extended with the orbital/reentry models — it is
    /// index-aligned with `MotionModeLabel` (`thresh-core/src/motion_mode.rs`)
    /// and the `learned-imm` classifier hard-requires exactly these four
    /// modes (`NUM_MODES` guard). The classifier contract is this four-mode
    /// order and its `(1, 10, 13)` feature window (`test-data/models/MODEL_CARD.md`);
    /// the checked-in ONNX model is a random-weight stub that exercises that
    /// contract, not a trained classifier. Appending modes would break the contract. Compose
    /// e.g. a boost(CA)/reentry bank manually via [`Reentry7Mapping`] and a
    /// custom [`ImmConfig`] instead.
    pub fn cv_ca_ctrv_ct(sigma_a: f64, sigma_j: f64, sigma_v: f64, sigma_omega: f64) -> Self {
        let cross = (1.0 - 0.90) / 3.0; // ~0.0333
        #[rustfmt::skip]
        let tpm = DMatrix::from_row_slice(4, 4, &[
            0.90, cross, cross, cross,
            cross, 0.90, cross, cross,
            cross, cross, 0.90, cross,
            cross, cross, cross, 0.90,
        ]);
        Self {
            models: vec![
                Box::new(ConstantVelocity::new(sigma_a)),
                Box::new(ConstantAcceleration::new(sigma_j)),
                Box::new(VerticalCv::new(Ctrv::new(sigma_v, sigma_omega), sigma_a)),
                Box::new(VerticalCv::new(
                    CoordinatedTurn::new(sigma_v, sigma_omega),
                    sigma_a,
                )),
            ],
            mappings: vec![
                Box::new(CvMapping),
                Box::new(CaMapping),
                Box::new(CtrvVerticalMapping),
                Box::new(CtVerticalMapping),
            ],
            transition_matrix: tpm,
            initial_mode_probabilities: DVector::from_column_slice(&[0.25, 0.25, 0.25, 0.25]),
        }
    }
}

// ---------------------------------------------------------------------------
// Mode-probability mathematics (shared by interaction, update and combine)
// ---------------------------------------------------------------------------

/// Predicted mode probabilities `c_j = Σ_i π_ij μ_i`.
fn predicted_probabilities(pi: &DMatrix<f64>, mu: &DVector<f64>) -> DVector<f64> {
    pi.transpose() * mu
}

/// Conditional mixing weights `μ_i|j = π_ij μ_i / c_j` (rows `i`, columns
/// `j`) for every destination with `c_j > 0`, however small; the column of a
/// destination with `c_j = 0` is zero. No threshold other than zero is used.
fn mixing_weights(pi: &DMatrix<f64>, mu: &DVector<f64>, c: &DVector<f64>) -> DMatrix<f64> {
    let n = mu.len();
    DMatrix::from_fn(n, n, |i, j| {
        if c[j] > 0.0 {
            pi[(i, j)] * mu[i] / c[j]
        } else {
            0.0
        }
    })
}

/// Moment match `x = Σ w_k x_k`, `P = Σ w_k [P_k + (x_k − x)(x_k − x)ᵀ]` of
/// common-state estimates. An exactly-zero weight is skipped, so a mode
/// with zero weight cannot affect the result whatever its estimate holds;
/// a non-finite weight is not skipped and makes the result non-finite.
fn moment_match(
    estimates: &[(DVector<f64>, DMatrix<f64>)],
    weights: impl Iterator<Item = f64> + Clone,
) -> (DVector<f64>, DMatrix<f64>) {
    let mut mean: DVector<f64> = DVector::zeros(COMMON_STATE_DIM);
    for ((x, _), w) in estimates.iter().zip(weights.clone()) {
        if w != 0.0 {
            mean += x * w;
        }
    }
    let mut cov: DMatrix<f64> = DMatrix::zeros(COMMON_STATE_DIM, COMMON_STATE_DIM);
    for ((x, p), w) in estimates.iter().zip(weights) {
        if w != 0.0 {
            let delta = x - &mean;
            cov += (p + &delta * delta.transpose()) * w;
        }
    }
    (mean, cov)
}

/// Cholesky factor `M = L Lᵀ` whose diagonal is finite and strictly
/// positive: `M` is positive definite to float64 working precision.
fn positive_definite_factor(m: &DMatrix<f64>) -> Option<Cholesky<f64, Dyn>> {
    let factor = Cholesky::new(m.clone())?;
    let l = factor.l_dirty();
    (0..m.nrows())
        .all(|i| l[(i, i)].is_finite() && l[(i, i)] > 0.0)
        .then_some(factor)
}

/// Whether a measurement is usable (`imm-estimation`, "Mode usability"): its
/// components and its covariance `R` are finite and `R` has a Cholesky
/// factor with a positive diagonal.
fn measurement_is_usable(z: &DVector<f64>, r: &DMatrix<f64>) -> bool {
    z.iter().all(|v| v.is_finite())
        && r.iter().all(|v| v.is_finite())
        && positive_definite_factor(r).is_some()
}

/// Gaussian log-likelihood of an innovation `y` with innovation covariance
/// `S` (`imm-estimation`, "Model-conditioned log-likelihood"):
/// `ℓ = −½ (m ln 2π + 2 Σ ln L_ii + yᵀ S⁻¹ y)` with `S = L Lᵀ`.
///
/// It is evaluated in log space from the Cholesky factor, without forming
/// the linear likelihood or the determinant, so a positive-definite `S`
/// whose determinant is below the float64 range still has a finite
/// log-likelihood. Returns `None` when `S` has no Cholesky factor with a
/// positive diagonal, or when `ℓ` is not finite: the mode is then not
/// usable for the update.
///
/// ```
/// use nalgebra::{DMatrix, DVector};
/// use thresh_filter::imm::innovation_log_likelihood;
///
/// let ll = innovation_log_likelihood(&DVector::zeros(3), &(DMatrix::identity(3, 3) * 1e-110));
/// assert!((ll.unwrap() - 377.16972474440354).abs() < 1e-9);
/// assert!(innovation_log_likelihood(&DVector::zeros(1), &DMatrix::from_element(1, 1, -1.0)).is_none());
/// ```
pub fn innovation_log_likelihood(y: &DVector<f64>, s: &DMatrix<f64>) -> Option<f64> {
    let factor = positive_definite_factor(s)?;
    let l = factor.l_dirty();
    let log_det = 2.0 * (0..s.nrows()).map(|i| l[(i, i)].ln()).sum::<f64>();
    let maha = y.dot(&factor.solve(y));
    let m = y.len() as f64;
    let ll = -0.5 * (m * (2.0 * std::f64::consts::PI).ln() + log_det + maha);
    ll.is_finite().then_some(ll)
}

/// Panic unless `floor` is finite and `0 ≤ floor < 1/n` (`imm-estimation`,
/// "Mode-probability floor"). Called before an update modifies the bank.
fn validate_floor(floor: f64, n: usize) {
    let bound = 1.0 / n as f64;
    assert!(
        floor.is_finite() && floor >= 0.0 && floor < bound,
        "mode_probability_floor {floor} must be finite and satisfy 0 ≤ floor < 1/N = {bound} \
         for a bank of N = {n} modes"
    );
}

/// Strict mode-probability floor by water-filling (`imm-estimation`,
/// "Strict mode-probability floor").
///
/// Every active mode ends with probability at least `floor`. The smallest
/// set of lowest active modes is pinned at exactly `floor`, raising the
/// lowest first; the other active modes keep the ratios of their exact
/// posteriors and are scaled to sum to one with the pinned ones. Inactive
/// modes stay at zero, and an active mode whose exact posterior underflowed
/// to zero is pinned. A zero floor returns the exact posterior unchanged.
///
/// Precondition: `0 ≤ floor < 1/N` ([`validate_floor`]) and at least one
/// active mode with positive posterior, as [`analytic_mode_posterior`]
/// guarantees, so the pinned set never exhausts the active modes.
fn apply_strict_floor(posterior: DVector<f64>, active: &[bool], floor: f64) -> DVector<f64> {
    if floor == 0.0 {
        return posterior;
    }
    let mut order: Vec<usize> = (0..posterior.len()).filter(|&j| active[j]).collect();
    order.sort_by(|&a, &b| posterior[a].total_cmp(&posterior[b]));
    let pinned = pinned_count(&posterior, &order, floor);
    let free_mass: f64 = order[pinned..].iter().map(|&j| posterior[j]).sum();
    let scale = (1.0 - floor * pinned as f64) / free_mass;
    let mut floored = DVector::zeros(posterior.len());
    for &j in &order[..pinned] {
        floored[j] = floor;
    }
    for &j in &order[pinned..] {
        floored[j] = posterior[j] * scale;
    }
    floored
}

/// Smallest number `k` of lowest active modes (in ascending `order`) to pin
/// at `floor` so that every remaining active mode, rescaled to the remaining
/// mass `1 − k·floor`, is at least `floor`.
fn pinned_count(posterior: &DVector<f64>, order: &[usize], floor: f64) -> usize {
    (0..order.len())
        .find(|&k| {
            let free: f64 = order[k..].iter().map(|&j| posterior[j]).sum();
            free > 0.0 && posterior[order[k]] * (1.0 - floor * k as f64) / free >= floor
        })
        .unwrap_or(order.len())
}

/// Exact Bayes mode-probability posterior over the active modes,
/// `μ⁺_j = c_j exp(ℓ_j) / Σ_k c_k exp(ℓ_k)` (`imm-estimation`, "Analytic
/// mode-probability posterior").
///
/// A mode is active when its predicted probability `c_j` is positive and its
/// log-likelihood `ℓ_j` is finite; every other mode gets exactly zero,
/// whatever its log-likelihood. The evaluation is in log space: each active
/// log-likelihood is shifted by the largest active one before `ln c_j` is
/// added, and the weights are normalised by log-sum-exp in the shifted
/// coordinates, so the predicted probabilities survive at any finite
/// log-likelihood magnitude and the result sums to one. Exactness is
/// relative to the given log-likelihoods.
///
/// Returns `None` when no mode is active.
///
/// ```
/// use nalgebra::DVector;
/// use thresh_filter::imm::analytic_mode_posterior;
///
/// let c = DVector::from_column_slice(&[0.6, 0.4]);
/// let mu = analytic_mode_posterior(&c, &[-1e16, -1e16 - 2.0]).unwrap();
/// assert!((mu[0] - 0.9172430971043682).abs() < 1e-12);
/// ```
pub fn analytic_mode_posterior(
    predicted: &DVector<f64>,
    log_likelihoods: &[f64],
) -> Option<DVector<f64>> {
    let active = |j: usize| predicted[j] > 0.0 && log_likelihoods[j].is_finite();
    let n = predicted.len();
    let max_active = (0..n)
        .filter(|&j| active(j))
        .map(|j| log_likelihoods[j])
        .fold(f64::NEG_INFINITY, f64::max);
    if max_active == f64::NEG_INFINITY {
        return None;
    }
    let log_weights: Vec<f64> = (0..n)
        .map(|j| {
            if active(j) {
                (log_likelihoods[j] - max_active) + predicted[j].ln()
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let max_weight = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let weights = DVector::from_iterator(n, log_weights.iter().map(|lw| (lw - max_weight).exp()));
    let sum = weights.sum();
    Some(weights / sum)
}

// ---------------------------------------------------------------------------
// Model-conditioned filter
// ---------------------------------------------------------------------------

/// A single model-conditioned filter within the IMM bank.
pub struct ModelConditionedFilter {
    /// The leaf filter for this mode (EKF / UKF / CKF, chosen at bank
    /// construction). Handles both linear and nonlinear models.
    pub leaf: Box<dyn LeafFilter>,
    /// The motion model for this mode.
    pub model: Box<dyn MotionModel>,
    /// State mapping between model-native and common space.
    pub mapping: Box<dyn StateMapping>,
}

/// A usable mode's predicted common-state estimate and log-likelihood for
/// one measurement update.
struct ModeLikelihood {
    x_common: DVector<f64>,
    p_common: DMatrix<f64>,
    log_likelihood: f64,
}

// ---------------------------------------------------------------------------
// IMM Filter
// ---------------------------------------------------------------------------

/// Interacting Multiple Model filter.
///
/// Maintains a bank of model-conditioned leaf filters and blends their
/// outputs using Bayesian mode probabilities updated at every measurement
/// step. The leaf kind is fixed at construction (see [`ImmFilter::new`] and
/// [`ImmFilter::with_leaf_kind`]).
pub struct ImmFilter {
    /// Bank of model-conditioned filters.
    pub filters: Vec<ModelConditionedFilter>,
    /// Mode probabilities in effect: the posterior after an update, or the
    /// predicted probabilities `c = Πᵀμ` after a prediction
    /// (`imm-estimation`, "Mode-probability propagation at prediction"). A
    /// measurement update uses them as its predicted probabilities and
    /// applies no transition, so `k` predictions without an update leave
    /// `(Πᵀ)ᵏ μ` in effect.
    pub mode_probabilities: DVector<f64>,
    /// Markov transition probability matrix, applied once per prediction
    /// whatever `dt` (see [`ImmConfig::transition_matrix`]); a measurement
    /// update applies none.
    pub transition_matrix: DMatrix<f64>,
    /// Strict minimum probability of every active mode after an update
    /// (`imm-estimation`, "Mode-probability floor"). Default 0, so the mode
    /// update is the exact Bayes posterior; the transition matrix's
    /// off-diagonal entries already prevent mode starvation. A positive
    /// floor `f` must satisfy `0 ≤ f < 1/N` for a bank of `N` modes, and is
    /// applied by water-filling: the lowest active modes are pinned at `f`
    /// and the others keep the ratios of their exact posteriors. An update
    /// with an out-of-range or non-finite floor panics.
    pub mode_probability_floor: f64,
    /// Leaf kind used for every mode, including the common-space update
    /// leaf. Owned by the filter instance, fixed at construction.
    pub leaf_kind: ImmLeafKind,
}

/// Result of a single IMM step.
pub struct ImmStepResult {
    /// Combined state estimate in common 6D space.
    pub state: DVector<f64>,
    /// Combined covariance in common 6D space.
    pub covariance: DMatrix<f64>,
    /// Updated mode probabilities.
    pub mode_probabilities: DVector<f64>,
    /// Index of the dominant (highest probability) mode.
    pub dominant_mode: usize,
}

/// Common-space state dimension `[x, vx, y, vy, z, vz]`.
const COMMON_STATE_DIM: usize = 6;

/// Length of the feature vector produced by [`project_filter_state`].
///
/// Six state components, six covariance-diagonal variances, then elapsed seconds.
pub const CLASSIFIER_FEATURE_DIM: usize = 2 * COMMON_STATE_DIM + 1;

/// Project an IMM common-space estimate into the fixed-length feature vector
/// consumed by the Track B IMM mode classifier.
///
/// The IMM `combine` step yields a 6D common state `[x, vx, y, vy, z, vz]` and
/// a 6×6 covariance. The feature is those six state components followed by the
/// six covariance-diagonal entries (variances), then `elapsed_seconds` since
/// the previous recorded measurement update — [`CLASSIFIER_FEATURE_DIM`]
/// (= 13) elements total. The first post-birth update uses zero elapsed time.
///
/// Acceleration is intentionally **not** fabricated here: the common space has
/// no acceleration component, and the downstream sequence model infers it from
/// the windowed state history. Only the leading 6 state entries and the leading
/// 6×6 covariance block are read, so larger inputs are tolerated; in debug
/// builds, smaller inputs trip an assertion.
///
/// # Panics
/// Panics if elapsed time is negative, nonfinite, or cannot fit in float32.
pub fn project_filter_state(
    state: &DVector<f64>,
    covariance: &DMatrix<f64>,
    elapsed_seconds: f64,
) -> Vec<f64> {
    assert!(
        elapsed_seconds >= 0.0 && (elapsed_seconds as f32).is_finite(),
        "classifier elapsed_seconds must be finite, nonnegative and fit float32"
    );
    debug_assert!(
        state.len() >= COMMON_STATE_DIM,
        "state has {} elements, need at least {COMMON_STATE_DIM}",
        state.len()
    );
    debug_assert!(
        covariance.nrows() >= COMMON_STATE_DIM && covariance.ncols() >= COMMON_STATE_DIM,
        "covariance is {}x{}, need at least {COMMON_STATE_DIM}x{COMMON_STATE_DIM}",
        covariance.nrows(),
        covariance.ncols()
    );
    let mut feature = Vec::with_capacity(CLASSIFIER_FEATURE_DIM);
    feature.extend((0..COMMON_STATE_DIM).map(|i| state[i]));
    feature.extend((0..COMMON_STATE_DIM).map(|i| covariance[(i, i)]));
    feature.push(elapsed_seconds);
    feature
}

impl ImmFilter {
    /// Create a new IMM filter from a configuration and initial
    /// state/covariance in common 6D space `[x, vx, y, vy, z, vz]`, using
    /// the default [`ImmLeafKind::Ekf`] leaf.
    ///
    /// Bit-identical to [`ImmFilter::with_leaf_kind`] with
    /// [`ImmLeafKind::Ekf`]. Existing call sites compile unchanged; the
    /// filtering behaviour is specified by the `imm-estimation` capability
    /// (see the crate README).
    ///
    /// # Panics
    ///
    /// Panics if `config` fails [`ImmConfig::validate`]; the panic message
    /// carries the validation error. Validate first to handle an invalid
    /// configuration without panicking.
    pub fn new(
        config: ImmConfig,
        initial_state: &DVector<f64>,
        initial_covariance: &DMatrix<f64>,
    ) -> Self {
        Self::with_leaf_kind(config, ImmLeafKind::Ekf, initial_state, initial_covariance)
    }

    /// Create a new IMM filter with an explicit leaf kind (EKF / UKF / CKF)
    /// for every mode. The kind is owned by the returned `ImmFilter` and
    /// also drives the common-space update leaf of every measurement update.
    ///
    /// # Panics
    ///
    /// Panics if `config` fails [`ImmConfig::validate`]; the panic message
    /// carries the validation error. Validate first to handle an invalid
    /// configuration without panicking.
    pub fn with_leaf_kind(
        config: ImmConfig,
        leaf_kind: ImmLeafKind,
        initial_state: &DVector<f64>,
        initial_covariance: &DMatrix<f64>,
    ) -> Self {
        config.validate().expect("Invalid ImmConfig");

        let n = config.models.len();
        let mode_probabilities = config.initial_mode_probabilities.clone();
        let transition_matrix = config.transition_matrix.clone();

        let mut models: Vec<_> = config.models.into_iter().collect();
        let mut mappings: Vec<_> = config.mappings.into_iter().collect();

        let mut filters = Vec::with_capacity(n);
        // Drain in reverse so we can pop efficiently, then reverse back
        models.reverse();
        mappings.reverse();
        for _ in 0..n {
            let model = models.pop().unwrap();
            let mapping = mappings.pop().unwrap();

            let (ms, mc) = mapping.from_common(initial_state, initial_covariance);
            let leaf = make_leaf(leaf_kind, ms, mc);
            filters.push(ModelConditionedFilter {
                leaf,
                model,
                mapping,
            });
        }

        Self {
            filters,
            mode_probabilities,
            transition_matrix,
            mode_probability_floor: 0.0,
            leaf_kind,
        }
    }

    /// Number of models in the filter bank.
    pub fn num_models(&self) -> usize {
        self.filters.len()
    }

    /// Run the full IMM cycle: a prediction ([`predict`](Self::predict)
    /// without its combination) followed by
    /// [`update_with_measurement`](Self::update_with_measurement), with
    /// identical results. The transition matrix is applied once, in the
    /// prediction, whatever `dt`.
    ///
    /// # Arguments
    /// * `dt` - Time step in seconds.
    /// * `z` - Measurement vector.
    /// * `h` - Observation matrix (maps common 6D state to measurement).
    /// * `r` - Measurement noise covariance.
    ///
    /// Returns the combined state, covariance, mode probabilities, and dominant mode index.
    ///
    /// # Panics
    ///
    /// Panics, before modifying the bank, if
    /// [`mode_probability_floor`](Self::mode_probability_floor) is not finite
    /// or lies outside `0 ≤ f < 1/N`.
    pub fn step(
        &mut self,
        dt: f64,
        z: &DVector<f64>,
        h: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) -> ImmStepResult {
        validate_floor(self.mode_probability_floor, self.num_models());
        self.interaction_step();
        self.predict_step(dt);
        self.update_with_measurement(z, h, r)
    }

    /// Interaction step: compute mixing probabilities, mix states/covariances
    /// in common space, then back-project to each model's native
    /// representation by [`StateMapping::from_common_with_prior`], with the
    /// mode's own pre-mixing estimate as the prior. A mode's components
    /// outside the common state (acceleration, turn rate, ballistic
    /// coefficient) are therefore carried, not re-created.
    pub fn interaction_step(&mut self) {
        let c = predicted_probabilities(&self.transition_matrix, &self.mode_probabilities);
        let weights = mixing_weights(&self.transition_matrix, &self.mode_probabilities, &c);
        let commons = self.common_estimates();
        for j in 0..self.num_models() {
            // A mode with c_j = 0 is excluded: it is not mixed and keeps its
            // own estimate, including its components outside the common
            // state (`imm-estimation`, "Zero-probability mode exclusion").
            if c[j] > 0.0 {
                let (mixed_state, mixed_cov) =
                    moment_match(&commons, weights.column(j).iter().copied());
                self.back_project_mixed(j, &mixed_state, &mixed_cov);
            }
        }
        // The predicted probabilities stay in effect until an update.
        self.mode_probabilities = c;
    }

    /// Every mode's estimate in the common state.
    fn common_estimates(&self) -> Vec<(DVector<f64>, DMatrix<f64>)> {
        self.filters
            .iter()
            .map(|f| f.mapping.to_common(f.leaf.x(), f.leaf.p()))
            .collect()
    }

    /// Back-project mode `j`'s mixed common moments to its own state,
    /// keeping its components outside the common state (its pre-mixing
    /// estimate is the prior of the conditional reconstruction).
    fn back_project_mixed(
        &mut self,
        j: usize,
        mixed_state: &DVector<f64>,
        mixed_cov: &DMatrix<f64>,
    ) {
        let f = &mut self.filters[j];
        let (ms, mc) =
            f.mapping
                .from_common_with_prior(mixed_state, mixed_cov, f.leaf.x(), f.leaf.p());
        f.leaf.set_x(ms);
        f.leaf.set_p(mc);
    }

    /// Run the interaction and prediction steps, leave the predicted mode
    /// probabilities `c = Πᵀμ` in effect, and return the predicted combined
    /// estimate: the moment match of the modes' predicted common-state
    /// estimates under `c` (`imm-estimation`, "Predicted combined
    /// estimate"). Call this before association so the tracker has the
    /// predicted combined estimate for gating.
    ///
    /// After calling this, the internal model-conditioned filters are in
    /// predicted (prior) state, ready for `update_with_measurement`. If no
    /// update follows (a coasted scan), the next prediction propagates the
    /// probabilities again. The transition matrix is applied once per
    /// prediction, whatever `dt`.
    pub fn predict(&mut self, dt: f64) -> (DVector<f64>, DMatrix<f64>) {
        self.interaction_step();
        self.predict_step(dt);
        self.combine()
    }

    /// Run the measurement update, mode probability update, and combination
    /// steps. The mode probabilities in effect are the update's predicted
    /// probabilities: after [`predict`](Self::predict) they are `c = Πᵀμ`;
    /// with no preceding prediction they are the last posterior. No
    /// transition is applied here.
    ///
    /// Returns the combined state, covariance, mode probabilities, and
    /// dominant mode index.
    ///
    /// # Panics
    ///
    /// Panics, before modifying the bank, if
    /// [`mode_probability_floor`](Self::mode_probability_floor) is not finite
    /// or lies outside `0 ≤ f < 1/N`.
    pub fn update_with_measurement(
        &mut self,
        z: &DVector<f64>,
        h: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) -> ImmStepResult {
        validate_floor(self.mode_probability_floor, self.num_models());
        let likelihoods = if measurement_is_usable(z, r) {
            self.mode_likelihoods(z, h, r)
        } else {
            (0..self.num_models()).map(|_| None).collect()
        };
        let log_likelihoods: Vec<f64> = likelihoods
            .iter()
            .map(|l| l.as_ref().map_or(f64::NEG_INFINITY, |l| l.log_likelihood))
            .collect();
        // With no usable mode of positive predicted probability, the update
        // changes nothing: every mode stays at its prediction (excluded ones
        // included) and c stays in effect (`imm-estimation`, "Updates with
        // unusable modes").
        if let Some(posterior) = analytic_mode_posterior(&self.mode_probabilities, &log_likelihoods)
        {
            self.update_usable_modes(&likelihoods, z, h, r);
            self.apply_posterior(posterior, &log_likelihoods);
        }
        self.step_result()
    }

    /// Model-conditioned prediction step.
    fn predict_step(&mut self, dt: f64) {
        for f in &mut self.filters {
            f.leaf.predict(f.model.as_ref(), dt);
        }
    }

    /// Each mode's predicted common-state estimate and log-likelihood for
    /// a usable measurement, or `None` when the mode is not usable (its
    /// innovation covariance is not positive definite, or its
    /// log-likelihood is not finite).
    fn mode_likelihoods(
        &self,
        z: &DVector<f64>,
        h: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) -> Vec<Option<ModeLikelihood>> {
        self.filters
            .iter()
            .map(|f| {
                let (x_common, p_common) = f.mapping.to_common(f.leaf.x(), f.leaf.p());
                let y = z - h * &x_common;
                let s = h * &p_common * h.transpose() + r;
                innovation_log_likelihood(&y, &s).map(|log_likelihood| ModeLikelihood {
                    x_common,
                    p_common,
                    log_likelihood,
                })
            })
            .collect()
    }

    /// Measurement-update every usable mode in common space, then
    /// back-project by `from_common_with_prior` with the predicted model
    /// estimate as the prior, so components outside the common state are
    /// carried and updated through their correlation. An unusable mode keeps
    /// its prediction. For a linear common-space `H` all leaf kinds reduce to
    /// the standard Kalman update; the temporary leaf follows the configured
    /// kind, and with the default EKF leaf its gain uses the same `S` as the
    /// log-likelihood. A usable mode's `S` has a Cholesky factor, and the EKF
    /// leaf solves with that factorisation, so its update cannot fail on it.
    /// A UKF or CKF leaf also factorises the mode's own covariance, and
    /// panics if that cannot be repaired.
    fn update_usable_modes(
        &mut self,
        likelihoods: &[Option<ModeLikelihood>],
        z: &DVector<f64>,
        h: &DMatrix<f64>,
        r: &DMatrix<f64>,
    ) {
        let leaf_kind = self.leaf_kind;
        for (f, likelihood) in self.filters.iter_mut().zip(likelihoods) {
            let Some(likelihood) = likelihood else {
                continue;
            };
            let mut common_leaf = make_leaf(
                leaf_kind,
                likelihood.x_common.clone(),
                likelihood.p_common.clone(),
            );
            common_leaf.update_linear(z, h, r);
            let (ms, mc) = f.mapping.from_common_with_prior(
                common_leaf.x(),
                common_leaf.p(),
                f.leaf.x(),
                f.leaf.p(),
            );
            f.leaf.set_x(ms);
            f.leaf.set_p(mc);
        }
    }

    /// Install the exact posterior over the active modes, after the
    /// configured strict floor. Active means a positive predicted
    /// probability (the probabilities in effect) and a finite
    /// log-likelihood.
    fn apply_posterior(&mut self, posterior: DVector<f64>, log_likelihoods: &[f64]) {
        let c = &self.mode_probabilities;
        let active: Vec<bool> = (0..c.len())
            .map(|j| c[j] > 0.0 && log_likelihoods[j].is_finite())
            .collect();
        self.mode_probabilities =
            apply_strict_floor(posterior, &active, self.mode_probability_floor);
    }

    /// The combined estimate under the probabilities in effect, with the
    /// dominant mode chosen by a total order, so a non-finite probability
    /// cannot make the selection panic.
    fn step_result(&self) -> ImmStepResult {
        let (state, covariance) = self.combine();
        let dominant_mode = self
            .mode_probabilities
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i);
        ImmStepResult {
            state,
            covariance,
            mode_probabilities: self.mode_probabilities.clone(),
            dominant_mode,
        }
    }

    /// Combine model-conditioned estimates into a single output in common 6D space.
    pub fn combine(&self) -> (DVector<f64>, DMatrix<f64>) {
        moment_match(
            &self.common_estimates(),
            self.mode_probabilities.iter().copied(),
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_filter_state_has_state_then_cov_diag() {
        let state = DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut cov = DMatrix::zeros(6, 6);
        for i in 0..6 {
            cov[(i, i)] = (i as f64 + 1.0) * 10.0; // 10, 20, ..., 60
        }
        // Off-diagonal entries must be ignored.
        cov[(0, 1)] = 999.0;
        cov[(3, 4)] = -999.0;

        let feature = project_filter_state(&state, &cov, 0.3);
        assert_eq!(feature.len(), CLASSIFIER_FEATURE_DIM);
        assert_eq!(&feature[0..6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(&feature[6..12], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
        assert_eq!(feature[12], 0.3);
    }

    // 6.1: State mapping round-trips
    #[test]
    fn cv_mapping_round_trip() {
        let mapping = CvMapping;
        let x = DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let p = DMatrix::identity(6, 6) * 10.0;
        let (xc, pc) = mapping.to_common(&x, &p);
        let (xr, pr) = mapping.from_common(&xc, &pc);
        assert!((xr - &x).norm() < 1e-12);
        assert!((pr - &p).norm() < 1e-12);
    }

    #[test]
    fn ca_mapping_round_trip_preserves_shared() {
        let mapping = CaMapping;
        // CA state: [x, vx, ax, y, vy, ay, z, vz, az]
        let x = DVector::from_column_slice(&[1.0, 2.0, 0.5, 3.0, 4.0, 0.3, 5.0, 6.0, 0.1]);
        let p = DMatrix::identity(9, 9) * 10.0;
        let (xc, _pc) = mapping.to_common(&x, &p);
        // Common should have [x=1, vx=2, y=3, vy=4, z=5, vz=6]
        assert!((xc[0] - 1.0).abs() < 1e-12);
        assert!((xc[1] - 2.0).abs() < 1e-12);
        assert!((xc[2] - 3.0).abs() < 1e-12);
        assert!((xc[3] - 4.0).abs() < 1e-12);
        assert!((xc[4] - 5.0).abs() < 1e-12);
        assert!((xc[5] - 6.0).abs() < 1e-12);

        // Round-trip: shared components preserved
        let (xr, pr) = mapping.from_common(&xc, &_pc);
        assert!((xr[0] - 1.0).abs() < 1e-12); // x
        assert!((xr[1] - 2.0).abs() < 1e-12); // vx
        assert!((xr[3] - 3.0).abs() < 1e-12); // y
        assert!((xr[4] - 4.0).abs() < 1e-12); // vy
        assert!((xr[6] - 5.0).abs() < 1e-12); // z
        assert!((xr[7] - 6.0).abs() < 1e-12); // vz
        // Covariance: the shared block round-trips exactly; `from_common` is
        // the construction-time birth, so each acceleration takes variance
        // 100 with zero cross-covariance.
        let shared = [0, 1, 3, 4, 6, 7];
        for &i in &shared {
            for &j in &shared {
                assert_eq!(pr[(i, j)], p[(i, j)], "shared entry ({i}, {j})");
            }
        }
        for k in [2, 5, 8] {
            assert_eq!(pr[(k, k)], 100.0);
            assert!((0..9).filter(|&o| o != k).all(|o| pr[(k, o)] == 0.0));
        }
    }

    #[test]
    fn ctrv_mapping_round_trip_preserves_shared() {
        let mapping = CtrvMapping;
        // CTRV state: [x, y, theta, v, omega]
        let theta = 0.5_f64;
        let v = 100.0;
        let x = DVector::from_column_slice(&[10.0, 20.0, theta, v, 0.1]);
        // Heading variance 1e-3 rad² keeps the speed identifiable, so the
        // linearised conversion (not the low-speed rule) round-trips.
        let mut p = DMatrix::identity(5, 5) * 10.0;
        p[(2, 2)] = 1e-3;
        let (xc, _pc) = mapping.to_common(&x, &p);
        // Common: [x, vx=v*cos(theta), y, vy=v*sin(theta), z=0, vz=0]
        assert!((xc[0] - 10.0).abs() < 1e-12);
        assert!((xc[1] - v * theta.cos()).abs() < 1e-10);
        assert!((xc[2] - 20.0).abs() < 1e-12);
        assert!((xc[3] - v * theta.sin()).abs() < 1e-10);

        // Round-trip: position and velocity magnitude preserved
        let (xr, pr) = mapping.from_common(&xc, &_pc);
        assert!((xr[0] - 10.0).abs() < 1e-10); // x
        assert!((xr[1] - 20.0).abs() < 1e-10); // y
        assert!((xr[2] - theta).abs() < 1e-10); // theta
        assert!((xr[3] - v).abs() < 1e-10); // v
        // Covariance: the inverse linearisation at the same point restores
        // the [x, y, θ, v] block; ω takes its birth variance 1, uncorrelated.
        for i in 0..4 {
            for j in 0..4 {
                let tol = 1e-9 * p[(i, j)].abs().max(1.0);
                assert!((pr[(i, j)] - p[(i, j)]).abs() < tol, "entry ({i}, {j})");
            }
        }
        assert_eq!(pr[(4, 4)], TURN_RATE_RESET_VARIANCE);
        assert!((0..4).all(|o| pr[(4, o)] == 0.0));
    }

    #[test]
    fn ct_mapping_round_trip_preserves_shared() {
        let mapping = CtMapping;
        // CT state: [x, vx, y, vy, omega]
        let x = DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0, 0.5]);
        let p = DMatrix::identity(5, 5) * 10.0;
        let (xc, _pc) = mapping.to_common(&x, &p);
        // Common: [x=1, vx=2, y=3, vy=4, z=0, vz=0]
        assert!((xc[0] - 1.0).abs() < 1e-12);
        assert!((xc[1] - 2.0).abs() < 1e-12);
        assert!((xc[2] - 3.0).abs() < 1e-12);
        assert!((xc[3] - 4.0).abs() < 1e-12);

        let (xr, pr) = mapping.from_common(&xc, &_pc);
        assert!((xr[0] - 1.0).abs() < 1e-12);
        assert!((xr[1] - 2.0).abs() < 1e-12);
        assert!((xr[2] - 3.0).abs() < 1e-12);
        assert!((xr[3] - 4.0).abs() < 1e-12);
        // Covariance: the [x, vx, y, vy] block round-trips exactly; ω takes
        // its birth variance 1, uncorrelated.
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(pr[(i, j)], p[(i, j)], "entry ({i}, {j})");
            }
        }
        assert_eq!(pr[(4, 4)], TURN_RATE_RESET_VARIANCE);
        assert!((0..4).all(|o| pr[(4, o)] == 0.0));
    }

    // F2 (correct-native-imm-mode-policies): the vertical turn mappings carry
    // z and vz through instead of writing z = vz = 0.
    fn vertical_test_cov(dim: usize, a: usize, b: usize, cross: f64) -> DMatrix<f64> {
        let mut p = DMatrix::from_diagonal(&DVector::from_fn(dim, |i, _| 10.0 + i as f64));
        p[(a, b)] = cross;
        p[(b, a)] = cross;
        p
    }

    /// [`vertical_test_cov`] for a CTRV layout at 100 m/s, with heading
    /// variance 1e-3 rad² so that the speed is identifiable
    /// (`vx² + vy² > tr P_h`) and the mapping uses its linearised conversion
    /// rather than the low-speed rule's isotropic one.
    fn identifiable_ctrv_cov(dim: usize, a: usize, b: usize, cross: f64) -> DMatrix<f64> {
        let mut p = vertical_test_cov(dim, a, b, cross);
        p[(2, 2)] = 1e-3;
        p
    }

    #[test]
    fn ctrv_vertical_mapping_carries_z_vz_and_matches_planar_horizontally() {
        let theta = 0.5_f64;
        let x = DVector::from_column_slice(&[10.0, 20.0, theta, 100.0, 0.1, 9000.0, -3.0]);
        // Cross-covariance between v (3) and z (5); identifiable speed.
        let p = identifiable_ctrv_cov(7, 3, 5, 2.0);
        let (xc, pc) = CtrvVerticalMapping.to_common(&x, &p);
        assert_eq!((xc[4], xc[5]), (9000.0, -3.0));
        assert_eq!((pc[(4, 4)], pc[(5, 5)]), (p[(5, 5)], p[(6, 6)]));
        // cov(vx, z) = cos(theta) * cov(v, z); cov(vy, z) = sin(theta) * cov(v, z).
        assert!((pc[(1, 4)] - theta.cos() * 2.0).abs() < 1e-12);
        assert!((pc[(3, 4)] - theta.sin() * 2.0).abs() < 1e-12);

        // Horizontal moments equal the planar mapping's on the planar block.
        let planar_x = x.rows(0, 5).clone_owned();
        let planar_p = p.view((0, 0), (5, 5)).clone_owned();
        let (xh, ph) = CtrvMapping.to_common(&planar_x, &planar_p);
        assert_eq!(xc.rows(0, 4), xh.rows(0, 4));
        // Equal up to the summation order of the 7-D and 5-D products.
        let (hv, hp) = (pc.view((0, 0), (4, 4)), ph.view((0, 0), (4, 4)));
        assert!((hv - hp).amax() <= 1e-12 * hp.amax(), "{hv} vs {hp}");

        // Round trip restores every component except the re-created omega.
        let (xr, pr) = CtrvVerticalMapping.from_common(&xc, &pc);
        assert_eq!(xr.len(), 7);
        for i in [0, 1, 2, 3, 5, 6] {
            assert!((xr[i] - x[i]).abs() < 1e-9, "component {i}");
        }
        assert_eq!((xr[4], pr[(4, 4)]), (0.0, TURN_RATE_RESET_VARIANCE));
        assert!((pr[(5, 5)] - p[(5, 5)]).abs() < 1e-9);
        assert!((pr[(3, 5)] - 2.0).abs() < 1e-9);
        // Every covariance entry outside ω round-trips.
        let kept = [0, 1, 2, 3, 5, 6];
        for &i in &kept {
            for &j in &kept {
                let tol = 1e-9 * p[(i, j)].abs().max(1.0);
                assert!((pr[(i, j)] - p[(i, j)]).abs() < tol, "entry ({i}, {j})");
            }
        }
    }

    #[test]
    fn ct_vertical_mapping_is_the_exact_marginal_and_round_trips() {
        let x = DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0, 0.5, 7000.0, 1.5]);
        // Cross-covariance between vx (1) and vz (6).
        let p = vertical_test_cov(7, 1, 6, 1.25);
        let (xc, pc) = CtVerticalMapping.to_common(&x, &p);
        assert_eq!(xc.as_slice(), &[1.0, 2.0, 3.0, 4.0, 7000.0, 1.5]);
        assert_eq!(pc[(1, 5)], 1.25);
        assert_eq!(pc[(4, 4)], p[(5, 5)]);

        let (xr, pr) = CtVerticalMapping.from_common(&xc, &pc);
        assert_eq!(xr.as_slice(), &[1.0, 2.0, 3.0, 4.0, 0.0, 7000.0, 1.5]);
        for (i, j) in [(0, 0), (1, 6), (5, 5), (6, 6), (5, 6)] {
            assert_eq!(pr[(i, j)], p[(i, j)], "entry ({i}, {j})");
        }
        assert_eq!(pr[(4, 4)], TURN_RATE_RESET_VARIANCE);
        assert!((0..7).filter(|&k| k != 4).all(|k| pr[(4, k)] == 0.0));
    }

    #[test]
    fn preset_turn_modes_carry_altitude_and_climb_rate() {
        let x0 = DVector::from_column_slice(&[0.0, 100.0, 0.0, 0.0, 10000.0, 2.0]);
        let p0 = DMatrix::identity(6, 6) * 25.0;
        let h = pos_obs_h();
        let r = DMatrix::identity(3, 3) * 100.0;
        for config in [
            ImmConfig::cv_ctrv(1.0, 5.0, 0.5),
            ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
        ] {
            let mut imm = ImmFilter::new(config, &x0, &p0);
            for f in &imm.filters {
                let (xc, pc) = f.mapping.to_common(f.leaf.x(), f.leaf.p());
                assert_eq!((xc[4], xc[5]), (10000.0, 2.0));
                assert!((pc[(4, 4)] - 25.0).abs() < 1e-12);
            }
            // One noise-free cycle at the truth: every mode predicts z = 10002.
            let z = DVector::from_column_slice(&[100.0, 0.0, 10002.0]);
            let (x_pred, _) = imm.predict(1.0);
            assert!((x_pred[4] - 10002.0).abs() < 1e-9);
            let res = imm.update_with_measurement(&z, &h, &r);
            assert!((res.state[4] - 10002.0).abs() < 1e-9);
        }
    }

    // imm-pluggable-leaf-filter, "Default leaf kind equals an explicit EKF
    // leaf": `ImmFilter::new` and an explicit `Ekf` bank built from the same
    // preset must agree bit-for-bit after every call. This replaces the old
    // byte-identity-with-the-pre-refactor-bank guarantee.
    fn assert_bit_identical(a: &ImmFilter, b: &ImmFilter, call: &str) {
        let (xa, pa) = a.combine();
        let (xb, pb) = b.combine();
        assert_eq!(xa, xb, "{call}: combined state");
        assert_eq!(pa, pb, "{call}: combined covariance");
        assert_eq!(
            a.mode_probabilities, b.mode_probabilities,
            "{call}: mode probabilities"
        );
    }

    /// Run a fixed sequence of full steps, coasts, and split predict/update
    /// calls on two banks, asserting bit-identity after every call.
    fn run_bit_identity_sequence(make: impl Fn() -> ImmConfig) {
        let x0 = DVector::from_column_slice(&[0.0, 80.0, 0.0, 60.0, 1000.0, 1.0]);
        let p0 = DMatrix::identity(6, 6) * 25.0;
        let mut a = ImmFilter::new(make(), &x0, &p0);
        let mut b = ImmFilter::with_leaf_kind(make(), ImmLeafKind::Ekf, &x0, &p0);
        assert_eq!(a.leaf_kind, ImmLeafKind::Ekf);
        assert_eq!(b.leaf_kind, ImmLeafKind::Ekf);
        assert_bit_identical(&a, &b, "construction");
        let h = pos_obs_h();
        let r = DMatrix::identity(3, 3) * 100.0;
        for k in 1..=9 {
            let t = k as f64;
            let z = DVector::from_column_slice(&[
                80.0 * t + 4.0 * (1.7 * t).sin(),
                60.0 * t - 3.0 * (0.9 * t).cos(),
                1000.0 + t + 2.0 * (2.3 * t).sin(),
            ]);
            match k % 3 {
                0 => {
                    let pa = a.predict(1.0);
                    let pb = b.predict(1.0);
                    assert_eq!(pa, pb, "predict {k}: predicted estimate");
                    assert_bit_identical(&a, &b, &format!("predict {k}"));
                }
                1 => {
                    let ra = a.step(1.0, &z, &h, &r);
                    let rb = b.step(1.0, &z, &h, &r);
                    assert_eq!(ra.state, rb.state, "step {k}: state");
                    assert_eq!(ra.covariance, rb.covariance, "step {k}: covariance");
                    assert_eq!(ra.mode_probabilities, rb.mode_probabilities, "step {k}: μ");
                    assert_bit_identical(&a, &b, &format!("step {k}"));
                }
                _ => {
                    let pa = a.predict(0.5);
                    let pb = b.predict(0.5);
                    assert_eq!(pa, pb, "split predict {k}");
                    let ra = a.update_with_measurement(&z, &h, &r);
                    let rb = b.update_with_measurement(&z, &h, &r);
                    assert_eq!(ra.state, rb.state, "split update {k}: state");
                    assert_eq!(ra.covariance, rb.covariance, "split update {k}: covariance");
                    assert_bit_identical(&a, &b, &format!("split update {k}"));
                }
            }
        }
    }

    // F1 (correct-native-imm-mode-policies): components outside the common
    // state are carried by the conditional rule instead of being reset.

    /// A 9-D CA estimate with nonzero acceleration and acceleration
    /// cross-covariances (x–ax 0.8, vx–ax 0.5, y–ay 0.25, vz–az −0.4).
    fn ca_prior() -> (DVector<f64>, DMatrix<f64>) {
        let x = DVector::from_column_slice(&[2.0, 12.0, 1.5, -1.0, 4.0, 0.5, 101.0, 0.2, -0.3]);
        let mut p = DMatrix::from_diagonal(&DVector::from_column_slice(&[
            9.0, 4.0, 1.0, 9.0, 4.0, 1.0, 9.0, 4.0, 1.0,
        ]));
        for (i, j, v) in [
            (0, 1, 1.0),
            (0, 2, 0.8),
            (1, 2, 0.5),
            (3, 5, 0.25),
            (7, 8, -0.4),
        ] {
            p[(i, j)] = v;
            p[(j, i)] = v;
        }
        (x, p)
    }

    type Estimate = (DVector<f64>, DMatrix<f64>);

    fn assert_estimates_close(label: &str, a: &Estimate, b: &Estimate, tol: f64) {
        assert!(
            (&a.0 - &b.0).amax() < tol,
            "{label} mean: {} vs {}",
            a.0,
            b.0
        );
        assert!(
            (&a.1 - &b.1).amax() < tol,
            "{label} cov: {} vs {}",
            a.1,
            b.1
        );
    }

    /// Round trip through the common state with the estimate as its own
    /// prior: nothing is lost.
    fn assert_prior_round_trip(label: &str, mapping: &dyn StateMapping, prior: Estimate) {
        let (xc, pc) = mapping.to_common(&prior.0, &prior.1);
        let back = mapping.from_common_with_prior(&xc, &pc, &prior.0, &prior.1);
        assert_estimates_close(label, &back, &prior, 1e-9);
    }

    #[test]
    fn conditional_reconstruction_round_trips_every_library_mapping() {
        let ct = [1.0, 90.0, 3.0, 40.0, 0.12, 7000.0, 1.5];
        let ctrv = [10.0, 20.0, 0.5, 100.0, 0.1, 9000.0, -3.0];
        let reentry = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2000.0];
        let cases: [(&str, &dyn StateMapping, Estimate); 6] = [
            ("CA", &CaMapping, ca_prior()),
            (
                "CT vertical",
                &CtVerticalMapping,
                (
                    DVector::from_column_slice(&ct),
                    vertical_test_cov(7, 1, 4, 0.3),
                ),
            ),
            (
                "CTRV vertical",
                &CtrvVerticalMapping,
                (
                    DVector::from_column_slice(&ctrv),
                    identifiable_ctrv_cov(7, 2, 4, 0.2),
                ),
            ),
            (
                "CTRV planar",
                &CtrvMapping,
                (
                    DVector::from_column_slice(&ctrv[..5]),
                    identifiable_ctrv_cov(5, 2, 4, 0.2),
                ),
            ),
            (
                "CT planar",
                &CtMapping,
                (
                    DVector::from_column_slice(&ct[..5]),
                    vertical_test_cov(5, 3, 4, 0.3),
                ),
            ),
            (
                "reentry",
                &Reentry7Mapping::default(),
                (
                    DVector::from_column_slice(&reentry),
                    vertical_test_cov(7, 5, 6, 3.0),
                ),
            ),
        ];
        for (label, mapping, prior) in cases {
            assert_prior_round_trip(label, mapping, prior);
        }
    }

    #[test]
    fn new_equals_explicit_ekf_cv_ca() {
        run_bit_identity_sequence(|| ImmConfig::cv_ca(1.0, 1.0));
    }

    #[test]
    fn new_equals_explicit_ekf_cv_ctrv() {
        run_bit_identity_sequence(|| ImmConfig::cv_ctrv(1.0, 5.0, 0.5));
    }

    #[test]
    fn new_equals_explicit_ekf_cv_ca_ctrv_ct() {
        run_bit_identity_sequence(|| ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1));
    }

    #[test]
    fn ca_reconstruction_after_common_update_equals_native_kalman_update() {
        // A measurement of the common components alone is conditionally
        // independent of acceleration, so the common-space update followed
        // by the conditional reconstruction is the 9-D Kalman update.
        let (x, p) = ca_prior();
        let h = pos_obs_h();
        let r = DMatrix::identity(3, 3) * 4.0;
        let z = DVector::from_column_slice(&[3.0, -0.5, 100.0]);
        let (xc, pc) = CaMapping.to_common(&x, &p);
        let mut common = ExtendedKalmanFilter::new(xc, pc);
        common.update_linear(&z, &h, &r);
        let reconstructed = CaMapping.from_common_with_prior(&common.x, &common.p, &x, &p);

        let mut selector = DMatrix::zeros(6, 9);
        for (row, col) in [0, 1, 3, 4, 6, 7].into_iter().enumerate() {
            selector[(row, col)] = 1.0;
        }
        let mut native = ExtendedKalmanFilter::new(x.clone(), p.clone());
        native.update_linear(&z, &(&h * &selector), &r);
        let expected = (native.x.clone(), native.p.clone());
        assert_estimates_close("CA update", &reconstructed, &expected, 1e-9);
        // Acceleration moved: the x measurement informs it through x–ax.
        assert!((native.x[2] - x[2]).abs() > 1e-3);
    }

    #[test]
    fn turn_rate_is_carried_and_updated_through_its_correlation() {
        // CT vertical: ω correlated with vy only; moving the common vy by 2
        // moves ω by K·2 with K = P[ω, vy] / P[vy, vy], instead of resetting ω.
        let x = DVector::from_column_slice(&[0.0, 100.0, 0.0, 5.0, 0.1, 1000.0, 0.0]);
        let p = vertical_test_cov(7, 3, 4, 0.5);
        let (xc, pc) = CtVerticalMapping.to_common(&x, &p);
        let mut moved = xc.clone();
        moved[3] += 2.0;
        let (xr, pr) = CtVerticalMapping.from_common_with_prior(&moved, &pc, &x, &p);
        let k = p[(4, 3)] / p[(3, 3)];
        assert!((xr[4] - (0.1 + k * 2.0)).abs() < 1e-12, "ω = {}", xr[4]);
        assert!((pr[(4, 4)] - p[(4, 4)]).abs() < 1e-12);
        assert!((pr[(4, 3)] - p[(4, 3)]).abs() < 1e-12);
    }

    #[test]
    fn ctrv_uncorrelated_turn_rate_unchanged_by_reconstruction() {
        // Vertical CTRV at 100 m/s with ω = 0.1, variance 0.01, uncorrelated
        // with every other component: moving the common moments (as an
        // update would) leaves ω's mean and variance unchanged.
        let x = DVector::from_column_slice(&[10.0, 20.0, 0.5, 100.0, 0.1, 9000.0, -3.0]);
        let mut p = DMatrix::from_diagonal(&DVector::from_column_slice(&[
            25.0, 25.0, 1e-3, 4.0, 0.01, 100.0, 25.0,
        ]));
        p[(0, 3)] = 1.5;
        p[(3, 0)] = 1.5;
        let (xc, pc) = CtrvVerticalMapping.to_common(&x, &p);
        let mut moved = xc.clone();
        moved[0] += 3.0;
        moved[1] -= 2.0;
        moved[3] += 1.0;
        let shrunk = &pc * 0.5;
        let (xr, pr) = CtrvVerticalMapping.from_common_with_prior(&moved, &shrunk, &x, &p);
        assert_eq!(xr[4], 0.1);
        assert!((pr[(4, 4)] - 0.01).abs() < 1e-15, "var ω {}", pr[(4, 4)]);
        assert!((0..7).filter(|&k| k != 4).all(|k| pr[(4, k)].abs() < 1e-15));
    }

    /// A caller-supplied mapping that implements only `to_common` and
    /// `from_common` (here: CA's layout with a different reset variance).
    struct CallerCaMapping;

    impl StateMapping for CallerCaMapping {
        fn to_common(
            &self,
            state: &DVector<f64>,
            cov: &DMatrix<f64>,
        ) -> (DVector<f64>, DMatrix<f64>) {
            CaMapping.to_common(state, cov)
        }

        fn from_common(
            &self,
            state: &DVector<f64>,
            cov: &DMatrix<f64>,
        ) -> (DVector<f64>, DMatrix<f64>) {
            let (ms, mut mc) = CaMapping.from_common(state, cov);
            for k in [2, 5, 8] {
                mc[(k, k)] = 7.0;
            }
            (ms, mc)
        }

        fn model_dim(&self) -> usize {
            9
        }
    }

    #[test]
    fn caller_mapping_without_override_keeps_its_reset() {
        let prior = ca_prior();
        let (xc, pc) = CallerCaMapping.to_common(&prior.0, &prior.1);
        let with_prior = CallerCaMapping.from_common_with_prior(&xc, &pc, &prior.0, &prior.1);
        let reset = CallerCaMapping.from_common(&xc, &pc);
        assert_eq!(with_prior, reset);
        assert_eq!(with_prior.1[(2, 2)], 7.0);
        assert_eq!(with_prior.0[2], 0.0);
    }

    #[test]
    fn interaction_with_identity_tpm_keeps_ca_acceleration() {
        let mut config = ImmConfig::cv_ca(1.0, 1.0);
        config.transition_matrix = DMatrix::identity(2, 2);
        let mut imm = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
        let prior = ca_prior();
        imm.filters[1].leaf.set_x(prior.0.clone());
        imm.filters[1].leaf.set_p(prior.1.clone());
        imm.interaction_step();
        let leaf = (
            imm.filters[1].leaf.x().clone(),
            imm.filters[1].leaf.p().clone(),
        );
        assert_estimates_close("CA leaf", &leaf, &prior, 1e-9);
    }

    // F4 and LL-SHIFT (correct-native-imm-mode-policies): c_j > 0 is the only
    // activity test, and the posterior is exact at any finite log-likelihood.
    #[test]
    fn excluded_mode_is_left_unmixed_and_gets_posterior_zero() {
        let mut config = ImmConfig::cv_ca(1.0, 1.0);
        config.transition_matrix = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 1.0, 0.0]);
        let mut imm = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
        imm.mode_probability_floor = 0.0;
        let prior = ca_prior();
        imm.filters[1].leaf.set_x(prior.0.clone());
        imm.filters[1].leaf.set_p(prior.1.clone());
        imm.interaction_step();
        assert_eq!(imm.filters[1].leaf.x(), &prior.0);
        assert_eq!(imm.filters[1].leaf.p(), &prior.1);
        let z = DVector::from_column_slice(&[0.5, -0.5, 0.2]);
        let res = imm.step(1.0, &z, &pos_obs_h(), &(DMatrix::identity(3, 3) * 4.0));
        assert_eq!(res.mode_probabilities.as_slice(), &[1.0, 0.0]);
    }

    #[test]
    fn posterior_keeps_priors_at_extreme_log_likelihoods() {
        let c = DVector::from_column_slice(&[0.6, 0.4]);
        let mu = analytic_mode_posterior(&c, &[-1e16, -1e16 - 2.0]).unwrap();
        assert!((mu[0] - 0.9172430971043682).abs() < 1e-12, "μ = {mu:?}");
        assert!((mu[1] - 0.08275690289563169).abs() < 1e-12, "μ = {mu:?}");
        let mu = analytic_mode_posterior(&c, &[-1e16, -1e16]).unwrap();
        assert!((mu[0] - 0.6).abs() < 1e-15 && (mu[1] - 0.4).abs() < 1e-15);
        // No active mode: every c_j is zero or every ℓ_j non-finite.
        let none = DVector::from_column_slice(&[0.0, 0.0]);
        assert!(analytic_mode_posterior(&none, &[-1.0, -2.0]).is_none());
        assert!(analytic_mode_posterior(&c, &[f64::NAN, f64::NEG_INFINITY]).is_none());
    }

    // F3 (correct-native-imm-mode-policies): default floor 0, strict floor.
    #[test]
    fn strict_floor_raises_the_lowest_modes() {
        let mu = DVector::from_column_slice(&[0.7, 0.21, 0.05, 0.04]);
        let floored = apply_strict_floor(mu, &[true; 4], 0.2);
        for (got, want) in floored.iter().zip([0.4, 0.2, 0.2, 0.2]) {
            assert!((got - want).abs() < 1e-15, "{floored:?}");
        }
    }

    #[test]
    fn strict_floor_raises_an_underflowed_active_mode() {
        // c = [0.5, 0.5] with log-likelihoods 1000+ nats apart.
        let c = DVector::from_column_slice(&[0.5, 0.5]);
        let lls = [-10.0, -1200.0];
        let posterior = analytic_mode_posterior(&c, &lls).unwrap();
        assert_eq!(posterior[1], 0.0);
        let floored = apply_strict_floor(posterior, &[true, true], 0.01);
        assert!(
            (floored[0] - 0.99).abs() < 1e-15 && floored[1] == 0.01,
            "{floored:?}"
        );
    }

    #[test]
    fn strict_floor_keeps_inactive_modes_at_zero() {
        let mu = DVector::from_column_slice(&[0.995, 0.005, 0.0]);
        let floored = apply_strict_floor(mu, &[true, true, false], 0.01);
        assert_eq!(floored[2], 0.0);
        assert_eq!(floored[1], 0.01);
        assert!((floored[0] - 0.99).abs() < 1e-15);
    }

    #[test]
    fn library_presets_default_to_floor_zero() {
        for config in [
            ImmConfig::cv_ca(1.0, 1.0),
            ImmConfig::cv_ctrv(1.0, 5.0, 0.5),
            ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
        ] {
            let imm = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
            assert_eq!(imm.mode_probability_floor, 0.0);
        }
    }

    // F5 and F6 (correct-native-imm-mode-policies): probabilities propagate
    // at prediction; an update applies no transition.
    #[test]
    fn coasts_propagate_mode_probabilities() {
        let mut config = ImmConfig::cv_ca(1.0, 1.0);
        config.transition_matrix = DMatrix::from_row_slice(2, 2, &[0.9, 0.1, 0.2, 0.8]);
        config.initial_mode_probabilities = DVector::from_column_slice(&[0.6, 0.4]);
        let pi = config.transition_matrix.clone();
        let mut imm = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
        let mut expected = DVector::from_column_slice(&[0.6, 0.4]);
        for _ in 0..3 {
            imm.predict(1.0);
            expected = pi.transpose() * expected;
        }
        assert!((&imm.mode_probabilities - &expected).amax() < 1e-15);
        // (Πᵀ)³ μ = [0.6438, 0.3562].
        assert!((imm.mode_probabilities[0] - 0.6438).abs() < 1e-12);
    }

    #[test]
    fn update_without_prediction_applies_no_transition() {
        // Identical modes have equal likelihoods, so the posterior equals the
        // predicted probabilities used: the update's c is μ itself.
        let config = ImmConfig {
            models: vec![
                Box::new(ConstantVelocity::new(1.0)),
                Box::new(ConstantVelocity::new(1.0)),
            ],
            mappings: vec![Box::new(CvMapping), Box::new(CvMapping)],
            transition_matrix: DMatrix::from_row_slice(2, 2, &[0.9, 0.1, 0.2, 0.8]),
            initial_mode_probabilities: DVector::from_column_slice(&[0.6, 0.4]),
        };
        let mut imm = ImmFilter::new(config, &DVector::zeros(6), &DMatrix::identity(6, 6));
        let z = DVector::from_column_slice(&[0.5, -0.5, 0.2]);
        let res = imm.update_with_measurement(&z, &pos_obs_h(), &(DMatrix::identity(3, 3) * 4.0));
        assert!(
            (res.mode_probabilities[0] - 0.6).abs() < 1e-15,
            "{:?}",
            res.mode_probabilities
        );
    }

    // F8 (correct-native-imm-mode-policies): Cholesky likelihood, unusable
    // modes and measurements, no panic from the update path.
    fn cv_cv_bank(mu: [f64; 2]) -> ImmFilter {
        let config = ImmConfig {
            models: vec![
                Box::new(ConstantVelocity::new(1.0)),
                Box::new(ConstantVelocity::new(3.0)),
            ],
            mappings: vec![Box::new(CvMapping), Box::new(CvMapping)],
            transition_matrix: DMatrix::from_row_slice(2, 2, &[0.9, 0.1, 0.2, 0.8]),
            initial_mode_probabilities: DVector::from_column_slice(&mu),
        };
        let x0 = DVector::from_column_slice(&[0.0, 10.0, 0.0, 5.0, 100.0, 0.0]);
        ImmFilter::new(config, &x0, &(DMatrix::identity(6, 6) * 4.0))
    }

    fn make_indefinite(imm: &mut ImmFilter, j: usize) {
        let mut p = imm.filters[j].leaf.p().clone();
        p[(0, 0)] = -100.0;
        imm.filters[j].leaf.set_p(p);
    }

    fn worked_z() -> DVector<f64> {
        DVector::from_column_slice(&[1.0, 0.5, 100.5])
    }

    #[test]
    fn indefinite_mode_is_skipped_next_to_a_usable_one() {
        let mut imm = cv_cv_bank([0.6, 0.4]);
        make_indefinite(&mut imm, 1);
        let kept = imm.filters[1].leaf.x().clone();
        let r = DMatrix::identity(3, 3) * 4.0;
        let res = imm.update_with_measurement(&worked_z(), &pos_obs_h(), &r);
        assert_eq!(res.mode_probabilities.as_slice(), &[1.0, 0.0]);
        assert_eq!(imm.filters[1].leaf.x(), &kept);
    }

    #[test]
    fn unusable_measurements_leave_the_bank_at_its_prediction() {
        let r_good = DMatrix::identity(3, 3) * 4.0;
        let mut nan_z = worked_z();
        nan_z[0] = f64::NAN;
        for (z, r) in [(nan_z, r_good), (worked_z(), -DMatrix::identity(3, 3))] {
            let mut imm = cv_cv_bank([0.6, 0.4]);
            let predicted = imm.predict(1.0);
            let c = imm.mode_probabilities.clone();
            let res = imm.update_with_measurement(&z, &pos_obs_h(), &r);
            assert_eq!(res.mode_probabilities, c);
            assert_eq!((res.state, res.covariance), predicted);
        }
    }

    #[test]
    fn no_usable_active_mode_leaves_the_excluded_mode_unchanged() {
        let mut imm = cv_cv_bank([1.0, 0.0]);
        make_indefinite(&mut imm, 0);
        let before = imm.filters[1].leaf.x().clone();
        let r = DMatrix::identity(3, 3) * 4.0;
        let res = imm.update_with_measurement(&worked_z(), &pos_obs_h(), &r);
        assert_eq!(res.mode_probabilities.as_slice(), &[1.0, 0.0]);
        assert_eq!(imm.filters[1].leaf.x(), &before);
    }

    #[test]
    fn non_finite_probabilities_make_the_combination_non_finite() {
        let mut imm = cv_cv_bank([0.6, 0.4]);
        imm.mode_probabilities = DVector::from_column_slice(&[f64::NAN, f64::NAN]);
        let (x, p) = imm.combine();
        assert!(x.iter().all(|v| v.is_nan()) && p.iter().any(|v| v.is_nan()));
        // The dominant-mode selection does not panic on NaN probabilities.
        let res = imm.step_result();
        assert!(res.dominant_mode < 2);
    }

    // Low-speed CTRV rule (correct-native-imm-mode-policies, Decision 10).
    fn common_estimate(v: [f64; 2], vel_var: f64) -> (DVector<f64>, DMatrix<f64>) {
        let x = DVector::from_column_slice(&[10.0, v[0], 20.0, v[1], 1000.0, 0.5]);
        let p = DMatrix::from_diagonal(&DVector::from_column_slice(&[
            100.0, vel_var, 100.0, vel_var, 100.0, 4.0,
        ]));
        (x, p)
    }

    #[test]
    fn ctrv_zero_velocity_birth_is_isotropic() {
        let (x, p) = common_estimate([0.0, 0.0], 25.0);
        let (ms, mc) = CtrvVerticalMapping.from_common(&x, &p);
        assert_eq!((ms[2], ms[3], ms[4]), (0.0, 0.0, 0.0));
        let pi = std::f64::consts::PI;
        assert!((mc[(2, 2)] - pi * pi / 3.0).abs() < 1e-15);
        assert_eq!((mc[(3, 3)], mc[(4, 4)]), (50.0, TURN_RATE_RESET_VARIANCE));
        for k in [2, 3] {
            assert!(
                (0..7).filter(|&o| o != k).all(|o| mc[(k, o)] == 0.0),
                "row {k}"
            );
        }
        // Position and the vertical channel map by identity.
        assert_eq!((ms[0], ms[1], ms[5], ms[6]), (10.0, 20.0, 1000.0, 0.5));
        assert_eq!((mc[(5, 5)], mc[(6, 6)]), (100.0, 4.0));
    }

    /// A vertical-CTRV prior at `speed` along heading 0.6 rad with heading
    /// variance `theta_var` and speed variance 1, and ω = 0.1 correlated with
    /// the heading.
    fn ctrv_prior(speed: f64, theta_var: f64) -> (DVector<f64>, DMatrix<f64>) {
        let x = DVector::from_column_slice(&[0.0, 0.0, 0.6, speed, 0.1, 1000.0, 0.0]);
        let mut p = DMatrix::from_diagonal(&DVector::from_column_slice(&[
            25.0, 25.0, theta_var, 1.0, 0.01, 25.0, 4.0,
        ]));
        p[(2, 4)] = 0.5 * (theta_var * 0.01).sqrt();
        p[(4, 2)] = p[(2, 4)];
        (x, p)
    }

    #[test]
    fn ctrv_slow_prior_keeps_its_turn_rate_marginal() {
        // 0.5 m/s with speed variance 1: below one standard deviation.
        let (x, p) = ctrv_prior(0.5, 0.2);
        let (xc, pc) = CtrvVerticalMapping.to_common(&x, &p);
        assert!(!speed_identifiable(&xc, &pc));
        let mut moved = xc.clone();
        moved[1] += 0.3;
        let (xr, pr) = CtrvVerticalMapping.from_common_with_prior(&moved, &pc, &x, &p);
        assert_eq!((xr[4], pr[(4, 4)]), (0.1, 0.01));
        assert!((0..7).filter(|&k| k != 4).all(|k| pr[(4, k)] == 0.0));
    }

    #[test]
    fn ctrv_slow_prior_fast_update_keeps_turn_rate_and_converts_at_c0() {
        let (x, p) = ctrv_prior(0.5, 0.2);
        // A fast, well-determined update: 80 m/s with velocity variance 1.
        let (c0, p0) = common_estimate([48.0, 64.0], 1.0);
        assert!(speed_identifiable(&c0, &p0));
        let (xr, pr) = CtrvVerticalMapping.from_common_with_prior(&c0, &p0, &x, &p);
        // (i) the regression is gated off: ω keeps its prior marginal.
        assert_eq!((xr[4], pr[(4, 4)]), (0.1, 0.01));
        assert!((0..7).filter(|&k| k != 4).all(|k| pr[(4, k)] == 0.0));
        // (ii) θ and v follow the linearised conversion of c0.
        let (ms, j) = ctrv_vertical_from_common(&c0);
        let linear = &j * &p0 * j.transpose();
        assert!((xr[2] - ms[2]).abs() < 1e-15 && (xr[3] - ms[3]).abs() < 1e-12);
        assert!((pr[(2, 2)] - linear[(2, 2)]).abs() < 1e-15);
        assert!(pr[(2, 2)] < 1e-3, "not the isotropic π²/3");
    }

    #[test]
    fn ctrv_rule_leaves_a_fast_estimate_bit_for_bit_unchanged() {
        let (x, p) = ctrv_prior(100.0, 1e-3);
        let (xc, pc) = CtrvVerticalMapping.to_common(&x, &p);
        let mut moved = xc.clone();
        moved[0] += 2.0;
        moved[3] -= 1.0;
        let with_rule = CtrvVerticalMapping.from_common_with_prior(&moved, &pc, &x, &p);
        let without = reconstruct_with_prior(&CtrvVerticalMapping, &moved, &pc, &x, &p);
        assert_eq!(with_rule, without);
    }

    // Task 3.9 (orbital-ballistic-filter-models): Reentry7Mapping drops and
    // appends the β row/col following the CaMapping pattern.
    #[test]
    fn reentry7_mapping_round_trip_preserves_shared() {
        let mapping = Reentry7Mapping::default();
        // Reentry state: [x, vx, y, vy, z, vz, beta]
        let x = DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2000.0]);
        let mut p = DMatrix::identity(7, 7) * 10.0;
        p[(0, 3)] = 2.5; // an off-diagonal entry inside the shared block
        p[(3, 0)] = 2.5;
        p[(6, 6)] = 9999.0;

        let (xc, pc) = mapping.to_common(&x, &p);
        // Common carries the leading six components; β is dropped.
        assert_eq!(xc.len(), 6);
        for i in 0..6 {
            assert!((xc[i] - x[i]).abs() < 1e-12);
        }
        assert!((pc[(0, 3)] - 2.5).abs() < 1e-12);

        // Round trip: shared block preserved, β re-initialized from config.
        let (xr, pr) = mapping.from_common(&xc, &pc);
        assert_eq!(xr.len(), 7);
        for i in 0..6 {
            assert!((xr[i] - x[i]).abs() < 1e-12);
        }
        assert!((xr[6] - mapping.beta_init).abs() < 1e-12);
        assert!((pr[(6, 6)] - mapping.beta_var).abs() < 1e-12);
        assert!((pr[(0, 3)] - 2.5).abs() < 1e-12);
        // Appended β row/col carries no cross-covariance.
        for i in 0..6 {
            assert_eq!(pr[(6, i)], 0.0);
            assert_eq!(pr[(i, 6)], 0.0);
        }
    }

    // Task 3.9: a boost(CA)/reentry two-mode bank is composable through the
    // public ImmConfig (Decision 6 — the built-in presets are not extended with orbital modes).
    #[test]
    fn reentry7_mapping_composes_ca_reentry_bank() {
        use crate::models::ballistic_reentry::BallisticReentry;
        use thresh_core::orbital::GravityModel;

        let config = ImmConfig {
            models: vec![
                Box::new(ConstantAcceleration::new(1.0)),
                Box::new(BallisticReentry::new(GravityModel::EARTH_WGS84, 1.0)),
            ],
            mappings: vec![Box::new(CaMapping), Box::new(Reentry7Mapping::default())],
            transition_matrix: DMatrix::from_row_slice(2, 2, &[0.95, 0.05, 0.05, 0.95]),
            initial_mode_probabilities: DVector::from_column_slice(&[0.5, 0.5]),
        };
        assert!(config.validate().is_ok());

        // A reentry-interface common state: the bank predicts finite output.
        let r = GravityModel::EARTH_WGS84.equatorial_radius + 120_000.0;
        let x0 = DVector::from_column_slice(&[r, -2000.0, 0.0, 6700.0, 0.0, 500.0]);
        let p0 = DMatrix::identity(6, 6) * 1e4;
        let mut imm = ImmFilter::new(config, &x0, &p0);
        let (state, cov) = imm.predict(1.0);
        assert!(state.iter().all(|v| v.is_finite()));
        assert!(cov.iter().all(|v| v.is_finite()));
    }

    // 6.2: Config validation
    #[test]
    fn config_validation_rejects_mismatched_dims() {
        let config = ImmConfig {
            models: vec![
                Box::new(ConstantVelocity::new(1.0)),
                Box::new(ConstantAcceleration::new(1.0)),
            ],
            mappings: vec![Box::new(CvMapping)], // only 1 mapping for 2 models
            transition_matrix: DMatrix::from_row_slice(2, 2, &[0.95, 0.05, 0.05, 0.95]),
            initial_mode_probabilities: DVector::from_column_slice(&[0.5, 0.5]),
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn config_validation_rejects_non_stochastic_tpm() {
        let config = ImmConfig {
            models: vec![
                Box::new(ConstantVelocity::new(1.0)),
                Box::new(ConstantAcceleration::new(1.0)),
            ],
            mappings: vec![Box::new(CvMapping), Box::new(CaMapping)],
            transition_matrix: DMatrix::from_row_slice(2, 2, &[0.8, 0.1, 0.05, 0.95]), // row 0 sums to 0.9
            initial_mode_probabilities: DVector::from_column_slice(&[0.5, 0.5]),
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn config_validation_rejects_bad_probabilities() {
        let config = ImmConfig {
            models: vec![
                Box::new(ConstantVelocity::new(1.0)),
                Box::new(ConstantAcceleration::new(1.0)),
            ],
            mappings: vec![Box::new(CvMapping), Box::new(CaMapping)],
            transition_matrix: DMatrix::from_row_slice(2, 2, &[0.95, 0.05, 0.05, 0.95]),
            initial_mode_probabilities: DVector::from_column_slice(&[0.3, 0.3]), // sums to 0.6
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn config_validation_accepts_valid() {
        let config = ImmConfig::cv_ca(1.0, 1.0);
        assert!(config.validate().is_ok());

        let config = ImmConfig::cv_ctrv(1.0, 1.0, 0.1);
        assert!(config.validate().is_ok());

        let config = ImmConfig::cv_ca_ctrv_ct(1.0, 1.0, 1.0, 0.1);
        assert!(config.validate().is_ok());
    }

    // 6.3: Interaction step invariant
    #[test]
    fn interaction_uniform_identical_states_unchanged() {
        let config = ImmConfig::cv_ca(1.0, 1.0);
        let x0 = DVector::from_column_slice(&[100.0, 10.0, 200.0, 5.0, 0.0, 0.0]);
        let p0 = DMatrix::identity(6, 6) * 50.0;
        let mut imm = ImmFilter::new(config, &x0, &p0);

        // Store pre-interaction states in common space
        let pre: Vec<(DVector<f64>, DMatrix<f64>)> = imm
            .filters
            .iter()
            .map(|f| f.mapping.to_common(f.leaf.x(), f.leaf.p()))
            .collect();

        imm.interaction_step();

        // After interaction with uniform probs and identical common states,
        // the common-space states are unchanged: mixing identical estimates
        // is exact (no spread) and the back-projection carries every mode's
        // own components. (The tolerance was a vacuous 1.0 before
        // correct-native-imm-mode-policies; covariance was not checked.)
        for (j, f) in imm.filters.iter().enumerate() {
            let (xc, pc) = f.mapping.to_common(f.leaf.x(), f.leaf.p());
            for k in 0..6 {
                assert!(
                    (xc[k] - pre[j].0[k]).abs() < 1e-9,
                    "Model {j}, component {k}: pre={}, post={}",
                    pre[j].0[k],
                    xc[k]
                );
            }
            assert!(
                (&pc - &pre[j].1).amax() < 1e-9,
                "Model {j} covariance: pre={}, post={pc}",
                pre[j].1
            );
        }
    }

    // 6.4: Mode probability shift
    #[test]
    fn mode_probability_shifts_to_better_model() {
        let config = ImmConfig::cv_ca(1.0, 1.0);
        let x0 = DVector::from_column_slice(&[0.0, 100.0, 0.0, 0.0, 0.0, 0.0]);
        let p0 = DMatrix::identity(6, 6) * 100.0;
        let mut imm = ImmFilter::new(config, &x0, &p0);

        // Position-only observation of x, y, z
        let h = DMatrix::from_row_slice(
            3,
            6,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                1.0, 0.0,
            ],
        );
        let r = DMatrix::identity(3, 3) * 25.0;

        // Straight-line trajectory: CV should have smaller innovations than CA
        let dt = 1.0;
        for step in 0..10 {
            let t = (step + 1) as f64 * dt;
            let z = DVector::from_column_slice(&[100.0 * t, 0.0, 0.0]);
            imm.step(dt, &z, &h, &r);
        }

        // CV (mode 0) should have higher probability than CA (mode 1) for straight line
        assert!(
            imm.mode_probabilities[0] > imm.mode_probabilities[1],
            "Expected CV dominant for straight line: mu = {:?}",
            imm.mode_probabilities
        );
    }

    // 6.5: CV+CA on straight line -> CV dominant
    /// Run `cv_ca(sigma_a, sigma_j)` for 20 scans on a noise-free 50 m/s
    /// straight line and return the final mode probabilities.
    fn straight_line_mode_probabilities(sigma_a: f64, sigma_j: f64) -> DVector<f64> {
        let x0 = DVector::from_column_slice(&[0.0, 50.0, 0.0, 0.0, 0.0, 0.0]);
        let p0 = DMatrix::identity(6, 6) * 100.0;
        let mut imm = ImmFilter::new(ImmConfig::cv_ca(sigma_a, sigma_j), &x0, &p0);
        let h = pos_obs_h();
        let r = DMatrix::identity(3, 3) * 25.0;
        for step in 0..20 {
            let t = (step + 1) as f64;
            let z = DVector::from_column_slice(&[50.0 * t, 0.0, 0.0]);
            imm.step(1.0, &z, &h, &r);
        }
        imm.mode_probabilities.clone()
    }

    #[test]
    fn cv_ca_straight_line_tighter_model_dominant() {
        // Correction, not tuning (correct-native-imm-mode-policies, F1): this
        // test used to assert that CV dominates `cv_ca(5, 1)` on a straight
        // line. That held only because CA's acceleration was reset to
        // variance 100 at every scan. With acceleration carried, CA with
        // σ_j = 1 is the tighter straight-line model (per-scan position
        // process noise far below CV's σ_a = 5), so it dominates; with the
        // noises swapped, CV does.
        let mu = straight_line_mode_probabilities(5.0, 1.0);
        assert!(mu[1] > 0.5, "CA should dominate cv_ca(5, 1): μ = {mu:?}");
        let mu = straight_line_mode_probabilities(1.0, 5.0);
        assert!(mu[0] > 0.5, "CV should dominate cv_ca(1, 5): μ = {mu:?}");
    }

    // 6.6: CV+CTRV mode switching on maneuver

    // -----------------------------------------------------------------------
    // Pluggable leaf filter (imm-pluggable-leaf-filter change)
    // -----------------------------------------------------------------------

    /// Deterministic LCG for reproducible measurement noise.
    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn next_gauss(&mut self) -> f64 {
            let s: f64 = (0..12).map(|_| self.next_unit()).sum();
            s - 6.0
        }
    }

    /// Position-only observation of the common `[x,vx,y,vy,z,vz]` state.
    fn pos_obs_h() -> DMatrix<f64> {
        DMatrix::from_row_slice(
            3,
            6,
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                1.0, 0.0,
            ],
        )
    }

    // Spec: "All three filters satisfy the trait" — exercise each concrete
    // filter through `&mut dyn LeafFilter` and assert it matches calling the
    // inherent methods directly (no behavioural change via the trait object).
    #[test]
    fn leaf_filter_trait_object_matches_inherent() {
        let x0 = DVector::from_column_slice(&[0.0, 5.0, 0.0, -3.0, 0.0, 1.0]);
        let p0 = DMatrix::identity(6, 6) * 50.0;
        let model = ConstantVelocity::new(1.0);
        let h = pos_obs_h();
        let r = DMatrix::identity(3, 3) * 9.0;
        let z = DVector::from_column_slice(&[5.0, -3.0, 1.0]);

        // (boxed-as-trait-object, concrete-via-inherent) pairs.
        let mut ekf_obj: Box<dyn LeafFilter> =
            Box::new(ExtendedKalmanFilter::new(x0.clone(), p0.clone()));
        let mut ekf_inh = ExtendedKalmanFilter::new(x0.clone(), p0.clone());
        let mut ukf_obj: Box<dyn LeafFilter> = Box::new(UnscentedKalmanFilter::new(
            x0.clone(),
            p0.clone(),
            UkfParams::default(),
        ));
        let mut ukf_inh = UnscentedKalmanFilter::new(x0.clone(), p0.clone(), UkfParams::default());
        let mut ckf_obj: Box<dyn LeafFilter> =
            Box::new(CubatureKalmanFilter::new(x0.clone(), p0.clone()));
        let mut ckf_inh = CubatureKalmanFilter::new(x0.clone(), p0.clone());

        ekf_obj.predict(&model, 1.0);
        ekf_obj.update_linear(&z, &h, &r);
        ekf_inh.predict(&model, 1.0);
        ekf_inh.update_linear(&z, &h, &r);
        ukf_obj.predict(&model, 1.0);
        ukf_obj.update_linear(&z, &h, &r);
        ukf_inh.predict(&model, 1.0);
        ukf_inh.update_linear(&z, &h, &r);
        ckf_obj.predict(&model, 1.0);
        ckf_obj.update_linear(&z, &h, &r);
        ckf_inh.predict(&model, 1.0);
        ckf_inh.update_linear(&z, &h, &r);

        assert!((ekf_obj.x() - &ekf_inh.x).norm() < 1e-12);
        assert!((ekf_obj.p() - &ekf_inh.p).norm() < 1e-12);
        assert!((ukf_obj.x() - &ukf_inh.x).norm() < 1e-12);
        assert!((ukf_obj.p() - &ukf_inh.p).norm() < 1e-12);
        assert!((ckf_obj.x() - &ckf_inh.x).norm() < 1e-12);
        assert!((ckf_obj.p() - &ckf_inh.p).norm() < 1e-12);
        assert!(ekf_obj.x().iter().all(|v| v.is_finite()));
    }

    // Task 3.1 / spec "CKF-leaf IMM behavioural parity": a CKF-leaf bank
    // tracks the same fixed-seed trajectory within a tight tolerance of the
    // EKF-leaf bank, with valid mode probabilities throughout. CV+CA are
    // linear motion models, so the two leaf kinds are theoretically
    // identical here — the tolerance only absorbs arithmetic ordering.
    #[test]
    fn imm_ckf_leaf_matches_ekf_leaf() {
        let x0 = DVector::from_column_slice(&[0.0, 50.0, 0.0, 10.0, 0.0, 0.0]);
        let p0 = DMatrix::identity(6, 6) * 100.0;
        let h = pos_obs_h();
        let r = DMatrix::identity(3, 3) * 25.0;
        let dt = 1.0;

        let mut ekf_bank = ImmFilter::new(ImmConfig::cv_ca(5.0, 1.0), &x0, &p0);
        let mut ckf_bank =
            ImmFilter::with_leaf_kind(ImmConfig::cv_ca(5.0, 1.0), ImmLeafKind::Ckf, &x0, &p0);

        let mut rng = Lcg::new(20260518);
        let mut max_state_diff = 0.0_f64;

        for step in 0..40 {
            let t = (step + 1) as f64 * dt;
            // Mild constant-acceleration truth so both modes stay active.
            let true_x = 50.0 * t + 0.5 * 0.2 * t * t;
            let true_y = 10.0 * t;
            let z = DVector::from_column_slice(&[
                true_x + 3.0 * rng.next_gauss(),
                true_y + 3.0 * rng.next_gauss(),
                0.0,
            ]);

            let res_ekf = ekf_bank.step(dt, &z, &h, &r);
            let res_ckf = ckf_bank.step(dt, &z, &h, &r);

            let d = (&res_ekf.state - &res_ckf.state).amax();
            max_state_diff = max_state_diff.max(d);

            for res in [&res_ekf, &res_ckf] {
                let psum: f64 = res.mode_probabilities.iter().sum();
                assert!(
                    (psum - 1.0).abs() < 1e-9,
                    "mode probabilities must sum to 1, got {psum}"
                );
            }
        }

        assert!(
            max_state_diff < 1e-6,
            "CKF-leaf and EKF-leaf banks must agree on a linear-model \
             trajectory; max combined-state diff was {max_state_diff:e}"
        );
    }

    // Task 3.2: smoke test — a UKF-leaf bank produces finite output and
    // valid mode probabilities.
    #[test]
    fn imm_ukf_leaf_runs() {
        let x0 = DVector::from_column_slice(&[0.0, 30.0, 0.0, 0.0, 0.0, 0.0]);
        let p0 = DMatrix::identity(6, 6) * 100.0;
        let h = pos_obs_h();
        let r = DMatrix::identity(3, 3) * 16.0;
        let dt = 1.0;

        let mut bank =
            ImmFilter::with_leaf_kind(ImmConfig::cv_ca(5.0, 1.0), ImmLeafKind::Ukf, &x0, &p0);
        assert_eq!(bank.leaf_kind, ImmLeafKind::Ukf);

        for step in 0..12 {
            let t = (step + 1) as f64 * dt;
            let z = DVector::from_column_slice(&[30.0 * t, 0.0, 0.0]);
            let res = bank.step(dt, &z, &h, &r);

            assert!(
                res.state.iter().all(|v| v.is_finite()),
                "UKF-leaf combined state must be finite"
            );
            assert!(res.covariance.iter().all(|v| v.is_finite()));
            let psum: f64 = res.mode_probabilities.iter().sum();
            assert!((psum - 1.0).abs() < 1e-9, "mode probs sum to {psum}");
            assert!(res.dominant_mode < bank.num_models());
        }
    }
}
