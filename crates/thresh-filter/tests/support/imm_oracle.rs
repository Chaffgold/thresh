//! Independent IMM reference oracle (test support; no `#[test]` here).
//!
//! Written from the textbook interacting-multiple-model formulation (Blom and
//! Bar-Shalom 1988; Bar-Shalom, Li and Kirubarajan 2001, ch. 11) and the
//! closed-form fixture models declared below. It shares no code with the
//! production filter bank, its motion models, state mappings or leaf filters:
//! it imports only `nalgebra` and `std`, and a source check in
//! `imm_reference.rs` enforces that.
//!
//! Common state: `[x, vx, y, vy, z, vz]` in metres and metres per second.
//! The constant-acceleration (CA) fixture layout is
//! `[x, vx, ax, y, vy, ay, z, vz, az]`; its common-state marginal uses the
//! selector `[0, 1, 3, 4, 6, 7]`.
//!
//! The oracle has two layers:
//!
//! - **Specified path** — the specified mathematics of the `imm-estimation`
//!   capability, as the phase sequence
//!   `predicted_mode_probabilities → mixing_weights → mix_common →
//!   carry_extras → predict` ([`specified_predict`], which leaves `c` in
//!   effect and returns the `c`-weighted predicted output) and
//!   `joseph_update → carry_extras → mode_posterior → combine`
//!   ([`specified_update`], which applies no transition), composed by
//!   [`specified_cycle`]. Coasting is repeated prediction. A mode whose
//!   state is a linear selection of more than the common state (CA) carries
//!   its other components by the conditional regression of
//!   [`condition_on_common`] on its own prior. A mode whose predicted
//!   probability is exactly zero is excluded: it is not mixed, keeps its own
//!   estimate, is still predicted and updated, and gets posterior weight
//!   exactly zero, with no clamp; a zero weight is skipped in combination.
//! - **Current-policy layer** — [`CurrentPolicy`] and [`policy_cycle`]. Every
//!   unspecified policy is an explicit parameter there, so a characterisation
//!   test states which policy it emulates. The specified path never calls
//!   this layer; the layer reuses the specified phase helpers.

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

/// Common state dimension, `[x, vx, y, vy, z, vz]`.
pub const COMMON_DIM: usize = 6;

/// Indices of the common components inside the CA layout.
pub const CA_COMMON_INDICES: [usize; COMMON_DIM] = [0, 1, 3, 4, 6, 7];

/// Indices of the CA acceleration components (outside the common state).
pub const CA_ACCEL_INDICES: [usize; 3] = [2, 5, 8];

/// Test precondition for the mixing-invariant checks and the hand-derived
/// cases: every predicted probability exceeds this bound. The specification
/// itself is exact for every positive `c_j` ("Mixing probabilities and
/// weights") and excludes only an exactly-zero one, so this is a stronger
/// precondition than the specification needs. It keeps the fixtures away
/// from subnormal probabilities, whose precision is unspecified.
pub const SPECIFIED_PROBABILITY_BOUND: f64 = 1e-12;

/// A Gaussian estimate: mean and covariance.
#[derive(Clone, Debug)]
pub struct Gaussian {
    /// Mean vector.
    pub mean: DVector<f64>,
    /// Covariance matrix.
    pub cov: DMatrix<f64>,
}

impl Gaussian {
    /// Build a Gaussian from a mean slice and a covariance.
    pub fn new(mean: &[f64], cov: DMatrix<f64>) -> Self {
        Self {
            mean: DVector::from_column_slice(mean),
            cov,
        }
    }
}

/// A linear-Gaussian fixture mode `x' = F x + w`, `w ~ N(0, Q)`, with a
/// selector `S` whose product `S x` is the mode's common-state marginal.
#[derive(Clone, Debug)]
pub struct LinearMode {
    /// State transition matrix for the cycle's elapsed time.
    pub f: DMatrix<f64>,
    /// Process-noise covariance for the cycle's elapsed time.
    pub q: DMatrix<f64>,
    /// Common-state selector (`COMMON_DIM` rows, one column per state).
    pub selector: DMatrix<f64>,
}

/// Measurement `z` with linear common-state observation `H` and noise `R`.
#[derive(Clone, Debug)]
pub struct Measurement {
    /// Measurement vector.
    pub z: DVector<f64>,
    /// Observation matrix acting on the common state.
    pub h: DMatrix<f64>,
    /// Measurement noise covariance.
    pub r: DMatrix<f64>,
}

// ---------------------------------------------------------------------------
// Closed-form fixture models
// ---------------------------------------------------------------------------

/// Place one per-axis block on the diagonal for each of the three axes.
fn per_axis(block: &DMatrix<f64>) -> DMatrix<f64> {
    let b = block.nrows();
    let mut out = DMatrix::zeros(3 * b, 3 * b);
    for axis in 0..3 {
        out.view_mut((axis * b, axis * b), (b, b)).copy_from(block);
    }
    out
}

/// CV transition: per axis `[[1, dt], [0, 1]]`.
pub fn cv_transition(dt: f64) -> DMatrix<f64> {
    per_axis(&DMatrix::from_row_slice(2, 2, &[1.0, dt, 0.0, 1.0]))
}

/// CV discrete white-noise acceleration:
/// per axis `σ_a² [[dt⁴/4, dt³/2], [dt³/2, dt²]]`.
pub fn cv_process_noise(dt: f64, sigma_a: f64) -> DMatrix<f64> {
    let block = DMatrix::from_row_slice(
        2,
        2,
        &[
            dt.powi(4) / 4.0,
            dt.powi(3) / 2.0,
            dt.powi(3) / 2.0,
            dt.powi(2),
        ],
    );
    per_axis(&(block * (sigma_a * sigma_a)))
}

/// CA transition: per axis `[[1, dt, dt²/2], [0, 1, dt], [0, 0, 1]]`.
pub fn ca_transition(dt: f64) -> DMatrix<f64> {
    let block =
        DMatrix::from_row_slice(3, 3, &[1.0, dt, dt * dt / 2.0, 0.0, 1.0, dt, 0.0, 0.0, 1.0]);
    per_axis(&block)
}

/// CA continuous white-noise jerk:
/// per axis `σ_j² [[dt⁵/20, dt⁴/8, dt³/6], [dt⁴/8, dt³/3, dt²/2], [dt³/6, dt²/2, dt]]`.
pub fn ca_process_noise(dt: f64, sigma_j: f64) -> DMatrix<f64> {
    let block = DMatrix::from_row_slice(
        3,
        3,
        &[
            dt.powi(5) / 20.0,
            dt.powi(4) / 8.0,
            dt.powi(3) / 6.0,
            dt.powi(4) / 8.0,
            dt.powi(3) / 3.0,
            dt.powi(2) / 2.0,
            dt.powi(3) / 6.0,
            dt.powi(2) / 2.0,
            dt,
        ],
    );
    per_axis(&(block * (sigma_j * sigma_j)))
}

/// Selector `S` (6 x 9) with `common = S · ca_state`.
pub fn ca_common_selector() -> DMatrix<f64> {
    let mut s = DMatrix::zeros(COMMON_DIM, 9);
    for (row, &col) in CA_COMMON_INDICES.iter().enumerate() {
        s[(row, col)] = 1.0;
    }
    s
}

impl LinearMode {
    /// CV mode over `dt` seconds with acceleration noise `sigma_a`.
    pub fn cv(dt: f64, sigma_a: f64) -> Self {
        Self {
            f: cv_transition(dt),
            q: cv_process_noise(dt, sigma_a),
            selector: DMatrix::identity(COMMON_DIM, COMMON_DIM),
        }
    }

    /// CA mode over `dt` seconds with jerk noise `sigma_j`.
    pub fn ca(dt: f64, sigma_j: f64) -> Self {
        Self {
            f: ca_transition(dt),
            q: ca_process_noise(dt, sigma_j),
            selector: ca_common_selector(),
        }
    }

    /// Dimension of the mode's own state.
    pub fn state_dim(&self) -> usize {
        self.selector.ncols()
    }

    /// Whether the mode's state is the common state itself (no projection).
    pub fn is_common(&self) -> bool {
        self.selector == DMatrix::identity(COMMON_DIM, COMMON_DIM)
    }

    /// Common-state marginal `(S x, S P Sᵀ)` of an estimate in the mode's state.
    pub fn marginal(&self, g: &Gaussian) -> Gaussian {
        Gaussian {
            mean: &self.selector * &g.mean,
            cov: &self.selector * &g.cov * self.selector.transpose(),
        }
    }

    /// Prediction `(F x, F P Fᵀ + Q)` in the mode's own state.
    pub fn predict(&self, g: &Gaussian) -> Gaussian {
        Gaussian {
            mean: &self.f * &g.mean,
            cov: &self.f * &g.cov * self.f.transpose() + &self.q,
        }
    }
}

// ---------------------------------------------------------------------------
// Specified path: phase helpers
// ---------------------------------------------------------------------------

/// Common-state marginals of each mode's estimate.
pub fn common_marginals(modes: &[LinearMode], leaves: &[Gaussian]) -> Vec<Gaussian> {
    modes
        .iter()
        .zip(leaves)
        .map(|(m, g)| m.marginal(g))
        .collect()
}

/// Predicted mode probabilities `c_j = Σ_i π_ij μ_i`.
pub fn predicted_mode_probabilities(pi: &DMatrix<f64>, mu: &DVector<f64>) -> DVector<f64> {
    pi.transpose() * mu
}

/// Conditional mixing weights `μ_i|j = π_ij μ_i / c_j` (rows `i`, columns
/// `j`) for every destination with `c_j > threshold`; other columns are zero.
pub fn mixing_weights_above(
    pi: &DMatrix<f64>,
    mu: &DVector<f64>,
    c: &DVector<f64>,
    threshold: f64,
) -> DMatrix<f64> {
    let n = mu.len();
    DMatrix::from_fn(n, n, |i, j| {
        if c[j] > threshold {
            pi[(i, j)] * mu[i] / c[j]
        } else {
            0.0
        }
    })
}

/// Specified mixing weights: exact, excluding only an exactly-zero `c_j`.
pub fn mixing_weights(pi: &DMatrix<f64>, mu: &DVector<f64>, c: &DVector<f64>) -> DMatrix<f64> {
    mixing_weights_above(pi, mu, c, 0.0)
}

/// Mixed common moments of one destination, with its between-mode spread.
#[derive(Clone, Debug)]
pub struct MixedEstimate {
    /// `(x0_j, P0_j)`, where `P0_j` includes the spread.
    pub estimate: Gaussian,
    /// Spread `Σ_i μ_i|j (x_i − x0_j)(x_i − x0_j)ᵀ`.
    pub spread: DMatrix<f64>,
}

/// Mix destination `j`: `x0_j = Σ_i μ_i|j x_i` and
/// `P0_j = Σ_i μ_i|j [P_i + (x_i − x0_j)(x_i − x0_j)ᵀ]`. A zero weight
/// column gives zero moments.
pub fn mix_destination(commons: &[Gaussian], weights: &DMatrix<f64>, j: usize) -> MixedEstimate {
    let mut mean = DVector::zeros(COMMON_DIM);
    for (i, g) in commons.iter().enumerate() {
        mean += &g.mean * weights[(i, j)];
    }
    let mut own = DMatrix::zeros(COMMON_DIM, COMMON_DIM);
    let mut spread = DMatrix::zeros(COMMON_DIM, COMMON_DIM);
    for (i, g) in commons.iter().enumerate() {
        let d = &g.mean - &mean;
        own += &g.cov * weights[(i, j)];
        spread += (&d * d.transpose()) * weights[(i, j)];
    }
    MixedEstimate {
        estimate: Gaussian {
            mean,
            cov: own + &spread,
        },
        spread,
    }
}

/// Specified mixing for every destination: `Some` for `c_j > 0`, `None` for
/// an exactly-zero `c_j` (that mode is excluded from the cycle).
pub fn mix_common(
    commons: &[Gaussian],
    weights: &DMatrix<f64>,
    c: &DVector<f64>,
) -> Vec<Option<MixedEstimate>> {
    (0..c.len())
        .map(|j| (c[j] > 0.0).then(|| mix_destination(commons, weights, j)))
        .collect()
}

/// Prediction of a mixed common estimate for a mode whose state is the
/// common state (a mode with other components is predicted from its carried
/// estimate; see [`carry_extras`]).
pub fn predict_common(mode: &LinearMode, mixed: &Gaussian) -> Gaussian {
    assert!(
        mode.is_common(),
        "predict_common takes common-state modes only; carry the other components \
         with carry_extras and predict in the mode's own state"
    );
    mode.predict(mixed)
}

/// Kalman update output in the observed state.
#[derive(Clone, Debug)]
pub struct UpdateOutput {
    /// Posterior estimate (Joseph-form covariance).
    pub posterior: Gaussian,
    /// Innovation `y = z − H x̂`.
    pub innovation: DVector<f64>,
    /// Innovation covariance `S = H P Hᵀ + R`.
    pub innovation_cov: DMatrix<f64>,
    /// Model-conditioned log-likelihood of `z`.
    pub log_likelihood: f64,
}

/// Cholesky factor of a positive-definite innovation covariance.
fn cholesky(s: &DMatrix<f64>) -> Cholesky<f64, Dyn> {
    Cholesky::new(s.clone()).expect("innovation covariance must be positive definite")
}

/// `ln det S = 2 Σ ln L_ii` from the Cholesky factor `S = L Lᵀ`.
pub fn log_det_spd(s: &DMatrix<f64>) -> f64 {
    let l = cholesky(s).l();
    2.0 * (0..l.nrows()).map(|i| l[(i, i)].ln()).sum::<f64>()
}

/// Gaussian log-likelihood `−½ (m ln 2π + ln det S + yᵀ S⁻¹ y)`, evaluated in
/// log space through the Cholesky factor.
pub fn gaussian_log_likelihood(y: &DVector<f64>, s: &DMatrix<f64>) -> f64 {
    let maha = y.dot(&cholesky(s).solve(y));
    let m = y.len() as f64;
    -0.5 * (m * (2.0 * std::f64::consts::PI).ln() + log_det_spd(s) + maha)
}

/// Kalman update with gain `K = P Hᵀ S⁻¹` and the Joseph-form covariance
/// `(I − K H) P (I − K H)ᵀ + K R Kᵀ`.
pub fn joseph_update(prior: &Gaussian, m: &Measurement) -> UpdateOutput {
    let y = &m.z - &m.h * &prior.mean;
    let s = &m.h * &prior.cov * m.h.transpose() + &m.r;
    let k = cholesky(&s).solve(&(&m.h * &prior.cov)).transpose();
    let n = prior.mean.len();
    let i_kh = DMatrix::identity(n, n) - &k * &m.h;
    let cov = &i_kh * &prior.cov * i_kh.transpose() + &k * &m.r * k.transpose();
    UpdateOutput {
        posterior: Gaussian {
            mean: &prior.mean + &k * &y,
            cov,
        },
        log_likelihood: gaussian_log_likelihood(&y, &s),
        innovation: y,
        innovation_cov: s,
    }
}

/// Cholesky factor whose diagonal is finite and positive, or `None`.
fn try_cholesky(m: &DMatrix<f64>) -> Option<Cholesky<f64, Dyn>> {
    let factor = Cholesky::new(m.clone())?;
    let l = factor.l();
    (0..l.nrows())
        .all(|i| l[(i, i)].is_finite() && l[(i, i)] > 0.0)
        .then_some(factor)
}

/// Whether a measurement is usable (`imm-estimation`, "Mode usability"):
/// finite `z` and `R`, and `R` positive definite to working precision.
pub fn measurement_usable(m: &Measurement) -> bool {
    m.z.iter().all(|v| v.is_finite())
        && m.r.iter().all(|v| v.is_finite())
        && try_cholesky(&m.r).is_some()
}

/// Fallible [`joseph_update`]: `None` when `S` has no Cholesky factor with a
/// positive diagonal or the log-likelihood is not finite (the mode is then
/// not usable).
pub fn try_joseph_update(prior: &Gaussian, m: &Measurement) -> Option<UpdateOutput> {
    let y = &m.z - &m.h * &prior.mean;
    let s = &m.h * &prior.cov * m.h.transpose() + &m.r;
    let factor = try_cholesky(&s)?;
    let l = factor.l();
    let log_det = 2.0 * (0..l.nrows()).map(|i| l[(i, i)].ln()).sum::<f64>();
    let dim = y.len() as f64;
    let log_likelihood =
        -0.5 * (dim * (2.0 * std::f64::consts::PI).ln() + log_det + y.dot(&factor.solve(&y)));
    if !log_likelihood.is_finite() {
        return None;
    }
    let k = factor.solve(&(&m.h * &prior.cov)).transpose();
    let n = prior.mean.len();
    let i_kh = DMatrix::identity(n, n) - &k * &m.h;
    let cov = &i_kh * &prior.cov * i_kh.transpose() + &k * &m.r * k.transpose();
    Some(UpdateOutput {
        posterior: Gaussian {
            mean: &prior.mean + &k * &y,
            cov,
        },
        log_likelihood,
        innovation: y,
        innovation_cov: s,
    })
}

/// Normalise log weights in shifted coordinates:
/// `w_j = exp(lw_j − max) / Σ_k exp(lw_k − max)`. Normalising after the
/// shift, rather than adding the log normaliser back to `max`, keeps the
/// result summing to one when `|max|` is large. Entries of `−∞` map to
/// exactly zero.
pub fn normalise_log_weights(log_weights: &[f64]) -> DVector<f64> {
    let max = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max.is_finite(),
        "at least one finite log weight is required"
    );
    let shifted = DVector::from_iterator(
        log_weights.len(),
        log_weights.iter().map(|lw| (lw - max).exp()),
    );
    let sum = shifted.sum();
    shifted / sum
}

/// Exact Bayes posterior `μ⁺_j ∝ c_j exp(ℓ_j)` in log space. The
/// log-likelihoods are shifted by the largest one among modes with
/// `c_j > 0` before the log priors are added, so the priors survive even
/// when `|ℓ|` is large; the shift cancels in the normalisation. A mode with
/// `c_j = 0` gets exactly zero, whatever its log-likelihood.
pub fn mode_posterior(c: &DVector<f64>, log_likelihoods: &[f64]) -> DVector<f64> {
    let max_active = c
        .iter()
        .zip(log_likelihoods)
        .filter(|(cj, _)| **cj > 0.0)
        .map(|(_, &lj)| lj)
        .fold(f64::NEG_INFINITY, f64::max);
    let log_weights: Vec<f64> = c
        .iter()
        .zip(log_likelihoods)
        .map(|(&cj, &lj)| {
            if cj > 0.0 {
                cj.ln() + (lj - max_active)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    normalise_log_weights(&log_weights)
}

/// Strict mode-probability floor (`imm-estimation`, "Strict
/// mode-probability floor") applied to the exact posterior `mu` over the
/// `active` modes: the smallest `k` for which pinning the `k` lowest active
/// modes at `floor` and rescaling the rest to `1 − k·floor` leaves every
/// rescaled mode at least `floor`. Inactive modes stay at zero.
pub fn strict_floor(mu: &DVector<f64>, active: &[bool], floor: f64) -> DVector<f64> {
    let mut idx: Vec<usize> = (0..mu.len()).filter(|&j| active[j]).collect();
    idx.sort_by(|a, b| mu[*a].partial_cmp(&mu[*b]).expect("finite posterior"));
    for k in 0..idx.len() {
        let rest: f64 = idx[k..].iter().map(|&j| mu[j]).sum();
        let scale = (1.0 - floor * k as f64) / rest;
        if rest > 0.0 && mu[idx[k]] * scale >= floor {
            let mut out = DVector::zeros(mu.len());
            for &j in &idx[..k] {
                out[j] = floor;
            }
            for &j in &idx[k..] {
                out[j] = mu[j] * scale;
            }
            return out;
        }
    }
    panic!("floor {floor} cannot be met by {} active modes", idx.len());
}

/// Moment match `x = Σ μ_j x_j`, `P = Σ μ_j [P_j + (x_j − x)(x_j − x)ᵀ]`.
pub fn combine(estimates: &[&Gaussian], mu: &[f64]) -> Gaussian {
    let dim = estimates[0].mean.len();
    let mut mean = DVector::zeros(dim);
    for (g, &w) in estimates.iter().zip(mu) {
        mean += &g.mean * w;
    }
    let mut cov = DMatrix::zeros(dim, dim);
    for (g, &w) in estimates.iter().zip(mu) {
        let d = &g.mean - &mean;
        cov += (&g.cov + &d * d.transpose()) * w;
    }
    Gaussian { mean, cov }
}

// ---------------------------------------------------------------------------
// Specified path: carried components outside the common state
// ---------------------------------------------------------------------------

/// Conditional regression of a prior's other components on new moments of
/// its common components (`imm-estimation`, "Conditional regression for
/// linear-selection modes"), in any dimension.
///
/// `common_idx` lists the prior's components that the new moments
/// `(c0, P0)` describe, in their order; `extra_idx` lists the others. With
/// the prior blocks `A_cc`, `A_ec`, `A_ee`, the gain is
/// `K = A_ec A_cc⁻¹` when `A_cc` is positive definite and zero otherwise,
/// and the result has common moments `(c0, P0)`, other mean
/// `e_p + K (c0 − c_p)`, cross-covariance `K P0` and other covariance
/// `A_ee + K (P0 − A_cc) Kᵀ`, in the prior's component order.
pub fn condition_on_common(
    prior: &Gaussian,
    common_idx: &[usize],
    extra_idx: &[usize],
    common: &Gaussian,
) -> Gaussian {
    let (nc, ne) = (common_idx.len(), extra_idx.len());
    let block = |rows: &[usize], cols: &[usize]| {
        DMatrix::from_fn(rows.len(), cols.len(), |r, c| prior.cov[(rows[r], cols[c])])
    };
    let a_cc = block(common_idx, common_idx);
    let a_ec = block(extra_idx, common_idx);
    let a_ee = block(extra_idx, extra_idx);
    let c_p = DVector::from_fn(nc, |r, _| prior.mean[common_idx[r]]);
    let e_p = DVector::from_fn(ne, |r, _| prior.mean[extra_idx[r]]);
    // K = A_ec A_cc⁻¹, i.e. Kᵀ solves A_cc Kᵀ = A_ce.
    let gain = Cholesky::new(a_cc.clone())
        .map(|ch| ch.solve(&a_ec.transpose()).transpose())
        .unwrap_or_else(|| DMatrix::zeros(ne, nc));
    let extra_mean = e_p + &gain * (&common.mean - c_p);
    let cross = &gain * &common.cov;
    let extra_cov = a_ee + &gain * (&common.cov - &a_cc) * gain.transpose();

    let n = nc + ne;
    let mut mean = DVector::zeros(n);
    let mut cov = DMatrix::zeros(n, n);
    for (r, &i) in common_idx.iter().enumerate() {
        mean[i] = common.mean[r];
        for (c, &j) in common_idx.iter().enumerate() {
            cov[(i, j)] = common.cov[(r, c)];
        }
    }
    for (r, &i) in extra_idx.iter().enumerate() {
        mean[i] = extra_mean[r];
        for (c, &j) in common_idx.iter().enumerate() {
            cov[(i, j)] = cross[(r, c)];
            cov[(j, i)] = cross[(r, c)];
        }
        for (c, &j) in extra_idx.iter().enumerate() {
            cov[(i, j)] = extra_cov[(r, c)];
        }
    }
    Gaussian { mean, cov }
}

impl LinearMode {
    /// The mode's components that form the common state, in common order,
    /// and its other components, read from the selector.
    pub fn component_split(&self) -> (Vec<usize>, Vec<usize>) {
        let n = self.state_dim();
        let common: Vec<usize> = (0..COMMON_DIM)
            .map(|r| {
                (0..n)
                    .find(|&k| self.selector[(r, k)] == 1.0)
                    .expect("linear-selection mode: every common row selects a component")
            })
            .collect();
        let extra = (0..n).filter(|k| !common.contains(k)).collect();
        (common, extra)
    }
}

/// The mode's estimate after new common moments, carrying its other
/// components from `prior` by [`condition_on_common`]. For a common-state
/// mode this is the common moments themselves.
pub fn carry_extras(mode: &LinearMode, prior: &Gaussian, common: &Gaussian) -> Gaussian {
    if mode.is_common() {
        return common.clone();
    }
    let (common_idx, extra_idx) = mode.component_split();
    condition_on_common(prior, &common_idx, &extra_idx, common)
}

// ---------------------------------------------------------------------------
// Specified path: one cycle
// ---------------------------------------------------------------------------

/// Every intermediate of one specified IMM cycle. In `mixed`, `None` marks a
/// mode excluded because its predicted probability is exactly zero; an
/// excluded mode is still predicted and updated from its own estimate.
#[derive(Clone, Debug)]
pub struct SpecifiedCycle {
    /// Predicted mode probabilities `c`.
    pub c: DVector<f64>,
    /// Mixing weights `μ_i|j`.
    pub weights: DMatrix<f64>,
    /// Mixed common moments per destination.
    pub mixed: Vec<Option<MixedEstimate>>,
    /// Mixed estimates in each mode's own state, carrying its other
    /// components from its pre-mixing estimate.
    pub mixed_native: Vec<Option<Gaussian>>,
    /// Predicted estimates in each mode's own state.
    pub predicted_native: Vec<Option<Gaussian>>,
    /// Predicted common-state estimates per mode.
    pub predicted: Vec<Option<Gaussian>>,
    /// Common-state measurement updates per mode.
    pub updates: Vec<Option<UpdateOutput>>,
    /// Posterior estimates in each mode's own state, carrying its other
    /// components from its prediction.
    pub posterior_native: Vec<Option<Gaussian>>,
    /// Posterior mode probabilities `μ⁺`.
    pub posterior_mu: DVector<f64>,
    /// Combined posterior estimate.
    pub combined: Gaussian,
}

impl SpecifiedCycle {
    /// Posterior estimate of every mode, for the next cycle.
    ///
    /// # Panics
    /// Panics if a mode was excluded from this cycle.
    pub fn posterior_leaves(&self) -> Vec<Gaussian> {
        self.posterior_native
            .iter()
            .map(|g| g.as_ref().expect("mode excluded from cycle").clone())
            .collect()
    }

    /// Log-likelihood of every mode (`−∞` for an excluded mode).
    pub fn log_likelihoods(&self) -> Vec<f64> {
        active_log_likelihoods(&self.updates)
    }
}

/// Carry each active mode's other components onto its mixed common moments,
/// with its pre-mixing estimate as the prior. An excluded mode (no mixed
/// moments) keeps its own estimate.
fn carry_mixed(
    modes: &[LinearMode],
    leaves: &[Gaussian],
    mixed: &[Option<MixedEstimate>],
) -> Vec<Option<Gaussian>> {
    modes
        .iter()
        .zip(leaves.iter().zip(mixed))
        .map(|(mode, (leaf, m))| {
            Some(match m {
                Some(m) => carry_extras(mode, leaf, &m.estimate),
                None => leaf.clone(),
            })
        })
        .collect()
}

fn predict_active(
    modes: &[LinearMode],
    mixed_native: &[Option<Gaussian>],
) -> Vec<Option<Gaussian>> {
    modes
        .iter()
        .zip(mixed_native)
        .map(|(mode, g)| g.as_ref().map(|g| mode.predict(g)))
        .collect()
}

fn active_log_likelihoods(updates: &[Option<UpdateOutput>]) -> Vec<f64> {
    updates
        .iter()
        .map(|u| u.as_ref().map_or(f64::NEG_INFINITY, |u| u.log_likelihood))
        .collect()
}

/// The interaction and prediction phases of a specified cycle
/// (`imm-estimation`, "Mode-probability propagation at prediction" and
/// "Predicted combined estimate"). After it, `c` is the bank's mode
/// probabilities in effect.
#[derive(Clone, Debug)]
pub struct SpecifiedPrediction {
    /// Predicted mode probabilities `c = Πᵀμ`, left in effect.
    pub c: DVector<f64>,
    /// Mixing weights `μ_i|j`.
    pub weights: DMatrix<f64>,
    /// Mixed common moments per destination (`None` when excluded).
    pub mixed: Vec<Option<MixedEstimate>>,
    /// Mixed estimates in each mode's own state.
    pub mixed_native: Vec<Option<Gaussian>>,
    /// Predicted estimates in each mode's own state.
    pub predicted_native: Vec<Option<Gaussian>>,
    /// Predicted common-state estimates per mode.
    pub predicted: Vec<Option<Gaussian>>,
    /// The predicted combined estimate: the moment match of the predicted
    /// common estimates under `c`, skipping zero weights.
    pub predicted_output: Gaussian,
}

impl SpecifiedPrediction {
    /// Every mode's predicted estimate in its own state, as leaves for the
    /// next phase.
    pub fn predicted_leaves(&self) -> Vec<Gaussian> {
        self.predicted_native
            .iter()
            .map(|g| g.as_ref().expect("every mode is predicted").clone())
            .collect()
    }
}

/// Interaction and prediction over one cycle of transition matrix `pi`.
pub fn specified_predict(
    modes: &[LinearMode],
    leaves: &[Gaussian],
    mu: &DVector<f64>,
    pi: &DMatrix<f64>,
) -> SpecifiedPrediction {
    let commons = common_marginals(modes, leaves);
    let c = predicted_mode_probabilities(pi, mu);
    let weights = mixing_weights(pi, mu, &c);
    let mixed = mix_common(&commons, &weights, &c);
    let mixed_native = carry_mixed(modes, leaves, &mixed);
    let predicted_native = predict_active(modes, &mixed_native);
    let predicted: Vec<Option<Gaussian>> = modes
        .iter()
        .zip(&predicted_native)
        .map(|(mode, p)| p.as_ref().map(|p| mode.marginal(p)))
        .collect();
    let (estimates, weights_c): (Vec<&Gaussian>, Vec<f64>) = predicted
        .iter()
        .zip(c.iter())
        .filter(|&(_, &w)| w != 0.0)
        .map(|(p, &w)| (p.as_ref().expect("every mode is predicted"), w))
        .unzip();
    let predicted_output = combine(&estimates, &weights_c);
    SpecifiedPrediction {
        c,
        weights,
        mixed,
        mixed_native,
        predicted_native,
        predicted,
        predicted_output,
    }
}

/// The measurement-update phase: every mode's estimate in its own state,
/// the probabilities in effect `c` as the predicted probabilities, and no
/// transition applied.
#[derive(Clone, Debug)]
pub struct SpecifiedUpdate {
    /// Common-state measurement updates per mode.
    pub updates: Vec<Option<UpdateOutput>>,
    /// Posterior estimates in each mode's own state.
    pub posterior_native: Vec<Option<Gaussian>>,
    /// Posterior mode probabilities.
    pub posterior_mu: DVector<f64>,
    /// Combined posterior estimate.
    pub combined: Gaussian,
}

/// Moment match of the modes' common estimates under `weights`, skipping
/// exactly-zero weights.
fn combine_nonzero(modes: &[LinearMode], leaves: &[Gaussian], weights: &DVector<f64>) -> Gaussian {
    let marginals = common_marginals(modes, leaves);
    let (estimates, w): (Vec<&Gaussian>, Vec<f64>) = marginals
        .iter()
        .zip(weights.iter())
        .filter(|&(_, &wj)| wj != 0.0)
        .map(|(g, &wj)| (g, wj))
        .unzip();
    combine(&estimates, &w)
}

/// Measurement update of `leaves` (each mode's estimate in its own state)
/// with the probabilities in effect `c` (`imm-estimation`, "Mode usability"
/// and "Updates with unusable modes"). A mode is updated only when the
/// measurement and the mode are usable; an unusable mode keeps its estimate
/// and gets posterior zero. When no mode with `c_j > 0` is usable, every
/// mode keeps its estimate, `c` stays in effect, and the combined estimate
/// is taken under `c`.
pub fn specified_update(
    modes: &[LinearMode],
    leaves: &[Gaussian],
    c: &DVector<f64>,
    m: &Measurement,
) -> SpecifiedUpdate {
    let usable = measurement_usable(m);
    let updates: Vec<Option<UpdateOutput>> = modes
        .iter()
        .zip(leaves)
        .map(|(mode, leaf)| {
            if usable {
                try_joseph_update(&mode.marginal(leaf), m)
            } else {
                None
            }
        })
        .collect();
    let any_active = (0..c.len()).any(|j| c[j] > 0.0 && updates[j].is_some());
    if !any_active {
        return SpecifiedUpdate {
            posterior_native: leaves.iter().cloned().map(Some).collect(),
            posterior_mu: c.clone(),
            combined: combine_nonzero(modes, leaves, c),
            updates,
        };
    }
    let posterior: Vec<Gaussian> = modes
        .iter()
        .zip(leaves.iter().zip(&updates))
        .map(|(mode, (leaf, u))| match u {
            Some(u) => carry_extras(mode, leaf, &u.posterior),
            None => leaf.clone(),
        })
        .collect();
    let posterior_mu = mode_posterior(c, &active_log_likelihoods(&updates));
    SpecifiedUpdate {
        combined: combine_nonzero(modes, &posterior, &posterior_mu),
        posterior_native: posterior.into_iter().map(Some).collect(),
        posterior_mu,
        updates,
    }
}

/// One specified cycle: a prediction followed by an update, with no
/// unspecified policy. A mode whose state is a linear selection of more than
/// the common state carries its other components through interaction and
/// the update by [`carry_extras`].
pub fn specified_cycle(
    modes: &[LinearMode],
    leaves: &[Gaussian],
    mu: &DVector<f64>,
    pi: &DMatrix<f64>,
    m: &Measurement,
) -> SpecifiedCycle {
    let p = specified_predict(modes, leaves, mu, pi);
    let u = specified_update(modes, &p.predicted_leaves(), &p.c, m);
    SpecifiedCycle {
        c: p.c,
        weights: p.weights,
        mixed: p.mixed,
        mixed_native: p.mixed_native,
        predicted_native: p.predicted_native,
        predicted: p.predicted,
        updates: u.updates,
        posterior_native: u.posterior_native,
        posterior_mu: u.posterior_mu,
        combined: u.combined,
    }
}

// ---------------------------------------------------------------------------
// Current-policy layer (characterisation only; never called by the
// specified path)
// ---------------------------------------------------------------------------

/// Mode-probability propagation when a prediction is not followed by an
/// update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoastPolicy {
    /// Keep the pre-prediction probabilities (stale `μ`).
    KeepModeProbabilities,
    /// Propagate `μ ← Πᵀ μ`.
    PropagateModeProbabilities,
}

/// Weights of the predicted (pre-update) combined estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredictedOutputWeighting {
    /// Weight by the prior mode probabilities `μ`.
    PriorModeProbabilities,
    /// Weight by the predicted mode probabilities `c`.
    PredictedModeProbabilities,
}

/// Explicit values for every unspecified policy the oracle can emulate.
#[derive(Clone, Copy, Debug)]
pub struct CurrentPolicy {
    /// Mean re-created for each state component outside the common state
    /// (CA acceleration) when a common estimate is expanded.
    pub reconstruction_mean: f64,
    /// Variance re-created for each such component, with zero
    /// cross-covariance.
    pub reconstruction_var: f64,
    /// Minimum posterior mode probability, followed by renormalisation.
    pub floor: f64,
    /// Mixing computes `μ_i|j` only when `c_j` exceeds this; otherwise the
    /// mixed state and covariance are zero.
    pub mixing_threshold: f64,
    /// The mode update uses `ln max(c_j, clamp)`.
    pub mode_update_clamp: f64,
    /// Mode probabilities after a prediction without an update.
    pub coast: CoastPolicy,
    /// Weights of the predicted combined estimate.
    pub predicted_output: PredictedOutputWeighting,
}

impl CurrentPolicy {
    /// The declared current production floor.
    pub const DEFAULT_FLOOR: f64 = 0.01;

    /// The declared current production policy, with the given floor:
    /// reconstruction mean 0 and variance 100 (m/s²)², mixing threshold
    /// 1e-30, mode-update clamp 1e-300, stale coasting and prior-weighted
    /// predicted output.
    pub fn current(floor: f64) -> Self {
        Self {
            reconstruction_mean: 0.0,
            reconstruction_var: 100.0,
            floor,
            mixing_threshold: 1e-30,
            mode_update_clamp: 1e-300,
            coast: CoastPolicy::KeepModeProbabilities,
            predicted_output: PredictedOutputWeighting::PriorModeProbabilities,
        }
    }
}

/// Expand a common estimate into the mode's own state: `(Sᵀ x, Sᵀ P S)`, then
/// re-create every component outside the common state from the policy.
pub fn reconstruct(mode: &LinearMode, common: &Gaussian, policy: &CurrentPolicy) -> Gaussian {
    let st = mode.selector.transpose();
    let mut g = Gaussian {
        mean: &st * &common.mean,
        cov: &st * &common.cov * &mode.selector,
    };
    for k in (0..mode.state_dim()).filter(|&k| mode.selector.column(k).iter().all(|&v| v == 0.0)) {
        g.mean[k] = policy.reconstruction_mean;
        g.cov[(k, k)] = policy.reconstruction_var;
    }
    g
}

/// Current mode update: `ln max(c_j, clamp) + ℓ_j`, log-sum-exp, then the
/// floor and renormalisation.
pub fn policy_mode_update(
    c: &DVector<f64>,
    log_likelihoods: &[f64],
    policy: &CurrentPolicy,
) -> DVector<f64> {
    let log_weights: Vec<f64> = c
        .iter()
        .zip(log_likelihoods)
        .map(|(&cj, &lj)| cj.max(policy.mode_update_clamp).ln() + lj)
        .collect();
    let floored = normalise_log_weights(&log_weights).map(|p| p.max(policy.floor));
    let sum = floored.sum();
    floored / sum
}

/// Every intermediate of one current-policy cycle.
#[derive(Clone, Debug)]
pub struct PolicyCycle {
    /// Predicted mode probabilities `c`.
    pub c: DVector<f64>,
    /// Mixing weights after the mixing threshold.
    pub weights: DMatrix<f64>,
    /// Mixed common moments (zero below the mixing threshold).
    pub mixed_common: Vec<Gaussian>,
    /// Mixed estimates expanded into each mode's own state.
    pub mixed_native: Vec<Gaussian>,
    /// Predictions in each mode's own state.
    pub predicted_native: Vec<Gaussian>,
    /// Predicted combined common estimate under the output weighting.
    pub predicted_output: Gaussian,
    /// Common-space updates per mode (`None` when coasting).
    pub updates: Option<Vec<UpdateOutput>>,
    /// Each mode's estimate after the cycle, in its own state.
    pub leaves: Vec<Gaussian>,
    /// Mode probabilities after the cycle.
    pub mode_probabilities: DVector<f64>,
    /// Combined posterior common estimate (`None` when coasting).
    pub combined: Option<Gaussian>,
}

impl PolicyCycle {
    /// Log-likelihood of every mode (panics when coasting).
    pub fn log_likelihoods(&self) -> Vec<f64> {
        self.updates
            .as_ref()
            .expect("cycle coasted")
            .iter()
            .map(|u| u.log_likelihood)
            .collect()
    }
}

fn policy_predicted_output(
    modes: &[LinearMode],
    predicted: &[Gaussian],
    mu: &DVector<f64>,
    c: &DVector<f64>,
    policy: &CurrentPolicy,
) -> Gaussian {
    let weights = match policy.predicted_output {
        PredictedOutputWeighting::PriorModeProbabilities => mu,
        PredictedOutputWeighting::PredictedModeProbabilities => c,
    };
    let marginals = common_marginals(modes, predicted);
    let refs: Vec<&Gaussian> = marginals.iter().collect();
    combine(&refs, weights.as_slice())
}

/// Common-space update of every predicted mode, re-expanded by the policy.
fn policy_updates(
    modes: &[LinearMode],
    predicted: &[Gaussian],
    m: &Measurement,
    policy: &CurrentPolicy,
) -> (Vec<UpdateOutput>, Vec<Gaussian>) {
    let updates: Vec<UpdateOutput> = common_marginals(modes, predicted)
        .iter()
        .map(|g| joseph_update(g, m))
        .collect();
    let leaves = modes
        .iter()
        .zip(&updates)
        .map(|(mode, u)| reconstruct(mode, &u.posterior, policy))
        .collect();
    (updates, leaves)
}

fn coast_mode_probabilities(
    mu: &DVector<f64>,
    c: &DVector<f64>,
    policy: &CurrentPolicy,
) -> DVector<f64> {
    match policy.coast {
        CoastPolicy::KeepModeProbabilities => mu.clone(),
        CoastPolicy::PropagateModeProbabilities => c.clone(),
    }
}

/// The interaction and prediction phases of a current-policy cycle.
struct PolicyPrediction {
    c: DVector<f64>,
    weights: DMatrix<f64>,
    mixed_common: Vec<Gaussian>,
    mixed_native: Vec<Gaussian>,
    predicted_native: Vec<Gaussian>,
    predicted_output: Gaussian,
}

fn policy_predict(
    modes: &[LinearMode],
    leaves: &[Gaussian],
    mu: &DVector<f64>,
    pi: &DMatrix<f64>,
    policy: &CurrentPolicy,
) -> PolicyPrediction {
    let commons = common_marginals(modes, leaves);
    let c = predicted_mode_probabilities(pi, mu);
    let weights = mixing_weights_above(pi, mu, &c, policy.mixing_threshold);
    let mixed_common: Vec<Gaussian> = (0..modes.len())
        .map(|j| mix_destination(&commons, &weights, j).estimate)
        .collect();
    let mixed_native: Vec<Gaussian> = modes
        .iter()
        .zip(&mixed_common)
        .map(|(mode, g)| reconstruct(mode, g, policy))
        .collect();
    let predicted_native: Vec<Gaussian> = modes
        .iter()
        .zip(&mixed_native)
        .map(|(mode, g)| mode.predict(g))
        .collect();
    let predicted_output = policy_predicted_output(modes, &predicted_native, mu, &c, policy);
    PolicyPrediction {
        c,
        weights,
        mixed_common,
        mixed_native,
        predicted_native,
        predicted_output,
    }
}

/// One cycle under an explicit current policy. With `measurement = None` the
/// cycle coasts: leaves are the predictions and the mode probabilities follow
/// the coast policy.
pub fn policy_cycle(
    modes: &[LinearMode],
    leaves: &[Gaussian],
    mu: &DVector<f64>,
    pi: &DMatrix<f64>,
    measurement: Option<&Measurement>,
    policy: &CurrentPolicy,
) -> PolicyCycle {
    let p = policy_predict(modes, leaves, mu, pi, policy);
    let (updates, leaves, mode_probabilities, combined) = match measurement {
        None => (
            None,
            p.predicted_native.clone(),
            coast_mode_probabilities(mu, &p.c, policy),
            None,
        ),
        Some(m) => {
            let (updates, leaves) = policy_updates(modes, &p.predicted_native, m, policy);
            let lls: Vec<f64> = updates.iter().map(|u| u.log_likelihood).collect();
            let posterior = policy_mode_update(&p.c, &lls, policy);
            let marginals = common_marginals(modes, &leaves);
            let refs: Vec<&Gaussian> = marginals.iter().collect();
            let combined = combine(&refs, posterior.as_slice());
            (Some(updates), leaves, posterior, Some(combined))
        }
    };
    PolicyCycle {
        c: p.c,
        weights: p.weights,
        mixed_common: p.mixed_common,
        mixed_native: p.mixed_native,
        predicted_native: p.predicted_native,
        predicted_output: p.predicted_output,
        updates,
        leaves,
        mode_probabilities,
        combined,
    }
}
