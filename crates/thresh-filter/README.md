# thresh-filter

Kalman filter family with configurable motion models for the thresh tracking
stack.

## Filters

| Filter | Type | Use it for |
|---|---|---|
| `kf` — Kalman Filter | Linear | Linear-Gaussian models; cheapest. |
| `ekf` — Extended KF | Jacobian linearization | Mildly nonlinear models; default IMM leaf. |
| `ukf` — Unscented KF | `2n + 1` weighted sigma points | Strongly nonlinear models; tunable via `UkfParams` (`alpha`, `beta`, `kappa`). |
| `ckf` — Cubature KF | `2n` equally-weighted cubature points | Strongly nonlinear models where robustness matters more than tuning flexibility. Parameter-free. |

All filters share the same surface: `new(x, p)` (UKF also takes `UkfParams`),
`predict(&dyn MotionModel, dt)`, `update_linear(z, h, r)` / closure `update`,
and public `x` / `p`.

Motion models (`models/`): CV, CA, CTRV, CT, and `VerticalCv`, which adds a
CV vertical channel `[z, vz]` to a planar model. The IMM filter (`imm`) blends
a bank of model-conditioned filters by Bayesian mode probability.

Model notes:

- **Process noise.** Every model's default process noise is symmetric and
  positive semidefinite for every `dt > 0`. CTRV's heading/turn-rate block is
  the discrete white-noise form the CV model uses per axis,
  `σ_ω² [[dt⁴/4, dt³/2], [dt³/2, dt²]]`. The earlier block
  `σ_ω² [[dt², dt], [dt, dt²]]` was indefinite for `dt < 1` s.
- **Turn-model Jacobians.** CTRV and CT evaluate their transition and
  Jacobian through `sin a / a` and `(1 − cos a)/a` with `a = ω·dt`, using a
  Taylor series near zero. Straight-line motion is the `ω = 0` case, and the
  turn-rate Jacobian column is kept at zero turn rate, so an EKF started at
  `ω = 0` can still learn a turn. The `omega_epsilon` fields no longer select
  a branch. CT's turning `dx/dω` had a sign error on its `vy` terms, now
  corrected.

## CKF vs UKF — when to choose which

Both are third-order-accurate deterministic-sample nonlinear filters and are
empirically interchangeable on linear and mildly nonlinear problems. Reach for
the **UKF** when you need the extra spread/prior flexibility its `(alpha,
beta, kappa)` knobs give and you are willing to tune them. Reach for the
**CKF** when you want a *parameter-free* filter that cannot mis-tune: its `2n`
points are equally and positively weighted, so the predicted covariance stays
positive-definite under the standard rule — useful for thresh's corner cases
(ballistic re-entry's wide dynamic range, hard-maneuvering UAVs, OTHR
ionospheric refraction) where a poorly-chosen UKF `kappa` can drive the
covariance indefinite. When in doubt on aerospace targets, prefer CKF.

CKF reference: I. Arasaratnam and S. Haykin, "Cubature Kalman Filters", *IEEE
Transactions on Automatic Control*, vol. 54, no. 6, pp. 1254–1269, June 2009.

## IMM leaf filter

The IMM bank's model-conditioned leaf is selectable — EKF, UKF, or CKF — via
the `ImmLeafKind` chosen at construction:

```rust
use thresh_filter::imm::{ImmConfig, ImmFilter, ImmLeafKind};

// Default leaf is EKF: bit-identical to an explicit `ImmLeafKind::Ekf` bank.
let ekf_bank = ImmFilter::new(ImmConfig::cv_ca(5.0, 1.0), &x0, &p0);

// Or pick the leaf kind explicitly (every mode uses the same kind).
let ckf_bank =
    ImmFilter::with_leaf_kind(ImmConfig::cv_ca(5.0, 1.0), ImmLeafKind::Ckf, &x0, &p0);
```

The kind is owned by the `ImmFilter` instance and also drives the
common-space measurement-update leaf. `ImmFilter::new` defaults to
`ImmLeafKind::Ekf` and is bit-identical to `with_leaf_kind(.., ImmLeafKind::Ekf,
..)`, and existing call sites compile unchanged. The filtering results are
specified by the `imm-estimation` capability (below); they changed with
`correct-native-imm-mode-policies`, whose CHANGELOG entry lists the behaviour
changes.

## IMM mathematics: specified, unspecified, verified

The `imm-estimation` capability specifies the IMM's mathematics and the
bank's mode policies; the policies it leaves open are listed under "Not
specified". In the common state `[x, vx, y, vy, z, vz]` (m, m/s):

- **Mixing.** `c_j = Σ_i π_ij μ_i`; for every mode with `c_j > 0`, however
  small, `μ_i|j = π_ij μ_i / c_j`, `x0_j = Σ_i μ_i|j x_i` and
  `P0_j = Σ_i μ_i|j [P_i + (x_i − x0_j)(x_i − x0_j)ᵀ]`, including the
  between-mode spread. A mode whose state contains the common components
  (such as CA) contributes their marginal. For a 1 s cycle, `Π` is the
  configured transition matrix.
- **Log-likelihood.** `ℓ = −½ (m ln 2π + 2 Σ ln L_ii + yᵀ S⁻¹ y)` with
  `y = z − H x̂`, `S = H P Hᵀ + R = L Lᵀ`, evaluated in log space from the
  Cholesky factor (`imm::innovation_log_likelihood`), so a positive-definite
  `S` with a determinant below the float64 range still has a finite `ℓ`.
  With the default EKF leaf, the update's gain uses the same `S`.
- **Numerical failures.** A measurement is usable only when `z` and `R` are
  finite and `R` is positive definite; a mode is usable only when, in
  addition, its `S` has a Cholesky factor and its `ℓ` is finite. Unusable
  modes are not updated, keep their prediction and get posterior 0. If no
  mode with `c_j > 0` is usable (always, for an unusable measurement), the
  update changes nothing: every mode stays at its prediction, `c` stays in
  effect and the result is the predicted combined estimate. With the default
  EKF leaf, an update does not panic on any measurement: the leaf solves with
  a Cholesky factorisation of `S`, as the usability check does, so it cannot
  fail on an `S` the check accepted. UKF and CKF leaves also factorise the
  mode's own covariance and panic if it cannot be repaired, for example when
  its variances span many tens of orders of magnitude. A measurement with
  `R = 0` is not usable. Mode probabilities containing a
  non-finite value make `combine` non-finite rather than silently finite.
- **Posterior.** With floor 0, the mode update is the exact Bayes posterior
  over the active modes, `μ⁺_j ∝ c_j exp(ℓ_j)`, at every finite
  log-likelihood (`imm::analytic_mode_posterior`). Each active `ℓ_j` is
  shifted by the largest before `ln c_j` is added, so the priors survive even
  at `ℓ ≈ −1e16`, and underflowing likelihoods give finite probabilities (for
  example `[0, 1]`), never NaN, and never a fallback to a uniform
  distribution or to `c` in place of the posterior.
- **Prediction and coasting.** `predict` leaves the predicted probabilities
  `c = Πᵀμ` in effect in `mode_probabilities` and returns the predicted
  (gating) combined estimate, the moment match of the predicted common
  estimates under `c`. `update_with_measurement` uses the probabilities in
  effect and applies no transition, so `k` coasted scans leave `(Πᵀ)ᵏ μ` in
  effect and an update without a prediction uses the last posterior. `step`
  equals `predict` followed by `update_with_measurement`, bit for bit.
- **Floor.** The default mode-probability floor is 0, so the default bank's
  mode update is the exact posterior. A configured floor `f` must satisfy
  `0 ≤ f < 1/N`; an update with any other value, or a non-finite one,
  panics before it modifies the bank. A positive floor is strict: the lowest
  active modes are pinned at exactly `f` (an underflowed active mode
  included), the others keep the ratios of their exact posteriors, and
  inactive modes stay at 0.
- **Zero-probability exclusion.** The only activity test is `c_j > 0`; there
  is no other threshold. A mode with `c_j = 0` is not mixed and keeps its own
  estimate, is still predicted (so it re-enters time-aligned) and updated,
  gets posterior exactly 0 whatever its log-likelihood, and a zero weight is
  skipped when estimates are combined.
- **Combination.** The output is the moment match
  `x = Σ_j μ⁺_j x_j`, `P = Σ_j μ⁺_j [P_j + (x_j − x)(x_j − x)ᵀ]` under
  whichever mode probabilities are in effect, including probabilities
  supplied by the learned classifier.
- **Components outside the common state are carried.** Interaction and the
  measurement update carry each mode's acceleration, turn rate or ballistic
  coefficient from its own estimate through
  `StateMapping::from_common_with_prior`, a conditional Gaussian regression
  on the mode's prior (its pre-mixing estimate at interaction, its
  prediction at the update). Fixed initial values (acceleration 0 with
  variance 100 (m/s²)², turn rate 0 with variance 1 (rad/s)², the configured
  ballistic coefficient) are used only at construction. For a mode whose
  state contains every common component (CA, the vertical CT, Reentry7) the
  common block is exactly the new common moments, and with the default EKF
  leaf the update equals the Kalman update of the full state. A
  caller-supplied mapping that does not override the method keeps the old
  reset.
- **Vertical channel of the preset turn modes.** In `ImmConfig::cv_ctrv` and
  `ImmConfig::cv_ca_ctrv_ct`, each turn mode is a planar CTRV or coordinated
  turn extended by `models::vertical_cv::VerticalCv`, so it carries its own
  `z`, `vz`, their variances and their cross-covariances, and reports them in
  the common state. The vertical channel uses the CV per-axis dynamics with
  `σ_z` equal to the preset's CV `σ_a`. The presets keep their parameter
  lists, transition matrices, initial probabilities and the CV, CA, CTRV, CT
  mode order. Verified by vertical-translation invariance tests.

**Not specified.** These are current implementation choices, not contract:

- the precision of mixing and of the posterior when a predicted
  probability is a subnormal float64 number;
- whether components outside the common state that two modes share in
  meaning (two CA modes' accelerations, CTRV's and CT's turn rates) are mixed
  across modes, as a full-state IMM would; the library carries each mode's
  own and does not mix them;
- for CTRV, the moment approximation of speed and heading (the library
  linearises at the prior mean) and how correlated components are carried
  through it, including at low speed. The library treats the speed as
  identifiable when `vx² + vy² > tr P_h`. Below that it drops the turn-rate
  regression, whose gain scales like `1/v`, so a hovering target's turn rate
  keeps its own marginal. When the new moments themselves are that slow,
  including a zero-velocity birth, it converts them isotropically: heading
  variance π²/3, speed variance `tr P_h`, uncorrelated;
- the common-state representation of a caller-assembled mode whose state
  lacks common-state components, such as the planar `CtrvMapping` and
  `CtMapping`, which still write `z = vz = 0` with variance 100 and are valid
  only when altitude is unobserved;
- how the transition matrix depends on the elapsed time, other than for a
  1 s cycle (currently applied once per prediction, as configured, for every
  `dt`);
- the maneuvering-detection performance of the preset banks (see below).

**Maneuvering detection (deferred).** The preregistered maneuvering criterion
of `resolve-stonesoup-mht-imm-claims` is run with its values unchanged by
`tests/imm_maneuvering_criterion.rs`, which pins the measured verdicts as
characterisation. 6 of 12 configurations pass all four conditions: every
0.15 rad/s turn, for both presets and every altitude. Every 0.05 rad/s turn
fails P2, because no turn mode exceeds 0.5 within five scans of the onset.
The maneuvering requirement is deferred to the preset and process-noise
study, and no preset is claimed to meet it.

**Verification.** `tests/imm_reference.rs` checks the specified mathematics
and mode policies against hand-derived exact rationals and an independent
reference (`tests/support/imm_oracle.rs`, which uses only `nalgebra` and
`std` and shares no code with this crate), at an absolute tolerance of 1e-10
plus a relative tolerance of 1e-9, with probability sums within 1e-12. Native
property tests cover what the reference does not reimplement: the preset
turn modes' vertical channel and construction values. Its native tests use
only configurations that depend on none of the open policies above.
`tests/imm_current_policy.rs` and `tests/imm_maneuvering_criterion.rs` pin
today's behaviour under those policies. Their tests are prefixed
`current_policy_` (with `harness_*` self-tests for the criterion) and are
characterisation, not evidence for the specification. All three targets are
protected by exact name in the native reference gate.

```sh
cargo test -p thresh-filter --test imm_reference --test imm_current_policy \
  --test imm_maneuvering_criterion
# Print every compared residual:
IMM_REFERENCE_RESIDUALS=1 cargo test -p thresh-filter --test imm_reference -- --nocapture
```

**Validation.** `ImmConfig::validate` rejects a configuration with no models;
with mismatched counts or dimensions; with any transition-matrix entry that
is non-finite (NaN, ±∞) or negative; with a transition-matrix row that does
not sum to one within 1e-6; with any initial mode probability that is
non-finite or negative; or with initial probabilities that do not sum to one
within 1e-6. The entry checks are new: a NaN entry, or a row such as
`[1.2, −0.2]` that sums to one, used to pass. The error names the offending
entry, for example `transition matrix entry (0, 1)` or
`initial mode probability 1`. Every library preset still validates, and
every configuration that still validates behaves exactly as before.

`ImmFilter::new`, `ImmFilter::with_leaf_kind` and
`thresh_tracker::tracker::MultiObjectTracker::new_imm_position` panic on a
rejected configuration (see their `# Panics` sections), while
`MultiObjectTracker::new_imm_position_learned` returns the error. Call
`validate()` first to handle an invalid configuration without panicking.

## `learned-imm` feature (Track B)

The optional `learned-imm` feature (off by default) adds `imm_adapter`, which
loads an ONNX mode classifier via `thresh-inference` and lets the IMM use
*learned* mode probabilities instead of the analytic Markov update:

```sh
cargo build -p thresh-filter --features learned-imm   # pulls the ort/ONNX stack
```

`ImmModeAdapter::from_onnx(path)` loads the checkpoint; `LearnedImmFilter` wraps
an `ImmFilter`, feeding it the classifier's probabilities once a full 10-step
window of filter-state projections (`project_filter_state`, 13-dim: state,
covariance diagonal, and elapsed seconds) exists, and
falling back to the analytic update on any error. The wrapper only overwrites
the public `mode_probabilities` and re-runs `combine()`, so the analytic test
suite passes with the feature on, and the learned probabilities propagate
like any posterior at the next prediction. The
training/export pipeline lives under `python/` (see `TRAINING.md`); the feature
is feature-gated because the `ort`/ONNX-Runtime stack is heavy. Ships off by
default until the trained checkpoint meets its exit criterion.

History contains post-birth measurement updates (including tentative tracks),
not births or prediction-only states. The first elapsed value is zero; later
values include all prediction intervals since the previous update. The adapter
rejects legacy 12-wide ONNX models at load time with a re-export instruction.
