# cubature-kalman-filter Specification

## Purpose

A third-order spherical-radial cubature Kalman filter for nonlinear state estimation. Sits alongside `UnscentedKalmanFilter` in `thresh-filter`; usable wherever the latter is. Differs from UKF in three concrete ways: parameter-free (no `α`/`β`/`κ`), uses `2n` equally-weighted points instead of UKF's `2n+1` weighted points, and guarantees positive-definite covariance updates under the standard third-order rule.

## Requirements

### Requirement: CKF struct and constructor

`thresh-filter` MUST expose a public `CubatureKalmanFilter` type with the same construction surface as `UnscentedKalmanFilter` minus the tuning-parameters struct.

#### Scenario: Constructing a CKF

**WHEN** a developer calls `CubatureKalmanFilter::new(x, p)` with an `n`-vector mean `x` and an `n × n` covariance matrix `p`

**THEN** the constructor returns a fully initialised filter whose state is `(x, p)` and whose subsequent `predict` / `update` calls advance the standard third-order cubature-Kalman recursion

**SHALL** require no other parameters. There is no `CkfParams` struct (CKF is parameter-free).

#### Scenario: Constructor follows the UKF convention for mismatched dimensions

**WHEN** the constructor is called with mismatched `x` and `p` dimensions

**THEN** the constructor stores `x` and `p` as given without validating their dimensions, which is the convention `UnscentedKalmanFilter::new` uses (callers are trusted to pass a consistent pair)

**SHALL** match `UnscentedKalmanFilter::new`'s error-handling convention for consistency.

### Requirement: Cubature-point generation

The CKF MUST generate `2n` cubature points from its current `(x, p)` state using the third-order spherical-radial rule: form `S = chol(P)`, then emit points `x ± √n · S_{:,i}` for each column `i` of `S`. All points carry weight `1/(2n)`.

#### Scenario: Cubature points reproduce mean and covariance

**WHEN** the filter has state `(x, p)` of dimension `n`, and `2n` cubature points are generated

**THEN** the weighted mean of the points equals `x` and the weighted sample covariance of the points equals `p` within numerical tolerance (`1e-9` in matrix norm on a 4D test)

**SHALL** be enforced by a unit test that constructs a fixed non-degenerate, non-diagonal `(x, p)` and round-trips it through cubature-point generation.

### Requirement: Predict step

The CKF's predict step MUST propagate each cubature point through the supplied `MotionModel`, recompute the mean and covariance with equal weights, and add the model's process-noise covariance.

#### Scenario: Predict over an identity motion model preserves state

**WHEN** the filter is constructed with arbitrary `(x, p)` and `predict` is called with an identity motion model and zero process noise

**THEN** the post-predict `(x, p)` equals the pre-predict `(x, p)` within numerical tolerance

**SHALL** verify that no spurious drift is introduced by the cubature-point round-trip.

#### Scenario: Predict adds process noise correctly

**WHEN** the predict step is called with a non-zero process-noise matrix `Q` from the motion model

**THEN** the post-predict covariance is `cov(propagated points) + Q`

**SHALL** preserve positive-definiteness of `P` provided `Q` is positive-semidefinite.

### Requirement: Update step

The CKF MUST expose both a closure-based nonlinear update and a closed-form linear update, matching `UnscentedKalmanFilter`'s API.

#### Scenario: Linear update converges to truth

**WHEN** the filter is initialised with a coarse prior, given a linear measurement function `h`, and stepped with repeated noisy measurements drawn from the true state

**THEN** the estimated state converges to the truth and the trace of the covariance decreases monotonically over the measurement sequence

**SHALL** be tested at `n = 4` over at least 20 measurements with a fixed seed for reproducibility.

#### Scenario: Nonlinear bearings-only update reduces uncertainty

**WHEN** the filter is given a bearings-only measurement function (atan2 of state position components) and stepped with multiple measurements at different sensor positions

**THEN** the position covariance shrinks over the measurement sequence

**SHALL** be enforced by a CKF unit test. `ukf::tests` has no bearings-only case, so there is no UKF twin to mirror.

### Requirement: Covariance invariants under perturbation

After every `predict` and `update` call, the CKF's covariance matrix MUST remain symmetric (within `||P - P^T|| < 1e-9`) and positive-definite (smallest eigenvalue strictly greater than zero).

#### Scenario: Random predict/update sequence preserves invariants

**WHEN** the filter is driven with a deterministically-seeded sequence of random `predict` and `update` calls for at least 100 iterations

**THEN** the symmetry and positive-definiteness checks above pass after every step

**SHALL** be a property test asserting both invariants in a single loop.

### Requirement: Parity with UKF on linear problems

CKF and UKF MUST produce posterior estimates that agree within tight tolerances on linear-Gaussian problems (where both filters are theoretically equivalent to the standard Kalman filter).

#### Scenario: CKF and UKF agree on a linear-Gaussian benchmark

**WHEN** both filters are initialised with the same `(x, p)` and stepped with the same linear motion model, the same measurement matrix `H`, and the same noisy measurement sequence

**THEN** the posterior means agree within `1e-6` per element and the posterior covariances agree within `1e-4` per element

**SHALL** be a shared test fixture that exercises both filters in parallel for at least 10 measurement steps.

### Requirement: IMM-compatible state representation
The CKF MUST use the same flat `(mean, covariance)` state representation as the other `thresh-filter` filters so that the IMM pluggable-leaf abstraction can use it without changing the CKF API.

**Note**: The `imm-pluggable-leaf-filter` capability wires the CKF in as an IMM-bank leaf: `CubatureKalmanFilter` implements the `LeafFilter` trait in `thresh-filter::imm` and is selected with `ImmLeafKind::Ckf`. `StateMapping` is implemented per motion model, not per filter.

#### Scenario: CKF state representation matches the sibling filters

**WHEN** a `CubatureKalmanFilter` is constructed and stepped

**THEN** its public state is a `DVector<f64>` mean `x` and a `DMatrix<f64>` covariance `p`, identical in shape and semantics to `ExtendedKalmanFilter` / `UnscentedKalmanFilter`

**SHALL** be the only IMM guarantee made by this capability; the `imm-pluggable-leaf-filter` capability owns the trait and the IMM-leaf behavioural parity test.

### Requirement: Filter-kind selector (conditional)

If `thresh-tracker` exposes a `FilterKind`-style enum or selector for choosing between KF / EKF / UKF, that enum MUST be extended with a `Ckf` variant.

#### Scenario: Selecting CKF at the tracker level

**WHEN** a tracker is configured with `FilterKind::Ckf` (or equivalent selector value)

**THEN** the tracker instantiates a `CubatureKalmanFilter` for each new track and uses it for all subsequent predict/update calls

**SHALL** be a no-op requirement if `thresh-tracker` does not expose a filter-kind selector. It currently exposes none, so this requirement is a no-op today; the IMM leaf is selected in `thresh-filter` with `ImmLeafKind`.

### Requirement: No new external dependencies

The CKF implementation MUST NOT add any new external crates to `thresh-filter`'s `Cargo.toml`. `nalgebra` provides the Cholesky decomposition and matrix arithmetic needed.

#### Scenario: Cargo lockfile remains unchanged for thresh-filter

**WHEN** `cargo build -p thresh-filter` is run after the CKF implementation lands

**THEN** the diff to `Cargo.lock` is limited to thresh-filter's own version bump (if any), with no new third-party entries

**SHALL** be verified by inspecting the PR diff before merge.

### Requirement: CKF update diagnostics parity with UKF
The `CubatureKalmanFilter` SHALL expose the same update-diagnostics surface added to the UKF: at the completion of each measurement update, the innovation and the cubature-point-derived innovation covariance `S` actually used in that update; plus the predicted (pre-update) state and covariance, readable after `predict` and before the subsequent `update`.

#### Scenario: CKF diagnostics feed NIS
- **WHEN** the CKF's exposed innovation and `S` from a consistent linear-Gaussian run of `N` updates with measurement dimension `m` are passed to the `thresh-eval` NIS computation
- **THEN** the average NIS SHALL fall inside the two-sided 95% bounds of the time-average test (chi-squared with `N·m` degrees of freedom, divided by `N`)

### Requirement: CKF exposes the cubature-point innovation covariance
The `S` exposed by the `CubatureKalmanFilter` SHALL be the value computed from the propagated cubature points inside `update` / `update_linear` — it is not reconstructable by callers.

#### Scenario: Cubature-point S is exposed from the update
- **WHEN** a CKF performs a nonlinear update and its internally computed cubature-point innovation covariance is compared against the exposed `S`
- **THEN** they SHALL be identical (same computation, not an approximation)

### Requirement: CKF diagnostics are non-breaking and match the UKF surface
The CKF update-diagnostics addition SHALL be non-breaking for existing CKF callers and SHALL preserve the CKF's spec'd API parity with `UnscentedKalmanFilter`: the diagnostics SHALL be exposed through the same mechanism, with the same names, types, and pre-first-update semantics as the UKF's.

#### Scenario: Diagnostics parity with UKF on a linear-Gaussian problem
- **WHEN** a CKF and a UKF are initialised identically and driven with the same linear measurement model and the same measurement sequence
- **THEN** their exposed innovations SHALL agree within `1e-6` per element and their exposed innovation covariances within `1e-4` per element, mirroring the existing CKF/UKF posterior-parity tolerances

#### Scenario: Existing CKF callers and tests are unaffected
- **WHEN** the workspace is built and tested after the diagnostics are added
- **THEN** all pre-existing CKF call sites SHALL compile without modification and all pre-existing CKF tests SHALL pass with unchanged expected values
