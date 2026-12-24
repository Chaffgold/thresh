# imm-pluggable-leaf-filter Specification

## Purpose
Define the pluggable IMM leaf-filter contract in `thresh-filter`: the
`LeafFilter` trait surface (predict/update plus state accessors and mutators),
selectable leaf-filter construction (`ImmLeafKind`), and the parity and scope
guarantees for EKF/UKF/CKF-backed IMM banks.

## Requirements

### Requirement: LeafFilter trait

`thresh-filter` MUST expose a `LeafFilter` trait capturing the predict/update contract plus state accessors **and mutators** — `x()`, `p()`, `set_x()`, `set_p()` — the IMM bank needs (the interaction step writes mixed state back into each leaf, so setters are mandatory, not optional). It MUST implement the trait for `ExtendedKalmanFilter`, `UnscentedKalmanFilter`, and `CubatureKalmanFilter`.

#### Scenario: All three filters satisfy the trait

**WHEN** the bank holds a `Box<dyn LeafFilter>` and calls `predict`, `update_linear`, and the state accessors

**THEN** an EKF, a UKF, and a CKF instance each behave correctly through the trait object with no behavioural change versus calling their inherent methods directly

**SHALL** be covered by a unit test exercising each concrete filter through `&dyn LeafFilter`.

### Requirement: CKF-leaf IMM behavioural parity

An IMM bank configured with CKF leaves MUST track a synthetic trajectory within statistical equivalence of the equivalent EKF-leaf bank, with valid mode probabilities throughout.

#### Scenario: CKF-leaf bank matches EKF-leaf bank on a fixed seed

**WHEN** two IMM banks are built from equivalent `ImmConfig`s — one via `ImmFilter::new` (Ekf), one via `ImmFilter::with_leaf_kind(.., Ckf, ..)` — and stepped over the same fixed-seed synthetic trajectory

**THEN** the combined-state RMSE difference between the two banks is within a tight tolerance and each bank's mode probabilities sum to one at every step

**SHALL** be a single deterministic test asserting both conditions.

### Requirement: No tracker-side selector and no new dependencies

`thresh-tracker` MUST NOT expose a selector for the IMM leaf-filter kind: the kind is chosen only through `ImmFilter::with_leaf_kind`. The leaf-filter kinds MUST be provided by `thresh-filter`'s existing runtime dependencies, so that supporting or selecting them adds no package to `Cargo.lock` and no runtime (non-dev) dependency to `thresh-filter`. A development-only dependency of `thresh-filter` on a package already in `Cargo.lock` is outside this requirement.

#### Scenario: Dependency and scope boundary held

**WHEN** a change to the IMM leaf filters or their selection is built and its diff reviewed

**THEN** `Cargo.lock` gains no new third-party entries, `thresh-filter` gains no runtime (non-dev) dependency, and `crates/thresh-tracker/` gains no leaf-kind selector

**SHALL** be verified by inspecting the PR diff before merge.

### Requirement: Selectable IMM leaf kind with source-compatible constructors

The IMM bank MUST expose an `ImmLeafKind` (`Ekf` / `Ukf` / `Ckf`) that selects the leaf filter for every mode. The kind is chosen at construction via `ImmFilter::with_leaf_kind` and owned by the `ImmFilter` instance. `ImmFilter::new` MUST default to `Ekf`, and MUST produce results bit-identical to `ImmFilter::with_leaf_kind` with `ImmLeafKind::Ekf` on the same inputs.

#### Scenario: Default leaf kind equals an explicit EKF leaf

**WHEN** two banks are built from the same `cv_ca`, `cv_ctrv` or `cv_ca_ctrv_ct` configuration and initial estimate, one via `ImmFilter::new` and one via `ImmFilter::with_leaf_kind(.., ImmLeafKind::Ekf, ..)`, and run the same fixed sequence of predictions and measurement updates

**THEN** both leaf kinds are `Ekf`, and every combined state, combined covariance and mode probability is bit-identical between the two banks

**SHALL** be enforced by a unit test for each of the three presets.

### Requirement: Source-compatible IMM configuration

`ImmConfig`, its public fields, and its `cv_ca` / `cv_ctrv` / `cv_ca_ctrv_ct` constructors MUST keep their names, field types and parameter lists, so that existing call sites compile without source edits. The filtering behaviour of the bank and of its presets is specified by the `imm-estimation` capability, not by this requirement. The leaf-kind selector is not a field on `ImmConfig`; the reason is recorded in `openspec/changes/archive/2026-06-09-imm-pluggable-leaf-filter/design.md` Decision 3.

#### Scenario: Existing call sites compile unchanged

**WHEN** the workspace's existing call sites are compiled against the change: `ImmConfig` (including struct literals of its four fields), its preset constructors, `ImmFilter::new` and `ImmFilter::with_leaf_kind`

**THEN** they compile without source edits

**SHALL** be verified by building every workspace crate and test target with those call sites unmodified.
