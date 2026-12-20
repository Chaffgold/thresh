# IMM Pluggable Leaf Filter Delta

## MODIFIED Requirements

### Requirement: No tracker-side selector and no new dependencies

`thresh-tracker` MUST NOT expose a selector for the IMM leaf-filter kind: the kind is chosen only through `ImmFilter::with_leaf_kind`. The leaf-filter kinds MUST be provided by `thresh-filter`'s existing runtime dependencies, so that supporting or selecting them adds no package to `Cargo.lock` and no runtime (non-dev) dependency to `thresh-filter`. A development-only dependency of `thresh-filter` on a package already in `Cargo.lock` is outside this requirement.

#### Scenario: Dependency and scope boundary held

**WHEN** a change to the IMM leaf filters or their selection is built and its diff reviewed

**THEN** `Cargo.lock` gains no new third-party entries, `thresh-filter` gains no runtime (non-dev) dependency, and `crates/thresh-tracker/` gains no leaf-kind selector

**SHALL** be verified by inspecting the PR diff before merge.

## REMOVED Requirements

### Requirement: Selectable IMM leaf kind with EKF default
**Reason**: `correct-native-imm-mode-policies` deliberately changes the results of every preset bank. Three parts of this requirement become false:
- **"Results identical to the pre-refactor implementation".** The change:
  - carries components outside the common state;
  - gives the turn modes their own vertical channel;
  - sets the default floor to zero, with exact exclusion of zero-probability modes;
  - propagates mode probabilities on prediction and weights the predicted output by them;
  - corrects the CTRV process noise and the CTRV and coordinated-turn Jacobians.
- **"`imm::tests` with no behavioural or assertion edits".** Two of that module's assertions encoded the old reset of components outside the common state and must be corrected, and its interaction test's tolerance of 1.0 was vacuous.
- **"Constructors MUST remain unchanged".** The `cv_ctrv` and `cv_ca_ctrv_ct` presets now build vertically extended turn modes, although their signatures are unchanged.

The scenario "Existing callers are byte-for-byte unchanged" therefore cannot be kept. The leaf-kind selection and EKF default it protected continue unchanged under "Selectable IMM leaf kind with source-compatible constructors", which renames this requirement; its constructor guarantee continues under "Source-compatible IMM configuration". The requirement also cited "design.md Decision 3", which no longer resolves in a live spec. It referred to `openspec/changes/archive/2026-06-09-imm-pluggable-leaf-filter/design.md` Decision 3.

**Migration**:
- **Callers need no source edits:**
  - `ImmLeafKind`, `ImmFilter::new`, `ImmFilter::with_leaf_kind`, `ImmConfig` and its fields, and the three preset constructors keep their names, types and parameter lists;
  - `ImmFilter::new` still defaults to `Ekf`.
- **Replacement guarantee.** Byte-identity with the pre-refactor bank is replaced by two guarantees:
  - `ImmFilter::new` is bit-identical to an explicit `Ekf` bank built from the same configuration;
  - call sites stay source-compatible.
- **Numbers change.** Filtering results, including every preset's, are now specified by the `imm-estimation` capability. A caller that depends on the previous numbers must pin a release from before `correct-native-imm-mode-policies`.

## ADDED Requirements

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
