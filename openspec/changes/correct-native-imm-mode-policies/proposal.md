# Proposal

## Why

The archived change `resolve-stonesoup-mht-imm-claims` specified only the policy-independent IMM mathematics. It listed the native bank's mode policies as unspecified because several are defective (F1–F8), and it named this change as the immediate follow-up. The defects affect every IMM tracker today:
- the turn modes of both turn presets fabricate `z = vz = 0`, so at altitude their probability is pinned at the floor and the combined altitude is biased by −99 m (B1) and −196 m (B2) at 10 km;
- acceleration and turn rate are reset at every scan;
- zero-probability modes can capture the posterior;
- coasting and gating use stale mode probabilities.

Prototyping exposed three further turn-model defects:
- the CTRV heading/turn-rate process noise is indefinite for dt < 1 s;
- CTRV and CT drop the turn-rate Jacobian column at zero turn rate;
- CT's turning-branch Jacobian has a sign error.

## What Changes

**Native fixes.**
- **BREAKING (behaviour): preset turn modes carry their own altitude (F2).** In `ImmConfig::cv_ctrv` and `ImmConfig::cv_ca_ctrv_ct`, every turn mode gains its own `[z, vz]`. The vertical channel uses constant-velocity dynamics at the preset's constant-velocity intensity σ_a. These stay unchanged: the constructor signatures, transition matrices, initial probabilities, the mode order (CV, CA, CTRV, CT) and the learned-classifier contract. The planar `CtrvMapping` and `CtMapping` stay, documented as valid only when altitude is unobserved.
- **BREAKING (behaviour): turn-model corrections, which reach every CTRV and CT user (maintainer decision D-B).**
  - The CTRV `[θ, ω]` process noise becomes σ_ω²[[dt⁴/4, dt³/2], [dt³/2, dt²]], the discrete white-noise form `cv.rs` uses (F1-Q).
  - The CTRV and CT Jacobians keep the turn-rate column at zero turn rate and are evaluated without cancellation near it (G1).
  - The sign of CT's turning-branch dx/dω `vy` term is corrected (G2).
  - CT's process noise was checked: it is positive semidefinite for every dt and does not change.
- **Mode-specific components are carried (F1).**
  - Acceleration, turn rate and ballistic coefficient survive interaction and update, by conditional Gaussian regression on each mode's own prior. Fixed initial values are used only at construction.
  - `StateMapping` gains a provided method whose default keeps the old reset, so custom mappings compile unchanged.
  - Disclosed limitation: components that two modes share are not mixed across modes.
- **Exact mode-probability policies.**
  - The default floor becomes 0 (was 0.01, renormalised). A configured floor is strict and validated (F3).
  - A single exclusion test, c_j > 0, replaces the 1e-30 and 1e-300 thresholds (F4).
  - The posterior is exact at every finite log-likelihood (LL-SHIFT).
  - A prediction propagates μ ← Πᵀμ (F5) and returns the c-weighted predicted estimate (F6).
- **Numerical failures (F8).**
  - The log-likelihood is computed from a Cholesky factor, in the same domain as the mode's update.
  - A mode whose innovation covariance is not positive definite is skipped for that scan.
  - A measurement with a non-finite component, or whose covariance R is not positive definite, makes no mode usable.
  - With no usable active mode, the whole bank, excluded modes included, stays at its prediction and does not panic.
  - Non-finite mode probabilities propagate through combination instead of yielding a confident zero estimate.
- **Smaller fixes.**
  - Π is documented as applied once per prediction (F7); its rate semantics stay unspecified.
  - A stated low-speed rule for CTRV, including the zero-speed birth prior.
  - The vacuous interaction-test tolerance and the mean-only mapping round trips are fixed (T).

**Tests and the criterion.**
- Ten `imm_current_policy` tests are re-homed as specified `imm_reference` tests under new names. The F7 and new characterisation pins remain.
- Two `imm::tests` tests that encoded F1 artefacts are handled, with recorded reasons. One is corrected in place. The other asserts a preset maneuvering response, which becomes unspecified, so it moves to `imm_current_policy` as labelled characterisation.
- New `imm::tests` show that `ImmFilter::new` is bit-identical to an explicit EKF bank for each preset.
- **Maneuvering requirement deferred (D-A).**
  - A new protected target, `imm_maneuvering_criterion`, pins each configuration's measured verdicts, with the preregistered values unchanged. Its fixed values that the preregistration left open need maintainer approval before the pins are measured.
  - No maneuvering SHALL is added. The gap is stated in the spec, the design, the README and the CHANGELOG.

**Re-baselines and coordination.**
- **Re-baselines, CPU only:**
  - the analytic eval baseline gains a dated note;
  - `imm-samples.parquet` is regenerated;
  - the stub ONNX is unchanged.
- **Coordination (D-C):** the pending `flight-data-training-pipeline` text and `TRAINING.md` are amended in place. D-C's cited lines do not hold the comparator numbers, so one further dated note and one further in-place edit are added and flagged for the maintainer to confirm (design Decision 15).
- **Dependencies:** `rand_chacha =0.9.0` and `rand_distr =0.5.1` become `thresh-filter` dev-dependencies. Both are already locked, so `Cargo.lock` gains no new package.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `imm-estimation`:
  The deltas target the split requirements that OpenSpec 2.4.1 (#175) introduced, and every requirement stays within its 500-character limit.
  - **MODIFIED (13):**
    - mixing: "Common-state mixing", "Mixing probabilities and weights" and "Mixed mean and covariance" (c_j > 0, with exclusion);
    - likelihood: "Model-conditioned log-likelihood" and "Log-likelihood state and log-space evaluation" (a Cholesky domain, finite below the float64 determinant range);
    - posterior: "Analytic mode-probability posterior" and "Zero-probability posterior" (active modes, exact at any finite ℓ, zero for inactive modes whatever their log-likelihood);
    - unspecified policies: "Explicitly unspecified mode policies", "Unspecified treatment of low-probability modes", "Unspecified state reconstruction and representation" and "Policy characterisation tests are labelled", reduced to the policies that stay open;
    - verification: "Independent IMM reference verification" and "IMM reference verification coverage".
  - **REMOVED (1):** "Unspecified gating-estimate and numerical-edge policies", because all three of its policies become specified.
  - **ADDED (19):**
    - log-space posterior: "Posterior evaluation in shifted log space";
    - carried components (F1): "Mode-specific state components", "Conditional regression for linear-selection modes", "Linear-selection round trip and full-state Kalman update" and "Carried components of speed-and-heading modes";
    - presets (F2): "Vertical channel of preset turn modes" and "Preset bank parameters and mode order";
    - exclusion and floor (F4, F3): "Zero-probability mode exclusion", "Mode-probability floor" and "Strict mode-probability floor";
    - prediction (F5, F6): "Mode-probability propagation at prediction" and "Predicted combined estimate";
    - numerical failures (F8): "Mode usability", "Updates with unusable modes" and "Non-finite mode probabilities in combination";
    - open policies: "Unspecified behaviour of caller-assembled banks" and "Unspecified maneuvering-detection performance";
    - verification: "IMM reference coverage of the corrected policies" and "Native property tests of the library's turn modes".
  - The Purpose is hand-edited at archive time.
- `imm-pluggable-leaf-filter`:
  - REMOVED "Selectable IMM leaf kind with EKF default" and ADDED "Selectable IMM leaf kind with source-compatible constructors" plus "Source-compatible IMM configuration". **This is a rename and split.** It drops the scenario "Existing callers are byte-for-byte unchanged", which this change deliberately falsifies. The delta carries the Reason and Migration.
  - MODIFIED "No tracker-side selector and no new dependencies": its dependency clause, written for its originating change, becomes a standing rule against new `Cargo.lock` packages and new runtime dependencies. Development-only dependencies on packages already locked are allowed.
- `state-estimation`: ADDED "Turn-model Jacobians exact across zero turn rate", "Positive-semidefinite default process noise" (with the CTRV discrete white-noise block) and "Vertical extension of planar motion models". "Configurable motion models" is unchanged.

## Impact

- **Code (`crates/thresh-filter`):**
  - `src/imm.rs`;
  - `src/models/{ctrv,coordinated_turn}.rs`;
  - a new vertical-extension model module, registered in `src/models.rs`;
  - rustdoc in `src/imm_adapter.rs`;
  - `tests/{imm_reference,imm_current_policy}.rs` and `tests/support/{imm_oracle,imm_fixtures}.rs`;
  - the new `tests/imm_maneuvering_criterion.rs`;
  - dev-dependencies in `Cargo.toml`.
- **Untouched:** `crates/thresh-tracker/`. Tracker behaviour changes only through the bank: gating, posteriors and altitude.
- **Gate:**
  - `scripts/native-reference-manifest.txt`;
  - `scripts/check-native-reference-tests.sh` (`REQUIRED_TARGETS` and its self-test);
  - `docs/native-reference-tests.md`.

  No CI workflow changes.
- **Docs and data:**
  - `crates/thresh-filter/README.md`, `CHANGELOG.md`, `docs/bridge-testing.md` and `docs/bridge-runtime.md`;
  - `docs/eval/flight-data-training-pipeline.md`;
  - `test-data/training/imm-classifier/{imm-samples.parquet,README.md}`;
  - `TRAINING.md` and the pending `flight-data-training-pipeline` text.
- **Results:**
  - every IMM preset, IMM tracker and eval baseline changes;
  - learned-IMM features shift, so any checkpoint trained on earlier features is invalid. None is checked in.
- **Dependencies on other PRs:**
  - #172 is merged, so `imm-estimation` is live.
  - #173, which archives `learned-imm-tracker-integration`, merged on 2026-12-20.
  - #175 upgraded the OpenSpec pin to 2.4.1 and split the live specs' long requirements. This change is rebased onto it.
- **Not addressed** (follow-ups in `design.md`):
  - the maneuvering SHALL and a preset/process-noise redesign (review P2-B);
  - Π rate semantics;
  - cross-mode mixing of shared components;
  - a sigma-point nonlinear CTRV update;
  - IMM with JPDA;
  - refreshing `Track.mode_probabilities` on coast;
  - trained-classifier acceptance (`flight-data-training-pipeline` 6.8 and 8.5).
