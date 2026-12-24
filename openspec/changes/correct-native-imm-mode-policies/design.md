# Design

## Context

See `proposal.md` for motivation and scope.

**Baseline.**
- `develop` at `7cd853f` (#175): `imm-estimation` is live (maintainer decision D-D, #172). No Rust source has changed since `0d7da47`, where this change was first planned. Every `path:line` below is against `7cd853f`.
- Planning uses the CI-pinned OpenSpec 2.4.1 (#175). Since 1.15.0, strict validation rejects a requirement whose text exceeds 500 characters. #175 therefore split the live specs' long requirements, and these deltas target the split structure.
- `learned-imm-tracker-integration` was archived by PR #173 (D-C), which merged on 2026-12-20.
- `flight-data-training-pipeline` stays active. Its open tasks are gated on GPU, data and rights.

**Evidence.**
- Research mapped the defects, their consumers and the spec surface.
- A scratch prototype, based on `bf79a2a` and never pushed, implemented them in six stages:

  | Prototype stage | Content |
  |---|---|
  | 0 | criterion harness |
  | 1 | F2 |
  | 2 | F1 |
  | 3 | F3–F8 and the log-likelihood shift |
  | 4a | G1 |
  | 4b | G2 |

- Two adversarial verification passes followed: one on harness fidelity, one on the mathematics of the fixes.
- Probe scripts and logs were ephemeral. Every number this change relies on is recorded here, and the committed tests re-derive it on the final code.
- Implementation may reuse prototype code. The prototype is not an evidence location.

**Defects** (all in `crates/thresh-filter`):

| ID | Location | Behaviour |
|---|---|---|
| F2 | `src/imm.rs:129-159`, `:215-230`, `:161-198`, `:232-249` | CTRV and CT write `z = vz = 0` into the common state, with variance 100 (`:139`, `:153-156`, `:226-228`), and drop the mixed `z`, `vz` on the way back. At altitude the turn modes sit at the floor (0.0099 for B1, 0.0196 for B2). Combined `z` is biased by −(floor share)·h: −99 m and −196 m at 10 km. The only `cv_ctrv` tests feed `z = 0` (`:1501`, `:1523`). |
| F1-Q | `src/models/ctrv.rs:115`, `:119-121` | The `[θ, ω]` block σ_ω²[[dt², dt], [dt, dt²]] is indefinite for every dt < 1 s; at dt 0.1 and σ_ω 0.5 its eigenvalues are −0.0225 and 0.0275. F1's reset masks this today. Once ω is carried, a B1 probe at dt 0.02 reached var ω = −0.186 and \|ω\| = 309 rad/s. |
| G1 | `src/models/ctrv.rs:73-78`, `src/models/coordinated_turn.rs:75-77` | The \|ω\| < 1e-6 Jacobian branch omits the ω column, so a CT EKF started at ω = 0 never leaves it. Just above the switch, the turning branch cancels catastrophically: CTRV dx/dω is off by about 2.5e-3 at ω = 2e-6. |
| G2 | `src/models/coordinated_turn.rs:86-87` | Wrong sign on the `vy` terms of dx/dω while turning (error ≈ 40 at ω 0.15, vy 40). |
| F1 | `src/imm.rs:104-108`, `:174`, `:193-195`, `:246-247`, `:315-316` | `from_common` re-creates acceleration (0, variance 100), turn rate (0, variance 1) and β (configured). It runs after every interaction (`:944-949`) and every update (`:1042-1044`). |
| F4 | `src/imm.rs:912`, `:1066` | Mixing skips c_j ≤ 1e-30 (zero mixed moments), and the mode update clamps c_j at 1e-300. A zero-probability mode captures the posterior when its ℓ exceeds the others' by more than 690.8 nats (probe: [0, 1] where the exact answer is [1, 0]). |
| LL-SHIFT | `src/imm.rs:1064-1083` | ln c_j is added before the max-shift. At ℓ ≈ −1e16, c = [0.6, 0.4] gives 0.881 instead of 0.917. |
| F3 | `src/imm.rs:837`, `:1085-1093` | The default floor is 0.01, applied as max-then-renormalise, so it is not a strict floor. |
| F5 | `src/imm.rs:959-963`, `:1056-1062` | `predict` leaves μ stale. The update recomputes c from that stale μ, so Π is applied once however many scans were coasted. |
| F6 | `src/imm.rs:962`, `:1099-1123` | The predicted (gating) output is weighted by μ, not c. |
| F7 | `src/imm.rs:896-907` | Π is applied once per prediction whatever dt (undocumented). |
| F8 | `src/imm.rs:1024-1032` | The inverse falls back to S + 1e-6 I, and ln\|det S\| is clamped at 1e-300 and sign-blind, while the leaf panics on a singular S (`src/ekf.rs:59-62`). |
| T | `src/imm.rs:1373-1381`, `:1165-1230` | The interaction test's tolerance is 1.0, and the CA, CTRV and CT mapping round trips (`:1165-1230`) check means only. The CV and Reentry7 round trips (`:1154-1162`, `:1235-1266`) already check covariance. |
| Low speed | `src/imm.rs:171-189` | At zero velocity, CTRV `from_common` gives θ and v zero variance. Tracker births have zero velocity (`crates/thresh-tracker/src/tracker.rs:23-24`, `:1037-1046`). With ω carried, slow targets (0–2 m/s, B1, EKF) inflate CTRV ω to 3.8–5.3 rad/s, because the regression gain scales like 1/v. |

**Consumers.**
- **Tracker:**
  - gates on the result of `predict` (`crates/thresh-tracker/src/tracker.rs:421-441`);
  - copies μ only after an update (`:823-853`);
  - never updates the bank on the JPDA path (`:567-633`).
- **Learned wrapper:** overwrites μ and re-combines (`src/imm_adapter.rs:245-254`). It needs the 4-mode order (`crates/thresh-core/src/motion_mode.rs:10-15`; `NUM_MODES`, `src/imm_adapter.rs:31`) and the 13-wide features of `project_filter_state` (`src/imm.rs:744-769`).
- **Bank B2 users** (`cv_ca_ctrv_ct(5, 1, 2, 0.1)`), all at 1000–1500 m:
  - the eval harness (`crates/thresh/src/eval_harness.rs:235`, `:260`);
  - training-data generation (`crates/thresh/src/training/mod.rs:202`).

**Specs and pending text.**
- **`imm-estimation`** lists F1–F8 as unspecified (`openspec/specs/imm-estimation/spec.md:144-186`). It already admits mixing beyond the common state (`:9`).
- **`imm-pluggable-leaf-filter`** promises results identical to the pre-refactor bank and unedited `imm::tests` (`openspec/specs/imm-pluggable-leaf-filter/spec.md:22-32`).
- **`state-estimation`** requires each model's Jacobian and default process noise but says nothing about positive semidefiniteness (`openspec/specs/state-estimation/spec.md:40-49`).
- **`flight-data-training-pipeline`** requires classical IMM to stay unchanged (`openspec/changes/flight-data-training-pipeline/specs/learned-tracker-components/spec.md:119`, `:121-127`).

**Maintainer decisions (binding).**
- **D-A:** land every fix. Commit the criterion harness as a protected target that pins each configuration's measured verdicts, with the criterion values unchanged. Do not add the maneuvering SHALL. Keep the gap explicit everywhere. Measure the pins on the final code.
- **D-B:** G1, G2 and F1-Q are in scope as separate tasks and commits, ahead of F1. MODIFY `state-estimation` for the CTRV process noise (discrete white-noise form) and check CT for the same defect.
- **D-C:** amend `flight-data-training-pipeline`'s pending text in place. Add dated notes, not rewrites.
- **D-D:** the deltas may MODIFY the live `imm-estimation`.

## Goals / Non-Goals

**Goals:**
- Fix F1–F8, LL-SHIFT, F1-Q, G1, G2 and T natively, and specify the corrected policies only where native demonstrably meets them.
- Keep every public signature source-compatible. Keep the learned contract unchanged: four modes in CV, CA, CTRV, CT order, and `(batch, 10, 13)` features.
- Record the preregistered criterion as protected characterisation, without tuning anything to it.
- Re-baseline the CPU-reproducible artefacts and keep the pending learned-IMM text true.

**Non-Goals:**
- **Deferred to the P2-B preset and process-noise study** (`docs/analysis/stonesoup-reference-review.md:410`):
  - the maneuvering SHALL;
  - preset redesign;
  - Π rate semantics;
  - heading-dependent CTRV process noise.
- **Other follow-ups:**
  - cross-mode mixing of shared components;
  - a sigma-point nonlinear update for CTRV;
  - any edit under `crates/thresh-tracker/`, including IMM with JPDA and the coast refresh of `Track.mode_probabilities`;
  - a trained classifier, or regenerating the ONNX stub.
- **Not edited:** the statements, inputs and expected values of every existing `imm_reference` test. Only the module documentation and one stale comment change. That comment (`tests/imm_reference.rs:816-819`) sits inside the body of `native_cv_ca_zero_destination_floor_zero_gives_exact_posterior`, so it is the only in-body edit.

## Decisions

### 1. F2: a generic vertical extension, with vertical mappings for the presets

**The change.**
- A new `models::vertical_cv::VerticalCv<M>` appends `[z, vz]` to any planar model:
  - transition `z ← z + vz·dt`;
  - block-diagonal Jacobian and process noise, with the vertical block σ_z²[[dt⁴/4, dt³/2], [dt³/2, dt²]] (`src/models/cv.rs:38-54`).
- New `CtrvVerticalMapping` (`[x, y, θ, v, ω, z, vz]`) and `CtVerticalMapping` (`[x, vx, y, vy, ω, z, vz]`) carry `z`, `vz` and their cross-covariances by identity.
- `cv_ctrv` and `cv_ca_ctrv_ct` use them, with **σ_z = the preset's CV σ_a**:
  - the turn modes and CV then share identical vertical dynamics, so vertical data cannot create spurious evidence between them;
  - CA keeps its own constant-acceleration vertical model.
- Unchanged: signatures, Π, μ0 and mode order.
- The planar `CtrvMapping` and `CtMapping` keep their arithmetic. Their rustdoc says they are valid only when z is unobserved. They are not deprecated, which avoids `#[allow(deprecated)]` churn under `-Dwarnings`.

**Disclosure.** The prototype used the turn mode's own σ_v. A verifier diagnostic with σ_z = CV σ_a gave the same 3/12 verdict set.

**P2-B constraint** (`docs/analysis/stonesoup-reference-review.md:410`: "do not change the learned model bank or checkpoint contract incidentally"). F2 and F1 shift the learned features deliberately, under D-A and D-B. The contract (four modes in order, `(batch, 10, 13)`) is kept (Goals), and earlier checkpoints become invalid (Risks).

**Alternatives considered:**
- **Change `Ctrv` and `CoordinatedTurn` to 7-D in place.** This breaks their 5-D users (`src/ekf.rs:104`, `src/ukf.rs:397`) and the `state-estimation` CTRV scenario.
- **Pass `z`, `vz` through the mapping unpredicted.** There is no `z += vz·dt` and no process noise, so turn modes are penalised in climbs.
- **Per-mode likelihoods in their own spaces, with turn modes on x and y only.** A 2-D density against a 3-D density is not a Bayes posterior.
- **Inflate the placeholder variance.** Any finite value still pins the mode.
- **σ_z = the turn mode's σ_v.** It gave the same verdicts but lacks the shared-dynamics property.

### 2. F1-Q: discrete white-noise CTRV heading/turn-rate block (D-B)

**The change.**
- Replace CTRV's `[θ, ω]` block with σ_ω²[[dt⁴/4, dt³/2], [dt³/2, dt²]], the convention `cv.rs` uses.
- This is a separate commit, ahead of F1, because F1 without it drives turn-mode covariances indefinite at 10 Hz.
- At dt = 1 s:
  - the θ increment drops from σ_ω² to σ_ω²/4;
  - the cross-term drops from σ_ω² to σ_ω²/2.

  So B1's turn mode is less diffuse than in every prototype stage, and the criterion verdicts are measured afresh (Decision 13).

**CT checked.** The CT process noise is discrete white-noise acceleration in x and y plus a diagonal dt²σ_ω² on ω (`src/models/coordinated_turn.rs:112-131`). It is positive semidefinite for every dt and stays unchanged.

**P2-B constraint** (`docs/analysis/stonesoup-reference-review.md:410`: "agree continuous/discrete `Q` units before matching numbers"). The units are agreed here as the discrete white-noise form, the `cv.rs` convention, under D-B. The P2-B study itself stays deferred.

**Left as a follow-up.** CTRV's heading-independent x–v coupling (`src/models/ctrv.rs:117-118`) is positive semidefinite but not physical. `MotionModel::process_noise(dt)` cannot see θ, so this goes to P2-B.

**Alternatives considered:**
- **The continuous white-noise form [[dt³/3, dt²/2], [dt²/2, dt]].** It is not the repository convention.
- **Repairing P with `ensure_psd`.** This silently changes the model, and the EKF leaf does not do it.

### 3. G1 and G2: Jacobians exact at and near zero turn rate

**G1.**
- CTRV and CT express the transition and Jacobian through a = ω·dt and the functions sin a / a and (1 − cos a)/a, together with their derivatives in a.
- These are evaluated by a truncated Taylor series for |a| < 1e-2, and in closed form above.
- **Series truncation, per function.** Each series alternates with decreasing terms, so its error is bounded by the first omitted term. Each is truncated so that this term is at most about 3.5e-16 relative at |a| = 1e-2:

  | Function | Series kept through | First omitted term | Relative error at \|a\| = 1e-2 |
  |---|---|---|---|
  | sin a / a | a⁴ | a⁶/5040 | 2.0e-16 |
  | (1 − cos a)/a | a⁵ | a⁷/40320 | 5.0e-17 |
  | d/da (sin a / a) | a⁵ | a⁷/45360 | 6.6e-17 |
  | d/da ((1 − cos a)/a) | a⁴ | a⁶/5760 | 3.5e-16 |

- **Closed form above the switch.** A float64 probe over 1e-2 ≤ a ≤ 1.5e-2 measured worst relative errors of 1.3e-16 for sin a / a, 1.1e-12 for (1 − cos a)/a and for d/da((1 − cos a)/a), and 5.7e-12 for d/da(sin a / a), about 3ε/a². The implementation (`models::turn_kernels`) evaluates 1 − cos a as 2 sin²(a/2), which removes that cancellation from (1 − cos a)/a and d/da((1 − cos a)/a); only d/da(sin a / a) keeps it, below 1e-11 at the switch. All are far inside the 1e-6 central-difference tolerance of the `state-estimation` scenario.
- The ω → 0 limits are therefore the Jacobian values at zero, stated in `state-estimation`:
  - CTRV: [−v sin θ dt²/2, v cos θ dt²/2, dt];
  - CT: [−vy dt²/2, −vy dt, vx dt²/2, vx dt].
- The public `omega_epsilon` field stays for source compatibility. Its rustdoc states that it no longer selects a branch. It has no in-repository users, and the CHANGELOG notes the change.

**G2.** The CT dx/dω `vy` coefficient becomes −T sin(ωT)/ω + (1 − cos ωT)/ω².

**Commits and tests.** Each fix is its own commit. G2 landed before G1, because G1 re-expresses the turning Jacobian through the kernels and would otherwise absorb the sign fix. Central-difference tests cover every column while turning, with a negative control: restoring the old sign must fail.

**Alternatives considered:**
- **Add the limit columns only in the \|ω\| < 1e-6 branch** (prototype G1). This leaves the cancellation band.
- **Raise `omega_epsilon`.** The straight-line branch is then wrong by O(v ω dt²).

### 4. F1: carry mode-specific components by conditional regression on the mode's own prior

**The API.**
- `StateMapping` gains a provided method, `from_common_with_prior(state, cov, prior_state, prior_cov)`. Its default calls `from_common`, so a caller's mapping compiles unchanged and keeps the legacy reset; the spec lists that as unspecified.
- Every library mapping carries its components outside the common state through a private augmented-form trait and one conditional-regression helper:
  - CA, CT-vertical and Reentry7: linear selections (a permutation, or the identity for Reentry7);
  - CTRV-vertical: linearised at the prior mean;
  - planar CTRV and CT: as their vertical counterparts, augmented with the legacy placeholder z = vz = 0 (variance 100), which the return conversion drops.
- The bank calls it after mixing, with the pre-mixing estimate as the prior, and after the common-state update, with the predicted estimate as the prior.
- `from_common` is used only at construction, as the birth prior.

**What is contract.** The spec makes the regression rule exact only for linear-selection modes whose state contains every common-state component. For speed-and-heading modes, the spec requires only that components are carried and that a component uncorrelated with the rest of the state keeps its mean and variance. That holds for any moment approximation, because the regression gain is then zero. The linearisation at the prior mean is an implementation choice: the moment approximation is listed as unspecified ("Unspecified state reconstruction and representation"), and so is how a speed-and-heading mode's correlated components are carried ("Carried components of speed-and-heading modes"). The vertical representation of the planar mappings is listed under "Unspecified behaviour of caller-assembled banks".

**Properties.**
- For linear selections, the common moments are exact.
- Round trips return the prior within the verification tolerance. They are not bitwise, because the cross-covariance is computed as K·P0.
- For linear selections with the EKF leaf, the result is the Kalman update of the full state. UKF and CKF leaves produce the common-state posterior by their own sigma-point update (Decision 8).
- The verifier matched a single-mode CA bank against a standalone 9-D EKF to 2.3e-13 over 30 scans, and a single-mode vertical CT bank against a standalone 7-D EKF to 4.2e-11 over 40 scans.
- With Π = I, the worked CV+CA cycle gives exactly the oracle's own-state posterior, 0.866616032108139.

**Disclosure.**
- Components outside the common state are never mixed across modes.
- A bank whose modes share such a component is therefore not the full-state textbook IMM, and those components lack the between-mode spread. Examples are CA+CA, and CTRV ω against CT ω in B2.
- A verifier probe used a CA(1)+CA(3) bank with Π = [[0.9, 0.1], [0.2, 0.8]] and μ = [0.6, 0.4]. Mode 0's acceleration was [1.077, 0.500, 0.000] with var(ax) 0.325. Full-state mixing gives [0.613, 0.565, 0.039] with var(ax) 1.358.
- The spec lists shared-component mixing as unspecified. The committed characterisation test `current_policy_shared_acceleration_is_not_mixed_across_modes` uses the worked CA estimate and a second CA estimate at the worked CV common moments with acceleration [−0.5, 1, 0.2]. It pins mode 1's carried acceleration [1.4705069124, 0.5, 0] with var(ax) 0.9998148187, beside the full-state value [1.2419354839, 0.5645161290, 0.0258064516] with var(ax) 1.5785639958.

**Alternatives considered:**
- **K = 0 augmentation:** each destination keeps its own marginal of the extras, uncorrelated with the common block. The prototype diagnostic gave the same verdict pattern (B2 noise-free P1 0.1658 against 0.1906). It was rejected because the update would then not equal the full-state Kalman update.
- **Union-state mixing of named components (C3).** It needs semantic labels, and CTRV's heading rate equals CT's turn rate only at constant speed. Follow-up.
- **Three provided methods: specific dimension, to-augmented and from-augmented.** More public surface for the same behaviour.
- **Changing the `from_common` signature.** Breaking.

### 5. F4 and LL-SHIFT: one exclusion predicate, exact posterior

**F4.**
- One predicate, c_j > 0, governs mixing, the posterior and combination. The 1e-30 and 1e-300 constants are removed.
- A mode with c_j = 0 keeps its own estimate and is still predicted, so it can re-enter time-aligned. It is also updated when usable, but only in an update in which at least one active mode is usable. When no active mode is usable, the whole bank stays at its prediction (Decision 8), excluded modes included.
- Its posterior is exactly 0, and a zero weight is skipped in moment matching, so it never enters a combined estimate.

**LL-SHIFT.** The largest active ℓ is subtracted before ln c_j is added, and normalisation happens in shifted coordinates, mirroring the oracle (`crates/thresh-filter/tests/support/imm_oracle.rs`, `mode_posterior`). The 1e6 magnitude bound leaves the spec.

**Fixture bound.** `SPECIFIED_PROBABILITY_BOUND = 1e-12` (`tests/support/imm_oracle.rs:39-41`) stays as a stronger test precondition, which keeps the existing `imm_reference` tests unedited. Only its doc comment changes. Subnormal c_j precision is listed as unspecified.

**Alternatives considered:**
- **`f64::MIN_POSITIVE` as the threshold.** It excludes legitimate small modes.
- **Freezing excluded modes.** Their estimates go stale.
- **Giving excluded modes the combined estimate.** This adds a policy without a defect to fix.

### 6. F3: default floor zero, strict positive floor

**Default.** The default `mode_probability_floor` is 0. The off-diagonals of Π prevent starvation.

**Positive floor.** A positive floor is strict, by water-filling:
- the smallest set of lowest active modes is pinned at f;
- the rest are rescaled to keep their ratios.

**Active.** "Active" means c_j > 0 with a usable likelihood. This fixes the verifier's edge case: the prototype treated "posterior > 0" as reachable, so an underflowed live mode stayed at 0.

**Range check.** A floor outside 0 ≤ f < 1/N, or a non-finite floor, panics at the start of the update, before any mutation (`# Panics` rustdoc on `step` and `update_with_measurement`). The tracker never sets the floor, so the panic is unreachable from `MultiObjectTracker::step`. The field stays: the fixtures write it (`tests/support/imm_fixtures.rs:228`).

**Alternatives considered:**
- **Keep 0.01 with renormalisation.** It is not a floor, and it dilutes the combination.
- **Remove the field.** Breaking.
- **Clamp an out-of-range floor.** It silently changes the requested behaviour.

### 7. F5 and F6: probabilities propagate at prediction; the predicted output is c-weighted

**The change.**
- `interaction_step` stores c = Πᵀμ in `mode_probabilities`.
- The update uses the stored probabilities and applies no Π.
- `predict`'s `combine()` is therefore c-weighted (Bar-Shalom, Li & Kirubarajan 2001, §11.6).
- `step` is literally `predict` without the combination, followed by `update_with_measurement`. A specified test asserts that both paths give identical results, so a double-applied Π cannot hide behind `step`-only tests.

**Consequences.**
- k coasts give (Πᵀ)ᵏμ. The verifier matched (Πᵀ)³⁰μ bit-for-bit.
- An update without a prediction uses the last posterior.
- The learned wrapper's overwritten μ is propagated at the next `predict`.
- The tracker writes `Track.mode_probabilities` only on update (`tracker.rs:842-851`), so a coasting track shows the last posterior. That stays a follow-up because the tracker is untouched.

**Alternatives considered:**
- **A separate `predicted_mode_probabilities` field.** More state, and `combine` would need explicit weights.
- **A (1 − P_D) likelihood on misses.** It equals μ ← c when P_D is mode-independent.

### 8. F8: Cholesky likelihood in the update's domain; no new panic from the tracker

**Usability.**
- The measurement is checked first. It is usable when z and R are finite and R has a Cholesky factor with a positive diagonal. Otherwise no mode is usable. Without this check, R = −I would leave S = H P Hᵀ − I positive definite whenever the predicted position variances exceed 1, which is the normal case, and every mode would be updated with an invalid R.
- S = H P_c Hᵀ + R is factorised by Cholesky. ℓ uses 2Σ ln L_ii, with no `abs`, no clamp and no regularisation.
- A mode is usable when the measurement is usable, the factorisation succeeds and ℓ is finite. Only usable modes run the leaf update.
- **Correction (2026-12-23, found in the PR #177 review).** The first implementation claimed that the EKF leaf could therefore never panic on S. That was wrong: the leaf used nalgebra's explicit inverse, which goes through the determinant. S = 1e-110 I passed the Cholesky check, its determinant 1e-330 underflowed to zero, and the leaf panicked; a determinant above the float64 range gave a zero inverse instead. The EKF now solves with a Cholesky factorisation of S. `native_update_succeeds_when_the_determinant_leaves_the_float_range` runs both cases through the bank and fails on the old leaf. A randomised sweep of 60,000 EKF-leaf updates, with variances from 1e-300 to 1e300, gave no panic and no non-finite result.

**Failures.**
- An unusable mode keeps its prediction and gets ℓ = −∞, hence posterior 0, whenever some active mode is usable.
- When no active mode is usable, the update returns without panicking. Every mode stays predicted, excluded modes included even when they would be usable, μ stays c, and the result is the c-weighted combination. This happens whenever the measurement is not usable (a non-finite component, or an R that is not positive definite), and when every active mode's S fails. Leaving excluded modes at their prediction keeps one rule: an update the bank cannot use changes nothing (Decision 5).
- This departs from the prototype, which asserted. The verifier showed the assertion would let one NaN detection abort `MultiObjectTracker::step`.
- A non-finite weight makes the combination non-finite instead of being silently skipped. The verifier found that all-NaN weights gave a confident zero estimate at the origin.

**Leaf kinds.** With the default EKF leaf, the gain uses the same S. A UKF or CKF leaf uses its own sigma-point S. That S agrees with H P Hᵀ + R up to sigma-point rounding and the leaf's eigenvalue repair, which is at most 1e-10 per eigenvalue once F1-Q keeps P positive semidefinite. The `imm-pluggable-leaf-filter` parity requirement governs these leaf kinds. They also factorise the mode's own covariance, and panic if it cannot be repaired. The same sweep found that only with variances spread over 1e-120 to 1e120, not over 1e-12 to 1e12. This behaviour predates the change.

**Spec impact.** This domain definition forces a MODIFIED "Model-conditioned log-likelihood". The old `det S > 1e-300` bound would leave a positive-definite S with a tiny determinant in neither the likelihood nor the failure requirement.

**Alternatives considered:**
- **Panic on any non-positive-definite S.** It widens tracker panics.
- **Fallible `try_step`.** Additive, but it is a follow-up.
- **Take ℓ from the leaf's `UpdateOutcome`.** This shares S exactly for every leaf kind, but the leaf would have to run before usability is known.

### 9. F7: Π per prediction, documented only

The change adds rustdoc only: on `ImmConfig.transition_matrix`, `ImmFilter.transition_matrix`, `predict` and `step`. It says Π is applied once per prediction, whatever dt, and that an update applies no transition.

The spec keeps rate semantics unspecified. The three `current_policy_f7_*` tests stay as characterisation, which keeps the required target `imm_current_policy` non-empty (`scripts/check-native-reference-tests.sh:23`).

**Alternative considered:** specify per-scan Π in the spec. Rejected: that codifies frame-rate dependence that P2-B should decide.

### 10. Low-speed CTRV rule and zero-speed birth

**The rule.** Speed is identifiable for a common-state estimate when vx² + vy² > tr P_h, where P_h is that estimate's horizontal velocity covariance. That is, the mean speed exceeds one standard deviation from zero. The rule has two parts, with different predicates:
- **(i) Regression gate.** At interaction and update, the regression of Decision 4 is linearised at the prior mean, where its gain scales like 1/v. It is therefore dropped (K = 0: ω keeps the mode's own prior marginal, with zero cross-covariance) when the speed of either the prior or the new common moments is not identifiable.
- **(ii) Conversion of the new moments.** The new common moments are converted to (θ, v) by the normal linearisation at c0, unless their own speed is not identifiable. Only then does the conversion use isotropic polar moments:
  - θ = atan2(vy, vx), or 0 when both are 0, with variance π²/3, the variance of a heading uniform on a full turn;
  - v = √(vx² + vy²), with variance tr P_h, a conservative bound on the speed's spread;
  - θ and v uncorrelated with each other and with every other component.

  At construction, (ii) applies to the birth estimate, and ω takes the birth prior (0, 1).
- Position and the vertical channel map by identity.
- Separate predicates matter. A slow prior followed by a fast, well-determined update must keep the update's heading information, so (ii) does not fire; only the gain, which is linearised at the slow prior, is dropped.
- The rule removes both the zero-variance birth and the 1/v regression gain.

**Not tuned to the criterion.** At the criterion's 100 m/s, with P0 velocity variance 25, it is never active. The criterion sees no change.

**Status.** The rule was not part of the prototype. The maintainer confirmed the rule, with its fallback, on 2026-12-05. Its effect is measured on the verifier's hover scenarios (0, 0.5 and 2 m/s in `cv_ctrv(1, 5, 0.5)`), on the stationary-target eval test (`crates/thresh/src/eval_harness.rs:367-397`, MOTA > 0.95) and on the zero-velocity adapter tests (`src/imm_adapter.rs:280-298`). It is pinned as characterisation. Low-speed behaviour stays unspecified in `imm-estimation`.

**Outcome (measured on the final group-9 code).** The stationary-target eval test, the zero-velocity adapter tests and the tracker tests pass with the rule, so the fallback was not needed. In the committed hover scenario (`current_policy_ctrv_low_speed_turn_rate`: zero-velocity birth, 30 scans at 0, 0.5 and 2 m/s), the CTRV turn rate stays at 0 with variance 1 + 30 × 0.25 = 8.5. Before the rule it reached 1.44, 1.51 and 0.17 rad/s (largest |ω| 1.49, 1.59 and 0.40 rad/s). These figures differ from the verifier's 3.8–5.3 rad/s because the scenario differs.

**Pre-declared fallback, applied without tuning:** if the rule makes any of those tests fail, keep only the birth rule, pin the measured low-speed ω as a documented limitation, and record the outcome here.

CT has no singularity: its regression gain on ω scales with speed. It needs no rule.

**Alternatives considered:**
- **Documented limitation only.** It leaves a zero-variance birth and meaningless hover turn rates in a tracker aimed at UAVs.
- **A speed threshold in m/s.** It depends on units and would need tuning.
- **UKF or CKF leaves.** These do not address birth.

### 11. Test-gap fixes (T) and `imm::tests` corrections

**T fixes.**
- The tolerance of `interaction_uniform_identical_states_unchanged` (`src/imm.rs:1376`) drops from 1.0 to 1e-9. It also checks covariance: with identical common estimates, mixing is now exact.
- The CA, CTRV and CT round trips (`:1165-1230`) gain covariance checks. The CV and Reentry7 round trips already have them.
- New tests cover the vertical and prior-aware round trips.

**`cv_ca_straight_line_cv_dominant` (`:1422-1451`)** encoded the F1 artefact. With its acceleration carried, CA with σ_j = 1 is the tighter straight-line model: its per-step position Q is 0.05, against CV's 6.25. The prototype measured μ_CV = 0.2609.
- **Rewrite:** "the tighter straight-line model dominates", asserted both ways: CA on `cv_ca(5, 1)` and CV on `cv_ca(1, 5)`.
- The reason is recorded in the test comment as a correction, not tuning.

**`cv_ctrv_mode_switching_on_maneuver` (`:1455-1560`)** sampled μ only at the final step of a trace that oscillates with a 3–4 scan period. At stage 4b the final CTRV μ was 0.1364. A stage-2 trace showed ω locking onto 0.15 within 3 scans, with μ oscillating with a 3–4 scan period.
- **Rewrite:** the maximum CTRV μ over the turn exceeds its maximum over the straight phase.
- Its single-model CTRV reference uses the vertical CTRV, so it compares like with like. The existing 1.5 × RMSE bound is unchanged.
- **Moved and relabelled.** The test runs the preset `cv_ctrv(1, 5, 0.5)` and asserts a preset maneuvering response, which `imm-estimation` now lists as unspecified, with tests that pin it labelled and kept separate. It therefore leaves `imm::tests` for `imm_current_policy` as `current_policy_cv_ctrv_turn_raises_ctrv_probability`. Its doc comment states that it characterises unspecified preset maneuvering performance. It uses only the public API. Renaming it in place was rejected because it would still sit among the specified-behaviour unit tests.

**New tests.** For each preset, `ImmFilter::new` and an explicit EKF bank give bit-identical results (`imm-pluggable-leaf-filter`): `new_equals_explicit_ekf_cv_ca`, `new_equals_explicit_ekf_cv_ctrv` and `new_equals_explicit_ekf_cv_ca_ctrv_ct` in `imm::tests`. They land with F2 (task 1.4), the first group that changes the presets, so they also guard F3's change to the default floor.

### 12. Characterisation rework and test re-homing

**Re-homing.** Each test whose policy becomes specified leaves `imm_current_policy` and is re-homed in `imm_reference` under a name without `current_policy_`. The manifest changes in the same task:

| Removed from `imm_current_policy` | Re-homed in `imm_reference` (expected value) |
|---|---|
| `current_policy_f1_ca_acceleration_reset_after_update` | `native_ca_leaf_update_equals_full_state_kalman_update` (oracle Joseph update with H·S) |
| `current_policy_f1_ca_leaf_round_trips_after_interaction` | `native_interaction_cv_ca_identity_ca_leaf_keeps_own_estimate` (acceleration [1.5, 0.5, 0]) |
| `current_policy_f1_worked_cv_ca_cycle_asymmetric` | `native_worked_cv_ca_cycle_asymmetric_matches_oracle` |
| `current_policy_f1_worked_cv_ca_cycle_identity_posterior` | `native_worked_cv_ca_cycle_identity_equals_independent_filters` ([0.866616032108139, 0.13338396789186124]) |
| `current_policy_f1_worked_cv_ca_cycle_symmetric_posterior` | `native_worked_cv_ca_cycle_symmetric_matches_oracle` |
| `current_policy_f3_default_floor_at_zero_probability_destination` | `native_default_floor_zero_destination_gives_exact_posterior` (var vz 2.6226006573) |
| `current_policy_f4_far_measurement_zero_destination_takes_posterior` | `native_far_measurement_zero_destination_gives_exact_posterior` ([1, 0]) |
| `current_policy_f4_mixing_threshold_zeroes_negligible_destination` | `native_negligible_destination_mixes_own_estimate` |
| `current_policy_f5_coast_keeps_stale_mode_probabilities` | `native_coast_propagates_mode_probabilities` (CV+CV; the CV+CA textbook assumed the reset) |
| `current_policy_f6_predicted_output_uses_prior_mode_probabilities` | `native_predicted_output_uses_predicted_mode_probabilities` (CV+CV; [58/5, 54/5, 21/5, 23/5, 502/5, 0]) |

**Keeping each group green.** F1 changes the pins of all ten tests, because each passes through the CA reset.
- The F1 task re-homes the five F1 tests.
- It re-targets the F3, F4, F5 and F6 pins to CV+CV banks, which do not depend on F1. The oracle's current-policy layer still emulates those policies on CV+CV.
- The F4 task re-pins F3 under exclusion.
- Each later group then re-homes its own test.

**Remaining characterisation** (`current_policy_` prefix):
- the three F7 tests;
- the shared-component pin (Decision 4);
- the low-speed pins (Decision 10);
- the preset turn-response test moved from `imm::tests` (Decision 11).

`imm_current_policy` therefore stays required and non-empty. The checker's "required target without entries" self-test case (`scripts/check-native-reference-tests.sh:334`) remains valid.

**Clean-up.** The oracle's current-policy layer (`tests/support/imm_oracle.rs:523-790`, from its banner to the end of the file, including `coast_mode_probabilities`, `policy_predict` and `policy_cycle`) shrinks to what the remaining characterisation uses. The module docs of both targets (`tests/imm_reference.rs:11-17`, `tests/imm_current_policy.rs:1-32`) and the stale comment at `tests/imm_reference.rs:816-819` are updated. No existing `imm_reference` test changes a statement, input or expected value; that comment is the only in-body edit.

**Oracle extension.** The oracle gains these specified paths, each independent of production code:
- carried components in augmented coordinates;
- the strict floor;
- coast propagation and c-weighted prediction;
- usability: a measurement check (finite z and R, fallible Cholesky of R), a fallible Cholesky of S with a finite ℓ, unusable modes skipped, and, when no active mode is usable, predicted estimates returned with μ = c. Today's `cholesky` panics on an indefinite S (`tests/support/imm_oracle.rs:313-315`) and `normalise_log_weights` asserts a finite weight (`:362-365`), so the specified path needs fallible variants. The indefinite-S and no-usable-mode tests then compare native results with the oracle, not only with hand values.

It keeps the nalgebra-and-std independence check.

### 13. Criterion target and verdict pins (D-A)

**The target.**
- `crates/thresh-filter/tests/imm_maneuvering_criterion.rs` adopts the prototype harness with every preregistered value unchanged. The source is `openspec/changes/archive/2026-11-28-resolve-stonesoup-mht-imm-claims/design.md:456-492`.
- The module header labels it current-policy characterisation and states that it is not a requirement.
- Contents:
  - harness self-tests, named `harness_*`;
  - a report test that prints the table and asserts 12 configurations with finite probabilities;
  - one pin test per configuration, named `current_policy_maneuvering_<bank>_<altitude>m_<rate>` (for example `current_policy_maneuvering_b1_10000m_0p05`), asserting the four measured pass/fail verdicts.
- The pins are measured on the final code. If all 12 configurations pass, D-A's premise no longer holds: implementation stops and asks the maintainer before continuing.

**Fixed values not stated in the preregistration.** These are first-run choices, made before any result was seen and not chosen among alternatives. They are retained and recorded:
- **Generator:** `rand_chacha::ChaCha12Rng`, pinned at `=0.9.0` and seeded by `SeedableRng::seed_from_u64(seed)`. This is the stream that rand 0.9's `StdRng` produced in the prototype.
- **Normal deviates:** `rand_distr::Normal(0, 10)`, pinned at `=0.5.1`.
- **Streams and draw order:** one generator per (configuration, seed), freshly seeded, drawing 120 deviates in scan order and then x, y, z. Every configuration therefore sees the same noise realisation for a given seed.
- **Geometry:** a counter-clockwise turn (positive ω), starting at the origin.
- **Scoring:** μ is the posterior after scan k's update. CV-largest is strict, so ties fail. NIS uses the c-weighted predicted combined estimate. RMSE uses the posterior combined estimate. The RMSE bound is the literal 17.32. Noise-free NIS and RMSE are informational.

**Maintainer approval.** The verifier required these fixed values to carry a recorded reason and maintainer approval. The reasons are above. D-A approved committing the harness with the preregistered values unchanged, but not these values, which the planning brief left as agent decisions. **Approved by the maintainer on 2026-12-05**, in the planning session, after the artifacts were committed and before any pin was measured (task 12.2). The approval covered every value listed above and was given with the ChaCha8 sensitivity (6/12) disclosed.

**Measured on the final code (2026-12-20).** 6/12 configurations pass all of P1–P4, and the verdicts do not depend on altitude:

| Bank | ω (rad/s) | P1 (nf max turn μ; seeded) | P2 (nf first scan, max μ 21–25; seeded) | P3 (seeded min fraction; max mean NIS) | P4 (seeded max RMSE; nf max \|dz\|) | All |
|---|---|---|---|---|---|---|
| B1 | 0.05 | PASS (0.0111; 10/10) | FAIL (none, 0.1206; 0/10) | PASS (0.943; 3.03) | PASS (13.47 m; 0.00 m) | FAIL |
| B1 | 0.15 | PASS (0.0111; 10/10) | PASS (23, 0.8872; 10/10) | PASS (0.943; 3.16) | PASS (15.20 m; 0.00 m) | PASS |
| B2 | 0.05 | PASS (0.0980; 9/10) | FAIL (none, 0.1653; 0/10) | PASS (0.943; 2.97) | PASS (14.03 m; 0.00 m) | FAIL |
| B2 | 0.15 | PASS (0.0980; 9/10) | PASS (23, 0.8130; 10/10) | PASS (0.971; 3.08) | PASS (15.55 m; 0.00 m) | PASS |

The prototype's 3/12 became 6/12: B2 at 0.15 now passes seeded P1 at 9/10, where stage 4b had 8/10. The remaining gap is P2 at 0.05 rad/s for both banks: neither turn mode exceeds 0.5 within five scans of a gentle turn. Not every configuration passes, so D-A's premise holds and implementation continued. The twelve `current_policy_maneuvering_*` tests pin these verdicts.

**Disclosed sensitivity.** These were verifier diagnostics on copies of the stage-4b code:
- `ChaCha8Rng` with the same seeds gave 6/12: B2/*/0.15 flipped to pass, and B1's seeded P1 reached 10/10.
- A clockwise turn changed no verdict.
- B2/*/0.15 sits on a one-seed margin.

**Self-tests.** A stream self-test pins the first deviates for seed 0, so any version drift fails loudly.

**Harness defects fixed.**
- The report test now asserts finiteness, as its doc already claimed.
- The P3 column header reads "max mean NIS".

**Dependencies and gate.**
- `rand_chacha` and `rand_distr` become `thresh-filter` dev-dependencies. Both are already locked, so `Cargo.lock` gains edges and no packages.
- The live `imm-pluggable-leaf-filter` clause "MUST NOT add any new external crate to `thresh-filter`" (`openspec/specs/imm-pluggable-leaf-filter/spec.md:48`) was written for its originating change ("This change"), but once live it reads as a standing ban that these dev-dependencies would break. The delta therefore MODIFIES "No tracker-side selector and no new dependencies" (Decision 14). The requirement now forbids new `Cargo.lock` packages and new runtime (non-dev) dependencies, and leaves out development-only dependencies on packages already locked. It keeps its scenario header verbatim, and this change meets it.
- The target joins the manifest and `REQUIRED_TARGETS`, and the checker's self-test valid body gains a line for it.

**Alternatives considered:**
- **Asserting the criterion.** D-A forbids it.
- **Keeping `StdRng`.** rand documents it as not reproducible across versions.
- **One stream shared across configurations.** Not what the prototype measured.

### 14. Spec delta mechanics

**Length limit.** OpenSpec 2.4.1 rejects, under `--strict`, any requirement whose text exceeds 500 characters. Every requirement in these deltas is therefore one behaviour, with detail in its scenarios. Where the planned content was longer, it is split into named requirements, following #175's convention.

**`imm-estimation`** (against the 20 requirements of the split live spec):
- **MODIFIED (13).** Each block restates the full requirement and keeps every existing scenario header verbatim.
  - Mixing: "Common-state mixing", "Mixing probabilities and weights" and "Mixed mean and covariance", for the c_j > 0 predicate and exclusion. The "Mixing invariants" scenario keeps its c_j > 1e-12 precondition, which the fixture bound asserts.
  - Likelihood: "Model-conditioned log-likelihood" and "Log-likelihood state and log-space evaluation", for the Cholesky domain (forced by Decision 8).
  - Posterior: "Analytic mode-probability posterior" and "Zero-probability posterior".
  - Open policies: "Explicitly unspecified mode policies" (now only Π's elapsed-time dependence), "Unspecified treatment of low-probability modes" (now only subnormal precision), "Unspecified state reconstruction and representation" (now shared components and speed-and-heading approximation), and "Policy characterisation tests are labelled" (examples updated).
  - Verification: "Independent IMM reference verification" and "IMM reference verification coverage".
- **REMOVED (1):** "Unspecified gating-estimate and numerical-edge policies". All three of its policies become specified, and its scenario cannot survive a MODIFIED.
- **ADDED (19):** the log-space posterior, F1 (four requirements), F2 (two), F4 and F3 (three), F5/F6 (two), F8 (three), two remaining open policies (caller-assembled banks and maneuvering performance), and two verification requirements.
- **Not modified:**
  - "Combined output moments" stays true, because a zero weight contributes nothing and the predicted output has its own requirement;
  - "Posterior under likelihood underflow" and "Learned classifier replaces the analytic posterior" stay true as written;
  - "IMM configuration validation" and "IMM validation errors and accepted configurations" are unchanged: every preset still validates, and `ImmConfig` gains no field;
  - "IMM reference tolerances and native lane" is unchanged.
- **Learned-classifier precedence.** When the opt-in learned classifier replaces the posterior, "Learned classifier replaces the analytic posterior" governs the probabilities it writes, including after an update with no usable mode. The zero-probability, exclusion and no-usable-mode clauses constrain the analytic update only; "Zero-probability posterior" says so explicitly. The four-mode preset's transition matrix has no zero entry, so its c_j is never zero.

**`imm-pluggable-leaf-filter`.**
- REMOVED plus a renamed ADDED, split in two to fit the length limit ("Selectable IMM leaf kind with source-compatible constructors" and "Source-compatible IMM configuration"), following the Change 1 precedent (archive `design.md:127-150`, Decision 3). The scenario "Existing callers are byte-for-byte unchanged" becomes false, and a MODIFIED cannot drop it: validation fails with "omits scenario(s)".
- MODIFIED "No tracker-side selector and no new dependencies" (Decision 13): the dependency clause becomes a standing rule on runtime dependencies and `Cargo.lock` packages, with the scenario header "Dependency and scope boundary held" kept verbatim. This change adds no tracker selector, does not touch `crates/thresh-tracker/`, and adds only dev-dependencies on locked packages.
- The archive replaces that requirement in place and appends the ADDED requirements at the end of the spec.

**`state-estimation`.** Three ADDED requirements: "Turn-model Jacobians exact across zero turn rate", "Positive-semidefinite default process noise" and "Vertical extension of planar motion models". "Configurable motion models" stays unmodified. "Diagnostics exposure is non-breaking" (split by #175 from "Filter update diagnostics exposure") belongs to its originating change, but its scenario "Existing callers are unaffected" is verified anyway, scoped to the KF, EKF, UKF, CKF and motion-model tests (`src/{kf,ekf,ukf,ckf}.rs`, `src/models/`). These must pass with unchanged expected values, including the EKF and UKF turning tests (`src/ekf.rs:103-131`, `src/ukf.rs:396-426`). The `imm::tests` corrections of Decision 11 are outside that scope.

**Archive.** A sandbox run of `openspec archive` (2.4.1) against a copy of this tree applied +24, ~14 and −2: `imm-estimation` +19 ~13 −1, `imm-pluggable-leaf-filter` +2 ~1 −1, `state-estimation` +3. The merged `imm-estimation` holds 38 requirements and 57 scenarios. Every scenario header of the live spec survives except the removed requirement's "Changing a numerical-edge policy". The result validated with `validate --specs --strict`. In `imm-pluggable-leaf-filter`, the MODIFIED requirement stayed in place and both ADDED requirements were appended after it. OpenSpec ignores a delta Purpose for an existing spec, so the `imm-estimation` Purpose (`spec.md:4`, "policy-independent") is hand-edited in the archive PR. The text is under "Archive handoff".

### 15. Coordination with the learned-IMM changes (D-C)

All edits land in this change's PR.

**Pending text in `flight-data-training-pipeline`, edited in place:**
- `specs/learned-tracker-components/spec.md:119`: the learned wrapper MUST NOT replace or alter the analytic transition matrix or interaction-step mixing, which `imm-estimation` specifies.
- `:121-127`: the header "Feature off — classical IMM unchanged" stays verbatim. The body says that the IMM is the analytic IMM of `imm-estimation`, and that the thresh-filter IMM suite in force passes whether the feature is on or off.
- `tasks.md:70` (6.8): "the IMM test suite in force" and "the post-Change-3 analytic baseline".
- `specs/learned-tracker-components/spec.md:141` (extension, see below): "the `thresh-filter` IMM test suite in force still passes". It used the same "existing … still passes" wording that 6.8 drops.

**Dated notes, not rewrites.** Each note carries D-C's content: the historical comparators (0.890 MOTA and 20.6 m MOTP) predate the F2 fix and plausibly carry its altitude bias. Each also adds one clause on its own line's claim:
- `design.md:98`: the analytic mixing that the wrapper leaves unchanged was itself corrected by `correct-native-imm-mode-policies` (F1, F4); the wrapper still does not alter it.
- `design.md:159`: "the existing IMM test suite" means the suite in force after `correct-native-imm-mode-policies`, as 6.8 now reads.
- `design.md:224-228`: the core `ImmFilter` was later changed by `correct-native-imm-mode-policies`, and two `imm::tests` assertions were corrected; "passes verbatim" describes 6.7 when it was completed.
- `TRAINING.md:172`: "passing IMM tests" means the suite in force, and "no worse than analytic" compares against the post-change analytic baseline.

**Placement found in review, approved by the maintainer.** D-C's cited lines do not contain the comparator numbers. In `flight-data-training-pipeline` they appear at `design.md:444-446`, in the pending 6.8 text (covered by its reword), and in the completed 9.4 (`tasks.md:103`). The eval report's table (`docs/eval/flight-data-training-pipeline.md:32-34`) is labelled pre-fix by task 13.1. Two edits therefore go beyond D-C's list:
- one further dated comparator note at `design.md:444-446`;
- the in-place edit of `spec.md:141`.

The completed 9.4 stays as a historical record. The maintainer approved both extensions on 2026-12-05, in the planning session. The PR description lists them and the per-line clauses above, so the extension of D-C is visible in review rather than silent.

**Left unchanged:** `spec.md:142` already reads relationally.

**`learned-imm-tracker-integration`.** Its pending text was relational and needed no edit; its 0.890 → 0.086 stub number is historical. PR #173 archived it on 2026-12-20, and this branch is rebased onto that merge (task 14.3).

### 16. Re-baselines (CPU only, no GPU)

**Analytic baseline.** `cargo run -p thresh --bin eval-tracker -- --json` is re-measured and recorded as a dated note beside the historical table in `docs/eval/flight-data-training-pipeline.md:28-41`. The historical table is kept and labelled as pre-fix.

**Training sample.** `test-data/training/imm-classifier/imm-samples.parquet` is regenerated with `gen-imm-dataset` under `training-export`, so the provenance in its README (`:3-12`) stays true. Labels are kinematic and do not change. Features and `imm_dominant_mode` do.

**Learned path.**
- The stub ONNX is unchanged: four modes, same order.
- The learned-IMM test lanes run on the maintainer's Mac; the prototype ran both.
- The stub smoke A/B (`eval-tracker --learned-imm`) is attempted there. The result, or the reason it cannot run, is recorded.

### 17. Implementation order and where tests and docs land

The order follows the planning decision:

`F2 → F1-Q, G1, G2 → F1 → F4 + LL-SHIFT → F3 → F5/F6 → F8 → F7 docs → low-speed rule → T → characterisation consolidation → criterion pins → re-baselines → learned-text edits → docs and CHANGELOG → integrated verification → archive handoff`

**Departure.** The planning order named the `imm_current_policy` rework and "docs/CHANGELOG" as late steps. To keep every group green and self-contained, each fix group lands its own:
- unit and specified tests;
- characterisation re-homing with its manifest lines;
- rustdoc;
- README bullet.

The late groups keep only cross-cutting work: consolidation, the criterion pins on the final code, the CHANGELOG, the bridge docs, the recorded counts and residuals, and integrated verification.

Tests follow phase-helper decomposition, with SonarCloud S3776 ≤ 15 (CLAUDE.md).

## Prototype evidence

**Harness.** The harness reproduces the archived criterion exactly. The verifier confirmed:
- banks, truth, R, initialisation, scan windows, thresholds and aggregation;
- that NIS equals the tracker's gating quantity (`crates/thresh-tracker/src/cost_matrix.rs` `build_track_cost_matrix`);
- that every stage table reproduces at printed precision after forced rebuilds.

**Configurations passing all of P1–P4, per stage:**

| Prototype stage | Fixes | Pass | Pattern |
|---|---|---|---|
| 0 | none | **0/12** | At 1 km and 10 km, turn μ is pinned at 0.0099 (B1) or 0.0196 (B2). Noise-free \|dz\| is 99.1–100.0 m (B1) and 196.09 m (B2) at 10 km. B2 at 0 m has pre-onset turn mass 0.9071. For B1/0/0.05, P2's noise-free max is 0.128. B1/0/0.15 has seeded P1 7/10. |
| 1 | F2 | **3/12** | B1 at 0.15 passes at every altitude. Results are altitude-invariant from here, with \|dz\| 0.00 m. B2 fails P1 (turn mass 0.8875, CV never largest). B2/0.15 has P3 3/10. |
| 2 | F1 | **3/12** | Same set. B2/0.15 reaches P3 10/10. B2 pre-onset mass is 0.8400. The identity posterior equals the oracle's own-state value. |
| 3 | F3–F8, shift | **3/12** | Same set. μ is unchanged at printed precision: there is no zero Π column, and the 0.01 floor never bound. Only P3 moves. |
| 4a | G1 | **3/12** | Same set. B2 pre-onset mass falls from 0.840 to 0.191, and CV is largest at 15/15 scans in the noise-free run. B2/0.15 now fails only seeded P1 (8/10). B2/0.05's earlier P2 pass is exposed as vacuous. |
| 4b | G2 | **3/12** | Same set. B2/0.15's noise-free peak is 0.8739, and B2/0.05's P2 max is 0.3221. |

**Failures at stage 4b** (verifier-corrected figures):
- **B1/*/0.05, P2.**
  - The noise-free window max is 0.1002 (peak 0.123 at scan 26). Seeded runs pass 0/10, with per-run maxima of 0.049–0.323.
  - Cause: the turn mode's heading noise of 0.25 rad² per scan makes its predictive density diffuse, at a cost of 1.6–1.9 nats. A 0.05 rad/s turn moves CV's Mahalanobis distance to only 3.4 within 5 scans.
  - F1-Q quarters this heading noise at dt = 1, so the final verdict is measured, not inferred.
- **B2/*/0.05, P2.** The noise-free max is 0.3221. With its acceleration carried, CA explains the gentle turn: μ at scan 25 is [0.355, 0.322, 0.142, 0.180]. This is a property of the criterion with this bank, because P2 counts turn modes only.
- **B2/*/{0.05, 0.15}, seeded P1 at 8/10.** Single-scan noise spikes (seed 0 peaks at 0.5815, seed 8 at 0.7052) are absorbed by the more diffuse turn modes. The noise-free run passes (0.1906, 15/15).

**Final code differs from stage 4b** in F1-Q, σ_z = CV σ_a (verified neutral), the G1 series, the low-speed rule (inactive at criterion speeds), the F8 no-panic path (inactive) and the strict-floor edge case (inactive at floor 0). Prototype counts are evidence only. The pins record what the final code measures.

**Prototype tree.** It was red at stage 4b: two lib tests and ten characterisation tests failed, so the gate failed. Decisions 11 and 12 address both. `imm_reference` passed 46/46 at every stage. The thresh-tracker tests (109) and the `thresh` lib and test targets (31) passed. Of the learned-IMM lanes, `thresh-tracker --features learned-imm` passed (114); `thresh-filter --features learned-imm` failed only on the same 12 tests.

## Risks / Trade-offs

**Criterion.**
- **[Final verdicts differ from the prototype's 3/12]** → Pins are measured on the final code, with stage 4b as evidence only. If all 12 configurations pass, implementation stops for a maintainer decision.
- **[Pins depend on the noise stream]** → Exact crate pins, a stream self-test and the disclosed ChaCha8 sensitivity (6/12). B2/0.15's one-seed margin is stated.
- **[The harness's fixed values were not preregistered]** → The maintainer approved them on 2026-12-05, before any pin was measured; recorded in Decision 13 (task 12.2).

**Behaviour.**
- **[Behaviour changes for every IMM and CTRV/CT user: gating, posteriors, altitude, model numbers]** → A BREAKING behaviour entry in the CHANGELOG, dated re-baselines, and existing tracker tests run unmodified. If one fails, implementation stops and records it, because the tracker stays untouched.
- **[Learned features shift]** → The sample is regenerated. Any checkpoint trained on earlier features is invalid; none is checked in. 6.8 and 8.5 compare against the post-change baseline.
- **[A skipped mode or a skipped update hides a model bug]** → The rustdoc documents it. An exclusion counter is a follow-up.
- **[Shared components are not the full-state IMM]** → Disclosed in the spec and pinned as characterisation; union-state mixing is a follow-up.
- **[The low-speed rule is new code]** → Measured on hover, stationary and zero-velocity tests, with the pre-declared fallback (Decision 10).
- **[The floor-range panic]** → Reachable only by callers who set the floor; documented under `# Panics`.
- **[Subnormal c_j loses precision]** → Listed as unspecified. The tests keep the stronger 1e-12 precondition.

**Specs.**
- **[Scenario loss or a renamed requirement moves in the spec]** → REMOVED plus ADDED, with Reason and Migration, as in Change 1. The archive sandbox and `--strict` both pass.
- **[Pending learned-IMM text contradicts the new behaviour]** → D-C edits it in this PR.

## Migration Plan

**Steps.**
1. Implement in the order of Decision 17, one group per task section, keeping the gate green at the end of each group.
2. Measure the criterion pins and the re-baselines on the final code.
3. Run integrated verification: CI lanes, native gate, SonarCloud, `openspec validate`.
4. Archive in a separate PR: hand-edit the `imm-estimation` Purpose, then run `openspec archive`.

**External callers.**
- No source edits are needed.
- Numbers change.
- `mode_probabilities` holds c between `predict` and update.
- An update without `predict` applies no transition.
- A caller's `StateMapping` keeps the legacy reset unless it overrides the new method.
- The default floor is 0 instead of 0.01, and a caller-set floor must satisfy 0 ≤ f < 1/N, or the update panics.
- A measurement with a non-finite component, or with an R that is not positive definite, leaves the bank at its prediction instead of being applied or panicking.
- Turn-mode states in the presets are 7-D.

**Rollback.** Revert the implementation PR as a unit, including the regenerated sample and the docs. The learned stub and contract are untouched.

## Follow-up changes

- **P2-B preset and process-noise study** (`docs/analysis/stonesoup-reference-review.md:410`):
  - add the maneuvering SHALL, with the preregistered criterion re-run unchanged;
  - preset redesign;
  - Π rate semantics (generator or sojourn time);
  - heading-dependent CTRV process noise and the x–v coupling.
- **Filter and IMM:**
  - union-state mixing of shared components (C3);
  - a nonlinear `LeafFilter` update, so sigma-point leaves update CTRV in its own state;
  - optional fallible `try_step` / `try_update_with_measurement`.
- **Tracker:**
  - the bank update on the IMM+JPDA path (`tracker.rs:567-633`);
  - refreshing `Track.mode_probabilities` on coast;
  - an exclusion counter;
  - telling a skipped correction from an applied one. The bank skips an unusable measurement, for example `R = 0`, but the tracker has no signal for it, so it may still count a hit (PR #177 review; the tracker side is not yet reproduced).
- **Learned IMM:**
  - `flight-data-training-pipeline` 6.8 and 8.5 on post-change features;
  - recording history, and training rows, only for applied corrections (PR #177 review; not yet reproduced);
  - rejecting a non-finite or negative classifier output, so that it falls back to the analytic posterior (PR #177 review; not yet reproduced).

## Archive handoff

In the archive PR, before running `openspec archive correct-native-imm-mode-policies`, replace the Purpose at `openspec/specs/imm-estimation/spec.md:4` with:

> Specifies the interacting-multiple-model (IMM) estimation of the native filter bank and its independent verification: predicted mode probabilities and mixing, the carrying of mode-specific state components, the vertical channel of the library's turn modes, model-conditioned Gaussian log-likelihoods, the analytic mode-probability posterior and floor, zero-probability exclusion, prediction and coasting, numerical-failure handling, combined output moments, and configuration validation. Mode policies that remain unspecified, including the maneuvering-detection performance of the presets, are listed explicitly, so that current implementation choices are not mistaken for contract.

The `imm-pluggable-leaf-filter` and `state-estimation` Purposes remain accurate.
