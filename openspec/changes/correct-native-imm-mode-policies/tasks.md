# Tasks

Paths are under `crates/thresh-filter/` unless stated. Each group ends with the tree green: `cargo test -p thresh-filter`, `cargo test -p thresh-tracker` and `bash scripts/check-native-reference-tests.sh` all pass. A thresh-tracker test that fails is not edited. Implementation stops, and the failure is recorded in design.md, because the tracker stays untouched (design Risks, "Behaviour", and Non-Goals).

Every `openspec` command below uses OpenSpec 2.4.1, the CI pin since #175: `openspec --version` must print 2.4.1. Under `--strict` it rejects any requirement whose text exceeds 500 characters, so a spec edit made during implementation keeps each requirement to one behaviour.

## 1. F2: preset turn modes carry their own vertical channel

- [x] 1.1 Add `src/models/vertical_cv.rs` with `VerticalCv<M>` (design Decision 1) and register it in `src/models.rs`.
  - **Verify:** unit tests in the module show:
    - the state is the planar state followed by `[z, vz]`;
    - the transition advances z by vz·dt;
    - the Jacobian and process noise are block-diagonal, with the vertical blocks equal to `ConstantVelocity`'s per-axis blocks at the same intensity;
    - `cargo clippy -p thresh-filter --all-targets -- -D warnings` passes.
- [x] 1.2 Add `CtrvVerticalMapping` and `CtVerticalMapping` to `src/imm.rs`. Leave the arithmetic of the planar `CtrvMapping` and `CtMapping` unchanged, and add rustdoc saying they are valid only when altitude is unobserved.
  - **Verify:**
    - round-trip tests check means, the z and vz variances and their cross-covariances with the horizontal components;
    - the CTRV-vertical horizontal block equals `CtrvMapping`'s;
    - the existing round-trip tests pass unedited.
- [x] 1.3 Switch the turn modes of `ImmConfig::cv_ctrv` and `ImmConfig::cv_ca_ctrv_ct` to `VerticalCv` with σ_z equal to the preset's σ_a.
  - Keep the parameter lists, transition matrices, initial probabilities and the CV, CA, CTRV, CT mode order.
  - Correct the preset rustdoc at `src/imm.rs:629-639`: the checked-in classifier is a random-weight stub, and the contract is the 4-mode order and `(batch, 10, 13)`.
  - **Verify:**
    - new `imm_reference` tests `native_preset_turn_modes_report_own_altitude`, `native_vertical_translation_invariance_cv_ctrv` and `native_vertical_translation_invariance_cv_ca_ctrv_ct`, added to the manifest, pass the spec scenarios "Turn modes report their own altitude" and "Vertical-translation invariance";
    - a new `imm_reference` test `native_presets_keep_parameters_and_mode_order`, added to the manifest, passes the spec scenario "Presets keep their parameters and mode order": each preset's transition matrix and initial probabilities equal the documented values, and the four-mode preset's models are CV, CA, vertical CTRV and vertical CT in that order (checked by state dimension and by each mode's common-state round trip);
    - `validate_accepts_library_presets` passes unedited;
    - `cargo test -p thresh-tracker` passes, and so does `cargo test -p thresh --lib --tests`.
- [x] 1.4 Add `new_equals_explicit_ekf_cv_ca`, `new_equals_explicit_ekf_cv_ctrv` and `new_equals_explicit_ekf_cv_ca_ctrv_ct` to `imm::tests` (design Decision 11). Each builds one bank with `ImmFilter::new` and one with `ImmFilter::with_leaf_kind(.., ImmLeafKind::Ekf, ..)` from the same preset configuration and initial estimate, and runs the same fixed sequence of predictions and measurement updates. They land here, with the first preset change, so they also guard the default-floor change in 5.1.
  - **Verify:**
    - each asserts that both leaf kinds are `Ekf`, and that every combined state, combined covariance and mode probability is bit-identical (`==`, no tolerance) after every call;
    - `cargo test -p thresh-filter --lib new_equals_explicit_ekf` reports 3 passed: the `imm-pluggable-leaf-filter` scenario "Default leaf kind equals an explicit EKF leaf".
- [x] 1.5 In `README.md`, move the turn-mode vertical channel from "Not specified" to the specified list. Keep the caller-assembled planar-mapping case listed as unspecified.
  - **Verify:** the README is checked by review; `RUSTDOCFLAGS=-Dwarnings cargo doc -p thresh-filter --no-deps` passes.

## 2. Turn-model corrections (D-B): F1-Q, G1 and G2, one commit each

- [x] 2.1 F1-Q: replace CTRV's `[θ, ω]` process-noise block (`src/models/ctrv.rs:115`, `:119-121`) with σ_ω²[[dt⁴/4, dt³/2], [dt³/2, dt²]]. Leave CT's process noise unchanged, and record in its rustdoc that it is positive semidefinite. Commit separately.
  - **Verify:**
    - a test covers CV, CA, CTRV and CT at dt 0.01, 0.1, 1 and 2.3 s: each process noise is symmetric with smallest eigenvalue ≥ −1e-12 × largest;
    - a test asserts the CTRV block exactly, with zero coupling to x, y and v;
    - `ekf_tracks_turning_target` (`src/ekf.rs:103-131`) and `ukf_tracks_turning_target` (`src/ukf.rs:396-426`) pass unedited.
- [x] 2.2 G1: evaluate the CTRV and CT transition and Jacobian through sin a / a and (1 − cos a)/a with a = ω·dt, using a Taylor series for |a| < 1e-2 and the closed form above (design Decision 3). Document `omega_epsilon` as retained for source compatibility; it no longer selects a branch. Commit separately.
  - **Verify:**
    - tests assert the zero-turn-rate ω columns of the spec scenario "Turn-rate column at zero turn rate";
    - every Jacobian column agrees with a central-difference derivative of the transition within 1e-6 × the column's largest entry, at ω = 0, ±1e-7, 2e-6, 1e-4, 1e-2 and 0.15 rad/s;
    - the existing `ctrv_*` and `ct_*` model tests pass unedited.
- [x] 2.3 G2: correct the `vy` term of CT's turning-branch dx/dω (`src/models/coordinated_turn.rs:86-87`). Commit separately. _Landed before 2.2, so the sign fix is visible in isolation: G1 re-expresses the turning Jacobian and would otherwise absorb it._
  - **Verify:**
    - all five columns of both the CT and CTRV Jacobians match central differences at ω = 0.15 rad/s;
    - restoring the old sign makes the CT test fail; revert that edit;
    - the full `cargo test -p thresh-filter` run passes.
- [x] 2.4 Update the model rustdoc and the README model notes for 2.1–2.3.
  - **Verify:** `RUSTDOCFLAGS=-Dwarnings cargo doc -p thresh-filter --no-deps` passes. Every pre-existing KF, EKF, UKF, CKF and motion-model test (`src/{kf,ekf,ukf,ckf}.rs`, `src/models/`) passes with unchanged expected values, including `ekf_tracks_turning_target` and `ukf_tracks_turning_target`. That is the scope of the `state-estimation` scenario "Existing callers are unaffected" in design Decision 14; the `imm::tests` corrections of 3.6 and 10.1 are outside it.

## 3. F1: carry mode-specific components

- [x] 3.1 Add the provided method `StateMapping::from_common_with_prior`. Its default calls `from_common`. Add the private conditional-regression helper and augmented-form implementations for `CvMapping`, `CaMapping`, `CtrvMapping`, `CtMapping`, `CtrvVerticalMapping`, `CtVerticalMapping` and `Reentry7Mapping` (design Decision 4). Follow the phase-helper rule.
  - **Verify:** unit tests show:
    - every library mapping round-trips its prior within the verification tolerance (atol 1e-10 + rtol 1e-9) when the common moments are unchanged;
    - a CA update through the rule equals the 9-D Kalman update within 1e-10 + 1e-9·|ref|;
    - a CTRV turn rate uncorrelated with the common components is unchanged by an update;
    - a caller-style mapping without an override keeps its reset.
- [x] 3.2 Use the method in `interaction_step`, with the pre-mixing estimate as the prior, and in the update, with the predicted estimate as the prior. Call `from_common` only at construction. Rewrite the rustdoc that becomes false: `src/imm.rs:442-443`, `:776-777`, `:792-795`, `:894-895` and `:1035-1039`.
  - **Verify:** `cargo test -p thresh-filter --lib` passes, except the two tests handled in 3.6. The 46 pre-existing `imm_reference` tests pass unedited, and the target passes 50/50 (with the four tests of 1.3).
- [x] 3.3 Add a specified carried-component path to `tests/support/imm_oracle.rs`: augmented coordinates by selector, then the conditional regression. Keep it independent of production code.
  - **Verify:** new oracle phase tests reproduce the conditional moments of a hand-built 2+1-dimensional case; `oracle_source_imports_only_nalgebra_and_std` passes.
- [x] 3.4 Re-home the five `current_policy_f1_*` tests into `imm_reference` under the names in design Decision 12, with oracle or hand expectations. Add these `imm_reference` tests, with a manifest line each:
  - `native_interaction_cv_ca_asymmetric_ca_leaf_follows_conditional_rule`;
  - `native_ctrv_uncorrelated_turn_rate_kept_by_interaction_and_update`: a `cv_ctrv` bank whose vertical CTRV mode moves at 100 m/s, with small velocity variances so that its speed is identifiable, is set through `set_x`/`set_p` to ω = 0.1 with variance 0.01 and zero cross-covariance. One `interaction_step` under the preset's Π, then one update with no prediction, each leaves ω's mean and variance unchanged within tolerance;
  - `native_construction_is_the_only_reset`, in two steps. First, after construction of a `cv_ca_ctrv_ct` bank and of a caller-assembled CA + Reentry7 bank from a moving common estimate, assert the birth values: CA acceleration 0 with variance 100, CTRV and CT ω 0 with variance 1, and Reentry7's configured β and variance. Second, overwrite the extras with non-birth values, uncorrelated with the common block: a = [1.5, 0.5, 0] with variance 0.3, ω = 0.1 with variance 0.01, and β different from β_init. Run one Π = I interaction and one update with no prediction, and assert that the overwritten values persist. A re-creation would reinstall the birth values and fail, which is why the overwrite comes first.

  Make the same manifest edits.
  - **Verify:**
    - the identity cycle gives μ⁺ = [0.866616032108139, 0.13338396789186124] within tolerance;
    - every spec scenario under "Mode-specific state components", "Conditional regression for linear-selection modes", "Linear-selection round trip and full-state Kalman update" and "Carried components of speed-and-heading modes" maps to a named `imm_reference` test, including "Turn rate uncorrelated with the common components is kept" and "Construction is the only reset", and passes;
    - the checker passes.
- [x] 3.5 Re-target `current_policy_f3_*`, `current_policy_f4_*` (two tests), `current_policy_f5_*` and `current_policy_f6_*` to CV+CV banks, pinned through the oracle's current-policy layer, so they no longer depend on F1. Add `current_policy_shared_acceleration_is_not_mixed_across_modes`. It pins a CA(1)+CA(3) bank's mixed acceleration, with the full-state IMM value recorded beside it. Update the manifest.
  - **Verify:** `cargo test -p thresh-filter --test imm_current_policy` and the checker pass.
- [x] 3.6 Handle the two `imm::tests` tests as described in design Decision 11, recording each reason in the test's comment:
  - correct `cv_ca_straight_line_cv_dominant` in place; _renamed `cv_ca_straight_line_tighter_model_dominant`, because the old name asserts what the correction falsifies; with acceleration carried, CA dominates `cv_ca(5, 1)` (μ_CA ≈ 0.74 after 20 scans) and CV dominates `cv_ca(1, 5)` (μ_CV ≈ 0.97); the assertion is "dominant" (> 0.5) both ways, with no threshold tuned to these values;_
  - move `cv_ctrv_mode_switching_on_maneuver` to `tests/imm_current_policy.rs` as `current_policy_cv_ctrv_turn_raises_ctrv_probability`, rewritten as Decision 11 describes. Its doc comment states that it characterises the preset's maneuvering response, which `imm-estimation` lists as unspecified. Add its manifest line.
  - **Verify:**
    - `cargo test -p thresh-filter --lib` passes, and the diff of `cv_ca_straight_line_cv_dominant` shows only the recorded correction;
    - `cargo test -p thresh-filter --test imm_current_policy` and the checker pass.
- [x] 3.7 Update the README: move carried components to the specified list, and add the shared-component limitation to "Not specified".
  - **Verify:** checked by review, and the doc build passes.

## 4. F4 and LL-SHIFT: one exclusion predicate, exact posterior

- [x] 4.1 Make c_j > 0 the only activity test for mixing, the posterior and combination, and delete the F4 constants: the 1e-30 mixing threshold (`src/imm.rs:912`) and the 1e-300 clamp on c_j (`:1066`). Excluded modes keep their estimate and are still predicted. They are updated when usable, in an update in which some active mode is usable (7.1 adds the no-usable-mode case). Moment matching skips zero weights. Write each change as phase helpers.
  - **Verify:**
    - `grep -nE "1e-30([^0]|$)" src/imm.rs` finds nothing, and the only `1e-300` left is the F8 determinant clamp in the update (`:1030`), which 7.1 removes; _the plain pattern `1e-30` also matches that `1e-300` literal, so the word-bounded pattern is the check until 7.1_;
    - new unit tests show an excluded mode is left unmixed and gets posterior 0;
    - the cognitive complexity of each new function is ≤ 15 by inspection, confirmed by zero new `rust:S3776` issues at 16.3.
- [x] 4.2 Shift by the largest active log-likelihood before adding ln c_j, and normalise in shifted coordinates.
  - **Verify:** given c = [0.6, 0.4] and ℓ = [−1e16, −1e16 − 2], a unit test returns [0.9172430971043682, 0.08275690289563169].
- [x] 4.3 Add these `imm_reference` tests, with manifest edits:
  - re-homed from `imm_current_policy`: `native_far_measurement_zero_destination_gives_exact_posterior` and `native_negligible_destination_mixes_own_estimate`;
  - new: `native_posterior_keeps_priors_at_extreme_log_likelihoods`, `native_excluded_mode_keeps_own_estimate` and `native_excluded_mode_re_enters_from_time_aligned_estimate`. _The extreme-ℓ test calls the new public pure function `imm::analytic_mode_posterior`, which the bank's update uses: at |ℓ| ≈ 1e16 a bank's own log-likelihoods carry rounding of order one, so the specified values are checkable only on given log-likelihoods. The function returns `None` when no mode is active, for 7.1. The far-measurement test adds a second configuration with μ = [1, 0] in which the excluded mode's own estimate is nearer the measurement, so its log-likelihood is the larger one (coverage item)._

  Also:
  - update the stale comment at `tests/imm_reference.rs:816-819` (comment only). It sits inside the body of `native_cv_ca_zero_destination_floor_zero_gives_exact_posterior`;
  - update the doc of `SPECIFIED_PROBABILITY_BOUND` (`tests/support/imm_oracle.rs:39-41`): it is now a stronger test precondition;
  - re-pin `current_policy_f3_*` under exclusion.
  - **Verify:**
    - the spec scenarios "Negligible predicted probability", "Zero predicted probability leaves a mode unmixed", "Far measurement at a zero-probability destination", "Extreme log-likelihood magnitudes", "Excluded mode keeps its own estimate" and "Re-entry after exclusion" pass;
    - no existing `imm_reference` test changes a statement, input or expected value. Within the existing `#[test]` functions, `git diff -U0` of `tests/imm_reference.rs` removes only the comment lines at `:816-819`;
    - the checker passes.
- [x] 4.4 Update the README thresholds bullet.
  - **Verify:** checked by review.

## 5. F3: default floor zero, strict positive floor

- [x] 5.1 Set the default floor to 0 in `with_leaf_kind` (`src/imm.rs:837`). Implement the strict water-filling floor over active modes, including an underflowed active mode. Refuse a floor outside 0 ≤ f < 1/N, or a non-finite floor, with a panic before any mutation. Add `# Panics` rustdoc to `step` and `update_with_measurement`.
  - **Verify:** unit tests show:
    - [0.7, 0.21, 0.05, 0.04] with f = 0.2 gives [0.4, 0.2, 0.2, 0.2];
    - c = [0.5, 0.5] with a log-likelihood gap above 1000 nats and f = 0.01 gives [0.99, 0.01];
    - an excluded mode stays at 0.
- [x] 5.2 Re-home `current_policy_f3_*` as `native_default_floor_zero_destination_gives_exact_posterior` (var vz ≈ 2.6226006573). Add `native_default_bank_floor_is_zero` and `native_strict_floor_matches_oracle`, plus `#[should_panic]` tests for a floor of 0.5, −0.1 and NaN on a two-mode bank. _Named `native_floor_at_one_over_n_panics`, `native_negative_floor_panics` and `native_nan_floor_panics`; each expects a panic message naming `mode_probability_floor`._ Add the strict floor to the oracle. Edit the manifest.
  - **Verify:** the spec scenarios under "Mode-probability floor" and "Strict mode-probability floor" pass, and the checker passes.
- [x] 5.3 Update the README floor bullet and the rustdoc of the `mode_probability_floor` field (`src/imm.rs:700-701`).
  - **Verify:** checked by review, and the doc build passes.

## 6. F5 and F6: propagation at prediction, c-weighted predicted output

- [x] 6.1 Make `interaction_step` store c in `mode_probabilities`, and make the update use the stored probabilities with no Π. `predict` then returns the c-weighted combination. Restructure `step` as prediction followed by `update_with_measurement`. Rewrite the rustdoc of `mode_probabilities`, `predict`, `update_with_measurement` (`src/imm.rs:965-966`) and `step`.
  - **Verify:** unit tests show that three coasts leave (Πᵀ)³μ in effect, and that an update without a prediction applies no transition.
- [x] 6.2 Re-home `current_policy_f5_*` and `current_policy_f6_*` as `native_coast_propagates_mode_probabilities` and `native_predicted_output_uses_predicted_mode_probabilities`, both on CV+CV banks. Add `native_predict_then_update_equals_step` and `native_update_without_prediction_applies_no_transition`. Move coast propagation and c-weighting into the oracle's specified path. Edit the manifest.
  - **Verify:**
    - the predicted combined mean is [58/5, 54/5, 21/5, 23/5, 502/5, 0];
    - the second coast leaves [0.634, 0.366] in effect;
    - the spec scenarios under "Mode-probability propagation at prediction" and "Predicted combined estimate" pass;
    - `cargo test -p thresh-filter --features learned-imm` passes;
    - the checker passes.
- [x] 6.3 Update the README coasting and predicted-output bullets. In `src/imm_adapter.rs`, document that learned probabilities propagate at the next prediction. _The `learned-imm` doc build also needed a pre-existing redundant intra-doc link target removed (`src/imm_adapter.rs:6`); CI's doc job builds without the feature, so it had not caught it._
  - **Verify:** checked by review, and the doc build passes with and without `learned-imm`.

## 7. F8: Cholesky likelihood and numerical failures

- [x] 7.1 Check the measurement first: it is usable when z and R are finite and R has a Cholesky factor with a positive diagonal; otherwise no mode is usable (design Decision 8). Compute ℓ from the Cholesky factor of S, with no `abs`, clamp or regularisation, and update a mode only when it is usable.
  - Unusable modes keep their prediction and get posterior 0 when some active mode is usable.
  - With no usable active mode, the update returns without panicking, leaves every mode at its prediction (excluded modes included, even when usable) with μ = c, and returns the c-weighted combination.
  - A non-finite weight makes the combination non-finite.
  - The dominant-mode selection no longer unwraps a NaN comparison.
  - **Verify:** unit tests cover:
    - an indefinite-S mode alongside a usable active one;
    - a NaN measurement;
    - R = −I with predicted position variances above 1, so that H P Hᵀ + R would be positive definite without the measurement check;
    - c = [1, 0] with an indefinite S for the active mode and a usable excluded mode;
    - NaN supplied probabilities.

    No `expect`, `unwrap` or `assert!` that a measurement can reach remains in the update path (`grep` of the update helpers). `grep -nE "1e-300|determinant\(\)|identity\(m, m\) \* 1e-6" src/imm.rs` finds nothing. _Checked for the bank's update helpers and the default EKF leaf: none. A UKF or CKF leaf can still panic when the mode's own covariance cannot be repaired, as before this change (design Decision 8). **Corrected 2026-12-23:** the EKF leaf's `expect` on a singular S (`src/ekf.rs:62`) was first recorded here as unreachable, but it was reachable for S = 1e-110 I, whose determinant underflows. The leaf now solves with a Cholesky factorisation (design Decision 8), tested through the bank. The log-likelihood kernel is exposed as the public pure function `imm::innovation_log_likelihood`, so the below-float64-determinant scenario is checked on a given S._
- [x] 7.2 Add the oracle's specified usability path to `tests/support/imm_oracle.rs` (design Decision 12): the measurement check, a fallible Cholesky of S with a finite ℓ, unusable modes skipped, and predicted estimates with μ = c when no active mode is usable. The existing `cholesky` (`:313-315`) and `normalise_log_weights` (`:362-365`) panic or assert on these inputs, so the path uses fallible variants. Then add `imm_reference` tests, with manifest edits:
  - `native_indefinite_innovation_covariance_excludes_mode`;
  - `native_non_finite_measurement_leaves_bank_at_prediction`;
  - `native_non_positive_definite_r_leaves_bank_at_prediction`, with R = −I and predicted position variances above 1;
  - `native_no_usable_active_mode_leaves_excluded_mode_at_prediction`, with c = [1, 0];
  - `native_non_finite_mode_probabilities_propagate_through_combine`;
  - `native_log_likelihood_below_float_determinant_range`.
  - **Verify:**
    - ℓ = 377.16972474440354 for S = 1e-110 I and y = 0;
    - the indefinite-S and both no-usable-mode tests agree with the oracle's usability path, as well as with hand values;
    - oracle phase tests cover the fallible paths, and `oracle_source_imports_only_nalgebra_and_std` passes;
    - the spec scenarios under "Mode usability", "Updates with unusable modes" and "Non-finite mode probabilities in combination" pass, including "No usable active mode with a usable excluded mode", and so does "Determinant below the float64 range";
    - `cargo test -p thresh-tracker` passes unedited;
    - the checker passes.
- [x] 7.3 Update the README bullet on non-positive-definite S and the rustdoc on the update path.
  - **Verify:** checked by review, and the doc build passes.

## 8. F7: transition matrix applied per prediction (docs only)

- [x] 8.1 Document on `ImmConfig.transition_matrix`, `ImmFilter.transition_matrix`, `predict` and `step` that Π is applied once per prediction, whatever dt, and that an update applies none. Rate semantics stay unspecified (P2-B).
  - **Verify:**
    - the doc build passes;
    - the three `current_policy_f7_*` tests pass unedited, and they keep their names in the manifest.

## 9. Low-speed CTRV rule and zero-speed birth

- [x] 9.1 Implement the speed-identifiability rule of design Decision 10 in the CTRV mappings, with its two predicates: (i) the regression gate, which drops the regression when the speed of either the prior or the new common moments is not identifiable, and (ii) isotropic polar moments only when the speed of the moments being converted is not identifiable, including at construction.
  - **Verify:** unit tests show:
    - a zero-velocity birth gives heading variance π²/3 and speed variance tr P_h, with zero cross-covariances;
    - at prior speeds below one standard deviation, the turn rate keeps its prior marginal;
    - a slow prior followed by a fast, well-determined update: ω keeps its prior marginal with zero cross-covariance, and θ and v follow the linearised conversion of c0, not variance π²/3;
    - a 100 m/s estimate is unaffected, bit-for-bit, by the rule.
  _Two existing mapping unit tests used a CTRV covariance with heading variance 12 rad² at 100 m/s, which the rule correctly treats as not identifiable. Their CTRV cases now use heading variance 1e-3 rad² (`identifiable_ctrv_cov`), keeping what they assert. One of them compared 7-D and 5-D products bit for bit, which now differ in the last bit through summation order, so that comparison is to 1e-12 relative._
- [x] 9.2 Add characterisation pins `current_policy_ctrv_zero_speed_birth_moments` and `current_policy_ctrv_low_speed_turn_rate` to `imm_current_policy`, with manifest edits. The second covers hovering and slow targets at 0, 0.5 and 2 m/s in `cv_ctrv(1, 5, 0.5)` with EKF leaves, and records the turn rate measured before the rule beside the pin.
  - **Verify:** the checker passes.
- [x] 9.3 Confirm the rule regresses nothing.
  - **Verify:**
    - `eval_harness::tests::detector_outputs_drive_metrics_on_identical_observations` (`crates/thresh/src/eval_harness.rs:367-397`) passes unedited;
    - the zero-velocity adapter tests pass under `--features learned-imm`;
    - `cargo test -p thresh-tracker` passes.
    - If any of these fails, apply the pre-declared fallback (birth rule only, plus a documented-limitation pin) and record the outcome in design.md Decision 10. Do not adjust the threshold.
- [x] 9.4 Update the README "Not specified" bullet on CTRV linearisation and low speed.
  - **Verify:** checked by review.

## 10. T: test-gap fixes

- [x] 10.1 Tighten `interaction_uniform_identical_states_unchanged` (`src/imm.rs:1376`) from 1.0 to 1e-9, and assert that the mixed covariances equal the pre-interaction covariances.
  - **Verify:** the test passes, and a deliberate 1e-6 perturbation of one leaf's mean makes it fail; revert the perturbation.
- [x] 10.2 Add covariance assertions to the CA, CTRV and CT mapping round-trip tests (`src/imm.rs:1165-1230`), which check means only, and to the new vertical ones. The CV and Reentry7 round trips already check covariance.
  - **Verify:** `cargo test -p thresh-filter --lib` passes.
  _The planar CTRV round trip now uses heading variance 1e-3 rad², because the original 10 rad² at 100 m/s is unidentifiable under the low-speed rule. The vertical CTRV test checks every non-ω entry. The 10.1 control, a 1e-6 perturbation of the CV leaf's x, fails the tightened test (Δ ≈ 5e-8 against 1e-9)._

## 11. Characterisation consolidation

- [x] 11.1 Bring both targets' documentation in line with the new scope:
  - rewrite the module header of `tests/imm_current_policy.rs` to list only the remaining characterisation: F7, shared components, low speed, and the preset turn response moved in 3.6;
  - shrink the oracle's current-policy layer to what those tests use;
  - update the scope paragraph of `tests/imm_reference.rs:11-17`;
  - update `tests/support/imm_fixtures.rs:1`.
  - **Verify:**
    - `bash scripts/check-native-reference-tests.sh --self-test` passes, including its "required target without entries" case;
    - the checker passes;
    - every `imm_current_policy` test name starts with `current_policy_`, and no `imm_reference` test references the characterisation target;
    - every test that pins a policy listed by an "Unspecified…" requirement of the delta (and "Explicitly unspecified mode policies") is a `current_policy_*` test in `imm_current_policy` or `imm_maneuvering_criterion`, and none is cited by `imm_reference`: the scenarios "Changing an unspecified policy", "Changing low-probability mode treatment", "Changing state reconstruction", "Changing caller-assembled behaviour" and "Characterisation is not specification".

## 12. Criterion target and verdict pins (D-A), on the final code

- [x] 12.1 Add `tests/imm_maneuvering_criterion.rs`, starting from the prototype harness, with every preregistered value unchanged. _The one-off check passed: `ChaCha12Rng::seed_from_u64` reproduced rand 0.9 `StdRng` bit for bit for seeds 0–9 over 120 Normal(0, 10) draws. Self-tests: `harness_noise_stream_is_pinned` and `harness_bounds_are_inclusive_at_their_preregistered_values` were added, and the prototype's five were renamed `harness_*`. The RMSE bound 17.32 has no exact float64 square, so it stays bracketed by 299 and 300 m² rather than tested at equality._ Add the dev-dependencies `rand_chacha = "=0.9.0"` and `rand_distr = "=0.5.1"`. Both are development-only and already locked, as the MODIFIED `imm-pluggable-leaf-filter` requirement "No tracker-side selector and no new dependencies" allows (design Decision 13).
  - Document the first-run choices and the disclosed sensitivity in the module header (design Decision 13).
  - Fix the harness defects: assert finite probabilities in the report test, and label the column "max mean NIS".
  - **Verify:**
    - `harness_*` self-tests cover truth geometry, determinism, a hand-computed NIS, bound boundaries, the strict CV-largest rule, and a pinned stream of the first deviates for seed 0;
    - a one-off check confirms that `ChaCha12Rng::seed_from_u64` reproduces rand 0.9 `StdRng`'s deviates for seeds 0–9. Record it in the test documentation;
    - `git diff Cargo.lock` shows new dependency edges and no new package entries.
- [x] 12.2 Obtain maintainer approval of the fixed values listed in design Decision 13 under "Fixed values not stated in the preregistration", before any pin is measured. Record the approver and the date in Decision 13 under "Maintainer approval". Approved by the maintainer on 2026-12-05 in the planning session.
  - **Verify:** Decision 13 cites the approval, and its date precedes the measurement run of 12.3.
- [x] 12.3 Run the criterion on the final code and record the table. _Measured 2026-12-20: 6/12. Every ω = 0.15 configuration passes; every ω = 0.05 configuration fails P2 only; verdicts are altitude-invariant. Table in design Decision 13._ Add the 12 pin tests `current_policy_maneuvering_<bank>_<altitude>m_<rate>`, each asserting the measured P1–P4 verdicts.
  - **Verify:**
    - the pins match a fresh `cargo test -p thresh-filter --test imm_maneuvering_criterion -- --nocapture` run;
    - if every configuration passes, stop and obtain a maintainer decision before continuing (design Decision 13).
- [x] 12.4 Add one manifest line per test in `imm_maneuvering_criterion` to `scripts/native-reference-manifest.txt`: every `harness_*` self-test, the report test under its final name, and the 12 `current_policy_maneuvering_*` pins. Add the target to `REQUIRED_TARGETS` (`scripts/check-native-reference-tests.sh:23`) and to the self-test valid manifest body (`:306-312`).
  - **Verify:**
    - the manifest's line count for the target equals the test count that libtest reports for it;
    - the self-test passes;
    - `PYO3_NO_PYTHON=1 bash scripts/check-native-reference-tests.sh` passes;
    - temporarily marking one pin `#[ignore]` makes the gate fail; revert that edit.

## 13. Re-baselines (CPU only)

- [x] 13.1 Re-measure the analytic baseline with `cargo run -p thresh --bin eval-tracker -- --json`. Add a dated "after `correct-native-imm-mode-policies`" table beside the historical one in `docs/eval/flight-data-training-pipeline.md:28-41`, and label the historical table as pre-F2.
  - **Verify:** a second run reproduces the recorded numbers exactly (seed 42).
- [x] 13.2 Regenerate `test-data/training/imm-classifier/imm-samples.parquet` with `cargo run -p thresh --features training-export --bin gen-imm-dataset -- test-data/training/imm-classifier/imm-samples.parquet`. Add a dated note to its README.
  - **Verify:**
    - `cargo test -p thresh --features training-export` passes;
    - the Python dataset tests pass (`uv run --project python pytest python/tests/test_imm_dataset.py`), including `test_committed_sample_loads`;
    - the stub ONNX is byte-identical.
- [x] 13.3 On the maintainer's Mac, run the learned-IMM lanes of the `onnx-tests` CI job (`.github/workflows/ci.yml:421-425`): `cargo test -p thresh-filter --features learned-imm`, `cargo test -p thresh-tracker --features learned-imm` and `cargo test -p thresh --features onnx,learned-imm --lib --test eval_tracker_cli`. Attempt the stub smoke A/B: `cargo run -p thresh --features learned-imm --bin eval-tracker -- --json --learned-imm --imm-model test-data/models/imm_mode_classifier.onnx`.
  - **Verify:** all three lanes pass. The smoke A/B numbers, or the exact reason it could not run, are recorded as a dated note in `docs/eval/flight-data-training-pipeline.md`.

## 14. Learned-IMM text (D-C)

- [x] 14.1 Edit `openspec/changes/flight-data-training-pipeline/specs/learned-tracker-components/spec.md:119` and `:121-127` as described in design Decision 15. Keep the scenario header "Feature off — classical IMM unchanged" verbatim, and keep each edited requirement within 500 characters. Also edit `:141` to "the `thresh-filter` IMM test suite in force still passes", an extension beyond D-C's list that Decision 15 records.
  - **Verify:** `openspec validate flight-data-training-pipeline --strict --no-interactive` passes with OpenSpec 2.4.1.
- [x] 14.2 Reword the pending text of `flight-data-training-pipeline` `tasks.md:70` (6.8) to "the IMM test suite in force" and "the post-Change-3 analytic baseline". Add the dated notes of design Decision 15, not rewrites:
  - at `design.md:98`, `:159` and `:224-228`, and at `TRAINING.md:172`: D-C's comparator note, plus each line's own clause from Decision 15;
  - at `design.md:444-446`, where the 0.890 MOTA and 20.6 m MOTP comparators actually appear: the comparator note, recorded as an extension beyond D-C's list.

  In the PR description, state that D-C's cited lines do not contain the comparators, and list the two extensions (this note and the `:141` edit of 14.1), which the maintainer approved on 2026-12-05, together with the per-line clauses.
  - **Verify:** the diff shows only these edits and the `:141` edit; the checked state of 6.8 is unchanged; the historical numbers remain, including the completed 9.4 (`tasks.md:103`).
- [x] 14.3 Check whether PR #173 (archive `learned-imm-tracker-integration`) has merged. If it has, rebase onto it. If not, leave that change untouched and record its status in design.md Decision 15. _#173 merged on 2026-12-20; the branch is rebased onto `7cd853f`, which includes it and #175. Recorded in Decision 15._
  - **Verify:** `openspec list` matches the recorded status.

## 15. Docs and CHANGELOG

- [x] 15.1 Add CHANGELOG `[Unreleased]` entries, written for readers who do not know the F-codes:
  - **Changed (BREAKING behaviour):**
    - IMM preset results change: components outside the common state are carried, turn modes carry their own altitude, zero-probability modes are excluded exactly, and the posterior is exact;
    - the default mode-probability floor is 0 (was 0.01), and a configured floor must satisfy 0 ≤ f < 1/N, or the update panics;
    - `mode_probabilities` holds the predicted probabilities c between `predict` and the update, and `predict` returns the c-weighted estimate;
    - an update without a preceding `predict` applies no transition;
    - a measurement with a non-finite component, or an R that is not positive definite, leaves the bank at its prediction;
    - turn-mode states in the `cv_ctrv` and `cv_ca_ctrv_ct` presets are 7-D;
    - a caller-supplied `StateMapping` keeps the old reset unless it overrides `from_common_with_prior`;
    - the CTRV process noise, and the CTRV and CT Jacobians (D-B).
  - **Added:**
    - `VerticalCv`;
    - the vertical mappings;
    - `StateMapping::from_common_with_prior`;
    - the criterion target.
  - **Notes:**
    - the maneuvering requirement remains deferred to P2-B, and no preset is claimed to meet the criterion;
    - `omega_epsilon` no longer selects a branch.
  - **Verify:** released sections are unchanged; every bullet of the design's Migration Plan "External callers" list appears in the `[Unreleased]` entry; the entries name the measured criterion pass count from 12.3.
- [x] 15.2 Make `README.md` consistent with the specs:
  - the leaf section (`:46`, `:55-57`);
  - the specified, "Not specified" and verification sections (`:59-141`);
  - the learned-IMM sentence (`:157-158`);
  - the maneuvering gap.

  Also update `src/imm_adapter.rs:16-18`, `docs/bridge-testing.md:9-11` and `docs/bridge-runtime.md:38-39`. The IMM interim gap is now the deferred maneuvering requirement.
  - **Verify:** a search for `correct-native-imm-mode-policies` outside `openspec/` finds only accurate references. A search for "byte-for-byte" and "untouched" in `crates/thresh-filter` finds no false claim.

## 16. Integrated verification

- [x] 16.1 Run the Rust lanes with CI's global `RUSTFLAGS=-Dwarnings` (`.github/workflows/ci.yml:17`) set for every cargo command. **Verify each passes:**
  - `cargo test --workspace --exclude thresh-py` locally (the full workspace in CI);
  - `cargo test -p thresh --features training-export` (`ci.yml:51`), re-run after groups 13–15;
  - the learned-IMM lanes of `onnx-tests` (`ci.yml:421-425`), which this PR triggers through its paths filter: `cargo test -p thresh-filter --features learned-imm`, `cargo test -p thresh-tracker --features learned-imm` and `cargo test -p thresh --features onnx,learned-imm --lib --test eval_tracker_cli`;
  - `cargo clippy --workspace --all-targets -- -D warnings`;
  - `cargo clippy -p thresh-filter -p thresh-tracker --all-targets --features learned-imm -- -D warnings`;
  - `cargo fmt --all -- --check`;
  - `RUSTDOCFLAGS=-Dwarnings cargo doc --workspace --no-deps`.

  These builds compile every workspace crate and test target. With the call-site check of 16.4, they verify the `imm-pluggable-leaf-filter` scenario "Existing call sites compile unchanged".
  _Passed 2026-12-20 on the maintainer's Mac: workspace tests excluding `thresh-py`, `training-export`, the three learned-IMM lanes, workspace and learned-IMM clippy, fmt and workspace docs._
- [x] 16.2 Run the native lane in CI's environment (`ci.yml:213-251`): `RUSTFLAGS=-Dwarnings PYO3_NO_PYTHON=1 PYO3_PYTHON=/__thresh_python_discovery_disabled__ PYTHON_SYS_EXECUTABLE=/__thresh_python_discovery_disabled__`, then, in order:
  - `cargo build --locked --workspace --exclude thresh-py --no-default-features`;
  - `cargo test --locked --workspace --exclude thresh-py --no-default-features`;
  - the checker's self-test and the full gate.

  Record the per-target counts and the maximum oracle residuals in a dated section of `docs/native-reference-tests.md`, and update its table (`:9-14`). In the same section, add a table that maps every item of "IMM reference verification coverage", "IMM reference coverage of the corrected policies" and "Native property tests of the library's turn modes" to the manifest test names that cover it.
  - **Verify:** the recorded counts equal the manifest's; the residuals are within atol 1e-10 + rtol 1e-9; every coverage item maps to at least one passing manifest test, which verifies the scenarios "Coverage is complete", "Corrected-policy evidence agrees with the reference", "Native property tests are protected" and "Independent numerical evidence".
- [x] 16.3 Confirm the SonarCloud pull-request gate (`.github/workflows/sonarcloud.yml`). _PR #177 at `e244617`: passed, 0 new issues, 99.6% new-code coverage, 0% duplication. Must be passed again on the final commit before merge._
  - **Verify:**
    - the gate reports "Passed", with zero new `rust:S3776` issues (≤ 15 per function) and new-code coverage and duplication within the gate. The link is recorded in the PR;
    - new `src/` code (`src/models/vertical_cv.rs` and the `src/imm.rs` helpers) is exercised by tests. SonarCloud excludes `**/tests/**` from coverage and treats it as test code (`sonarcloud.yml:85-88`), so test-file duplication is not measured there;
    - the Codecov patch status is informational (`fail_ci_if_error: false`) and is not required.
- [x] 16.4 Run the specification and scope checks, with OpenSpec 2.4.1:
  - `openspec validate --all --strict --no-interactive` and `openspec validate --archived --strict --no-interactive`;
  - `git diff --check`.
  - **Verify the diff:**
    - nothing changes under `crates/thresh-tracker/` or `openspec/specs/`;
    - `Cargo.lock` gains no package entry;
    - no existing `imm_reference` test changes a statement, input or expected value. Within the existing `#[test]` functions, `git diff -U0` of `tests/imm_reference.rs` removes only the comment lines at `:816-819`;
    - existing call sites are unmodified ("Existing call sites compile unchanged"): `git diff develop -U0 -- crates/thresh crates/thresh-tracker crates/thresh-filter/src/imm_adapter.rs crates/thresh-filter/tests/learned_imm.rs crates/thresh-filter/tests/support/imm_fixtures.rs crates/thresh-filter/benches` removes no line containing `ImmConfig`, `ImmFilter::new` or `with_leaf_kind`. `crates/thresh-py` has no such call site. The `imm::tests` and `imm_current_policy` tests that this change deliberately rewrites are outside this check;
    - no scratch evidence path is committed;
    - every scenario in the three deltas maps to a passing test or a recorded check.

## 17. Archive handoff

- [ ] 17.1 In the archive/sync PR, before running `openspec archive correct-native-imm-mode-policies`, replace the Purpose at `openspec/specs/imm-estimation/spec.md:4` with the text in design.md "Archive handoff". OpenSpec ignores a delta Purpose for an existing spec.
  - **Verify before archiving:** the Purpose no longer says "policy-independent", and `openspec validate --all --strict` passes with OpenSpec 2.4.1.

**Archive-PR acceptance** (checked after `openspec archive`, with OpenSpec 2.4.1; not a tracked task):
- `openspec/specs/imm-estimation/spec.md` contains the 19 ADDED requirements, no longer contains "Unspecified gating-estimate and numerical-edge policies", and the 13 MODIFIED requirements keep every original scenario header (38 requirements in all).
- `openspec/specs/imm-pluggable-leaf-filter/spec.md` contains "Selectable IMM leaf kind with source-compatible constructors" and "Source-compatible IMM configuration", and no longer contains "Selectable IMM leaf kind with EKF default". Its "No tracker-side selector and no new dependencies" carries the MODIFIED text and keeps the scenario header "Dependency and scope boundary held".
- `openspec/specs/state-estimation/spec.md` contains "Turn-model Jacobians exact across zero turn rate", "Positive-semidefinite default process noise" and "Vertical extension of planar motion models", and "Configurable motion models" is unchanged.
- `openspec validate --all --strict` and `openspec validate --archived --strict` both pass.
