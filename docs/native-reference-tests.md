# Native reference tests

The native MHT and IMM capabilities are verified against independent, Rust-only
references that run in the `native-no-python` CI lane, with no Python, Stone
Soup or GPU. Because `cargo test` passes silently when a test is ignored,
renamed or filtered out, those reference targets are also protected by an
exact-name gate.

| Package | Test target | Required tests | What it verifies |
|---|---|---|---|
| `thresh-association` | `mht_reference` | 47 | `mht-tracking` "Exhaustive reference verification": a std-only exhaustive enumerator of global association hypotheses (scalar fixtures C1–C9, of which C7–C9 have groups of targets that stay apart, meet or join, and a planar crossing fixture with constant-velocity states), checked against a second enumeration order and hand-derived anchors. It also replays the "N-scan pruning" rule over both enumerations and pins the kept counts and final best scores, and the committed decisions of the scalar fixtures. It asserts no native output. |
| `thresh-association` | `mht_conformance` | 31 | `mht-tracking` "Native conformance with the exhaustive reference": the native `MhtTree`, run with a track model of its own, compared with `mht_reference`'s enumeration after every scan. It compares kept histories, cumulative scores, best history and committed decisions for every fixture without pruning, for C1–C5 at N = 1 and 2, and for C6 and the crossing fixture at N = 1, 2 and 3. It also covers k-best pruning against full enumeration, history-dependent scores, a change of units, repeated runs and the identity of a withdrawn birth. The clustered `MhtForest` is compared with the enumeration in the same way for all fixtures, and without a hypothesis limit with `MhtTree` on 600 generated scenes; under a limit, its hypotheses are looked up in the enumeration, and separate groups are compared with runs of each group alone. |
| `thresh-tracker` | `mht_tracker` | 17 | The tracker under `AssociationStrategy::Mht`, through its public API: the tracker scenarios of `mht-tracking` (track initiation in and out of clutter, a window too short to start a track, a birth withdrawn and restored, a deleted track restored by a rival hypothesis, repeated runs, 50 targets that appear together, 20 targets in clutter) and of `track-management` (reported births, identity through a gap), with class heads, a 7-D ballistic track through the reentry model, a moving platform, two formations that pass each other, and deletion. It compares with no reference: the expected values are those of the scenarios. Two tests (`characterisation_*`) are not requirements: ten simultaneous targets, and crossing targets in clutter against Hungarian association. |
| `thresh-filter` | `imm_reference` | 85 | `imm-estimation`: exact-rational and given-likelihood cases, an independent nalgebra-only oracle (mixing, carried components, exclusion, posterior, floor, prediction and coasting, numerical failures), native conformance on configurations that depend on no unspecified policy, native property tests of the preset turn modes, and configuration validation. |
| `thresh-filter` | `imm_current_policy` | 7 | Current-policy characterisation (`current_policy_*`) of policies `imm-estimation` leaves unspecified: the transition matrix's elapsed-time dependence, shared components, low-speed CTRV and the `cv_ctrv` turn response. Not cited as verification. |
| `thresh-filter` | `imm_maneuvering_criterion` | 20 | Current-policy characterisation: the preregistered maneuvering criterion, run with its values unchanged, with its measured verdicts pinned (`current_policy_maneuvering_*`) and its harness self-tested (`harness_*`). Not a requirement. |
| **Total** | | **207** | |

The references share no code with the production code they check: each oracle
source, including every file of the MHT support module, is scanned by an
`include_str!` test that rejects any `thresh_` path. For the MHT support module,
a second test rejects inline paths to the package's other dependencies and code
included from elsewhere, and a third compares the list of scanned files with the
directory.
By itself, `mht_reference` certifies only its own enumeration; see the
`mht-tracking` scenario "Reference evidence is not native conformance". Native
MHT is verified by the two targets that assert native output:

- `mht_conformance` compares the generic types `thresh_association::mht::MhtTree`
  and `MhtForest` with that enumeration after every scan.
- `mht_tracker` checks the tracker, which runs `MhtForest` under
  `AssociationStrategy::Mht` with its own track model, against the tracker
  scenarios of the specs. No reference enumerates the tracker's scenes.

## The gate

- **Manifest:** `scripts/native-reference-manifest.txt`, one
  `<package> <test-target> <test-name>` entry per line.
- **Checker:** `scripts/check-native-reference-tests.sh` (bash and cargo only).
  For each manifest target it:
  1. rejects an empty, duplicated or malformed manifest, or one with no entry
     for a protected target;
  2. compares `cargo test --locked -p <package> --no-default-features --test <target> -- --list --format terse`
     with the manifest, failing on any missing or unlisted test;
  3. runs the target and requires every listed test to report `ok` (a
     `#[should_panic]` test reports `test <name> - should panic ... ok`), and
     exactly one summary of
     `N passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`, where N is
     the manifest count.
- **Self-test:** `--self-test` runs the checker's own logic against canned
  libtest output and manifests. It must fail on missing, unlisted, ignored,
  failed, filtered-out and zero-test output, on a wrong summary, and on an
  empty, duplicated or malformed manifest, and must pass on a matching
  inventory that includes a should-panic line.

Run locally:

```sh
bash scripts/check-native-reference-tests.sh --self-test
PYO3_NO_PYTHON=1 bash scripts/check-native-reference-tests.sh
```

CI runs both steps in the `native-no-python` job, after the native workspace
tests, with Python discovery disabled and no path filtering.

The checker must stay portable to bash 3.2 (macOS `/bin/bash`) and to both BSD
and GNU userlands: no associative arrays, `mapfile`/`readarray` or `${x,,}`,
and no GNU-only flags such as `grep -P`, suffixless `sed -i` or `sort -V`.

## Changing a protected test

Adding, removing or renaming a test in a protected target requires the same
edit to the manifest, so the change is visible in review. Never mark a
reference test `#[ignore]`; the gate fails if any test is ignored.

## Recorded verification (2026-11-26)

Verified locally on macOS (bash 3.2 for the checker) with Python discovery
disabled (`PYO3_NO_PYTHON=1`) and `RUSTFLAGS=-Dwarnings`:

- `cargo tree --locked --workspace --exclude thresh-py --no-default-features`
  contains no PyO3; the native workspace builds, and its tests pass (1130
  passed, 0 failed; pre-existing ignored tests are outside the protected
  targets).
- The checker self-test passed all 19 cases, and the gate passed **89** required
  tests across 3 targets (30 `mht_reference`, 46 `imm_reference`, 13
  `imm_current_policy`) with zero ignored. Temporarily marking one
  `imm_reference` test `#[ignore]` made the gate fail
  (`44 passed; 0 failed; 1 ignored`, before a 46th test was added); the change
  was reverted.

Maximum observed residuals:

| Comparison | Target | Max absolute | Max relative | Comparisons |
|---|---|---|---|---|
| Two MHT enumeration orders (per-scan and cumulative scores) | `mht_reference` | 3.6e-15 | — | all C1–C5 hypotheses |
| Native vs IMM oracle | `imm_reference` | 6.8e-13 | 2.6e-14 | 211 |
| IMM oracle vs hand-derived exact rationals | `imm_reference` | 1.6e-12 | 1.8e-14 | 52 |
| Native vs hand-derived exact rationals | `imm_reference` | 1.4e-14 | 1.2e-15 | 24 |
| Native vs IMM oracle (current-policy emulation) | `imm_current_policy` | 1.1e-13 | 1.8e-14 | 194 |
| Native and oracle vs 10-decimal characterisation pins | `imm_current_policy` | 4.8e-11 | 4.1e-11 | 65 |

Relative residuals are against `max(|expected|, 1)`. The mean mixing invariant
is checked separately, with its tolerance scaled by the magnitude of the summed
terms, and is not counted here. The required tolerance is
`atol = 1e-10` plus `rtol = 1e-9`; the characterisation pins are rounded to ten
decimals, which accounts for their larger residuals. To reproduce:

```sh
cargo test -p thresh-association --test mht_reference enumeration_orders_agree -- --nocapture
IMM_REFERENCE_RESIDUALS=1 cargo test -p thresh-filter --test imm_reference -- --nocapture
IMM_REFERENCE_RESIDUALS=1 cargo test -p thresh-filter --test imm_current_policy -- --nocapture
```

This is local verification, not a claim that a GitHub PR or remote CI has
completed.

## Run record: `correct-native-imm-mode-policies` (2026-12-20, updated 2026-12-23)

The native lane was run in CI's environment: `RUSTFLAGS=-Dwarnings`,
`PYO3_NO_PYTHON=1` and Python discovery disabled. The PyO3 dependency check
found nothing; `cargo build --locked` and `cargo test --locked --workspace
--exclude thresh-py --no-default-features` passed; the checker's self-test
passed with 19 cases; and the gate passed with 142 required tests across 4
targets and none ignored (30 + 85 + 7 + 20, equal to the manifest's counts).

Maximum residuals over the 642 `imm_reference` comparisons
(`IMM_REFERENCE_RESIDUALS=1`), all within atol 1e-10 + rtol 1e-9:

| Comparison | Count | Max abs | Max rel |
|---|---|---|---|
| native vs oracle | 335 | 4.5e-13 | 9.5e-15 |
| oracle vs hand | 75 | 1.6e-12 | 1.8e-14 |
| native vs hand | 82 | 4.1e-11 | 1.6e-11 |
| native vs native (vertical-translation invariance; altitude-scaled tolerance) | 150 | 4.7e-11 | 5.3e-13 |

### Coverage of the `imm-estimation` verification requirements

Each item of the three coverage requirements maps to protected tests in
`imm_reference`. Every name below is in the manifest.

| Requirement | Item | Tests |
|---|---|---|
| "IMM reference verification coverage" | identity, symmetric and asymmetric transition matrices | `oracle_identity_mixing_matches_exact_rationals`, `oracle_symmetric_mixing_matches_exact_rationals`, `oracle_asymmetric_mixing_matches_exact_rationals`, `native_interaction_cv_cv_identity_matches_mixed_moments`, `native_interaction_cv_cv_symmetric_matches_mixed_moments`, `native_interaction_cv_cv_asymmetric_matches_mixed_moments` |
| "IMM reference verification coverage" | elapsed times of 0.1 s, 1 s and 2.3 s | `oracle_elapsed_time_log_likelihoods_match_closed_form`, `native_cv_cv_identity_run_dt_0p1_matches_oracle`, `native_cv_cv_identity_run_dt_1_matches_oracle`, `native_cv_cv_identity_run_dt_2p3_matches_oracle` |
| "IMM reference verification coverage" | log-space underflow and extreme log-likelihoods | `oracle_log_space_underflow_gives_zero_and_one`, `native_cv_cv_underflow_run_matches_oracle`, `oracle_posterior_is_exact_for_extreme_log_likelihoods`, `native_posterior_keeps_priors_at_extreme_log_likelihoods` |
| "IMM reference verification coverage" | zero-probability destinations (including a larger excluded log-likelihood) and negligible probabilities | `native_cv_ca_zero_destination_floor_zero_gives_exact_posterior`, `oracle_zero_destination_combined_mean_matches_exact_rationals`, `native_far_measurement_zero_destination_gives_exact_posterior`, `native_negligible_destination_mixes_own_estimate`, `native_excluded_mode_keeps_own_estimate`, `native_excluded_mode_re_enters_from_time_aligned_estimate` |
| "IMM reference verification coverage" | combination under supplied mode probabilities | `oracle_worked_combination_matches_given_moments`, `native_combine_with_supplied_probabilities_matches_moment_match`, `native_combine_reproduces_worked_combination` |
| "IMM reference verification coverage" | the mixing invariants | `oracle_mixing_invariants_hold`, `native_mixing_and_posterior_invariants_hold` |
| "IMM reference coverage of the corrected policies" | carried components at interaction and update, with the full-state Kalman equality | `oracle_phase_conditional_regression_matches_hand_case`, `oracle_phase_conditional_regression_drops_gain_for_singular_common_block`, `native_interaction_cv_ca_identity_ca_leaf_keeps_own_estimate`, `native_interaction_cv_ca_asymmetric_ca_leaf_follows_conditional_rule`, `native_worked_cv_ca_cycle_asymmetric_matches_oracle`, `native_worked_cv_ca_cycle_symmetric_matches_oracle`, `native_worked_cv_ca_cycle_identity_equals_independent_filters`, `native_ca_leaf_update_equals_full_state_kalman_update` |
| "IMM reference coverage of the corrected policies" | the default floor and a strict positive floor | `native_default_bank_floor_is_zero`, `native_default_floor_zero_destination_gives_exact_posterior`, `oracle_phase_strict_floor_matches_hand_cases`, `native_strict_floor_matches_oracle`, `native_floor_at_one_over_n_panics`, `native_negative_floor_panics`, `native_nan_floor_panics` |
| "IMM reference coverage of the corrected policies" | coasting, the predicted combined estimate, and a full cycle against prediction then update | `native_coast_propagates_mode_probabilities`, `native_predicted_output_uses_predicted_mode_probabilities`, `native_predict_then_update_equals_step`, `native_update_without_prediction_applies_no_transition` |
| "IMM reference coverage of the corrected policies" | an indefinite innovation covariance, an unusable measurement, and no usable active mode (with a usable excluded mode) | `oracle_phase_fallible_update_rejects_indefinite_innovation_covariance`, `oracle_phase_measurement_usability`, `native_indefinite_innovation_covariance_excludes_mode`, `native_non_finite_measurement_leaves_bank_at_prediction`, `native_non_positive_definite_r_leaves_bank_at_prediction`, `native_no_usable_active_mode_leaves_excluded_mode_at_prediction`, `native_non_finite_mode_probabilities_propagate_through_combine`, `native_log_likelihood_below_float_determinant_range`, `native_update_succeeds_when_the_determinant_leaves_the_float_range` |
| "Native property tests of the library's turn modes" | vertical-translation invariance and each turn mode's own vertical moments | `native_preset_turn_modes_report_own_altitude`, `native_vertical_translation_invariance_cv_ctrv`, `native_vertical_translation_invariance_cv_ca_ctrv_ct`, `native_presets_keep_parameters_and_mode_order` |
| "Native property tests of the library's turn modes" | the clause of "Carried components of speed-and-heading modes" | `native_ctrv_uncorrelated_turn_rate_kept_by_interaction_and_update` |
| "Native property tests of the library's turn modes" | the fixed initial values at construction, never re-created later | `native_construction_is_the_only_reset` |

## Run record: `rebuild-native-mht-hypothesis-history` (2026-12-24)

The native lane was run locally on macOS in CI's environment:
`RUSTFLAGS=-Dwarnings`, `PYO3_NO_PYTHON=1` and Python discovery disabled. It is
the first record in which the tracker runs `thresh_association::mht::MhtTree`
under `AssociationStrategy::Mht` and the old hypothesis tree no longer exists.

- The PyO3 dependency check found nothing, and `cargo build --locked
  --workspace --exclude thresh-py --no-default-features` passed.
- `cargo test --locked --workspace --exclude thresh-py --no-default-features`
  passed: 1355 passed, 0 failed, 1 ignored. The ignored test is a `thresh-viz`
  doctest, outside the protected targets.
- The checker's self-test passed with 19 cases, and the gate passed with 186
  required tests across 6 targets and none ignored (44 + 16 + 14 + 85 + 7 + 20,
  equal to the manifest's counts).
- Marking one `mht_tracker` test `#[ignore]` made the gate fail
  (`13 passed; 0 failed; 1 ignored`). The change was reverted.

Largest difference between a native cumulative score and the reference's, over
the 23 runs of `mht_conformance` that compare every scan (seven fixtures, each
without pruning and at its N-scan depths): 1.1e-14, on the crossing fixture.
The tolerance is `atol = 1e-10` plus `rtol = 1e-9`. To reproduce:

```sh
cargo test -p thresh-association --test mht_conformance -- --nocapture
```

`mht_tracker` compares with no reference, so it has no residual. Its two
`characterisation_*` tests print what they measured (`-- --nocapture`): ten
targets 200 m apart were all confirmed at scan 14, 5 of ten targets 20 m apart
were confirmed after 40 scans, and in the crossing scene MHT kept both IDs in 6
of 10 seeds and Hungarian association in none with 9 false alarms per scan, and
in 7 and 3 with 1 per scan.

This is local verification, not a claim that a GitHub PR or remote CI has
completed.

## Run record: `cluster-native-mht-hypotheses` (2026-12-25)

The native lane was run locally on macOS in CI's environment:
`RUSTFLAGS=-Dwarnings`, `PYO3_NO_PYTHON=1` and Python discovery disabled. It is
the first record in which the tracker runs `thresh_association::mht::MhtForest`,
with one hypothesis list for each independent cluster of targets.

- The PyO3 dependency check found nothing.
- `cargo test --locked --workspace --exclude thresh-py --no-default-features`
  passed: 1407 passed, 0 failed, 1 ignored. The ignored test is a `thresh-viz`
  doctest, outside the protected targets.
- The checker's self-test passed with 19 cases, and the gate passed with 207
  required tests across 6 targets and none ignored (47 + 31 + 17 + 85 + 7 + 20,
  equal to the manifest's counts).

Largest score differences, with a tolerance of `atol = 1e-10` plus
`rtol = 1e-9`:

| Comparison | Runs | Max absolute |
|---|---|---|
| `MhtTree` with the enumeration | 23 | 1.1e-14 |
| `MhtForest` with the enumeration | 32 | 1.1e-14 |
| `MhtForest` with `MhtTree` | 600 generated scenes, 6,341 scans | 3.6e-14 |

The generated scenes contained 573 merges and 249 splits of clusters. No
committed decision was tied, so all had to agree. 229 scenes were stopped early,
once they passed 2,000 hypotheses.

`mht_tracker` printed (`-- --nocapture`), all with seed 42: 50 targets 400 m
apart were all confirmed at scan 7, and 20 targets among 8 false alarms per scan
at scan 4. On the tracker with one list, the same two tests failed: 14 of the 50
targets were confirmed after 40 scans, and the 20 only at scan 24. Of the
`characterisation_*` tests, ten targets 200 m apart were all confirmed at scan 4
(14 with one list), and 4 of ten targets 20 m apart were confirmed after 40
scans (5 with one list). The crossing scene gave the same counts as before.

This is local verification, not a claim that a GitHub PR or remote CI has
completed.
