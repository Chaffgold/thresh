# IMM Estimation Mode Policies Delta

## MODIFIED Requirements

### Requirement: Common-state mixing
Mixing SHALL produce, for each mode with a positive predicted probability c_j (defined below), mixed moments of the common state [x, vx, y, vy, z, vz], in metres and metres per second, computed from each mode's estimate expressed in the common state. A mode whose state contains the common-state components SHALL contribute the marginal of those components. An implementation that also mixes components outside the common state SHALL still produce these common-state moments. "Mode-specific state components" specifies how the library carries a mode's components outside the common state.

Let Π be the transition matrix in effect for the cycle, whose entry π_ij is the probability of switching from mode i to mode j during that cycle; for a cycle of 1 s, Π SHALL be the configured transition matrix. Let μ be the current mode probabilities. Then:
- **Predicted mode probability:** c_j = Σ_i π_ij μ_i for each mode j.
- **Conditional mixing weight:** μ_i|j = π_ij μ_i / c_j for every mode j with c_j > 0, however small c_j is.
- **Mixed mean:** x0_j = Σ_i μ_i|j x_i for every such mode j.
- **Mixed covariance:** P0_j = Σ_i μ_i|j [P_i + (x_i − x0_j)(x_i − x0_j)ᵀ] for every such mode j, including the between-mode spread term.

A mode with c_j = 0 SHALL NOT be mixed. It keeps its own estimate, as specified by "Zero-probability mode exclusion". No threshold other than zero SHALL decide whether a mode is mixed.

#### Scenario: Asymmetric two-mode mixing
- **WHEN** the inputs are:
  - Π = [[0.9, 0.1], [0.2, 0.8]] and μ = [0.6, 0.4];
  - mode 1's common estimate x = [0, 10, 0, 5, 100, 0] with P = diag(4, 1, 4, 1, 4, 1);
  - mode 2's common estimate x = [2, 12, −1, 4, 101, 0] with P = diag(9, 4, 9, 4, 9, 4), plus a covariance of 1 between x and vx.
- **THEN** c = [31/50, 19/50] and, with rows i and columns j, μ_i|j = [[27/31, 3/19], [4/31, 16/19]]
- **AND** x0_1 = [8, 318, −4, 151, 3104, 0]/31 and x0_2 = [32, 222, −16, 79, 1916, 0]/19
- **AND** each spread term equals w₁w₂ΔΔᵀ, with Δ = [2, 2, −1, −1, 1, 0] and w₁w₂ = 108/961 for mode 1 and 48/361 for mode 2
- **AND** P0_1[x,x] = 4896/961, P0_1[x,vx] = 556/961, P0_2[x,x] = 3156/361 and P0_2[x,vx] = 496/361

#### Scenario: Identity and symmetric transition matrices
- **WHEN** the same estimates and μ are mixed with Π = I, or with Π = [[0.95, 0.05], [0.05, 0.95]]
- **THEN** the identity matrix gives c = [3/5, 2/5], with μ_i|j equal to the identity and each mixed estimate equal to that mode's own estimate with zero spread
- **AND** the symmetric matrix gives c = [59/100, 41/100] and μ_i|j = [[57/59, 3/41], [2/59, 38/41]]

#### Scenario: Mixing invariants
- **WHEN** a valid Π and μ mix finite common estimates, and every predicted probability c_j exceeds 1e-12
- **THEN** each column of μ_i|j sums to one within 1e-12
- **AND** Σ_j c_j x0_j equals Σ_i (Σ_j π_ij) μ_i x_i componentwise, within an absolute tolerance of 1e-10 plus 1e-9 times Σ_i (Σ_j π_ij) μ_i |x_i|, so that the bound scales with the summed terms rather than with a result that may cancel; when every row of Π sums to exactly one, the right-hand side is Σ_i μ_i x_i
- **AND** every spread term is positive semidefinite within the verification tolerance

#### Scenario: Negligible predicted probability
- **WHEN** Π = I and μ = [1, 1e-40] mix two modes' common estimates
- **THEN** c = [1, 1e-40] and μ_i|j is the identity
- **AND** each mode's mixed estimate, including mode 2's, equals that mode's own estimate with zero spread

#### Scenario: Zero predicted probability leaves a mode unmixed
- **WHEN** Π = [[1, 0], [1, 0]] and μ = [0.6, 0.4] mix the estimates of "Asymmetric two-mode mixing"
- **THEN** c = [1, 0], and mode 1's mixed mean is x0_1 = [0.8, 10.8, −0.4, 4.6, 100.4, 0], the moment match under the weights [0.6, 0.4]
- **AND** mode 2 is not mixed: its estimate, including any components outside the common state, is unchanged by the interaction

### Requirement: Model-conditioned log-likelihood
For each mode, let x̂ and P be the mean and covariance of its predicted estimate, expressed in a state in which the measurement is linear with observation matrix H; for position measurements, that state is the common state. For a measurement z of dimension m with measurement covariance R:
- **Innovation:** y = z − H x̂.
- **Innovation covariance:** S = H P Hᵀ + R.
- **Log-likelihood:** S is positive definite to float64 working precision when it has a Cholesky factor S = L Lᵀ whose diagonal is positive. For such S, the mode's log-likelihood SHALL be ℓ = −½ (m ln 2π + ln det S + yᵀ S⁻¹ y), with ln det S = 2 Σ_i ln L_ii. It SHALL be evaluated in log space, without forming the linear likelihood or the determinant, so that a positive-definite S whose determinant is below the float64 range still yields a finite log-likelihood.
- **Shared domain:** a mode's measurement update SHALL run only when its log-likelihood is defined by this requirement. With the default extended-Kalman leaf, the update's gain SHALL use the same S.

"Innovation-covariance and numerical failures" specifies the behaviour when S is not positive definite.

#### Scenario: Worked constant-velocity mode
- **WHEN** mode 1's mixed estimate from the asymmetric mixing scenario is predicted over 1 s by a constant-velocity model, using a discrete white-noise acceleration covariance of σ_a² [[dt⁴/4, dt³/2], [dt³/2, dt²]] per axis with σ_a = 1
- **AND** it is updated with z = [11, 6, 100.5], observing x, y and z with R = 4I
- **THEN** the predicted mean is [326, 318, 147, 151, 3104, 0]/31 and the innovation is [15/31, 39/31, 23/62]
- **AND** det S = 80701246125/59105344 and ℓ = −6.461143273565262

#### Scenario: Elapsed-time intervals
- **WHEN** the same mixed estimate is predicted over 0.1 s, 1 s and 2.3 s by a mode model with no projection between state spaces
- **THEN** each mode's log-likelihood agrees with an independently derived value for that interval, within the verification tolerance

#### Scenario: Determinant below the float64 range
- **WHEN** a three-dimensional position measurement has innovation y = 0 and innovation covariance S = 1e-110 I, whose determinant 1e-330 is below the float64 range
- **THEN** ℓ = −½ (3 ln 2π − 330 ln 10) ≈ 377.16972474440354, finite and within the verification tolerance

### Requirement: Analytic mode-probability posterior
With no probability floor applied (floor zero, the library default), the analytic mode-probability update SHALL return the exact Bayes posterior over the active modes, μ⁺_j = c_j exp(ℓ_j) / Σ_k c_k exp(ℓ_k), with the sum over the active modes. It SHALL hold within the verification tolerance for every finite value of the active modes' log-likelihoods, whenever at least one mode is active. A mode is active for an update when its predicted probability c_j is positive and it is usable for that update, as defined by "Innovation-covariance and numerical failures". Every other mode SHALL receive exactly zero.

The update SHALL be evaluated in log space:
- each active log-likelihood SHALL be shifted by the largest active log-likelihood before ln c_j is added;
- the weights SHALL be normalised by log-sum-exp in the shifted coordinates.

As a result, the predicted probabilities are not lost to rounding at any finite log-likelihood magnitude, and the probabilities are finite and sum to one within 1e-12. Exactness is relative to the given log-likelihoods.
- **Zero predicted probability:** a mode with c_j = 0 SHALL receive μ⁺_j = 0 exactly, whatever its log-likelihood, which need not be computed or finite.
- **Underflow:** when linear likelihoods underflow, the update SHALL NOT produce NaN, and SHALL NOT fall back to a uniform distribution or to the predicted probabilities in place of the posterior. A uniform result, or one equal to the predicted probabilities, is correct only when it is the Bayes posterior, for example when every log-likelihood is equal.
- **Learned classifier:** when an opt-in learned mode classifier replaces the analytic posterior, the requirements that define that classifier govern the replacement probabilities. The combination requirement still applies to the replaced probabilities.

#### Scenario: Worked posterior
- **WHEN** c = [0.62, 0.38] and ℓ = [−6.461143273565262, −8.519306179549595], with floor zero
- **THEN** μ⁺ = [0.9274195958363679, 0.07258040416363172]

#### Scenario: Log-space underflow
- **WHEN** c = [0.62, 0.38] and ℓ = [−163428.31075105123, −44784.431767829774], with floor zero, so that both linear likelihoods underflow to zero in float64
- **THEN** μ⁺ = [0, 1], with no NaN and no reversion to c

#### Scenario: Zero-probability destination
- **WHEN** Π = [[1, 0], [1, 0]] and μ = [0.6, 0.4] mix the asymmetric-mixing estimates, with floor zero
- **AND** mode 1 uses the worked constant-velocity model and measurement
- **THEN** c = [1, 0] and μ⁺ = [1, 0] within the verification tolerance
- **AND** the combined mean equals mode 1's posterior mean [1689797/152447, 1612044/152447, 207755578/37959303, 63716985/12653101, 2541809541/25306202, 494019/12653101], approximately [11.0844883796, 10.5744553845, 5.4731136133, 5.0356813717, 100.4421580528, 0.0390433144], within the verification tolerance

#### Scenario: Extreme log-likelihood magnitudes
- **WHEN** c = [0.6, 0.4] and ℓ = [−1e16, −1e16 − 2], with floor zero
- **THEN** μ⁺ = [0.9172430971043682, 0.08275690289563169] within the verification tolerance, the exact posterior for those log-likelihoods
- **AND** when ℓ = [−1e16, −1e16], μ⁺ = [0.6, 0.4]

#### Scenario: Far measurement at a zero-probability destination
- **WHEN** a constant-velocity mode and a constant-acceleration mode, both with unit process-noise intensity, hold common estimates at [10000, 0, 0, 0, 1000, 0] with unit covariance
- **AND** Π = [[1, 0], [1, 0]], μ = [0.6, 0.4] and the floor is zero
- **AND** after one 1 s prediction, a measurement of x, y and z at the origin with R = 4I is applied
- **THEN** μ⁺ = [1, 0], whatever the constant-acceleration mode's log-likelihood

### Requirement: Explicitly unspecified mode policies
This capability SHALL NOT be read as specifying the following behaviours. They remain implementation choices until a requirement of this capability specifies them:
- **Elapsed-time dependence of the transition matrix:** how the transition matrix in effect for a cycle depends on that cycle's elapsed time, other than for a 1 s cycle. The library applies the configured matrix once per prediction, whatever the elapsed time, and that is not contract.
- **Shared components:** whether components outside the common state that two modes share in meaning should be mixed across modes, as a full-state IMM would. Examples are the accelerations of two constant-acceleration modes, and the turn rates of a speed-and-heading mode and a Cartesian turn mode. "Mode-specific state components" carries each mode's own components, so those components are not mixed and carry no between-mode spread.
- **Speed-and-heading modes:** for modes that represent horizontal velocity by speed and heading, the moment approximation that expresses their speed and heading in the common state, and therefore how their components outside the common state are carried beyond what "Mode-specific state components" requires. The library linearises at the prior mean, and that is not contract. Also their estimates when the horizontal speed is not distinguishable from zero, including at construction.
- **Caller-assembled banks:** the common-state representation, including the vertical channel, of a mode in a caller-assembled bank whose state lacks some common-state components and whose state mapping supplies fixed values for them.
- **Caller-supplied mappings:** the reconstruction performed by a caller-supplied state mapping that does not implement the rule of "Mode-specific state components".
- **Subnormal probabilities:** the precision of mixing and of the posterior when a predicted probability is a subnormal float64 number.
- **Maneuvering detection:** the maneuvering-detection performance of the library's preset banks. The archived change `resolve-stonesoup-mht-imm-claims` preregistered a maneuvering criterion, which is recorded with its fixed values unchanged. It is not a requirement of this capability, and this capability does not claim that any preset meets it.

Tests that pin these behaviours SHALL be labelled as current-policy characterisation and kept separate from tests of specified behaviour. They SHALL NOT be cited as evidence for this capability's requirements.

#### Scenario: Changing an unspecified policy
- **WHEN** a listed policy changes, such as the transition matrix's dependence on elapsed time or the low-speed handling of a speed-and-heading mode
- **THEN** no test cited as verification of this capability changes, and every specified requirement of this capability remains satisfied

#### Scenario: Characterisation is not specification
- **WHEN** a test pins a listed policy, for example:
  - the transition matrix applied unchanged at an elapsed time other than 1 s;
  - a preset's measured verdicts on the preregistered maneuvering criterion.
- **THEN** that test's name and documentation identify it as current-policy characterisation, and it is not counted as verification of this capability

#### Scenario: Maneuvering criterion recorded, not required
- **WHEN** the preregistered maneuvering criterion runs on the library preset banks
- **THEN** it uses the preregistered fixed values unchanged
- **AND** its measured verdicts for each configuration and pass condition are pinned by a characterisation target that runs in the native test lane under exact-name protection
- **AND** no requirement of this capability is satisfied or violated by those verdicts, so a change to them is a recorded characterisation change, not a specification change

### Requirement: Independent IMM reference verification
The specified IMM requirements SHALL be verified against both of the following:
- hand-derived exact-rational cases;
- an independently authored reference that shares no code with the production IMM bank, its motion models, state mappings or leaf filters, and uses only a general-purpose linear-algebra library.

Verification SHALL cover:
- identity, symmetric and asymmetric transition matrices;
- elapsed times of 0.1 s, 1 s and 2.3 s;
- log-space underflow, and log-likelihoods of extreme magnitude;
- **zero-probability destinations,** including one in which the excluded mode would have the larger log-likelihood, and negligible positive predicted probabilities;
- **carried components outside the common state,** for a mode whose common-state components are a linear selection of its own state. Both interaction and the measurement update are covered, including equality with the Kalman update of the mode's full state;
- the default floor, and a strict positive floor;
- **prediction and coasting:**
  - mode-probability propagation over predictions without an update;
  - the predicted combined estimate;
  - equality of a full cycle with a prediction followed by an update;
- a mode whose innovation covariance is not positive definite, a measurement that is not usable, and an update with no usable active mode, including one whose excluded mode would be usable;
- combination under supplied mode probabilities;
- the mixing invariants.

The reference reimplements neither the preset motion models nor the library's speed-and-heading mappings and fixed initial values. The following SHALL therefore also be verified by native property tests in the same protected target:
- the vertical channel of the library's preset turn modes: vertical-translation invariance and each turn mode's own vertical moments;
- the speed-and-heading clause of "Mode-specific state components": a turn rate uncorrelated with the mode's other components keeps its mean and variance through interaction and update;
- the fixed initial values at construction, and that no later interaction or update re-creates them.

Numerical comparisons SHALL use an absolute tolerance of 1e-10 plus a relative tolerance of 1e-9, and probability sums SHALL hold within 1e-12. The required tests SHALL run in the native test lane without Python. That lane SHALL fail when a required test is missing, renamed without a manifest update, ignored, or failing, or when its target executes zero tests.

#### Scenario: Independent numerical evidence
- **WHEN** the IMM reference suite runs
- **THEN** the reference itself reproduces the hand-derived values
- **AND** for every configuration whose outputs depend on no listed unspecified policy, the production bank's mixing, carried components, posterior, predicted and combined outputs agree with the hand-derived values and with the reference

#### Scenario: Required tests cannot disappear
- **WHEN** a required IMM reference test is removed, renamed without a manifest update, marked ignored, filtered out, or fails, or its target runs zero tests
- **THEN** the native lane fails rather than reporting the IMM as verified

## ADDED Requirements

### Requirement: Mode-specific state components
For every state mapping the library provides, interaction and the measurement update SHALL carry each mode's components outside the common state from the mode's own estimate, such as acceleration, turn rate and ballistic coefficient. They SHALL NOT re-create those components with fixed values. Fixed initial values SHALL be used only when a mode is constructed from a common-state estimate.

**Linear-selection modes.** The following rule applies to a mode whose state contains every common-state component, so that its common-state components are a linear selection of its state. Let the mode's prior be its own estimate before mixing (at interaction), or its predicted estimate (at the update). Write the prior in augmented coordinates [c_p; e_p], a reordering of its state: its common-state components, then its other components, with covariance blocks A_cc, A_ce, A_ec and A_ee. Let (c0, P0) be the new common-state moments: the mixed moments at interaction, or the common-state measurement posterior at the update. When A_cc is positive definite, the mode's new estimate SHALL be, in augmented coordinates:
- common components: mean c0 and covariance P0, exactly;
- other components: mean e_p + K (c0 − c_p), with K = A_ec A_cc⁻¹;
- cross-covariance of the other components with the common components: K P0;
- covariance of the other components: A_ee + K (P0 − A_cc) Kᵀ.

When A_cc is not positive definite, K SHALL be zero. Consequently, for such a mode:
- a round trip with unchanged common moments SHALL return the prior within the verification tolerance, so an identity transition matrix leaves the mode's estimate unchanged by interaction, within the verification tolerance;
- with the default extended-Kalman leaf, the measurement update SHALL equal the Kalman update of the mode's full state with observation matrix H·S_j, where S_j selects the mode's common-state components, within the verification tolerance.

**Speed-and-heading modes.** For a mode that represents horizontal velocity by speed and heading, expressing the mode in the common state needs a moment approximation of its speed and heading. That approximation is listed under "Explicitly unspecified mode policies". Whatever the approximation, a component outside the common state that is uncorrelated with every other component of the mode's state SHALL keep its mean and variance through interaction and through the measurement update.

**Shared components.** Two modes of a bank may have components of the same meaning outside the common state. The library applies the same rule to each, so those components are not mixed across modes. That treatment is listed under "Explicitly unspecified mode policies".

#### Scenario: Identity transition matrix keeps each mode's own estimate
- **WHEN** Π = I and μ = [0.6, 0.4] mix two estimates:
  - the worked constant-velocity estimate;
  - a constant-acceleration estimate whose common components are those of mode 2 in "Asymmetric two-mode mixing", with acceleration [1.5, 0.5, 0] and a covariance of 0.5 between vx and its acceleration.
- **THEN** each mode's estimate after interaction equals its estimate before, including the acceleration and its cross-covariances, within the verification tolerance

#### Scenario: Identity transition matrix runs independent filters
- **WHEN** those two estimates run one full cycle with Π = I and μ = [0.6, 0.4]
- **AND** both modes have unit process-noise intensity, dt = 1 s, and the measurement is z = [11, 6, 100.5] of x, y and z with R = 4I
- **THEN** μ⁺ = [0.866616032108139, 0.13338396789186124] within the verification tolerance: the posterior of two independent single-model filters
- **AND** the constant-acceleration mode's estimate equals the Kalman posterior of its full state, predicted from its own estimate

#### Scenario: Mixing into a mode with components outside the common state
- **WHEN** the asymmetric transition matrix of "Asymmetric two-mode mixing" and μ = [0.6, 0.4] mix those two estimates
- **THEN** the constant-acceleration mode's common block equals x0_2 and P0_2 of that scenario
- **AND** its acceleration mean, acceleration covariance and cross-covariances follow the rule above from its own prior, and agree with the independent reference

#### Scenario: Turn rate uncorrelated with the common components is kept
- **WHEN** a speed-and-heading mode moving at 100 m/s has a turn-rate estimate uncorrelated with every other component of its state
- **AND** it is mixed under a transition matrix other than the identity and then updated with a position measurement, with no prediction between
- **THEN** its turn-rate mean and variance are unchanged by the interaction and by the update, rather than reset

#### Scenario: Construction is the only reset
- **WHEN** a bank is constructed from a common-state estimate
- **THEN** each mode's components outside the common state take the mapping's fixed initial values:
  - zero acceleration with variance 100 (m/s²)²;
  - zero turn rate with variance 1 (rad/s)²;
  - the configured ballistic coefficient and its variance.
- **AND** no later interaction or update re-creates them

### Requirement: Vertical channel of preset turn modes
The library's preset banks that include turn modes are the two-mode constant-velocity/speed-and-heading bank and the four-mode bank. In these banks, each turn mode SHALL carry its own altitude z and vertical rate vz through interaction, prediction and update, together with their variances and their cross-covariances with the other components. This applies whether the mode represents horizontal velocity by speed and heading or by Cartesian components with a turn rate.

Each turn mode's vertical channel SHALL:
- be propagated by the constant-velocity per-axis dynamics, decoupled from its horizontal state;
- use the discrete white-noise acceleration covariance σ_z² [[dt⁴/4, dt³/2], [dt³/2, dt²]], with σ_z equal to the bank's constant-velocity process-noise intensity σ_a.

Each turn mode's common-state estimate SHALL report its own vertical moments. No preset turn mode SHALL report a fixed altitude or a fixed vertical variance.

The presets SHALL keep their parameter lists, transition matrices and initial mode probabilities. The four-mode preset SHALL keep the mode order: constant velocity, constant acceleration, speed-and-heading turn, Cartesian turn.

#### Scenario: Turn modes report their own altitude
- **WHEN** each preset bank with turn modes is constructed from a common estimate at z = 10000 m, vz = 0, with vertical variances 100 m² and 25 (m/s)²
- **THEN** every mode's common-state estimate reports z = 10000 m, vz = 0 and those vertical variances

#### Scenario: Vertical-translation invariance
- **WHEN** a preset bank with turn modes runs the same horizontal trajectory and measurement sequence twice:
  - once at altitude 0;
  - once at altitude h = 10000 m, with the initial estimate, the truth and the measurements shifted by h in z.
- **THEN** the mode probabilities and the horizontal combined estimates of the two runs agree within the verification tolerance
- **AND** the combined z minus h agrees within an absolute tolerance of 1e-10 plus 1e-9 times h

### Requirement: Zero-probability mode exclusion
A mode whose predicted probability c_j is exactly zero in a cycle SHALL be excluded for that cycle:
- interaction SHALL leave its estimate unmixed, including its components outside the common state;
- it SHALL still be predicted, so that its estimate stays time-aligned for a later cycle in which the transition matrix gives it positive probability;
- in an update in which at least one mode with c_j > 0 is usable, it SHALL also be updated when it is usable. Otherwise it keeps its predicted estimate, as "Innovation-covariance and numerical failures" specifies;
- its posterior probability SHALL be exactly zero, whatever its log-likelihood;
- it SHALL NOT affect a combined estimate, whatever its estimate holds.

Every mode with c_j > 0 SHALL be mixed and weighted by the exact formulas of this capability, however small c_j is.

#### Scenario: Excluded mode keeps its own estimate
- **WHEN** Π = [[1, 0], [1, 0]] and μ = [0.6, 0.4] are applied to a constant-velocity mode and a constant-acceleration mode
- **THEN** the constant-acceleration mode's estimate after interaction equals its estimate before
- **AND** after the cycle, its posterior probability is exactly zero, and the combined estimate equals the constant-velocity mode's posterior estimate

#### Scenario: Default bank at a zero-probability destination
- **WHEN** the configuration of "Zero-probability destination" runs with the library default floor
- **THEN** μ⁺ = [1, 0], and the combined mean equals mode 1's posterior mean given there
- **AND** the combined vz variance equals mode 1's posterior vz variance, approximately 2.6226006573

#### Scenario: Re-entry after exclusion
- **WHEN** a mode excluded in one cycle receives a positive predicted probability in the next
- **THEN** in that cycle it is mixed from its own time-aligned estimate and weighted by the exact formulas

### Requirement: Mode-probability floor
The library default mode-probability floor SHALL be zero, so that the default bank's mode update is the exact posterior of "Analytic mode-probability posterior".

**Allowed range.** A configured floor f SHALL satisfy 0 ≤ f < 1/N for a bank of N modes. An update with a floor outside that range, or with a non-finite floor, SHALL panic before it modifies the bank.

**Strict floor.** A positive floor SHALL be strict. After the exact posterior μ* over the active modes is computed:
- every active mode SHALL end with probability at least f;
- the active modes that would otherwise fall below f SHALL be set to exactly f. This SHALL be the smallest such set, chosen by raising the lowest modes first;
- the remaining active modes SHALL keep the ratios of their exact posteriors, and be scaled so that the probabilities sum to one;
- a mode that is not active SHALL stay at zero;
- an active mode whose exact posterior underflows to zero SHALL be raised to f.

#### Scenario: Default floor
- **WHEN** a bank is constructed from any library preset
- **THEN** its mode-probability floor is zero

#### Scenario: Strict floor raises the lowest modes
- **WHEN** four active modes have the exact posterior [0.7, 0.21, 0.05, 0.04] and the floor is 0.2
- **THEN** the floored probabilities are [0.4, 0.2, 0.2, 0.2]

#### Scenario: Underflowed active mode is raised to the floor
- **WHEN** two active modes have c = [0.5, 0.5], their log-likelihoods differ by more than 1000 nats, and the floor is 0.01
- **THEN** μ⁺ = [0.99, 0.01]

#### Scenario: Inactive mode stays at zero
- **WHEN** the floor is 0.01 and a mode has zero predicted probability
- **THEN** that mode's posterior probability is exactly zero

#### Scenario: Floor outside its range is refused
- **WHEN** a two-mode bank's floor is 0.5, negative or NaN, and a measurement update is attempted
- **THEN** the update panics with a message that names the floor

### Requirement: Prediction, coasting and the predicted combined estimate
A prediction is the interaction followed by every mode's model-conditioned prediction. A prediction SHALL leave the predicted probabilities c = Πᵀμ in effect as the bank's mode probabilities, whether or not a measurement update follows. A measurement update SHALL use the mode probabilities in effect as its predicted probabilities, and SHALL NOT apply the transition matrix again. Consequently:
- k predictions without an update leave Π_kᵀ ⋯ Π_1ᵀ μ in effect, where Π_i is the transition matrix in effect for prediction i; when that matrix is the same for every prediction, this is (Πᵀ)ᵏ μ;
- an update with no preceding prediction uses the last posterior as its predicted probabilities.

The predicted combined estimate that a prediction returns SHALL be the moment match of the modes' predicted common-state estimates under c:
- x⁻ = Σ_j c_j x̂_j⁻;
- P⁻ = Σ_j c_j [P_j⁻ + (x̂_j⁻ − x⁻)(x̂_j⁻ − x⁻)ᵀ].

A full cycle SHALL produce the same results as a prediction followed by a measurement update.

#### Scenario: Predicted output uses predicted mode probabilities
- **WHEN** two modes that both predict the common mean with constant-velocity dynamics hold the estimates of "Asymmetric two-mode mixing"
- **AND** they are predicted over 1 s with that scenario's Π and μ = [0.6, 0.4]
- **THEN** the mode probabilities in effect are c = [31/50, 19/50]
- **AND** the predicted combined mean is [58/5, 54/5, 21/5, 23/5, 502/5, 0], and the predicted combined covariance agrees with the independent reference, within the verification tolerance

#### Scenario: Coast propagates mode probabilities
- **WHEN** that bank is predicted twice, each time over 1 s, with no update in between, and is then updated
- **THEN** after the second prediction the mode probabilities in effect are (Πᵀ)² μ = [0.634, 0.366]
- **AND** the update uses them as its predicted probabilities, and its posterior agrees with the independent reference

#### Scenario: Update without a preceding prediction
- **WHEN** two measurement updates run with no prediction between them
- **THEN** the second update uses the first update's posterior as its predicted probabilities, without applying the transition matrix

#### Scenario: Full cycle equals prediction then update
- **WHEN** the same bank, inputs and measurement are run once as a full cycle and once as a prediction followed by an update
- **THEN** the two runs give identical mode probabilities, every mode's estimate, and the combined estimate

### Requirement: Innovation-covariance and numerical failures
A measurement is usable when its components and its covariance R are finite and R is positive definite to float64 working precision, meaning that R has a Cholesky factor whose diagonal is positive, as for S in "Model-conditioned log-likelihood". A mode is usable for a measurement update when the measurement is usable, the mode's innovation covariance S is positive definite to float64 working precision, and its log-likelihood is finite. In each update:
- every active, usable mode SHALL be updated, and its log-likelihood SHALL be used in the posterior;
- a mode that is not usable SHALL NOT be updated. It keeps its predicted estimate. When at least one mode with a positive predicted probability is usable, its posterior probability for that update is exactly zero;
- if no mode with a positive predicted probability is usable, the update SHALL NOT panic. This happens, for example, whenever the measurement is not usable. The update SHALL then:
  - leave every mode at its predicted estimate, including a mode excluded under "Zero-probability mode exclusion" that would be usable;
  - leave the predicted probabilities c in effect;
  - return the combined estimate under c.

Combination under mode probabilities that include a non-finite value SHALL NOT return a finite estimate: the combined state and covariance SHALL contain non-finite values.

#### Scenario: Mode with an indefinite innovation covariance
- **WHEN** one mode's predicted covariance makes its S indefinite while another mode with a positive predicted probability is usable
- **THEN** the update does not panic
- **AND** the first mode keeps its predicted estimate and receives posterior probability exactly zero
- **AND** the usable modes' posterior is the exact posterior over them

#### Scenario: Non-finite measurement
- **WHEN** the measurement has a NaN component
- **THEN** the update returns without panicking, and every mode keeps its predicted estimate
- **AND** the mode probabilities in effect equal c, and the returned combined estimate equals the predicted combined estimate

#### Scenario: Measurement covariance not positive definite
- **WHEN** the measurement covariance is −I, whatever the modes' predicted covariances
- **THEN** the measurement is not usable, so no mode is usable
- **AND** the update returns without panicking, and every mode keeps its predicted estimate
- **AND** the mode probabilities in effect equal c

#### Scenario: No usable active mode with a usable excluded mode
- **WHEN** c = [1, 0], the measurement is usable, the active mode's predicted covariance makes its S indefinite, and the excluded mode would be usable
- **THEN** the update returns without panicking, and both modes keep their predicted estimates
- **AND** the mode probabilities in effect equal c = [1, 0], and the returned combined estimate equals the active mode's predicted common-state estimate

#### Scenario: Non-finite supplied probabilities
- **WHEN** the mode probabilities in effect are replaced by a distribution containing NaN, and the bank combines its estimates
- **THEN** the combined state and covariance contain non-finite values, rather than a finite estimate
