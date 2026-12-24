//! CURRENT-POLICY CHARACTERISATION — the preregistered IMM maneuvering
//! criterion, measured and pinned; not a requirement.
//!
//! Implements the "Preregistered IMM maneuvering criterion" of the archived
//! `resolve-stonesoup-mht-imm-claims` design with every preregistered value
//! unchanged. `imm-estimation` lists the maneuvering-detection performance of
//! the preset banks as unspecified ("Unspecified maneuvering-detection
//! performance"): this target records the measured P1–P4 verdicts of each
//! configuration (the `current_policy_maneuvering_*` pins), and no
//! requirement is satisfied or violated by them. A change to a pin is a
//! recorded characterisation change. The requirement itself is deferred to
//! the preset and process-noise study (P2-B, maintainer decision D-A of
//! `correct-native-imm-mode-policies`).
//!
//! ```sh
//! cargo test -p thresh-filter --test imm_maneuvering_criterion -- --nocapture
//! # per-seed rows:            IMM_CRITERION_VERBOSE=1
//! # per-scan noise-free trace: IMM_CRITERION_TRACE=B1/10000/0.05
//! ```
//!
//! # Fixed values the preregistration left open
//!
//! First-run choices, made before any result was seen and approved by the
//! maintainer on 2026-12-05 (design Decision 13 of
//! `correct-native-imm-mode-policies`):
//!
//! - **Generator:** `rand_chacha::ChaCha12Rng` (pinned `=0.9.0`), seeded by
//!   `SeedableRng::seed_from_u64(seed)`. A one-off check confirmed that it
//!   reproduces rand 0.9's `StdRng::seed_from_u64` deviates bit for bit for
//!   seeds 0–9 (all 120 draws), the stream the prototype measured; the
//!   `harness_noise_stream_is_pinned` self-test pins the first deviates of
//!   seed 0 so that version drift fails loudly.
//! - **Normal deviates:** `rand_distr::Normal(0, 10)` (pinned `=0.5.1`).
//! - **Streams and draw order:** one generator per (configuration, seed),
//!   freshly seeded, drawing 120 deviates in scan order and x, y, z order per
//!   scan, so every configuration sees the same noise realisation for a seed.
//! - **Geometry:** a counter-clockwise turn (positive ω) from the origin.
//! - **Scoring:** μ is the posterior after scan k's update; CV-largest is
//!   strict, so ties fail; NIS uses the predicted combined estimate; RMSE uses
//!   the posterior combined estimate; the RMSE bound is the literal 17.32;
//!   noise-free NIS and RMSE are informational.
//!
//! **Disclosed sensitivity** (verifier diagnostics on the prototype): with
//! `ChaCha8Rng` and the same seeds, 6/12 configurations passed instead of
//! 3/12; a clockwise turn changed no verdict; B2 at ω = 0.15 sits on a
//! one-seed margin of seeded P1.
//!
//! # Configuration
//!
//! - **Banks:** B1 = `ImmConfig::cv_ctrv(1, 5, 0.5)` (turn mode CTRV, index 1)
//!   and B2 = `ImmConfig::cv_ca_ctrv_ct(5, 1, 2, 0.1)` (turn modes CTRV and
//!   CT, indices 2 and 3), each with its preset transition matrix and initial
//!   μ. Turn-mode probability is the sum over the turn modes. CV is index 0.
//! - **Truth:** constant altitude h ∈ {0, 1000, 10000} m, 100 m/s along +x,
//!   straight and level for t ∈ (0, 20] s, then an exact constant-rate
//!   horizontal (counter-clockwise) turn at ω ∈ {0.05, 0.15} rad/s until
//!   t = 40 s. Speed stays 100 m/s and vz = 0 throughout.
//! - **Measurements:** 3-D Cartesian position [x, y, z] at t = 1, …, 40 s
//!   (dt = 1 s; "scan k" is the measurement at t = k s), R = 10² I m². One
//!   noise-free run and ten seeded runs (seeds 0–9), with the noise stream
//!   above.
//! - **Initialisation:** at t = 0, the true state [0, 100, 0, 0, h, 0] with
//!   P0 = diag(100, 25, 100, 25, 100, 25) on [x, vx, y, vy, z, vz], passed to
//!   `ImmFilter::new` — the only public initialisation path. Each mode's
//!   native state is therefore whatever its mapping's `from_common` makes of
//!   that common estimate (identity for CV; CA appends acceleration 0 with
//!   variance 100; CTRV takes θ = atan2(vy, vx) = 0, v = 100 and ω = 0 with
//!   variance 1; CT copies [x, vx, y, vy] and appends ω = 0 with variance 1;
//!   the turn modes carry z and vz). The floor is the library default that
//!   `ImmFilter::new` installs (0); this harness never sets it.
//! - **Cycle:** exactly the tracker's (`MultiObjectTracker::predict_imm` then
//!   `apply_measurement_update`): `ImmFilter::predict(1.0)` returns the
//!   predicted combined estimate the tracker gates with, then
//!   `ImmFilter::update_with_measurement` returns the posterior combined
//!   estimate and mode probabilities.
//!
//! # Pass conditions (every configuration must pass all four)
//!
//! | ID | Per-run condition | Aggregation |
//! |---|---|---|
//! | P1 | every scan 6–20: turn-mode μ < 0.5 and CV's μ strictly exceeds every other single mode's | noise-free run and ≥ 9 of 10 seeded runs |
//! | P2 | turn-mode μ > 0.5 at some scan 21–25 | noise-free run and ≥ 9 of 10 seeded runs |
//! | P3 | ≥ 90% of scans 6–40 (so ≥ 32 of 35) have NIS ≤ 7.8147 | each seeded run |
//! | P4 | 3-D position RMSE over scans 6–40 ≤ 17.32 m; noise-free run also needs \|combined z − true z\| ≤ 1 m at every scan 6–40 | each seeded run (RMSE) plus the noise-free run (altitude) |
//!
//! NIS is the gating quantity: y = z − H x̂⁻ and S = H P⁻ Hᵀ + R from the
//! predicted combined estimate (x̂⁻, P⁻) returned by `ImmFilter::predict`,
//! exactly what `build_track_cost_matrix` in `thresh-tracker` computes for an
//! IMM track. RMSE and the altitude error use the posterior combined
//! estimate. Noise-free NIS and RMSE are printed for information only.

use std::ops::RangeInclusive;

use nalgebra::{DMatrix, DVector};
use rand_chacha::ChaCha12Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_distr::{Distribution, Normal};
use thresh_filter::imm::{ImmConfig, ImmFilter};

// ---------------------------------------------------------------------------
// Preregistered values (fixed; see module docs)
// ---------------------------------------------------------------------------

/// Truth speed (m/s).
const SPEED: f64 = 100.0;
/// Turn onset (s).
const ONSET_T: f64 = 20.0;
/// Last scan (measurement at t = 40 s).
const LAST_SCAN: usize = 40;
/// Scan interval (s).
const DT: f64 = 1.0;
/// Measurement standard deviation per axis (m); R = 10² I.
const MEAS_SIGMA: f64 = 10.0;
/// Truth altitudes (m).
const ALTITUDES: [f64; 3] = [0.0, 1000.0, 10000.0];
/// Truth turn rates (rad/s).
const TURN_RATES: [f64; 2] = [0.05, 0.15];
/// Seeds of the ten seeded runs.
const SEEDS: [u64; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
/// P0 diagonal on [x, vx, y, vy, z, vz].
const P0_DIAG: [f64; 6] = [100.0, 25.0, 100.0, 25.0, 100.0, 25.0];
/// P1 window: no false turn.
const P1_SCANS: RangeInclusive<usize> = 6..=20;
/// P2 window: detection within 5 update cycles of onset.
const P2_SCANS: RangeInclusive<usize> = 21..=25;
/// P3 and P4 window.
const P34_SCANS: RangeInclusive<usize> = 6..=40;
/// Turn-mode probability threshold for P1 (strictly below) and P2 (strictly above).
const TURN_THRESHOLD: f64 = 0.5;
/// χ²₀.₉₅(3).
const NIS_BOUND: f64 = 7.8147;
/// Minimum fraction of P3 scans with NIS ≤ the bound.
const NIS_FRACTION_MIN: f64 = 0.9;
/// P4 RMSE bound (m), 10√3 rounded as preregistered.
const RMSE_BOUND: f64 = 17.32;
/// P4 noise-free altitude bound (m).
const ALTITUDE_BOUND: f64 = 1.0;
/// "At least 9 of 10 seeded runs" for P1 and P2.
const SEEDED_PASS_MIN: usize = 9;
/// CV mode index in both banks.
const CV_MODE: usize = 0;

// ---------------------------------------------------------------------------
// Configurations
// ---------------------------------------------------------------------------

/// The two preregistered banks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bank {
    /// `cv_ctrv(1, 5, 0.5)`.
    B1,
    /// `cv_ca_ctrv_ct(5, 1, 2, 0.1)`.
    B2,
}

impl Bank {
    fn config(self) -> ImmConfig {
        match self {
            Bank::B1 => ImmConfig::cv_ctrv(1.0, 5.0, 0.5),
            Bank::B2 => ImmConfig::cv_ca_ctrv_ct(5.0, 1.0, 2.0, 0.1),
        }
    }

    fn turn_modes(self) -> &'static [usize] {
        match self {
            Bank::B1 => &[1],
            Bank::B2 => &[2, 3],
        }
    }

    fn label(self) -> &'static str {
        match self {
            Bank::B1 => "B1",
            Bank::B2 => "B2",
        }
    }
}

/// One of the 12 configurations.
#[derive(Clone, Copy, Debug)]
struct Scenario {
    bank: Bank,
    altitude: f64,
    omega: f64,
}

impl Scenario {
    fn label(&self) -> String {
        format!("{}/{}/{}", self.bank.label(), self.altitude, self.omega)
    }
}

/// All 12 configurations, bank-major then altitude then turn rate.
fn all_scenarios() -> Vec<Scenario> {
    let mut out = Vec::with_capacity(12);
    for bank in [Bank::B1, Bank::B2] {
        for altitude in ALTITUDES {
            for omega in TURN_RATES {
                out.push(Scenario {
                    bank,
                    altitude,
                    omega,
                });
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Truth and measurements
// ---------------------------------------------------------------------------

/// Exact truth [x, vx, y, vy, z, vz] at time `t`.
fn truth_state(t: f64, altitude: f64, omega: f64) -> [f64; 6] {
    if t <= ONSET_T {
        return [SPEED * t, SPEED, 0.0, 0.0, altitude, 0.0];
    }
    let heading = omega * (t - ONSET_T);
    let radius = SPEED / omega;
    [
        SPEED * ONSET_T + radius * heading.sin(),
        SPEED * heading.cos(),
        radius * (1.0 - heading.cos()),
        SPEED * heading.sin(),
        altitude,
        0.0,
    ]
}

/// One scan's truth and measurement.
struct Scan {
    truth: [f64; 6],
    z: DVector<f64>,
}

/// Scans 1..=40: noise-free when `seed` is `None`.
fn generate_scans(scenario: &Scenario, seed: Option<u64>) -> Vec<Scan> {
    let normal = Normal::new(0.0, MEAS_SIGMA).expect("valid normal");
    let mut rng = seed.map(ChaCha12Rng::seed_from_u64);
    (1..=LAST_SCAN)
        .map(|k| {
            let truth = truth_state(k as f64 * DT, scenario.altitude, scenario.omega);
            let mut z = DVector::from_column_slice(&[truth[0], truth[2], truth[4]]);
            if let Some(rng) = rng.as_mut() {
                z.iter_mut().for_each(|v| *v += normal.sample(rng));
            }
            Scan { truth, z }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Filter run
// ---------------------------------------------------------------------------

/// Position observation of the common state.
fn observation_matrix() -> DMatrix<f64> {
    let mut h = DMatrix::zeros(3, 6);
    h[(0, 0)] = 1.0;
    h[(1, 2)] = 1.0;
    h[(2, 4)] = 1.0;
    h
}

/// Per-scan record of one filter run.
#[derive(Clone, Debug)]
struct ScanRecord {
    /// Scan number (1..=40).
    scan: usize,
    /// Posterior mode probabilities.
    mu: Vec<f64>,
    /// Gating NIS from the predicted combined estimate.
    nis: f64,
    /// Squared 3-D position error of the posterior combined estimate.
    pos_err_sq: f64,
    /// Posterior combined z minus true z.
    z_err: f64,
}

/// NIS yᵀ S⁻¹ y; NaN when S cannot be inverted.
fn nis(y: &DVector<f64>, s: &DMatrix<f64>) -> f64 {
    match s.clone().cholesky() {
        Some(chol) => y.dot(&chol.solve(y)),
        None => s
            .clone()
            .try_inverse()
            .map_or(f64::NAN, |s_inv| (y.transpose() * s_inv * y)[(0, 0)]),
    }
}

/// Build the bank and initialise it at the true t = 0 state with P0.
fn initial_filter(scenario: &Scenario) -> ImmFilter {
    let x0 = DVector::from_column_slice(&truth_state(0.0, scenario.altitude, scenario.omega));
    let p0 = DMatrix::from_diagonal(&DVector::from_column_slice(&P0_DIAG));
    ImmFilter::new(scenario.bank.config(), &x0, &p0)
}

/// One tracker-equivalent cycle: predict, gating NIS, update.
fn run_cycle(imm: &mut ImmFilter, scan_no: usize, scan: &Scan) -> ScanRecord {
    let h = observation_matrix();
    let r = DMatrix::identity(3, 3) * (MEAS_SIGMA * MEAS_SIGMA);
    let (x_pred, p_pred) = imm.predict(DT);
    let y = &scan.z - &h * &x_pred;
    let s = &h * &p_pred * h.transpose() + &r;
    let gating_nis = nis(&y, &s);
    let result = imm.update_with_measurement(&scan.z, &h, &r);
    let x = &result.state;
    let dx = x[0] - scan.truth[0];
    let dy = x[2] - scan.truth[2];
    let dz = x[4] - scan.truth[4];
    ScanRecord {
        scan: scan_no,
        mu: result.mode_probabilities.iter().copied().collect(),
        nis: gating_nis,
        pos_err_sq: dx * dx + dy * dy + dz * dz,
        z_err: dz,
    }
}

/// Run the filter over all scans of one run.
fn run_filter(scenario: &Scenario, scans: &[Scan]) -> Vec<ScanRecord> {
    let mut imm = initial_filter(scenario);
    scans
        .iter()
        .enumerate()
        .map(|(i, scan)| run_cycle(&mut imm, i + 1, scan))
        .collect()
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

/// P1–P4 metrics of one run.
#[derive(Clone, Debug)]
struct RunMetrics {
    /// Max turn-mode μ over scans 6–20.
    max_turn_p1: f64,
    /// Number of scans 6–20 at which CV has the strictly largest μ.
    cv_largest_scans: usize,
    p1: bool,
    /// First scan 21–25 with turn-mode μ > 0.5.
    first_detect: Option<usize>,
    /// Max turn-mode μ over scans 21–25.
    max_turn_p2: f64,
    p2: bool,
    /// Fraction of scans 6–40 with NIS ≤ 7.8147.
    nis_fraction: f64,
    /// Mean NIS over scans 6–40.
    mean_nis: f64,
    p3: bool,
    /// 3-D position RMSE over scans 6–40.
    rmse: f64,
    p4_rmse: bool,
    /// Max |combined z − true z| over scans 6–40.
    max_abs_z_err: f64,
    p4_alt: bool,
    /// Every posterior mode probability of the run is finite.
    finite_mu: bool,
}

fn turn_probability(mu: &[f64], bank: Bank) -> f64 {
    bank.turn_modes().iter().map(|&j| mu[j]).sum()
}

fn cv_is_strictly_largest(mu: &[f64]) -> bool {
    mu.iter()
        .enumerate()
        .all(|(j, &p)| j == CV_MODE || mu[CV_MODE] > p)
}

fn in_window<'a>(
    records: &'a [ScanRecord],
    window: &'a RangeInclusive<usize>,
) -> impl Iterator<Item = &'a ScanRecord> {
    records.iter().filter(move |r| window.contains(&r.scan))
}

/// P1 phase: (max turn μ, CV-largest count, pass).
fn p1_metrics(records: &[ScanRecord], bank: Bank) -> (f64, usize, bool) {
    let window: Vec<&ScanRecord> = in_window(records, &P1_SCANS).collect();
    let max_turn = window
        .iter()
        .map(|r| turn_probability(&r.mu, bank))
        .fold(f64::NEG_INFINITY, f64::max);
    let cv_largest = window
        .iter()
        .filter(|r| cv_is_strictly_largest(&r.mu))
        .count();
    let pass = max_turn < TURN_THRESHOLD && cv_largest == window.len();
    (max_turn, cv_largest, pass)
}

/// P2 phase: (first detection scan, max turn μ in window).
fn p2_metrics(records: &[ScanRecord], bank: Bank) -> (Option<usize>, f64) {
    let first = in_window(records, &P2_SCANS)
        .find(|r| turn_probability(&r.mu, bank) > TURN_THRESHOLD)
        .map(|r| r.scan);
    let max_turn = in_window(records, &P2_SCANS)
        .map(|r| turn_probability(&r.mu, bank))
        .fold(f64::NEG_INFINITY, f64::max);
    (first, max_turn)
}

/// P3 phase: (fraction with NIS ≤ bound, mean NIS). A NaN NIS counts as
/// exceeding the bound.
fn p3_metrics(records: &[ScanRecord]) -> (f64, f64) {
    let nis: Vec<f64> = in_window(records, &P34_SCANS).map(|r| r.nis).collect();
    let within = nis.iter().filter(|&&v| v <= NIS_BOUND).count();
    let n = nis.len() as f64;
    (within as f64 / n, nis.iter().sum::<f64>() / n)
}

/// P4 phase: (RMSE, max |z error|). A non-finite z error makes the maximum
/// NaN, which fails the altitude bound; `f64::max` alone would skip a NaN.
fn p4_metrics(records: &[ScanRecord]) -> (f64, f64) {
    let window: Vec<&ScanRecord> = in_window(records, &P34_SCANS).collect();
    let mse = window.iter().map(|r| r.pos_err_sq).sum::<f64>() / window.len() as f64;
    let max_z = if window.iter().all(|r| r.z_err.is_finite()) {
        max_of(window.iter().map(|r| r.z_err.abs()))
    } else {
        f64::NAN
    };
    (mse.sqrt(), max_z)
}

fn evaluate_run(records: &[ScanRecord], bank: Bank) -> RunMetrics {
    let (max_turn_p1, cv_largest_scans, p1) = p1_metrics(records, bank);
    let (first_detect, max_turn_p2) = p2_metrics(records, bank);
    let (nis_fraction, mean_nis) = p3_metrics(records);
    let (rmse, max_abs_z_err) = p4_metrics(records);
    RunMetrics {
        max_turn_p1,
        cv_largest_scans,
        p1,
        first_detect,
        max_turn_p2,
        p2: first_detect.is_some(),
        nis_fraction,
        mean_nis,
        p3: nis_fraction >= NIS_FRACTION_MIN,
        rmse,
        p4_rmse: rmse <= RMSE_BOUND,
        max_abs_z_err,
        p4_alt: max_abs_z_err <= ALTITUDE_BOUND,
        finite_mu: records.iter().all(|r| r.mu.iter().all(|p| p.is_finite())),
    }
}

// ---------------------------------------------------------------------------
// Aggregation
// ---------------------------------------------------------------------------

/// One configuration's noise-free and seeded runs.
struct ConfigResult {
    scenario: Scenario,
    noise_free: RunMetrics,
    seeded: Vec<RunMetrics>,
}

/// Configuration-level verdicts under the aggregation rules.
#[derive(Clone, Copy, Debug)]
struct Verdict {
    p1: bool,
    p2: bool,
    p3: bool,
    p4: bool,
}

impl Verdict {
    fn all(&self) -> bool {
        self.p1 && self.p2 && self.p3 && self.p4
    }
}

impl ConfigResult {
    fn seeded_count(&self, pred: impl Fn(&RunMetrics) -> bool) -> usize {
        self.seeded.iter().filter(|m| pred(m)).count()
    }

    fn verdict(&self) -> Verdict {
        let n = self.seeded.len();
        Verdict {
            p1: self.noise_free.p1 && self.seeded_count(|m| m.p1) >= SEEDED_PASS_MIN,
            p2: self.noise_free.p2 && self.seeded_count(|m| m.p2) >= SEEDED_PASS_MIN,
            p3: self.seeded_count(|m| m.p3) == n,
            p4: self.seeded_count(|m| m.p4_rmse) == n && self.noise_free.p4_alt,
        }
    }
}

fn run_configuration(scenario: Scenario) -> ConfigResult {
    let noise_free_records = run_filter(&scenario, &generate_scans(&scenario, None));
    maybe_trace(&scenario, &noise_free_records);
    let noise_free = evaluate_run(&noise_free_records, scenario.bank);
    let seeded = SEEDS
        .iter()
        .map(|&seed| {
            let records = run_filter(&scenario, &generate_scans(&scenario, Some(seed)));
            evaluate_run(&records, scenario.bank)
        })
        .collect();
    ConfigResult {
        scenario,
        noise_free,
        seeded,
    }
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

fn pf(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}

fn fmt_scan(scan: Option<usize>) -> String {
    scan.map_or_else(|| "none".to_string(), |s| s.to_string())
}

fn max_of(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(f64::NEG_INFINITY, f64::max)
}

fn min_of(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(f64::INFINITY, f64::min)
}

fn summary_header() -> String {
    [
        "| config (bank/h/ω) | P1 nf max turn μ (6–20) | P1 nf CV-largest | P1 seeded | P1 \
         | P2 nf first scan (max μ 21–25) | P2 seeded | P2 \
         | P3 seeded min frac (max mean NIS) | P3 seeded | P3 \
         | P4 seeded max RMSE | P4 seeded | P4 nf max abs dz | P4 | all |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    .join("\n")
}

fn summary_row(c: &ConfigResult) -> String {
    let v = c.verdict();
    let n = c.seeded.len();
    let nf = &c.noise_free;
    let min_frac = min_of(c.seeded.iter().map(|m| m.nis_fraction));
    let max_mean_nis = max_of(c.seeded.iter().map(|m| m.mean_nis));
    let max_rmse = max_of(c.seeded.iter().map(|m| m.rmse));
    format!(
        "| {} | {:.4} | {}/{} | {}/{n} | {} | {} ({:.4}) | {}/{n} | {} | {:.3} ({:.2}) | {}/{n} | {} | {:.2} | {}/{n} | {:.2} | {} | {} |",
        c.scenario.label(),
        nf.max_turn_p1,
        nf.cv_largest_scans,
        P1_SCANS.clone().count(),
        c.seeded_count(|m| m.p1),
        pf(v.p1),
        fmt_scan(nf.first_detect),
        nf.max_turn_p2,
        c.seeded_count(|m| m.p2),
        pf(v.p2),
        min_frac,
        max_mean_nis,
        c.seeded_count(|m| m.p3),
        pf(v.p3),
        max_rmse,
        c.seeded_count(|m| m.p4_rmse),
        nf.max_abs_z_err,
        pf(v.p4),
        pf(v.all()),
    )
}

fn run_row(label: &str, m: &RunMetrics) -> String {
    format!(
        "  {label:>10}: P1 max turn {:.4} CV-largest {:>2} {} | P2 first {} max {:.4} {} | \
         P3 frac {:.3} mean NIS {:.2} {} | P4 RMSE {:.2} {} max abs dz {:.2} {}",
        m.max_turn_p1,
        m.cv_largest_scans,
        pf(m.p1),
        fmt_scan(m.first_detect),
        m.max_turn_p2,
        pf(m.p2),
        m.nis_fraction,
        m.mean_nis,
        pf(m.p3),
        m.rmse,
        pf(m.p4_rmse),
        m.max_abs_z_err,
        pf(m.p4_alt),
    )
}

fn print_detail(c: &ConfigResult) {
    println!("{}", c.scenario.label());
    println!("{}", run_row("noise-free", &c.noise_free));
    for (seed, m) in SEEDS.iter().zip(&c.seeded) {
        println!("{}", run_row(&format!("seed {seed}"), m));
    }
}

fn env_flag(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Per-scan trace of the noise-free run when `IMM_CRITERION_TRACE` names
/// this configuration (e.g. `B1/10000/0.05`).
fn maybe_trace(scenario: &Scenario, records: &[ScanRecord]) {
    if env_flag("IMM_CRITERION_TRACE").as_deref() != Some(scenario.label().as_str()) {
        return;
    }
    println!("trace {} (noise-free)", scenario.label());
    for r in records {
        let mu: Vec<String> = r.mu.iter().map(|p| format!("{p:.4}")).collect();
        println!(
            "  scan {:>2}: mu [{}] turn {:.4} NIS {:.3} pos err {:.3} dz {:.3}",
            r.scan,
            mu.join(", "),
            turn_probability(&r.mu, scenario.bank),
            r.nis,
            r.pos_err_sq.sqrt(),
            r.z_err,
        );
    }
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

/// Prints the preregistered P1–P4 table for all 12 configurations and
/// asserts that the harness ran all of them with finite mode probabilities.
/// The verdicts themselves are pinned by the `current_policy_maneuvering_*`
/// tests below.
#[test]
fn preregistered_imm_maneuvering_criterion_report() {
    let results: Vec<ConfigResult> = all_scenarios().into_iter().map(run_configuration).collect();
    println!("\nPreregistered IMM maneuvering criterion (nf = noise-free run)\n");
    println!("{}", summary_header());
    for c in &results {
        println!("{}", summary_row(c));
    }
    let passing = results.iter().filter(|c| c.verdict().all()).count();
    println!(
        "\nconfigurations passing all of P1–P4: {passing}/{}",
        results.len()
    );
    if env_flag("IMM_CRITERION_VERBOSE").is_some() {
        println!();
        results.iter().for_each(print_detail);
    }
    assert_eq!(results.len(), 12);
    for c in &results {
        let runs = std::iter::once(&c.noise_free).chain(&c.seeded);
        assert!(
            runs.clone().all(|m| m.finite_mu),
            "{}: non-finite mode probability",
            c.scenario.label()
        );
    }
}

// ---------------------------------------------------------------------------
// Harness self-tests (per phase)
// ---------------------------------------------------------------------------

#[test]
fn harness_truth_is_straight_then_an_exact_level_turn() {
    for omega in TURN_RATES {
        assert_eq!(
            truth_state(20.0, 1000.0, omega),
            [2000.0, 100.0, 0.0, 0.0, 1000.0, 0.0]
        );
        let radius = SPEED / omega;
        for k in 21..=LAST_SCAN {
            let s = truth_state(k as f64, 1000.0, omega);
            // Constant speed, level, and on the circle centred at (2000, R).
            assert!((s[1].hypot(s[3]) - SPEED).abs() < 1e-9);
            assert!(((s[0] - 2000.0).hypot(s[2] - radius) - radius).abs() < 1e-9);
            assert_eq!((s[4], s[5]), (1000.0, 0.0));
            // Velocity is the time derivative of position.
            let a = truth_state(k as f64 - 1e-6, 1000.0, omega);
            let b = truth_state(k as f64 + 1e-6, 1000.0, omega);
            assert!(((b[0] - a[0]) / 2e-6 - s[1]).abs() < 1e-4);
            assert!(((b[2] - a[2]) / 2e-6 - s[3]).abs() < 1e-4);
        }
    }
}

#[test]
fn harness_noise_free_scans_measure_true_position_and_seeded_scans_are_deterministic() {
    let scenario = Scenario {
        bank: Bank::B1,
        altitude: 10000.0,
        omega: 0.15,
    };
    let clean = generate_scans(&scenario, None);
    assert_eq!(clean.len(), LAST_SCAN);
    for s in &clean {
        assert_eq!(s.z.as_slice(), &[s.truth[0], s.truth[2], s.truth[4]]);
    }
    let a = generate_scans(&scenario, Some(3));
    let b = generate_scans(&scenario, Some(3));
    let c = generate_scans(&scenario, Some(4));
    assert!(a.iter().zip(&b).all(|(x, y)| x.z == y.z));
    assert!(a.iter().zip(&c).any(|(x, y)| x.z != y.z));
}

#[test]
fn harness_nis_matches_hand_value() {
    let y = DVector::from_column_slice(&[1.0, 2.0, 3.0]);
    let s = DMatrix::from_diagonal(&DVector::from_column_slice(&[1.0, 4.0, 9.0]));
    assert!((nis(&y, &s) - 3.0).abs() < 1e-12);
}

fn synthetic_records(turn_mu: f64, nis_value: f64) -> Vec<ScanRecord> {
    (1..=LAST_SCAN)
        .map(|scan| ScanRecord {
            scan,
            mu: vec![1.0 - turn_mu, turn_mu],
            nis: nis_value,
            pos_err_sq: 299.0,
            z_err: 0.5,
        })
        .collect()
}

#[test]
fn harness_run_metrics_apply_preregistered_bounds() {
    // Turn μ below 0.5 everywhere: P1 passes, P2 fails.
    let m = evaluate_run(&synthetic_records(0.4, 1.0), Bank::B1);
    assert!(m.p1 && !m.p2 && m.p3 && m.p4_rmse && m.p4_alt);
    assert_eq!(m.cv_largest_scans, 15);
    assert!((m.rmse - 299f64.sqrt()).abs() < 1e-12);
    // RMSE sqrt(300) = 17.3205 exceeds the preregistered 17.32; |dz| 1.5 > 1 m.
    let mut rec = synthetic_records(0.4, 1.0);
    rec.iter_mut().for_each(|r| {
        r.pos_err_sq = 300.0;
        r.z_err = -1.5;
    });
    let m = evaluate_run(&rec, Bank::B1);
    assert!(!m.p4_rmse && !m.p4_alt);

    // 32 of 35 scans within the NIS bound passes; 31 fails.
    let mut rec = synthetic_records(0.6, 1.0);
    rec.iter_mut()
        .filter(|r| (6..=8).contains(&r.scan))
        .for_each(|r| r.nis = 8.0);
    let m = evaluate_run(&rec, Bank::B1);
    assert!(m.p3 && !m.p1 && m.p2);
    assert_eq!(m.first_detect, Some(21));
    rec[8].nis = f64::NAN; // scan 9
    assert!(!evaluate_run(&rec, Bank::B1).p3);

    // One NaN altitude error, or a window of them, fails the altitude bound.
    let mut rec = synthetic_records(0.4, 1.0);
    assert!(evaluate_run(&rec, Bank::B1).p4_alt);
    rec[8].z_err = f64::NAN; // scan 9
    assert!(!evaluate_run(&rec, Bank::B1).p4_alt);
    rec.iter_mut().for_each(|r| r.z_err = f64::NAN);
    assert!(!evaluate_run(&rec, Bank::B1).p4_alt);
}

#[test]
fn harness_turn_probability_sums_turn_modes_and_cv_must_be_strictly_largest() {
    let mu = [0.4, 0.2, 0.3, 0.1];
    assert!((turn_probability(&mu, Bank::B2) - 0.4).abs() < 1e-15);
    assert!(cv_is_strictly_largest(&mu));
    assert!(!cv_is_strictly_largest(&[0.4, 0.4, 0.1, 0.1]));
}

#[test]
fn harness_noise_stream_is_pinned() {
    // The first deviates of seed 0 (ChaCha12 0.9.0, Normal(0, 10) 0.5.1):
    // a version change of either crate fails here rather than silently
    // moving the pins.
    let normal = Normal::new(0.0, MEAS_SIGMA).expect("valid normal");
    let mut rng = ChaCha12Rng::seed_from_u64(0);
    let first: Vec<f64> = (0..6).map(|_| normal.sample(&mut rng)).collect();
    assert_eq!(
        first,
        [
            7.128130103834549,
            8.583314468179001,
            -24.362438894664365,
            1.633442588933682,
            -12.750102039848832,
            12.871709906391997,
        ]
    );
    // generate_scans draws them in scan order, x, y, z.
    let scenario = Scenario {
        bank: Bank::B1,
        altitude: 0.0,
        omega: 0.05,
    };
    let scans = generate_scans(&scenario, Some(0));
    assert_eq!(scans[0].z[0], scans[0].truth[0] + first[0]);
    assert_eq!(scans[1].z[2], scans[1].truth[4] + first[5]);
}

#[test]
fn harness_bounds_are_inclusive_at_their_preregistered_values() {
    // NIS exactly at its bound counts as within, |dz| exactly at its bound
    // passes, and a turn μ of exactly 0.5 neither passes P1 nor detects.
    // (The RMSE bound 17.32 has no exact float64 square; it is bracketed by
    // 299 and 300 m² in harness_run_metrics_apply_preregistered_bounds.)
    let mut rec = synthetic_records(0.5, NIS_BOUND);
    rec.iter_mut().for_each(|r| r.z_err = ALTITUDE_BOUND);
    let m = evaluate_run(&rec, Bank::B1);
    assert!(m.p3 && (m.nis_fraction - 1.0).abs() < 1e-15);
    assert!(m.p4_alt);
    assert!(!m.p1 && !m.p2);
}

// ---------------------------------------------------------------------------
// Verdict pins (current-policy characterisation)
// ---------------------------------------------------------------------------
//
// Measured on the final `correct-native-imm-mode-policies` code
// (2026-12-20): 6/12 configurations pass all of P1–P4. Every ω = 0.15 rad/s
// configuration passes; every ω = 0.05 rad/s configuration fails P2 only
// (no turn-mode μ above 0.5 within scans 21–25). The verdicts do not depend
// on altitude. These pins record the measurement; they are not a
// requirement, and a change to one is a recorded characterisation change.

const PASS: bool = true;
const FAIL: bool = false;

/// Run one configuration and assert its measured `[P1, P2, P3, P4]`.
fn assert_pinned_verdicts(bank: Bank, altitude: f64, omega: f64, pinned: [bool; 4]) {
    let c = run_configuration(Scenario {
        bank,
        altitude,
        omega,
    });
    let v = c.verdict();
    assert_eq!(
        [v.p1, v.p2, v.p3, v.p4],
        pinned,
        "{}: measured [P1, P2, P3, P4] differ from the pin\n{}",
        c.scenario.label(),
        summary_row(&c)
    );
}

#[test]
fn current_policy_maneuvering_b1_0m_0p05() {
    assert_pinned_verdicts(Bank::B1, 0.0, 0.05, [PASS, FAIL, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b1_0m_0p15() {
    assert_pinned_verdicts(Bank::B1, 0.0, 0.15, [PASS, PASS, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b1_1000m_0p05() {
    assert_pinned_verdicts(Bank::B1, 1000.0, 0.05, [PASS, FAIL, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b1_1000m_0p15() {
    assert_pinned_verdicts(Bank::B1, 1000.0, 0.15, [PASS, PASS, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b1_10000m_0p05() {
    assert_pinned_verdicts(Bank::B1, 10000.0, 0.05, [PASS, FAIL, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b1_10000m_0p15() {
    assert_pinned_verdicts(Bank::B1, 10000.0, 0.15, [PASS, PASS, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b2_0m_0p05() {
    assert_pinned_verdicts(Bank::B2, 0.0, 0.05, [PASS, FAIL, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b2_0m_0p15() {
    assert_pinned_verdicts(Bank::B2, 0.0, 0.15, [PASS, PASS, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b2_1000m_0p05() {
    assert_pinned_verdicts(Bank::B2, 1000.0, 0.05, [PASS, FAIL, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b2_1000m_0p15() {
    assert_pinned_verdicts(Bank::B2, 1000.0, 0.15, [PASS, PASS, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b2_10000m_0p05() {
    assert_pinned_verdicts(Bank::B2, 10000.0, 0.05, [PASS, FAIL, PASS, PASS]);
}

#[test]
fn current_policy_maneuvering_b2_10000m_0p15() {
    assert_pinned_verdicts(Bank::B2, 10000.0, 0.15, [PASS, PASS, PASS, PASS]);
}
