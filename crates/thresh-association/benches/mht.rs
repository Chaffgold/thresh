//! Time per scan of the MHT tree on a dense scene, for three levels of clutter.
//!
//! Ten targets fly in line, 20 m apart, with a position noise of 5 m, so that
//! each detection can belong to several of them. The tree starts with a track
//! for each target: from an empty tree, this scene never has all ten tracks at
//! once, which would hide part of the cost. New-track branches stay enabled,
//! and a track retires after five misses in a row.
//!
//! The budget is a median of 10 ms per scan at about 20 and about 50 detections
//! on the maintainer's machine. It is not checked in CI, because shared runners
//! are too noisy.

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};
use nalgebra::{Matrix2, Matrix3, Matrix6, SMatrix, Vector2, Vector3, Vector6};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use thresh_association::mht::{Innovation, MhtTree, MhtTreeConfig, TrackModel};

const TARGETS: usize = 10;
const SPACING: f64 = 20.0;
const VELOCITY: Vector3<f64> = Vector3::new(5.0, 3.0, 0.0);
const NOISE_SIGMA: f64 = 5.0;
const DETECTION_PROB: f64 = 0.9;
const FALSE_ALARM_DENSITY: f64 = 1e-6;
/// Volume in which clutter appears.
const CLUTTER_BOX: Vector3<f64> = Vector3::new(400.0, 275.0, 100.0);
/// Name of each case and its false alarms per scan. Nine targets are detected
/// on average, which gives the detection count in the name. Eleven false alarms
/// match the density above. The other cases do not change the setting, so that
/// only the number of detections differs.
const CASES: [(&str, usize); 3] = [
    ("mht_10_targets_20_detections", 11),
    ("mht_10_targets_50_detections", 41),
    ("mht_10_targets_100_detections", 91),
];
const SCANS: usize = 40;
/// Squared distance. Wide, as in the tracker's own MHT tests.
const GATE: f64 = 50.0;

/// Per axis: the noise densities of a target of unknown class.
const ACCELERATION_SIGMA: f64 = 10.0;
const BIRTH_VELOCITY_VARIANCE: f64 = 1000.0;
const MAX_COASTED: usize = 5;

type Observation = SMatrix<f64, 3, 6>;

struct Estimate {
    mean: Vector6<f64>,
    covariance: Matrix6<f64>,
    coasted: usize,
}

struct Predicted {
    mean: Vector6<f64>,
    covariance: Matrix6<f64>,
    coasted: usize,
    /// Inverse of the lower Cholesky factor of S. `None` if S has none.
    whitening: Option<Matrix3<f64>>,
}

/// Constant velocity over one second on three axes, ordered
/// `[x, vx, y, vy, z, vz]`, with a position measurement.
struct ConstantVelocity {
    transition: Matrix6<f64>,
    process_noise: Matrix6<f64>,
    observation: Observation,
    measurement_noise: Matrix3<f64>,
}

impl ConstantVelocity {
    fn new() -> Self {
        let identity = Matrix3::identity();
        let transition = Matrix2::new(1.0, 1.0, 0.0, 1.0);
        let process_noise =
            Matrix2::new(1.0 / 3.0, 0.5, 0.5, 1.0) * ACCELERATION_SIGMA * ACCELERATION_SIGMA;
        Self {
            transition: identity.kronecker(&transition),
            process_noise: identity.kronecker(&process_noise),
            observation: identity.kronecker(&Vector2::new(1.0, 0.0).transpose()),
            measurement_noise: identity * NOISE_SIGMA * NOISE_SIGMA,
        }
    }
}

impl TrackModel for ConstantVelocity {
    type State = Estimate;
    type Prediction = Predicted;
    type Detection = Vector3<f64>;

    fn predict(&self, state: &Estimate) -> Predicted {
        let covariance =
            self.transition * state.covariance * self.transition.transpose() + self.process_noise;
        let innovation =
            self.observation * covariance * self.observation.transpose() + self.measurement_noise;
        Predicted {
            mean: self.transition * state.mean,
            covariance,
            coasted: state.coasted,
            whitening: innovation.cholesky().and_then(|c| c.l().try_inverse()),
        }
    }

    fn innovation(&self, prediction: &Predicted, z: &Vector3<f64>) -> Option<Innovation> {
        let whitening = prediction.whitening?;
        let d2 = (whitening * (z - self.observation * prediction.mean)).norm_squared();
        let log_volume = 1.5 * std::f64::consts::TAU.ln() - whitening.determinant().ln();
        Some(Innovation {
            d2,
            log_density: -0.5 * d2 - log_volume,
        })
    }

    fn update(&self, prediction: &Predicted, z: &Vector3<f64>) -> Estimate {
        let whitening = prediction
            .whitening
            .expect("only feasible updates are made");
        let cross = prediction.covariance * self.observation.transpose() * whitening.transpose();
        let residual = whitening * (z - self.observation * prediction.mean);
        Estimate {
            mean: prediction.mean + cross * residual,
            covariance: prediction.covariance - cross * cross.transpose(),
            coasted: 0,
        }
    }

    fn miss(&self, prediction: &Predicted) -> Estimate {
        Estimate {
            mean: prediction.mean,
            covariance: prediction.covariance,
            coasted: prediction.coasted + 1,
        }
    }

    fn birth(&self, z: &Vector3<f64>) -> Option<Estimate> {
        let velocity = Matrix2::new(0.0, 0.0, 0.0, BIRTH_VELOCITY_VARIANCE);
        let position = Matrix2::new(NOISE_SIGMA * NOISE_SIGMA, 0.0, 0.0, 0.0);
        Some(Estimate {
            mean: self.observation.transpose() * z,
            covariance: Matrix3::identity().kronecker(&(position + velocity)),
            coasted: 0,
        })
    }

    fn is_retired(&self, state: &Estimate) -> bool {
        state.coasted >= MAX_COASTED
    }
}

/// Standard normal deviate by the Box-Muller transform.
fn normal(rng: &mut StdRng) -> f64 {
    let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
    radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
}

/// Position of a target. The first scan is 1.
fn target_position(target: usize, scan: usize) -> Vector3<f64> {
    let start = Vector3::new(50.0 + SPACING * target as f64, 50.0, 50.0);
    start + VELOCITY * scan as f64
}

/// Detections of one scan: detected targets first, then false alarms.
fn detections(rng: &mut StdRng, scan: usize, clutter: usize) -> Vec<Vector3<f64>> {
    let mut detections = Vec::new();
    for target in 0..TARGETS {
        let noise = Vector3::from_fn(|_, _| NOISE_SIGMA * normal(rng));
        if rng.random::<f64>() < DETECTION_PROB {
            detections.push(target_position(target, scan) + noise);
        }
    }
    for _ in 0..clutter {
        detections.push(CLUTTER_BOX.map(|side| side * rng.random::<f64>()));
    }
    detections
}

/// A tree with one track per target, as if each was born one scan earlier.
fn initial_tree(model: &ConstantVelocity) -> MhtTree<Estimate> {
    let config = MhtTreeConfig {
        detection_prob: DETECTION_PROB,
        false_alarm_density: FALSE_ALARM_DENSITY,
        birth_density: 0.1 * FALSE_ALARM_DENSITY,
        n_scan: NonZeroUsize::new(3),
        k_best: NonZeroUsize::new(100),
    };
    let tracks = (0..TARGETS)
        .filter_map(|target| model.birth(&target_position(target, 0)))
        .collect();
    MhtTree::new(config, tracks).expect("valid configuration")
}

/// Each iteration is one scan. The scene continues across samples and starts
/// again at its end, so the samples cover all of it evenly.
fn bench_scene(c: &mut Criterion, name: &str, clutter: usize) {
    let mut rng = StdRng::seed_from_u64(42);
    let scene: Vec<_> = (1..=SCANS)
        .map(|scan| detections(&mut rng, scan, clutter))
        .collect();
    let model = ConstantVelocity::new();
    let mut tree = initial_tree(&model);
    let mut position = 0;
    let mut times = Vec::new();
    c.bench_function(name, |b| {
        b.iter_custom(|scans| {
            let mut elapsed = Duration::ZERO;
            for _ in 0..scans {
                if position == SCANS {
                    position = 0;
                    tree = initial_tree(&model);
                }
                let start = Instant::now();
                black_box(tree.step(&model, black_box(&scene[position]), Some(GATE)));
                times.push(start.elapsed());
                elapsed += times[times.len() - 1];
                position += 1;
            }
            elapsed
        })
    });
    report_scan_times(times);
}

fn mht_dense_scenes(c: &mut Criterion) {
    for (name, clutter) in CASES {
        bench_scene(c, name, clutter);
    }
}

/// Criterion averages the scans of a sample. The budget is a median over
/// single scans, so that is printed as well.
fn report_scan_times(mut times: Vec<Duration>) {
    times.sort_unstable();
    if let (Some(median), Some(longest)) = (times.get(times.len() / 2), times.last()) {
        eprintln!(
            "{} single scans: median {median:.2?}, longest {longest:.2?}",
            times.len()
        );
    }
}

criterion_group!(benches, mht_dense_scenes);
criterion_main!(benches);
