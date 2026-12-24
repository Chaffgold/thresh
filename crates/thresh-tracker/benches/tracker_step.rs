use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};
use nalgebra::DVector;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};
use thresh_tracker::tracker::{AssociationStrategy, MultiObjectTracker};

/// Generate N detections spread across space, with small Gaussian noise.
fn generate_detections(n: usize, seed: u64) -> Vec<DVector<f64>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let noise = Normal::new(0.0, 5.0).unwrap();
    (0..n)
        .map(|i| {
            let base_x = (i as f64) * 200.0;
            let base_y = (i as f64) * 100.0;
            let base_z = 50.0;
            DVector::from_column_slice(&[
                base_x + noise.sample(&mut rng),
                base_y + noise.sample(&mut rng),
                base_z + noise.sample(&mut rng),
            ])
        })
        .collect()
}

/// Create a tracker and warm it up for 5 frames so tracks are confirmed.
fn warm_tracker(n_targets: usize) -> (MultiObjectTracker, Vec<DVector<f64>>) {
    let mut tracker = MultiObjectTracker::new_cv_position(10.0, 100.0);
    let detections = generate_detections(n_targets, 42);

    // Run 5 warm-up steps to confirm tracks
    for _ in 0..5 {
        tracker.step(&detections, 1.0);
    }

    (tracker, detections)
}

fn tracker_step_10(c: &mut Criterion) {
    c.bench_function("tracker_step_10", |b| {
        b.iter_batched(
            || warm_tracker(10),
            |(mut tracker, dets)| {
                tracker.step(black_box(&dets), black_box(1.0));
            },
            criterion::BatchSize::SmallInput,
        )
    });
}

fn tracker_step_50(c: &mut Criterion) {
    c.bench_function("tracker_step_50", |b| {
        b.iter_batched(
            || warm_tracker(50),
            |(mut tracker, dets)| {
                tracker.step(black_box(&dets), black_box(1.0));
            },
            criterion::BatchSize::SmallInput,
        )
    });
}

fn tracker_step_200(c: &mut Criterion) {
    c.bench_function("tracker_step_200", |b| {
        b.iter_batched(
            || warm_tracker(200),
            |(mut tracker, dets)| {
                tracker.step(black_box(&dets), black_box(1.0));
            },
            criterion::BatchSize::SmallInput,
        )
    });
}

const MHT_TARGETS: usize = 10;
const MHT_SPACING: f64 = 20.0;
const MHT_VELOCITY: [f64; 3] = [5.0, 3.0, 0.0];
const MHT_NOISE_SIGMA: f64 = 5.0;
const MHT_DETECTION_PROB: f64 = 0.9;
const MHT_FALSE_ALARMS: usize = 10;
/// Sides of the box in which false alarms appear. It moves with the targets,
/// which stay inside it. Ten false alarms in it are 0.9e-6 per m³.
const MHT_CLUTTER_BOX: [f64; 3] = [400.0, 275.0, 100.0];
/// Scans between the first detections of one target and of the next.
const MHT_STAGGER: usize = 4;
/// Scans that are not timed: those in which the targets appear, and five
/// more for the last track.
const MHT_WARM_UP: usize = MHT_STAGGER * MHT_TARGETS + 5;
const MHT_TIMED: usize = 40;

/// Position of a target of the MHT scene. The first scan is 1.
fn mht_target_position(target: usize, scan: usize) -> [f64; 3] {
    let start = [50.0 + MHT_SPACING * target as f64, 50.0, 50.0];
    std::array::from_fn(|axis| start[axis] + MHT_VELOCITY[axis] * scan as f64)
}

/// Detections of the MHT scene, one list per scan: the detected targets,
/// then the false alarms.
///
/// Ten targets fly in line, 20 m apart, with a position noise of 5 m, so
/// that each detection can belong to several of them. It is the scene of
/// `thresh-association`'s `mht` bench with one difference: the tracker
/// cannot be given tracks, so target `i` is first detected at scan
/// `4 i + 1`. Appearing together, only about half of the ten would have a
/// track, which would hide part of the cost. Even so the scene is too dense
/// for all ten: the bench prints how many tracks the timed scans had.
fn mht_scene() -> Vec<Vec<DVector<f64>>> {
    let mut rng = StdRng::seed_from_u64(42);
    let noise = Normal::new(0.0, MHT_NOISE_SIGMA).unwrap();
    (1..=MHT_WARM_UP + MHT_TIMED)
        .map(|scan| {
            let mut detections = Vec::with_capacity(MHT_TARGETS + MHT_FALSE_ALARMS);
            for target in 0..MHT_TARGETS.min(scan.div_ceil(MHT_STAGGER)) {
                let seen = mht_target_position(target, scan).map(|c| c + noise.sample(&mut rng));
                if rng.random::<f64>() < MHT_DETECTION_PROB {
                    detections.push(DVector::from_column_slice(&seen));
                }
            }
            for _ in 0..MHT_FALSE_ALARMS {
                let seen: [f64; 3] = std::array::from_fn(|axis| {
                    MHT_VELOCITY[axis] * scan as f64 + MHT_CLUTTER_BOX[axis] * rng.random::<f64>()
                });
                detections.push(DVector::from_column_slice(&seen));
            }
            detections
        })
        .collect()
}

/// An MHT tracker that has processed the warm-up scans of the scene.
fn warm_mht_tracker(scene: &[Vec<DVector<f64>>]) -> MultiObjectTracker {
    let strategy = AssociationStrategy::Mht {
        n_scan: 3,
        k_best: 100,
        detection_prob: MHT_DETECTION_PROB,
        clutter_density: 1e-6,
        birth_density: 1e-7,
    };
    let mut tracker =
        MultiObjectTracker::new_cv_position_with_strategy(MHT_NOISE_SIGMA, 50.0, strategy);
    for detections in &scene[..MHT_WARM_UP] {
        tracker.step(detections, 1.0);
    }
    tracker
}

/// Time per scan of the tracker under MHT: 10 targets and 10 false alarms
/// per scan, with 100 hypotheses and a window of 3 scans.
///
/// Each iteration is one scan. The scene continues across samples and starts
/// again, behind a new warm-up, at its end. The budget is a median of 10 ms
/// per scan on the maintainer's machine. It is not checked in CI, because
/// shared runners are too noisy.
fn tracker_step_mht(c: &mut Criterion) {
    let scene = mht_scene();
    let mut tracker = warm_mht_tracker(&scene);
    let mut position = MHT_WARM_UP;
    let mut times = Vec::new();
    let mut confirmed = Vec::new();
    c.bench_function("tracker_step_mht_10_targets_10_clutter", |b| {
        b.iter_custom(|scans| {
            let mut elapsed = Duration::ZERO;
            for _ in 0..scans {
                if position == scene.len() {
                    position = MHT_WARM_UP;
                    tracker = warm_mht_tracker(&scene);
                }
                let start = Instant::now();
                tracker.step(black_box(&scene[position]), black_box(1.0));
                times.push(start.elapsed());
                elapsed += times[times.len() - 1];
                confirmed.push(tracker.confirmed_count());
                position += 1;
            }
            elapsed
        })
    });
    report_scan_times(times, confirmed);
}

/// Criterion averages the scans of a sample. The budget is a median over
/// single scans, so that is printed as well, with the number of confirmed
/// tracks after the timed scans: it shows how much of the scene was tracked.
fn report_scan_times(mut times: Vec<Duration>, mut confirmed: Vec<usize>) {
    times.sort_unstable();
    confirmed.sort_unstable();
    if let (Some(median), Some(longest)) = (times.get(times.len() / 2), times.last()) {
        eprintln!(
            "{} single scans: median {median:.2?}, longest {longest:.2?}",
            times.len()
        );
    }
    if let (Some(fewest), Some(median), Some(most)) = (
        confirmed.first(),
        confirmed.get(confirmed.len() / 2),
        confirmed.last(),
    ) {
        eprintln!("confirmed tracks after a scan: {fewest} to {most}, median {median}");
    }
}

criterion_group!(
    benches,
    tracker_step_10,
    tracker_step_50,
    tracker_step_200,
    tracker_step_mht
);
criterion_main!(benches);
