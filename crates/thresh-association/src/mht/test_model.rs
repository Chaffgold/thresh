//! A scalar track model for the unit tests of this module.

use std::cell::Cell;
use std::f64::consts::PI;
use std::num::NonZeroUsize;
use std::rc::Rc;

use super::tree::{Innovation, MhtTreeConfig, TrackModel};

/// Counts its live instances through a shared counter.
#[derive(Debug)]
struct LiveToken(Rc<Cell<usize>>);

impl LiveToken {
    fn new(counter: &Rc<Cell<usize>>) -> Self {
        counter.set(counter.get() + 1);
        Self(Rc::clone(counter))
    }
}

impl Drop for LiveToken {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
    }
}

#[derive(Debug)]
pub(super) struct Scalar {
    pub(super) mean: f64,
    pub(super) variance: f64,
    /// Misses since the last detection.
    pub(super) coasted: usize,
    _live: LiveToken,
}

impl Scalar {
    pub(super) fn values(&self) -> (f64, f64, usize) {
        (self.mean, self.variance, self.coasted)
    }
}

/// Scalar random walk that counts the calls the tree makes.
pub(super) struct Walk {
    pub(super) process_variance: f64,
    pub(super) measurement_variance: f64,
    /// Misses in a row that end a track.
    pub(super) max_coasted: usize,
    /// A detection that `birth` rejects although it is finite.
    pub(super) unusable: Option<f64>,
    pub(super) live: Rc<Cell<usize>>,
    pub(super) predictions: Cell<usize>,
    pub(super) updates: Cell<usize>,
    pub(super) misses: Cell<usize>,
    pub(super) births: Cell<usize>,
}

impl Default for Walk {
    fn default() -> Self {
        Self {
            process_variance: 0.5,
            measurement_variance: 0.5,
            max_coasted: usize::MAX,
            unusable: None,
            live: Rc::default(),
            predictions: Cell::new(0),
            updates: Cell::new(0),
            misses: Cell::new(0),
            births: Cell::new(0),
        }
    }
}

impl Walk {
    pub(super) fn state(&self, mean: f64, variance: f64, coasted: usize) -> Scalar {
        Scalar {
            mean,
            variance,
            coasted,
            _live: LiveToken::new(&self.live),
        }
    }

    pub(super) fn priors(&self, estimates: &[(f64, f64)]) -> Vec<Scalar> {
        let states = estimates.iter();
        states.map(|&(m, p)| self.state(m, p, 0)).collect()
    }
}

fn increment(counter: &Cell<usize>) {
    counter.set(counter.get() + 1);
}

impl TrackModel for Walk {
    type State = Scalar;
    type Prediction = (f64, f64, usize);
    type Detection = f64;

    fn predict(&self, state: &Scalar) -> Self::Prediction {
        increment(&self.predictions);
        let variance = state.variance + self.process_variance;
        (state.mean, variance, state.coasted)
    }

    fn innovation(&self, &(mean, p, _): &Self::Prediction, z: &f64) -> Option<Innovation> {
        let s = p + self.measurement_variance;
        (s > 0.0).then(|| {
            let d2 = (z - mean).powi(2) / s;
            Innovation {
                d2,
                log_density: -0.5 * (d2 + (2.0 * PI * s).ln()),
            }
        })
    }

    fn update(&self, &(mean, p, _): &Self::Prediction, z: &f64) -> Scalar {
        increment(&self.updates);
        let gain = p / (p + self.measurement_variance);
        self.state(mean + gain * (z - mean), (1.0 - gain) * p, 0)
    }

    fn miss(&self, &(mean, p, coasted): &Self::Prediction) -> Scalar {
        increment(&self.misses);
        self.state(mean, p, coasted + 1)
    }

    fn birth(&self, z: &f64) -> Option<Scalar> {
        increment(&self.births);
        let usable = z.is_finite() && self.unusable != Some(*z);
        usable.then(|| self.state(*z, self.measurement_variance, 0))
    }

    fn is_retired(&self, state: &Scalar) -> bool {
        state.coasted >= self.max_coasted
    }
}

/// No births and no pruning.
pub(super) const BASE: MhtTreeConfig = MhtTreeConfig {
    detection_prob: 0.9,
    false_alarm_density: 0.05,
    birth_density: 0.0,
    n_scan: None,
    k_best: None,
};

/// `base` with both limits. Zero means no limit.
pub(super) fn pruned(n_scan: usize, k_best: usize, base: MhtTreeConfig) -> MhtTreeConfig {
    MhtTreeConfig {
        n_scan: NonZeroUsize::new(n_scan),
        k_best: NonZeroUsize::new(k_best),
        ..base
    }
}

/// Scans with 3 detections each that repeat every 4 scans.
pub(super) fn long_run() -> impl Iterator<Item = [f64; 3]> {
    let cycle = [
        [0.1, 4.2, 2.0],
        [2.2, -0.3, 3.8],
        [1.8, 2.1, 9.0],
        [0.4, 3.9, -5.0],
    ];
    cycle.into_iter().cycle().take(200)
}

pub(super) fn assert_near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-10 + 1e-9 * expected.abs(),
        "actual {actual:?}, expected {expected:?}"
    );
}
