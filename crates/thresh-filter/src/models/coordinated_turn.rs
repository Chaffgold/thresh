//! Coordinated Turn motion model.
//!
//! State: [x, vx, y, vy, omega] (5D).
//! Quasi-linear given omega; EKF treatment standard.

use nalgebra::{DMatrix, DVector};

use super::turn_kernels::TurnKernels;
use crate::traits::MotionModel;

/// Coordinated Turn model in Cartesian coordinates.
///
/// State: [x, vx, y, vy, omega].
/// The transition is quasi-linear given omega, but since omega
/// evolves, EKF/UKF treatment is standard.
pub struct CoordinatedTurn {
    /// Process noise for velocity components (m/s²).
    pub sigma_v: f64,
    /// Process noise for turn rate (rad/s²).
    pub sigma_omega: f64,
    /// Retained for source compatibility; it no longer selects a branch.
    ///
    /// The transition and Jacobian are evaluated through kernels of `ω·dt`
    /// that are smooth through zero, so constant-velocity motion is the
    /// `ω = 0` case of the turning equations and the turn-rate Jacobian
    /// column is kept at zero turn rate.
    pub omega_epsilon: f64,
}

impl CoordinatedTurn {
    pub fn new(sigma_v: f64, sigma_omega: f64) -> Self {
        Self {
            sigma_v,
            sigma_omega,
            omega_epsilon: 1e-6,
        }
    }
}

impl MotionModel for CoordinatedTurn {
    fn state_dim(&self) -> usize {
        5
    }

    /// `x' = x + dt·(vx·s(a) − vy·c(a))`, `y' = y + dt·(vx·c(a) + vy·s(a))`,
    /// with the velocity rotated by `a = ω·dt`, `s(a) = sin a / a` and
    /// `c(a) = (1 − cos a)/a`. This equals the turning equations for every
    /// `ω ≠ 0` and constant velocity at `ω = 0`, without cancellation near
    /// zero.
    fn predict(&self, state: &DVector<f64>, dt: f64) -> DVector<f64> {
        let (x, vx, y, vy, omega) = (state[0], state[1], state[2], state[3], state[4]);
        let k = TurnKernels::new(omega * dt);
        DVector::from_column_slice(&[
            x + dt * (vx * k.s - vy * k.c),
            k.cos_a * vx - k.sin_a * vy,
            y + dt * (vx * k.c + vy * k.s),
            k.sin_a * vx + k.cos_a * vy,
            omega,
        ])
    }

    /// The derivative of [`predict`](Self::predict) at every turn rate,
    /// including zero, where the turn-rate column is
    /// `[−vy dt²/2, −vy dt, vx dt²/2, vx dt, 1]`.
    fn jacobian(&self, state: &DVector<f64>, dt: f64) -> DMatrix<f64> {
        let (vx, vy, omega) = (state[1], state[3], state[4]);
        let k = TurnKernels::new(omega * dt);
        let dt2 = dt * dt;

        let mut f = DMatrix::identity(5, 5);
        // Row 0: x
        f[(0, 1)] = dt * k.s;
        f[(0, 3)] = -dt * k.c;
        f[(0, 4)] = dt2 * (vx * k.ds - vy * k.dc);
        // Row 1: vx
        f[(1, 1)] = k.cos_a;
        f[(1, 3)] = -k.sin_a;
        f[(1, 4)] = -dt * (vx * k.sin_a + vy * k.cos_a);
        // Row 2: y
        f[(2, 1)] = dt * k.c;
        f[(2, 3)] = dt * k.s;
        f[(2, 4)] = dt2 * (vx * k.dc + vy * k.ds);
        // Row 3: vy
        f[(3, 1)] = k.sin_a;
        f[(3, 3)] = k.cos_a;
        f[(3, 4)] = dt * (vx * k.cos_a - vy * k.sin_a);
        // Row 4: omega is identity (already set)
        f
    }

    /// Default process noise: discrete white-noise acceleration on each of
    /// `[x, vx]` and `[y, vy]` (the
    /// [`ConstantVelocity`](crate::models::cv::ConstantVelocity) per-axis
    /// form), plus `dt² σ_ω²` on `ω`. Each block is positive semidefinite, so
    /// the matrix is symmetric and positive semidefinite for every `dt > 0`.
    fn process_noise(&self, dt: f64) -> DMatrix<f64> {
        let sv2 = self.sigma_v * self.sigma_v;
        let so2 = self.sigma_omega * self.sigma_omega;
        let dt2 = dt * dt;

        let mut q = DMatrix::zeros(5, 5);
        // Discrete white noise acceleration model per axis
        q[(0, 0)] = dt2 * dt2 / 4.0 * sv2;
        q[(0, 1)] = dt2 * dt / 2.0 * sv2;
        q[(1, 0)] = dt2 * dt / 2.0 * sv2;
        q[(1, 1)] = dt2 * sv2;

        q[(2, 2)] = dt2 * dt2 / 4.0 * sv2;
        q[(2, 3)] = dt2 * dt / 2.0 * sv2;
        q[(3, 2)] = dt2 * dt / 2.0 * sv2;
        q[(3, 3)] = dt2 * sv2;

        q[(4, 4)] = dt2 * so2;
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn ct_straight_line() {
        let ct = CoordinatedTurn::new(1.0, 0.1);
        let state = DVector::from_column_slice(&[0.0, 100.0, 0.0, 0.0, 0.0]);
        let next = ct.predict(&state, 1.0);
        assert!((next[0] - 100.0).abs() < 1e-10);
        assert!(next[2].abs() < 1e-10);
    }

    #[test]
    fn ct_full_circle() {
        let ct = CoordinatedTurn::new(1.0, 0.1);
        // omega = 2*PI rad/s, speed 100 m/s -> full circle in 1 second
        let state = DVector::from_column_slice(&[0.0, 100.0, 0.0, 0.0, 2.0 * PI]);
        let next = ct.predict(&state, 1.0);
        // After full circle: back to start, velocities restored
        assert!((next[0]).abs() < 1e-8);
        assert!((next[2]).abs() < 1e-8);
        assert!((next[1] - 100.0).abs() < 1e-8);
    }
}
