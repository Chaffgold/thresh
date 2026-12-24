//! Constant Turn Rate and Velocity (CTRV) motion model.
//!
//! State: [x, y, theta, v, omega] (5D).
//! Nonlinear — requires EKF or UKF.

use nalgebra::{DMatrix, DVector};

use super::turn_kernels::TurnKernels;
use crate::traits::MotionModel;

/// CTRV model for 2D planar tracking with heading.
///
/// State: [x, y, theta, v, omega] where theta is heading, v is speed,
/// omega is yaw rate.
pub struct Ctrv {
    /// Process noise standard deviation for velocity (m/s²).
    pub sigma_v: f64,
    /// Process noise standard deviation for yaw rate (rad/s²).
    pub sigma_omega: f64,
    /// Retained for source compatibility; it no longer selects a branch.
    ///
    /// The transition and Jacobian are evaluated through kernels of `ω·dt`
    /// that are smooth through zero, so straight-line motion is the `ω = 0`
    /// case of the turning equations and the turn-rate Jacobian column is
    /// kept at zero turn rate.
    pub omega_epsilon: f64,
}

impl Ctrv {
    pub fn new(sigma_v: f64, sigma_omega: f64) -> Self {
        Self {
            sigma_v,
            sigma_omega,
            omega_epsilon: 1e-6,
        }
    }
}

impl MotionModel for Ctrv {
    fn state_dim(&self) -> usize {
        5
    }

    /// `x' = x + v·dt·(cos θ·s(a) − sin θ·c(a))`,
    /// `y' = y + v·dt·(sin θ·s(a) + cos θ·c(a))`, `θ' = θ + ω·dt`, with
    /// `a = ω·dt`, `s(a) = sin a / a` and `c(a) = (1 − cos a)/a`. This equals
    /// `x + (v/ω)(sin(θ + ω·dt) − sin θ)` while turning and straight-line
    /// motion at `ω = 0`, without cancellation near zero.
    fn predict(&self, state: &DVector<f64>, dt: f64) -> DVector<f64> {
        let (x, y, theta, v, omega) = (state[0], state[1], state[2], state[3], state[4]);
        let k = TurnKernels::new(omega * dt);
        let (sin_t, cos_t) = theta.sin_cos();
        DVector::from_column_slice(&[
            x + v * dt * (cos_t * k.s - sin_t * k.c),
            y + v * dt * (sin_t * k.s + cos_t * k.c),
            theta + omega * dt,
            v,
            omega,
        ])
    }

    /// The derivative of [`predict`](Self::predict) at every turn rate,
    /// including zero, where the turn-rate column is
    /// `[−v sin θ dt²/2, v cos θ dt²/2, dt, 0, 1]`.
    fn jacobian(&self, state: &DVector<f64>, dt: f64) -> DMatrix<f64> {
        let (theta, v, omega) = (state[2], state[3], state[4]);
        let k = TurnKernels::new(omega * dt);
        let (sin_t, cos_t) = theta.sin_cos();
        let dt2 = dt * dt;

        let mut f = DMatrix::identity(5, 5);
        f[(0, 2)] = -v * dt * (sin_t * k.s + cos_t * k.c);
        f[(0, 3)] = dt * (cos_t * k.s - sin_t * k.c);
        f[(0, 4)] = v * dt2 * (cos_t * k.ds - sin_t * k.dc);
        f[(1, 2)] = v * dt * (cos_t * k.s - sin_t * k.c);
        f[(1, 3)] = dt * (sin_t * k.s + cos_t * k.c);
        f[(1, 4)] = v * dt2 * (sin_t * k.ds + cos_t * k.dc);
        f[(2, 4)] = dt;
        f
    }

    /// Default process noise, symmetric and positive semidefinite for every
    /// `dt > 0`.
    ///
    /// The heading/turn-rate block is the discrete white-noise form that
    /// [`ConstantVelocity`](crate::models::cv::ConstantVelocity) uses on each
    /// axis, driven by a white turn-rate acceleration of standard deviation
    /// `sigma_omega`:
    /// `Q[θ, ω] = σ_ω² [[dt⁴/4, dt³/2], [dt³/2, dt²]]`, with no coupling to
    /// `x`, `y` or `v`. (The earlier block `σ_ω² [[dt², dt], [dt, dt²]]` was
    /// indefinite for every `dt < 1` s.)
    ///
    /// The speed noise enters `v` and, heading-independently, `x` and `y`;
    /// that `x`–`v` coupling is positive semidefinite but not physical, and is
    /// left to a later process-noise study because `process_noise(dt)` cannot
    /// see the heading.
    fn process_noise(&self, dt: f64) -> DMatrix<f64> {
        let dt2 = dt * dt;
        let mut q = DMatrix::zeros(5, 5);
        // Acceleration noise affects v, which propagates to x, y
        let sv2 = self.sigma_v * self.sigma_v;
        let so2 = self.sigma_omega * self.sigma_omega;

        q[(0, 0)] = dt2 * dt2 / 4.0 * sv2;
        q[(1, 1)] = dt2 * dt2 / 4.0 * sv2;
        q[(3, 3)] = dt2 * sv2;
        q[(3, 0)] = dt2 * dt / 2.0 * sv2;
        q[(0, 3)] = dt2 * dt / 2.0 * sv2;

        // Discrete white-noise turn-rate acceleration on [θ, ω].
        q[(2, 2)] = dt2 * dt2 / 4.0 * so2;
        q[(2, 4)] = dt2 * dt / 2.0 * so2;
        q[(4, 2)] = dt2 * dt / 2.0 * so2;
        q[(4, 4)] = dt2 * so2;

        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn ctrv_straight_line_when_omega_zero() {
        let ctrv = Ctrv::new(1.0, 0.1);
        // Heading 0 (along +x), speed 100 m/s, omega = 0
        let state = DVector::from_column_slice(&[0.0, 0.0, 0.0, 100.0, 0.0]);
        let next = ctrv.predict(&state, 1.0);
        assert!((next[0] - 100.0).abs() < 1e-10);
        assert!(next[1].abs() < 1e-10);
    }

    #[test]
    fn ctrv_circular_motion() {
        let ctrv = Ctrv::new(1.0, 0.1);
        // Full circle: omega = 2*PI, dt = 1 -> should return to start
        let state = DVector::from_column_slice(&[0.0, 0.0, 0.0, 100.0, 2.0 * PI]);
        let next = ctrv.predict(&state, 1.0);
        assert!((next[0] - 0.0).abs() < 1e-8);
        assert!((next[1] - 0.0).abs() < 1e-8);
    }

    #[test]
    fn ctrv_degenerate_omega_small() {
        let ctrv = Ctrv::new(1.0, 0.1);
        // Very small omega should behave like straight line
        let state = DVector::from_column_slice(&[0.0, 0.0, 0.0, 100.0, 1e-10]);
        let next = ctrv.predict(&state, 1.0);
        assert!((next[0] - 100.0).abs() < 1e-3);
        assert!(next[1].abs() < 1e-3);
    }

    #[test]
    fn ctrv_heading_turn_rate_noise_is_dwna_block() {
        let (sigma_omega, dt) = (0.5_f64, 0.1_f64);
        let q = Ctrv::new(2.0, sigma_omega).process_noise(dt);
        let so2 = sigma_omega * sigma_omega;
        let expected = [
            dt.powi(4) / 4.0 * so2,
            dt.powi(3) / 2.0 * so2,
            dt.powi(2) * so2,
        ];
        for (actual, want) in [q[(2, 2)], q[(2, 4)], q[(4, 4)]].iter().zip(expected) {
            assert!(
                (actual - want).abs() <= 1e-15 * want.abs(),
                "{actual} vs {want}"
            );
        }
        assert_eq!(q[(4, 2)], q[(2, 4)]);
        // No coupling of θ or ω to x, y or v.
        for i in [2, 4] {
            for j in [0, 1, 3] {
                assert_eq!((q[(i, j)], q[(j, i)]), (0.0, 0.0), "entry ({i}, {j})");
            }
        }
    }

    #[test]
    fn ctrv_quarter_turn() {
        let ctrv = Ctrv::new(1.0, 0.1);
        // omega = PI/2, dt = 1 -> 90 degree turn
        let omega = PI / 2.0;
        let v = 100.0;
        let state = DVector::from_column_slice(&[0.0, 0.0, 0.0, v, omega]);
        let next = ctrv.predict(&state, 1.0);
        // radius = v/omega
        let r = v / omega;
        // After 90 deg: x = r*sin(pi/2) = r, y = r*(1-cos(pi/2)) = r
        assert!((next[0] - r).abs() < 1e-8);
        assert!((next[1] - r).abs() < 1e-8);
    }
}
