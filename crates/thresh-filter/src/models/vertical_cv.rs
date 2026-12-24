//! Vertical nearly-constant-velocity channel for planar motion models.
//!
//! [`VerticalCv`] appends `[z, vz]` to a planar model's state and propagates
//! them with the discrete white-noise acceleration (DWNA) model that
//! [`ConstantVelocity`](crate::models::cv::ConstantVelocity) uses per axis:
//!
//! - `z ← z + vz·dt`, `vz ← vz`;
//! - `Q_z = σ_z² [[dt⁴/4, dt³/2], [dt³/2, dt²]]`.
//!
//! The planar and vertical channels are dynamically decoupled: the Jacobian
//! and the process noise are block-diagonal, with the planar model's blocks
//! first. This is the standard 3-D extension of a horizontal turn model
//! (horizontal coordinated turn plus a nearly-constant-velocity vertical
//! channel), and it is what lets an IMM turn mode carry its own altitude and
//! climb rate instead of a fixed `z = vz = 0`.

use nalgebra::{DMatrix, DVector};

use crate::traits::MotionModel;

/// A planar motion model extended with a vertical DWNA channel.
///
/// State: the planar model's state followed by `[z, vz]`, so the dimension
/// is `planar.state_dim() + 2`.
pub struct VerticalCv<M> {
    /// The planar (horizontal) model, applied to the leading components.
    pub planar: M,
    /// Vertical white-noise acceleration standard deviation (m/s²).
    pub sigma_z: f64,
}

impl<M: MotionModel> VerticalCv<M> {
    /// Extend `planar` with a vertical DWNA channel of standard deviation
    /// `sigma_z` (m/s²).
    pub fn new(planar: M, sigma_z: f64) -> Self {
        Self { planar, sigma_z }
    }

    fn planar_dim(&self) -> usize {
        self.planar.state_dim()
    }

    fn planar_part(&self, state: &DVector<f64>) -> DVector<f64> {
        state.rows(0, self.planar_dim()).clone_owned()
    }
}

/// Block-diagonal `[[a, 0], [0, b]]`.
fn block_diag(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    let (ra, ca) = a.shape();
    let (rb, cb) = b.shape();
    let mut out = DMatrix::zeros(ra + rb, ca + cb);
    out.view_mut((0, 0), (ra, ca)).copy_from(a);
    out.view_mut((ra, ca), (rb, cb)).copy_from(b);
    out
}

impl<M: MotionModel> MotionModel for VerticalCv<M> {
    fn state_dim(&self) -> usize {
        self.planar_dim() + 2
    }

    fn predict(&self, state: &DVector<f64>, dt: f64) -> DVector<f64> {
        let n = self.planar_dim();
        let mut next = DVector::zeros(n + 2);
        next.rows_mut(0, n)
            .copy_from(&self.planar.predict(&self.planar_part(state), dt));
        next[n] = state[n] + state[n + 1] * dt;
        next[n + 1] = state[n + 1];
        next
    }

    fn jacobian(&self, state: &DVector<f64>, dt: f64) -> DMatrix<f64> {
        let vertical = DMatrix::from_row_slice(2, 2, &[1.0, dt, 0.0, 1.0]);
        block_diag(
            &self.planar.jacobian(&self.planar_part(state), dt),
            &vertical,
        )
    }

    fn process_noise(&self, dt: f64) -> DMatrix<f64> {
        let q = self.sigma_z * self.sigma_z;
        let dt2 = dt * dt;
        let vertical = DMatrix::from_row_slice(
            2,
            2,
            &[
                dt2 * dt2 / 4.0 * q,
                dt2 * dt / 2.0 * q,
                dt2 * dt / 2.0 * q,
                dt2 * q,
            ],
        );
        block_diag(&self.planar.process_noise(dt), &vertical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::coordinated_turn::CoordinatedTurn;
    use crate::models::ctrv::Ctrv;
    use crate::models::cv::ConstantVelocity;

    #[test]
    fn vertical_channel_is_constant_velocity_and_planar_part_unchanged() {
        let model = VerticalCv::new(Ctrv::new(2.0, 0.1), 3.0);
        let planar = Ctrv::new(2.0, 0.1);
        let x = DVector::from_column_slice(&[10.0, 20.0, 0.3, 100.0, 0.05, 5000.0, -2.0]);
        let next = model.predict(&x, 1.5);
        let planar_next = planar.predict(&x.rows(0, 5).clone_owned(), 1.5);
        assert_eq!(model.state_dim(), 7);
        assert_eq!(next.rows(0, 5).clone_owned(), planar_next);
        assert!((next[5] - (5000.0 - 3.0)).abs() < 1e-12);
        assert_eq!(next[6], -2.0);
    }

    #[test]
    fn jacobian_and_noise_are_block_diagonal() {
        let model = VerticalCv::new(CoordinatedTurn::new(2.0, 0.1), 3.0);
        let x = DVector::from_column_slice(&[0.0, 100.0, 0.0, 10.0, 0.1, 1000.0, 1.0]);
        let dt = 2.0;
        let f = model.jacobian(&x, dt);
        let q = model.process_noise(dt);
        let planar = CoordinatedTurn::new(2.0, 0.1);
        let head = x.rows(0, 5).clone_owned();
        assert_eq!(
            f.view((0, 0), (5, 5)).clone_owned(),
            planar.jacobian(&head, dt)
        );
        assert_eq!(
            q.view((0, 0), (5, 5)).clone_owned(),
            planar.process_noise(dt)
        );
        assert!(f.view((0, 5), (5, 2)).iter().all(|&v| v == 0.0));
        assert!(q.view((5, 0), (2, 5)).iter().all(|&v| v == 0.0));
        assert_eq!(
            f.view((5, 5), (2, 2)).clone_owned(),
            DMatrix::from_row_slice(2, 2, &[1.0, dt, 0.0, 1.0])
        );
    }

    #[test]
    fn vertical_noise_matches_constant_velocity_z_block() {
        // Same DWNA convention as ConstantVelocity's z axis.
        let model = VerticalCv::new(Ctrv::new(2.0, 0.1), 3.0);
        let cv = ConstantVelocity::new(3.0);
        let dt = 0.7;
        let q = model.process_noise(dt);
        let q_cv = cv.process_noise(dt);
        assert_eq!(
            q.view((5, 5), (2, 2)).clone_owned(),
            q_cv.view((4, 4), (2, 2)).clone_owned()
        );
    }
}
