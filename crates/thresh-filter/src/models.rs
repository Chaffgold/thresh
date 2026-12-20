//! Built-in motion models: CV, CA, CTRV, Coordinated Turn, Kepler+J2,
//! ballistic reentry, and the vertical-channel extension for planar models.

pub mod ballistic_reentry;
pub mod ca;
pub mod coordinated_turn;
pub mod ctrv;
pub mod cv;
pub mod equinoctial;
pub mod kepler_j2;
mod turn_kernels;
pub mod vertical_cv;

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, DVector, SymmetricEigen};

    use super::ca::ConstantAcceleration;
    use super::coordinated_turn::CoordinatedTurn;
    use super::ctrv::Ctrv;
    use super::cv::ConstantVelocity;
    use crate::traits::MotionModel;

    /// `state-estimation`, "Process noise is positive semidefinite": each
    /// matrix is symmetric, with smallest eigenvalue ≥ −1e-12 × largest.
    fn assert_symmetric_psd(label: &str, q: &DMatrix<f64>) {
        assert_eq!(q, &q.transpose(), "{label}: not symmetric");
        let eig = SymmetricEigen::new(q.clone()).eigenvalues;
        let (min, max) = (eig.min(), eig.max());
        assert!(
            min >= -1e-12 * max,
            "{label}: smallest eigenvalue {min:e} against largest {max:e}"
        );
    }

    #[test]
    fn default_process_noise_is_symmetric_psd() {
        let models: [(&str, Box<dyn MotionModel>); 4] = [
            ("CV", Box::new(ConstantVelocity::new(1.0))),
            ("CA", Box::new(ConstantAcceleration::new(1.0))),
            ("CTRV", Box::new(Ctrv::new(5.0, 0.5))),
            ("CT", Box::new(CoordinatedTurn::new(2.0, 0.1))),
        ];
        for (name, model) in &models {
            for dt in [0.01, 0.1, 1.0, 2.3] {
                assert_symmetric_psd(&format!("{name} dt {dt}"), &model.process_noise(dt));
            }
        }
    }

    /// Central-difference derivative of `model.predict` at `state`, column by
    /// column, with step `h` on each component.
    fn central_difference_jacobian(
        model: &dyn MotionModel,
        state: &DVector<f64>,
        dt: f64,
    ) -> DMatrix<f64> {
        let n = state.len();
        let h = 1e-5;
        let mut jac = DMatrix::zeros(n, n);
        for j in 0..n {
            let (mut up, mut down) = (state.clone(), state.clone());
            up[j] += h;
            down[j] -= h;
            let col = (model.predict(&up, dt) - model.predict(&down, dt)) / (2.0 * h);
            jac.set_column(j, &col);
        }
        jac
    }

    /// `state-estimation`, "Jacobians match the transition derivative": every
    /// column agrees with the central difference within 1e-6 times the
    /// column's largest entry magnitude.
    pub(super) fn assert_jacobian_matches_transition(
        label: &str,
        model: &dyn MotionModel,
        state: &DVector<f64>,
        dt: f64,
    ) {
        let analytic = model.jacobian(state, dt);
        let numeric = central_difference_jacobian(model, state, dt);
        for j in 0..state.len() {
            let col_a = analytic.column(j);
            let col_n = numeric.column(j);
            let scale = col_a.amax().max(col_n.amax()).max(1e-300);
            let err = (col_a - col_n).amax();
            assert!(
                err <= 1e-6 * scale,
                "{label}: column {j} differs by {err:e} (scale {scale:e})\nanalytic {col_a:?}\nnumeric {col_n:?}"
            );
        }
    }

    /// A CTRV state at 100 m/s on a heading that is not axis-aligned.
    fn ctrv_state(omega: f64) -> DVector<f64> {
        DVector::from_column_slice(&[10.0, 20.0, 0.7, 100.0, omega])
    }

    /// A CT state at 100 m/s, velocity (60, 80), not axis-aligned.
    fn ct_state(omega: f64) -> DVector<f64> {
        DVector::from_column_slice(&[10.0, 60.0, 20.0, 80.0, omega])
    }

    #[test]
    fn turn_model_jacobians_match_central_differences_while_turning() {
        let ctrv = Ctrv::new(5.0, 0.5);
        let ct = CoordinatedTurn::new(2.0, 0.1);
        for omega in [0.15, -0.15] {
            assert_jacobian_matches_transition(
                &format!("CTRV ω {omega}"),
                &ctrv,
                &ctrv_state(omega),
                1.0,
            );
            assert_jacobian_matches_transition(
                &format!("CT ω {omega}"),
                &ct,
                &ct_state(omega),
                1.0,
            );
        }
    }

    #[test]
    fn turn_model_jacobians_match_central_differences_near_zero_turn_rate() {
        let ctrv = Ctrv::new(5.0, 0.5);
        let ct = CoordinatedTurn::new(2.0, 0.1);
        for omega in [0.0, 1e-7, -1e-7, 2e-6, 1e-4, 1e-2, 0.15] {
            assert_jacobian_matches_transition(
                &format!("CTRV ω {omega}"),
                &ctrv,
                &ctrv_state(omega),
                1.0,
            );
            assert_jacobian_matches_transition(
                &format!("CT ω {omega}"),
                &ct,
                &ct_state(omega),
                1.0,
            );
        }
    }

    /// `state-estimation`, "Turn-rate column at zero turn rate".
    #[test]
    fn turn_rate_columns_at_zero_turn_rate_are_the_limits() {
        let dt = 1.5;
        let (theta, v) = (0.7_f64, 100.0);
        let ctrv = Ctrv::new(5.0, 0.5).jacobian(&ctrv_state(0.0), dt);
        let expected = [
            -v * theta.sin() * dt * dt / 2.0,
            v * theta.cos() * dt * dt / 2.0,
            dt,
            0.0,
            1.0,
        ];
        for (i, want) in expected.iter().enumerate() {
            assert!(
                (ctrv[(i, 4)] - want).abs() <= 1e-12 * want.abs().max(1.0),
                "CTRV row {i}"
            );
        }
        let (vx, vy) = (60.0, 80.0);
        let ct = CoordinatedTurn::new(2.0, 0.1).jacobian(&ct_state(0.0), dt);
        let expected = [
            -vy * dt * dt / 2.0,
            -vy * dt,
            vx * dt * dt / 2.0,
            vx * dt,
            1.0,
        ];
        for (i, want) in expected.iter().enumerate() {
            assert!(
                (ct[(i, 4)] - want).abs() <= 1e-12 * want.abs().max(1.0),
                "CT row {i}"
            );
        }
    }
}
