//! Built-in motion models: CV, CA, CTRV, Coordinated Turn, Kepler+J2,
//! ballistic reentry, and the vertical-channel extension for planar models.

pub mod ballistic_reentry;
pub mod ca;
pub mod coordinated_turn;
pub mod ctrv;
pub mod cv;
pub mod equinoctial;
pub mod kepler_j2;
pub mod vertical_cv;

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, SymmetricEigen};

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
}
