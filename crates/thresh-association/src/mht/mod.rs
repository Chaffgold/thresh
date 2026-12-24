//! Multi-Hypothesis Tracking (MHT).
//!
//! [`HypothesisTree`] is the tree that the tracker uses today. It is kept only
//! until the next pull request of the native MHT rebuild replaces it and moves
//! the tracker to the replacement.

mod legacy;

pub use legacy::{Hypothesis, HypothesisTree};
