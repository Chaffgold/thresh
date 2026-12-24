//! Multi-Hypothesis Tracking (MHT).
//!
//! [`MhtTree`] keeps several global association hypotheses alive, each with
//! its own track states, so that later scans can settle an ambiguous one. It
//! is generic over the tracks: a [`TrackModel`] supplies prediction,
//! likelihood, update and birth.
//!
//! [`HypothesisTree`] is the tree that the tracker uses today. It is kept only
//! until the next pull request of the native MHT rebuild moves the tracker to
//! [`MhtTree`].

mod kbest;
mod legacy;
mod tree;

pub use legacy::{Hypothesis, HypothesisTree};
pub use tree::{
    DetectionLabel, Innovation, Leaf, MhtTree, MhtTreeConfig, ScanRecord, TrackEvent, TrackKey,
    TrackModel, TrackRecord,
};
