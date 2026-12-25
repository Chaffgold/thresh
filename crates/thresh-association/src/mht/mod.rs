//! Multi-Hypothesis Tracking (MHT).
//!
//! [`MhtTree`] keeps several global association hypotheses alive, each with
//! its own track states, so that later scans can settle an ambiguous one. It
//! is generic over the tracks: a [`TrackModel`] supplies prediction,
//! likelihood, update and birth.

mod kbest;
mod scan;
mod tree;

pub use tree::{
    DetectionLabel, Innovation, Leaf, MhtTree, MhtTreeConfig, ScanRecord, TrackEvent, TrackKey,
    TrackModel, TrackRecord,
};
