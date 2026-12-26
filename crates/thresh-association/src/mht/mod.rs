//! Multi-Hypothesis Tracking (MHT).
//!
//! Several association hypotheses stay alive, each with its own track states,
//! so that later scans can settle an ambiguous one. Two types do this:
//!
//! - [`MhtForest`] divides the scene into independent clusters of tracks and
//!   detections and keeps one list of hypotheses for each. Use it for tracking.
//! - [`MhtTree`] keeps one list for the whole scene. It is the simplest form and
//!   serves as the reference for the other. Without a hypothesis limit, both
//!   represent the same hypotheses, as long as no score overflows.
//!
//! Both are generic over the tracks: a [`TrackModel`] supplies prediction,
//! likelihood, update and birth.

mod cluster;
mod forest;
mod kbest;
mod scan;
#[cfg(test)]
mod test_model;
mod tree;

pub use cluster::MhtCluster;
pub use forest::MhtForest;
pub use tree::{
    DetectionLabel, Innovation, Leaf, MhtTree, MhtTreeConfig, ScanRecord, TrackEvent, TrackKey,
    TrackModel, TrackRecord,
};
