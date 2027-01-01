//! Test data pipeline and dataset adapters for the thresh tracking framework.

#[cfg(feature = "adsb")]
pub mod adsb;
#[cfg(feature = "adsb")]
pub mod adsb_fixtures;
pub mod benchmark;
pub mod cache;
pub mod category;
pub mod credentials;
pub mod dataset;
pub mod frame;
pub mod golden;
pub mod mixing;
#[cfg(feature = "nuscenes")]
pub mod nuscenes;
#[cfg(feature = "orbital")]
pub mod orbital;
pub mod synthetic;
