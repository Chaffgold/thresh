//! `gen-adsb-fixtures` — writes the flights of the `adsb-*` benchmark
//! scenarios to `crates/thresh-data/scenarios/`.
//!
//! Run by hand after a change to `thresh_data::adsb_fixtures`, then commit the
//! output and recalibrate the scenarios' baselines. CI only reads the files,
//! and a test compares them with the generator.
//!
//! ```text
//! cargo run -p thresh-data --features adsb --bin gen-adsb-fixtures
//! ```

use std::path::Path;
use std::process::ExitCode;

use thresh_data::adsb::StateVector;
use thresh_data::adsb_fixtures::{single_flight, to_json, tracon};

fn write(file: &str, states: &[StateVector]) -> Result<(), String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("scenarios")
        .join(file);
    let json = to_json(states).map_err(|e| format!("serialize {file}: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("write {}: {e}", path.display()))?;
    println!("wrote {} ({} reports)", path.display(), states.len());
    Ok(())
}

fn main() -> ExitCode {
    let written = write("adsb-single-flight.json", &single_flight())
        .and_then(|()| write("adsb-tracon.json", &tracon()));
    match written {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
