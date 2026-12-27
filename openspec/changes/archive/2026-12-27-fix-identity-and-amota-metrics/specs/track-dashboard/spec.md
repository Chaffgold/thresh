# Spec Delta

## MODIFIED Requirements

### Requirement: Real-time metric sidebar

The system MUST display a metric sidebar showing per-frame MOT metrics (MOTA, MOTP, IDF1, track count, confirmed/tentative/lost breakdown) and a scrolling track lifecycle event log (births, deaths, ID switches, merges) updated at each timestep. When ground truth is unavailable (live streaming with no GT feed), structural counters MUST still update and the GT-dependent metrics MUST be displayed as "n/a — no ground truth" rather than stale values.

#### Scenario: Live metric updates during streaming

- **WHEN** the visualization is connected to a live streaming tracker via broadcast channel and ground truth is available
- **THEN** the metric sidebar updates at each timestep with current MOTA, MOTP, IDF1, total track count, counts of confirmed / tentative / lost tracks, and the most recent ten lifecycle events
- **AND** metrics display with no more than one-timestep latency from the tracker's broadcast

#### Scenario: Streaming with no ground truth

- **WHEN** the visualization is connected to a live streaming tracker but no ground truth source is configured
- **THEN** the structural counters (track count, confirmed/tentative/lost breakdown, lifecycle event log) MUST continue to update each timestep
- **AND** the MOTA, MOTP, and IDF1 fields MUST display "n/a — no ground truth" without showing stale values from a previous run

#### Scenario: Per-frame metric incremental computation

- **WHEN** the dashboard receives a snapshot at timestep T
- **THEN** the metrics builder MUST update its internal state at a cost that depends only on that frame (one assignment solve over the K active tracks and M active ground-truth objects), without recomputing over the full history of timesteps 0..T
- **AND** reading a fresh `MotMetrics` value MUST cost one assignment solve over the identities seen so far, whatever the number of timesteps

#### Scenario: Loading a recording

- **WHEN** the dashboard loads a recording with ground truth
- **THEN** it MUST take in all frames and compute IDF1 once at the end, not once per frame
