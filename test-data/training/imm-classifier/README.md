# Synthetic IMM training fixture

`imm-samples.parquet` contains only built-in synthetic cruise and maneuver
trajectories generated through radar synthesis and the analytic IMM tracker.
No OpenSky, ADSBx, or other external captures are used.

Regenerate from the repository root:

```sh
cargo run -p thresh --features training-export --bin gen-imm-dataset -- \
  test-data/training/imm-classifier/imm-samples.parquet
```

Decision 30's elapsed-time schema (2026-09-22) stores 13 floats per `feature`:
`[x, vx, y, vy, z, vz, Pxx, Pvxvx, Pyy, Pvyvy, Pzz, Pvzvz, elapsed_seconds]`.
Rows are actual post-birth measurement updates, including tentative tracks;
birth initialization and prediction-only ticks are omitted. The first row for
each track has elapsed time zero. Later intervals equal consecutive `time_s`
differences, including gaps from missed updates. Python checks this before
constructing sliding windows; windows preserve their first row's interval.

The former 12-wide, confirmed/coasting-inclusive sample is incompatible and
must be regenerated, not silently assigned a rate. This fixture proves schema
and timing behavior, not representative classifier accuracy or release gates.

**Regenerated 2026-12-20 after `correct-native-imm-mode-policies`.** The
analytic IMM now carries each mode's acceleration, turn rate and altitude, uses
the exact posterior (default floor 0), and propagates mode probabilities at
prediction. The features (filter-state projections) and `imm_dominant_mode`
therefore changed. The kinematic labels, the schema (13 floats per `feature`)
and the 442-row count did not. Any checkpoint trained on the earlier sample is
invalid for the current tracker. The stub ONNX model is unchanged.
Refreshed 2026-12-23 after the EKF gain solve moved to a Cholesky
factorisation: features changed by at most 1e-10 relative, and nothing else
changed.
