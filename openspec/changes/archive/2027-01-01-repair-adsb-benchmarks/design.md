# Design

## Context

See proposal.md, Why. MOTA of the committed seed, each cause corrected in turn (old fixtures, gate 500):

| Scenario | Before | Truth in ENU | Truth in ENU, same paths at 180 m/s |
|---|---|---|---|
| `adsb-single-flight` | -0.2333 | -0.2333 | 0.9667 |
| `adsb-tracon` | -0.9556 | 0.9333 to 0.9444 | 0.9667 to 0.9778 |

The ranges come from the hash map order: the four aircraft ended at one point, and the order of the truth decided the tie.

The single flight needs both corrections. A track is born with zero velocity and a spread of 31.6 m/s. At about 1580 m/s the third or fourth detection lies outside the gate of 500, just before the velocity estimate converges. The tracker holds aircraft up to 900 m/s with the same settings, so the fixture was wrong, not the tracker.

## Goals / Non-Goals

**Goals:** scores that describe the tracker; gates that fail for a broken pipeline, a mistuned filter and mixed-up aircraft.

**Non-Goals:** messy input to the runner (repeated reports, missing altitude, `dt` other than 1 s, heading interpolation across north); the birth velocity of the aircraft head; other scenarios. Those were found in the same investigation and need changes of their own.

## Decisions

### 1. Convert in the runner, not in `extract_ground_truth`

`extract_ground_truth` also feeds `AdsBDataset`, which declares the WGS84 frame, and it has no reference point. The runner converts truth and detections with one method, so they cannot drift apart. The units are now in the documentation of `extract_ground_truth` and `GroundTruthEntry`.

### 2. Flights from a generator in Rust

`thresh-synth` already has straight and turning segments and an ADS-B report generator. The module that builds the flights is part of the library, so a test can compare its output with the committed files. The files stay, so that the JSON path is still exercised. Values are rounded, so that the last digits of trigonometric functions do not differ between platforms.

### 3. Turns, crossings and shuffled detections

Straight, separated approaches test too little: in trials, with bounds set as in Decision 5, a process noise of 0.1 m/s² was caught on 65 of 100 noise seeds. With 3°/s turns onto final it was caught on all. Two level transits, each 1000 ft above an arrival, put a second detection inside the gate.

The files list the aircraft in the same order every second, and tracks are born in that order. The runner therefore shuffles the detections of each second, after the noise is added. Scores of `adsb-tracon` with a deliberately wrong association (`hungarian_assignment` replaced in a scratch copy), and runs out of 200 noise seeds that violate a baseline:

| Association | File order | Shuffled |
|---|---|---|
| Correct | 0.9778, 0 of 200 | 0.9778, 0 of 200 |
| By list position | 0.9778, 0 of 200 | -0.8296, 200 of 200 |
| First detection in the gate | 0.9778, 0 of 200 | -0.8296, 200 of 200 |
| Last detection in the gate | 0.9741, 200 of 200 | -0.8296, 200 of 200 |

Approaches are flown at 140 kt and transits at 250 kt.

### 4. Gate 50

500 is effectively no gate. 50 is what the orbital and ballistic scenarios use. A correct update exceeds it with a probability of 8e-11. At 16 that is 1e-3, which already caused ID switches in correct runs.

### 5. Baselines from noise seeds

MOTA and IDF1 floors follow the convention of the other scenarios: the score minus 0.15. For ANEES and ANIS the bounds are the range of a correct run over 200 noise seeds, widened by 0.15. `synth-cv-clean` widens the theoretical interval instead. That does not fit here: the tracks have more process noise than the aircraft need, so correct runs tend to lie below the interval. This run happens to meet it, but another noise sequence, for example after an update of `rand`, would often fail.

Runs that violate at least one baseline, over 200 noise seeds:

| Setting | `adsb-single-flight` | `adsb-tracon` |
|---|---|---|
| Correct | 0 | 0 |
| Process noise 0.1 m/s² | 200 | 200 |
| Process noise 50 m/s² | 50 | 198 |
| Gate 1 | 200 | 200 |

The committed seed of `adsb-tracon` catches all three, that of `adsb-single-flight` all but process noise 50. `calibrate_adsb_baselines`, an ignored test, prints these numbers.

## Risks / Trade-offs

- **Calibrated on macOS only.** → CI runs the scenarios on Linux; the margins are far larger than rounding differences.
- **The ranges include the seeds they are checked with,** so "0 of 200" for the correct run is true by construction. → The committed run uses one fixed seed, which is not among the 200.
- **A single aircraft cannot test association and sees little of too much process noise.** → `adsb-tracon` covers both.
- **Greedy instead of optimal assignment is hardly covered.** A greedy choice per track fails on the committed seed (IDF1 0.837, ANEES 3.20) but on none of the 200 others. Taking the smallest distances first gives the same scores as the optimal assignment. → Left to the unit tests of `thresh-association`.
- **The noise is white and there are no dropouts,** unlike real ADS-B. → Out of scope.
- **Matches count up to 500 m.** A time shift of one second (72 m) would not lower MOTA. → ANEES would see it; not tested.
