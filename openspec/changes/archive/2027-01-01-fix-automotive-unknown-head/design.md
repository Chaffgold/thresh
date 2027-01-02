# Design

## Context

See proposal.md, Why. All nuScenes figures are from `eval-nuscenes` on `v1.0-mini`, 10 scenes, 2 m threshold.

**Cause, measured.** Before #133, `predict_single_model` used `ConstantVelocity::new(5.0)` for every track. Since then the constant-velocity path reads the head's `process_noise_sigma`.

| Setting | σ = 0: MOTA / ID switches | σ = 0.3 m: MOTA / ID switches |
|---|---|---|
| Last version before #133 | 0.9251 / 336 | not run |
| `develop` with 5 m/s² for every head | 0.9251 / 336 | 0.8484 / 1761 |
| `develop` | 0.8913 / 958 | 0.8465 / 1792 |
| `develop`, `Unknown` head at 5 m/s² | 0.9310 / 194 | 0.8844 / 1067 |

So the per-class values of the road heads are better than 5 m/s², and the aerospace `Unknown` head does the damage. Of the 958 switches, 895 are in one scene.

**Mechanism, inferred.** The gate of the aerospace head is wider than the spacing of cones and barriers, so neighbours take each other's detections. Individual switches were not traced. The unit test with a row of static objects shows the same effect.

#133 promised "zero behavior change for aircraft/UAV/automotive". Its test checked only that the heads use the constant-velocity model, not the noise, and no CI job runs nuScenes.

## Goals / Non-Goals

**Goals:** far fewer identity changes among unclassified road objects; an unclassified vehicle at motorway speed is still tracked; no change outside automotive trackers.

**Non-Goals:** the road-user heads; class-aware association; a nuScenes gate in CI; retuning the aerospace fallback head.

## Decisions

### 1. An automotive registry, not new values for the shared head

`HeadRegistry::automotive()` replaces only the `Unknown` head, and `new_automotive_enu` uses it. Changing `TrackHead::unknown()` instead (10 to 5 m/s²) fails the `synth-cv-clean` consistency gate (ANEES 3.75, bound 3.56) and two MHT tests, and helps less.

### 2. Keep the per-class process noise

Going back to 5 m/s² for automotive trackers restores the June numbers, but is worse than this change on every overall figure above and discards the tuning of the road heads.

### 3. Values: 2 m/s², position variance 4 m², speed variance 100 m²/s²

`Unknown` is the fallback for whatever a detector could not classify and for every detection of the classless `step`, so the maintainer chose values that also fit moving objects.

| Process noise, speed variance | σ = 0 | σ = 0.3 m | Fastest lone object held at 2 Hz | Accelerating at 5 m/s² from rest, frames covered (no noise) |
|---|---|---|---|---|
| **2 m/s², 100 (chosen)** | 0.9381 / 56 | 0.8928 / 895 | 40 m/s | 22 of 24 |
| 1 m/s², 100 | 0.9381 / 54 | 0.9027 / 710 | 40 m/s | 18 of 24 |
| 1 m/s², 25 | 0.9381 / 55 | 0.9047 / 675 | 25 m/s | 8 of 24 |
| 1 m/s², 4 | 0.9381 / 55 | 0.9059 / 656 | 10 m/s | 4 of 24 |

40 m/s is the highest speed in this comparison. With a gate of 16 and 0.5 m measurement noise the limit is about 43 m/s at 2 Hz, because the gate reaches 21.7 m from the first detection. The three unchosen rows were measured with a build that overrides the head values. All rows cover at most 22 of 24 frames, because a track is confirmed on its third hit.

### 4. Confirmation and deletion stay as they were

The head keeps the 3-of-5 confirmation and the 5-frame coast limit of the aerospace head.

## Risks / Trade-offs

- **The values were chosen on the ten scenes they are scored on,** and one scene holds most of the switches. → No held-out check was made; `trainval` would be one.
- **With 0.3 m noise, a tighter head has fewer switches** (656 to 710, against 895). → Accepted for the moving objects, see Decision 3.
- **Static objects still swap identities when they are close.** In the synthetic row, without noise, the chosen head swaps at 3.8 m and less, and with 0.3 m noise below 5 m. The head with 1 m/s² and speed variance 4 swaps only below 3 m without noise. → The aerospace head is worse at every spacing from 2 to 4 m without noise: for example 238 changes against 154 at 3 m, and 238 against none at 4 m. Association ignores the class.
- **Unclassified objects faster than about 43 m/s are not tracked at 2 Hz;** the old fallback followed 62 m/s. → Stated in the rustdoc and the changelog. With the car head's speed variance (225) the limit would be about 62 m/s, for 83 switches instead of 56 with ideal detections, and 863 instead of 895 with 0.3 m noise. Classed cars are not affected.
- **Hard manoeuvres can break the track of an unclassified vehicle.** Identity changes per run with 0.5 m noise, old and new fallback: braking at 5 m/s², 0.00 and 0.50 at 2 Hz, 0.12 and 2.19 at 10 Hz; turning at 8 m/s on a 12 m radius, 0.00 and 0.46 at 2 Hz. Braking at 2 to 3 m/s² at 2 Hz loses practically nothing. → The car head behaves the same. All tracks of the classless `step` are affected, but fed through it nuScenes mini still improves: 1626 to 78 switches with ideal detections, 3649 to 1050 with 0.3 m noise.
- **Callers of `new_automotive_enu` see different results,** also for classed objects near unclassified ones, because association ignores the class. → Stated in the rustdoc and the changelog. Setting `tracker.heads = HeadRegistry::default()` gives the old behaviour.
- **nuScenes still has no CI gate.** → The new unit tests guard this case only.
