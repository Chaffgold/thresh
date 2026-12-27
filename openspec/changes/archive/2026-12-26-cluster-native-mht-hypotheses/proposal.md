# Proposal

## Why

`AssociationStrategy::Mht` works for about ten well-separated targets. One list of `k_best` hypotheses covers the whole scene, so the uncertainties of unrelated targets multiply and compete for the same places. With `k_best = 50`, ten targets of class Unknown that appear together 200 m apart are all confirmed only at scans 14 to 17, and of 50 targets 400 m apart only 13 to 15 are confirmed after 40 scans. Hungarian association confirms all of them at scan 3.

The first release shipped with this limit on purpose (`rebuild-native-mht-hypothesis-history`, MD2) and left clustering as its own change. This is that change.

## What Changes

- **One hypothesis list per independent group.** The scene is divided into clusters of tracks and uncommitted detections. Each cluster has its own ranked list. A hypothesis for the whole scene is one hypothesis from every cluster, and its score is the sum of theirs.
- **Clusters merge and split.** Clusters that compete for a detection are merged before the scan is processed. After the scan, a cluster falls apart into the groups that no kept decision links.
- **`k_best` limits each cluster, not the scene.** The parameter keeps its name and type. A scene of separate targets can now represent up to the product of the list lengths.
- **Same results where the limit plays no part.** Without a hypothesis limit, the clusters represent exactly the hypotheses, scores and committed decisions of one list for the scene. `design.md` gives the argument, and tests check it against the exhaustive reference.
- **A new type, `MhtForest`,** in `thresh_association::mht`, beside `MhtTree`. The two share the code that processes a scan. `MhtTree` keeps its behaviour: one list, the simplest form.
- **The tracker always clusters.** There is no switch.

No signature of the tracker changes. `TrackRecord`, which is not in a release yet, gains a field with the score of its event.

What does not change: Hungarian and JPDA association, birth states, the condition on the densities for starting a track, and the meaning of `n_scan`. One tight group of targets is one cluster, so ten Unknown targets 20 m apart gain nothing.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `mht-tracking`:
  - **Added:** "Independent hypothesis clusters", "Merging clusters", "Splitting clusters", "Clustering without a hypothesis limit", "Clustering under a hypothesis limit" and "Simultaneous separate targets".
  - **Modified:** "Hypothesis tree maintenance", "K-best pruning", "Order of pruning within a scan", "Exact k-best expansion", "Repeatable hypothesis ranking", "Bounded hypothesis storage" and "Hypothesis limit needed for track initiation". Each now says what applies per cluster.

`track-management` does not change. It refers to the reported hypothesis, which is still the highest-scoring one.

## Impact

- **Code:** `crates/thresh-association/src/mht/` (the scan code moves out of `tree.rs`, new clustering code), `crates/thresh-tracker/src/mht.rs`, and the rustdoc of `AssociationStrategy::Mht` in `crates/thresh-tracker/src/tracker.rs`.
- **Tests:** three new reference fixtures, clustered conformance in `mht_conformance`, two acceptance tests in `mht_tracker`, the native reference manifest, and one more bench case.
- **Docs:** `docs/native-reference-tests.md` and `CHANGELOG.md`.
- **Callers:** results under `AssociationStrategy::Mht` change when the hypothesis limit is reached. A `k_best` that was raised because of the number of detections in the scene can be lowered.
- **Time per scan:** higher, because more hypotheses are kept. In the prototype, 50 Aircraft among 20 false alarms took a median of 12 ms per scan, against 1 ms for the one list that lost about 20 of them.
- **Dependencies:** none. `Cargo.lock` does not change.
