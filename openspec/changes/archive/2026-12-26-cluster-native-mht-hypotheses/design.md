# Design

## Context

See proposal.md, "Why". The tree of `rebuild-native-mht-hypothesis-history` keeps one ranked list of hypotheses for the whole scene (`crates/thresh-association/src/mht/tree.rs`). Its MD2 records the limit of about ten targets and names clustering as a separate change.

**What the code already gives us.**
- A hypothesis (`Leaf`) holds its current tracks and one `ScanRecord` per uncommitted scan. A record names every track that existed before the scan, what happened to it, and the label of every other detection.
- Hypotheses that agree on a track's history hold the same `Rc` state. Equal history and equal address go together.
- Every score term belongs to one track in one scan, or to one unassigned detection.

**Evidence labels.** The prototype was throwaway code and is not committed. Every number needed later is restated here. All measurements are from an Apple A18 Pro that was also doing other work.

| Label | Source |
|---|---|
| **[P]** | A prototype of this design with the tracker's real Kalman filter and class heads: 40 scans, 5 m noise, gate 50, λ_FA = 1e-6 and λ_B = 1e-7 per m³, N = 3, k = 50, seeds 42, 1 and 2, targets in a line. |
| **[C]** | A comparison of that prototype with `MhtTree`, without a hypothesis limit, on 3,000 generated scenes (Decision 2). |
| **[R]** | The exhaustive reference, run on the three new fixtures. |

**Prototype results [P].** Scan at which all targets were confirmed, for the three seeds, and the median time per scan:

| Scene | One list | Clustered |
|---|---|---|
| 10 Unknown, 200 m | 14, 17, 15; 0.4 ms | 4, 7, 7; 1.9 ms |
| 50 Unknown, 400 m | never, 13 to 15 of 50 after 40 scans; 0.8 ms | 7, 8, 7; 2.8 ms |
| 50 Aircraft, 200 m | never, 30 to 33 of 50; 0.9 ms | 4, 4, 6; 6.4 ms, longest scan 57 ms |
| 100 Aircraft, 400 m | never, 30 to 35 of 100; 1.5 ms | 4, 6, 4; 21 ms, longest scan 36 ms |
| 20 Aircraft, 400 m, 8 false alarms per scan | 24, 24, 24; 0.6 ms | 4, 3, 4; 2.8 ms |
| 50 Aircraft, 400 m, 20 false alarms per scan | never, 26 to 31 of 50; 1.0 ms | 5, 6, 4; 12 ms, longest scan 22 ms |
| 10 Unknown, 20 m | never, 3 to 5 of 10 after 40 scans; 0.5 ms | never, 4 to 5 of 10; 0.9 ms |

- Hungarian association confirmed all targets at scan 3 in every one of these scenes except the last.
- With the tracker switched to the prototype, all 14 tests of `mht_tracker` passed unedited in 7 s (debug build), and all 128 unit tests of `thresh-tracker` passed after changing only how they reach the lists.
- The existing bench scene, 10 targets 20 m apart among 10 false alarms with k = 100, took a median of 3.6 ms per scan, against 0.7 ms for the single list at the same load.

## Goals / Non-Goals

**Goals:**
- Separate targets do not compete for the hypothesis limit.
- Without a limit, clustering changes nothing. This is argued in Decision 2 and tested.
- `MhtTree` stays as it is and serves as the reference for the clustered form.

**Non-Goals:**
- Helping one tight group of targets. It is one cluster and one list.
- Splitting a cluster further by approximation, for example by cutting unlikely links.
- Processing clusters in parallel. Track states are shared through `Rc`.
- An upper bound on the time per scan.

## Decisions

### 1. A cluster and its life

A **cluster** is a ranked list of hypotheses about a set of tracks and of detections in the window (the uncommitted scans). A **global hypothesis** is one hypothesis from every cluster. The lists are never multiplied out.

`MhtForest::step` processes scan t in these phases:

1. **Predict and gate** every distinct track state of all clusters once.
2. **Group.** Clusters whose gates contain the same detection form a group with that detection. This looks at the track states of every kept hypothesis, not only of the best. A detection in no gate forms a group alone.
3. **Merge** the lists of a group into its k best combinations. A group with one cluster keeps its list as it is. A detection alone starts from one empty hypothesis.
4. **Advance** the group as `MhtTree` does today: best child of each parent, commitment of scan t − N, exact k-best, new leaves.
5. **Split** the result into the components that its kept decisions link.
6. **Join** the committed parts of all groups into one `ScanRecord` for the scene.

**Interface.** Names may change during implementation. The information may not.

```rust
/// One independent group. `leaves()` is ranked, best first, and never empty.
pub struct MhtCluster<S> { /* leaves: Vec<Leaf<S>> */ }

impl<S> MhtForest<S> {
    /// Every prior track starts a cluster of its own, as `Prior(0)`, `Prior(1)`, ...
    pub fn new(config: MhtTreeConfig, initial: Vec<S>) -> Result<Self, String>;
    /// Returns the committed scan of the whole scene: `Some` for every t > N.
    pub fn step<M: TrackModel<State = S>>(
        &mut self, model: &M, detections: &[M::Detection], gate: Option<f64>,
    ) -> Option<ScanRecord<S>>;
    pub fn clusters(&self) -> &[MhtCluster<S>];
    /// Number of scans processed.
    pub fn scan(&self) -> usize;
    /// Sum of the terms of all committed scans.
    pub fn committed_score(&self) -> f64;
    pub fn edit_track(&mut self, key: TrackKey, f: impl FnMut(&S) -> S) -> bool;
}
// TrackRecord gains `score: f64`, what the event added to the score.
```

- **Score of a cluster's hypothesis.** It is the sum of the terms in its window. The committed terms are the same for all hypotheses and move to `committed_score()`. Scores of clusters then stay comparable and additive however old the clusters are. The score of a global hypothesis is `committed_score()` plus the sum over the clusters. In `MhtTree`, `Leaf::score` stays cumulative.
- **Shared scan code.** `ScanWork` moves to `mht/scan.rs`. It holds the predictions, gates, births and outcomes of one scan for any number of lists, and advances one list with a subset of the detections. `MhtTree::step` calls it once with everything.
- **Files.** `mht/cluster.rs` holds merging and splitting as functions on lists. `mht/forest.rs` holds the type. The union-find helpers of `jpda.rs` (`find_root`, `union_sets`) become `pub(crate)` and are reused.
- **Addresses.** `ScanWork` finds a state's prediction by its address. The lists from before the scan must therefore stay alive until every group has advanced.
- *Alternative:* track-oriented MHT, which stores one tree per track and searches for global hypotheses at every scan. Rejected: it would replace the verified tree, and the archived change `jpda-mht-association` excluded it.

### 2. Clustering is exact without a hypothesis limit

**Claim.** With `k_best = None`, the combinations of the clusters are exactly the hypotheses of `MhtTree`, with the same scores and the same committed decisions, for every N. Where the best score is tied, the two may commit different members of the tie.

**What makes a hypothesis feasible.** Fix the decisions committed so far.
- **F1.** Each assignment is inside the gate of the state that this track's own history gives. No other track matters.
- **F2.** Each detection is assigned to at most one track, or has one label. A new track needs a usable detection and λ_B > 0.
- **F3.** A born track exists exactly when its detection has the label "new track". It leaves when its own history retires it.

**Step 1: the single list is complete.** After each scan, `MhtTree` holds every feasible hypothesis that agrees with the committed decisions. Every child is generated, and commitment removes only those that disagree.

**Step 2: splitting loses and adds nothing.** Let K be such a complete list, split by the links that occur in K.
- Every hypothesis in K is a combination of its own parts.
- Conversely, take a part from any hypothesis for each component and combine them:
  - F1 and F3 hold, because a track's whole uncommitted history lies in one component, together with every detection it uses and with the detection it was born from.
  - F2 holds, because a detection can be used only by tracks of its own component. A link to any other track would have joined the two.
  - The combination agrees with the committed decisions, because every part does.
- So the combination is feasible, and by step 1 it is in K.

**Step 3: groups advance independently.** Assume that the combinations of the clusters are the complete list before the scan.
- If a track in some kept hypothesis has a detection in its gate, grouping put the two in one group. No assignment is feasible across groups.
- F2 for the new detections is therefore checked inside each group. The children of a combination are the combinations of the children of its groups.
- Merging without a limit takes all combinations and changes nothing.

**Step 4: scores add up.** Each term depends on the history of one track or on one detection, so a hypothesis scores `committed + Σ clusters`. The best combination consists of the best hypothesis of each group.

**Step 5: commitment per group is commitment for the scene.**
- `MhtTree` commits the record of scan t − N of the best child's parent. By step 4 the best child is the combination of the groups' best children, so its record is the union of the records that the groups commit.
- Tracks and detections of different groups differ. A combination therefore agrees with the union exactly when each part agrees with its own group. Both forms remove the same hypotheses.
- A group without a record for scan t − N has no track or detection in that scan, so it has nothing to decide and removes nothing.

Steps 2 to 5 carry the assumption of step 3 from one scan to the next. It holds at the start: one list with one hypothesis, split into one cluster per prior track. ∎

**Limits of the argument.** It is about real numbers. Rounding can decide between scores that are equal on paper. Values whose sums overflow are treated in Decision 5.

**Checked [C].** 3,000 scenes with 0 to 3 prior tracks, up to 3 detections per scan, λ_B ∈ {0, 0.002, 0.03}, λ_FA = 0.02, gate 9, tracks retiring after 1 to 3 misses, NaN detections, empty scans and edited tracks, at N = 1, 2, 3 and without N-scan pruning. After each of 18,626 scans, histories, current tracks and scores were equal (largest difference 2.1e-14), and so were all committed decisions. In 12,915 of those scans, hypotheses held different numbers of tracks. 71 scenes were stopped at 40,000 hypotheses. The comparison left out one defect of the prototype: it returned nothing, instead of an empty record, for a committed scan without tracks and detections.

### 3. The cases that could break it

| Case | What happens | Checked by task |
|---|---|---|
| **Birth inside the window** | The label "new track" links the detection and its track, also in hypotheses that call the detection a false alarm. Track and detection stay together until the scan is committed. | 1.1, 4.2 |
| **Track retires in some hypotheses only** | The records of its past keep it in the cluster, so its earlier misses and hits still count. The hypotheses that retired it differ from the others by those records. | 4.2 |
| **Track retired in every hypothesis** | The cluster holds its records until they are committed, and then disappears. The ID retires when no hypothesis of any cluster holds the track. | 3.3, 5.1 |
| **Prior tracks** | Each starts as a cluster with one hypothesis, no records and score 0. | 4.1 |
| **Unusable detection** | It is in no gate and cannot start a track. It forms a cluster with the single hypothesis "false alarm", which adds 0, and leaves when committed. | 3.3, 4.2 |
| **False alarm in every hypothesis** | The same. It is linked to nothing, so it holds no tracks together, but it stays in a cluster until its scan is committed: the committed record must name it. | 3.2 |
| **Empty scan** | Every cluster advances and every track is missed. The window moves on. A scene without clusters still commits, with an empty record. | 3.3, 4.2 |
| **`n_scan` = None** | Nothing is committed, so clusters only merge and never disappear. Storage grows, as documented for `MhtTree`. | 4.1 |
| **`k_best` = None** | A merge takes every combination. Only for very small scenes, as today. | 4.1 |
| **Windows that start at different scans** | Records are joined by scan number. The younger part has no decision at the older scans. After a scan, every record in every window is newer than t − N, and all hypotheses of one list cover the same scans. | 1.1, 3.1 |
| **Ties** | Equal scores are ordered by position in the list, which is repeatable but arbitrary, and not the order that `MhtTree` finds. After a tied commitment the two forms can continue differently. | 4.2, 4.3 |
| **`edit_track`** | A track is in one cluster only. All its current states change, once per distinct state. Records keep theirs. Equal histories still share one state afterwards. | 4.2 |
| **NIS statistics** | The committed part comes from the joined record that `step` returns, the open part from the windows of the best hypothesis of every cluster. A split keeps the records of the retired tracks, so no update is lost. | 5.1 |
| **NIS reset** | Records are compared with `MhtForest::scan()`. The newest record of a window does not serve any more, because a scene can have no cluster. | 5.1 |
| **Bounded storage** | At most k × N records per cluster. Every cluster contains a track or a detection of the window, so their number is bounded as well. | 3.3 |
| **Repeatability** | Maps are only looked up, never iterated. Groups, components and equal scores keep the order of first appearance. Each detection still takes one ID per scan. | 4.3 |

### 4. What the hypothesis limit does

**Merging.** The merged list holds the k best combinations, found exactly:
- Two ranked lists are combined pair by pair. Pair (i, j), counted from 1, has at least i·j − 1 pairs that score no lower. It is needed only if i·j ≤ k.
- More lists are folded in one after another. A combination outside the k best of the first lists cannot be among the k best of all, because the k combinations before it can be completed in the same way.

This selection comes before the scan is expanded, so a merge can drop a parent whose child would have been kept. The best combination always survives. Selecting after the expansion would need the children of up to k^m parents. The requirement "Order of pruning within a scan" states this.

**Splitting.** After pruning, the list of a cluster is no longer complete, and its parts can combine to hypotheses that it did not hold.
- They are feasible and agree with the committed decisions. The second half of step 2 uses only what the links guarantee; completeness was needed only to conclude that the combination was already in the list.
- Their scores are right, because terms do not depend on other tracks.
- The best one can score higher than the best of the list before the split. It is then the one reported. It cannot contradict a commitment.

**No promise of a better score.** In 2,000 crowded generated scenes of 8 scans with k = 2, 3, 5 or 8, the final best score was the same in 1,976, higher with clusters in 19 and lower in 5. What clustering changes is the size of the scene that a limit can serve.

### 5. Numerics

- Scores are compared with `total_cmp`, as in the tree.
- A merged combination whose score is not finite is dropped. The best combination is always finite: each list's best scores at least as much as missing every track since it was best before, and positive terms are below 710 each.
- After every scan, a cluster's scores are summed again from the records of its window. Rounding errors do not accumulate with time.
- Hypotheses whose parts have the same decisions have the same terms, so it does not matter which one a split keeps.

### 6. The tracker

- `Hypotheses` in `crates/thresh-tracker/src/mht.rs` holds an `MhtForest`. The report is the tracks of the best hypothesis of every cluster, sorted by ID.
- Histories, `edit_track` and ID retirement look at the hypotheses of all clusters.
- Unit tests in that file that read the tree's leaves need another accessor. Their assertions do not change. The tests in `tests/mht_tracker.rs` are not edited, except for comments that say that one list covers the scene.

### 7. Time budget

Median per scan in a release build on the maintainer's machine, N = 3:

| Scene | Prototype | Budget |
|---|---|---|
| Existing bench: 10 Unknown, 20 m, 10 false alarms, k = 100 | 3.6 ms | 10 ms, unchanged |
| New bench: 50 Aircraft, 400 m, 20 false alarms, k = 50 | 12 ms | 20 ms |
| `MhtTree` benches with about 20 and 50 detections, k = 100 | 0.6 and 1.1 ms | 10 ms, unchanged |

**Gating costs (states of all clusters) × (all detections).** With one list, the hypothesis limit also kept the number of distinct states low. With clusters it grows with the number of targets, and nearly every pair is far apart. `ScanModel` therefore first tests single components of the residual r: `rᵀS⁻¹r ≥ rᵢ² / Sᵢᵢ`, so `rᵢ² > gate · Sᵢᵢ` for one i decides that the detection is outside, without an allocation or a solve. A relative margin of 1e-9 keeps rounding from rejecting a detection on the gate. A unit test compares the gated detections with and without the test. 480 short runs of the tracker (four classes, gates of 9, 50 and infinity, k = 3 and 50) reported bit for bit the same tracks and innovation statistics before and after.

**Measured with the finished tracker** on an Apple A18 Pro, on battery. Medians of single scans over repeated runs. "Before" is without the test of single components and on a machine with other work running (load averages from 5 to 27 on six cores); "after" is with it, at load averages of 3 to 4:

| Scene | Before | After | Budget |
|---|---|---|---|
| Existing bench | 1.3, 1.5, 1.5, 1.8, 2.2, 2.2, 2.9 ms | 1.1, 1.1, 1.1 ms | met |
| New bench, all 50 targets confirmed in the median scan | 7.0, 9.8, 11.0, 14.5, 17.1 ms; 20.7, 24.1, 28.0 ms at load averages of 19 to 48 | 3.4, 3.4, 3.4 ms | met after; before, exceeded at the highest loads |

Both versions at the same load, 40 scans and four seeds, median CPU time per scan with k = 50: 50 Aircraft with 20 false alarms 6.1 → 3.3 ms, 100 Aircraft 12.5 → 5.9 ms, 200 Aircraft 42 → 13 ms, 100 Aircraft with 100 false alarms 27 → 8.4 ms.

| Scene | Medians | Budget |
|---|---|---|
| `MhtTree`, about 20, 50 and 100 detections | 1.1, 1.7, 3.2 ms and 1.3, 2.5, 4.0 ms | met |

- The longest single scan was 2.2 ms for the existing bench and 5.1 ms for the new one in the runs "after". The runs "before" had outliers of up to 0.7 s (1.3 s for `MhtTree`). The machine entered sleep during several of the runs, so these say nothing about the code.
- The new bench uses one false-alarm box over the whole line, detections at every scan and ten untimed scans.
- 20 ms leaves room for a loaded machine: medians of the existing bench ranged from 0.7 to 1.6 ms with the load. It is 2% of a one-second scan interval.
- The budgets are measured with Criterion and recorded. They are not a CI gate, because shared runners are too noisy.
- Two counts are checked in tests: one prediction per distinct track state per scan over all clusters, and at most H + k·M assignment solutions for a group with H parents and M detections.
- The production code should not copy a list that needs no merge, nor rebuild the records of a cluster that does not split. The prototype did both.

### 8. Tests

- **Three reference fixtures [R].** They use the scalar model with gate 9 and join the existing fixtures as C7, C8 and C9. The counts per depth are in the spec. "Lists" gives the lengths that a clustered tree must have:

  | Fixture | N | Lists after each scan | Final best score |
  |---|---|---|---|
  | C7, two separate groups | none | 3+3, 9+7, 51+13 | −6.10255984453131 |
  | | 1 | 3+3, 3+3, 5+2+1 | −9.233056236937884 |
  | | 2 | 3+3, 9+7, 17+2+2 | −6.10255984453131 |
  | C8, meeting groups | none | 2+2, 8, 32, 128 | 5.523444978599803 |
  | | 1 | 2+2, 1+1+1, 2+2, 2+2 | 5.523444978599803 |
  | | 2 | 2+2, 8, 2+2+1, 4+4 | 5.523444978599803 |
  | C9, joining birth | none | 3, 10+2, 84, 940, 14447 | 17.47698432362521 |
  | | 1 | 3, 3+2, 3, 3+2, 3+3 | 16.34296862824796 |
  | | 2 | 3, 10+2, 23, 42, 115 | 17.47698432362521 |

  A list of 1 is a detection that is a false alarm in every hypothesis. No best history is tied: the smallest lead of a best history is 0.044 (C7, N = 1). The list lengths come from the prototype; the counts and scores come from the reference.
- **Generated scenes** compare `MhtForest` with `MhtTree` without a limit (Decision 2). They also count merges, splits, births and one-sided retirements, so that they cannot pass without exercising them.
- **With a limit**, every combination of the lists is looked up in the exhaustive enumeration.

### 9. Scenarios and the tests that cover them

Test targets: **conf** is `mht_conformance`, **unit** the unit tests of `thresh-association` under `mht::`, **tracker** is `mht_tracker`.

| Scenario | Tests |
|---|---|
| Two distant groups have separate lists | conf `clustered::c7_groups_never_share_a_list` |
| A rival hypothesis links two clusters | conf `clustered::c8_groups_meet_and_separate` |
| Clusters of different age merge | conf `clustered::c9_clusters_of_different_age_merge` |
| Merging under a limit is exact | unit `cluster::a_merge_keeps_the_best_of_all_combinations`; that a scan applies the limit: unit `forest::merged_lists_are_limited_before_the_scan_is_expanded` |
| Groups separate once their shared detection is committed | conf `clustered::c8_groups_meet_and_separate` |
| Detection that every hypothesis calls a false alarm | unit `cluster::a_false_alarm_in_every_hypothesis_becomes_a_part_of_its_own`, `forest::a_cluster_disappears_when_its_last_decision_is_committed` |
| Conformance with the exhaustive reference | conf `clustered::clusters_conform_for_c1_to_c5_at_each_depth`, `..._for_c6_...`, `..._for_the_crossing_fixture_...`, and the three tests of C7 to C9 |
| Agreement with the single list on generated scenes | conf `generated::clusters_agree_with_one_list_at_depth_1`, `_2`, `_3` and `..._without_n_scan_pruning` |
| Represented hypotheses are feasible | conf `generated::hypotheses_kept_under_a_limit_are_in_the_full_enumeration` |
| Fifty targets appear together | tracker `fifty_targets_that_appear_together_are_all_confirmed` |
| Twenty targets in clutter | tracker `twenty_targets_in_clutter_are_all_confirmed` |
| Expanding hypotheses at a new scan | unit `kbest::k_best_children_equal_full_enumeration_for_every_k`, `tree::each_scan_adds_the_recorded_terms_to_the_score_of_the_parent` |
| Retaining top 50 hypotheses | conf `crossing_fixture_keeps_the_50_best_of_650_children`; storage: unit `tree::storage_is_released_when_tracks_are_born_and_retired` |
| N-scan pruning precedes k-best pruning | conf `c2_applies_n_scan_pruning_before_the_limit` |
| A small limit can lose the best history | conf `c1_with_a_small_limit_can_lose_the_best_history` |
| Agreement with full enumeration | conf `kept_scores_equal_the_highest_of_the_full_enumeration` |
| Repeated runs agree | conf `repeated_runs_of_c4_are_identical_despite_ties`, tracker `clutter_scene_is_repeatable_apart_from_id_values` |
| Repeated runs with merging and splitting clusters agree | conf `generated::repeated_runs_give_the_same_clusters_in_the_same_order` |
| Storage does not grow with time | unit `forest::storage_does_not_grow_with_time`, `tree::storage_does_not_grow_with_time` |
| The hypothesis limit covers every first-scan birth | unit `tree::a_limit_of_one_more_than_the_detections_keeps_every_first_scan_birth` |
| A small limit covers the first scan of a large scene | unit `forest::a_limit_of_two_covers_every_birth_of_a_first_scan` |

## Decisions for the maintainer to confirm

These were taken so that the work could start. The maintainer confirmed all three on 2026-12-26, before #187 was merged.

### CD1. `k_best` limits each cluster, not the scene

- **Taken:** each cluster keeps up to `k_best` hypotheses.
- **Alternative:** share one limit among the clusters, for example by keeping the k best global hypotheses. Not chosen: unrelated targets would compete again, which is the limit this change removes. Storage would be bounded for the scene and not per cluster.
- **Consequence:** time and memory grow with the number of clusters. A scene with 50 separate targets can hold 50 lists.
- **Consequence:** more tracks on false alarms are confirmed in dense clutter at the same settings, because births of different clusters no longer displace each other. With one Aircraft among 45 false alarms per scan in 500 × 500 × 100 m, k = 50 and λ_B = 0.1 λ_FA, 0.65 confirmed tracks on average were more than 50 m from the target, against 0.45 with one list (60 seeds, paired difference 0.20 ± 0.03). One list does the same as its limit grows: 0.63 at k = 100 and 0.78 at k = 400. With λ_B = 0.01 λ_FA the clustered tracker had 0.13.

### CD2. The tracker always clusters

- **Taken:** no switch, and `AssociationStrategy::Mht` keeps its fields.
- **Alternative:** a parameter that selects one list. Not chosen: without a limit the two forms agree, and with a limit one list is what fails above ten targets. A switch would double what has to be tested and documented.
- **Consequence:** results of existing MHT configurations change where the limit is reached. `MhtTree` remains available in `thresh-association` for anyone who needs one list.

### CD3. Clusters split on kept decisions, not on gates

- **Taken:** two tracks stay together only while a kept hypothesis gave each of them a detection that a chain of such decisions connects.
- **Alternative:** split when no gate contains detections of both. Not chosen: it is equally exact, but it holds clusters together for longer. The gates of young tracks are hundreds of metres wide, and most detections in them are never assigned in a hypothesis that survives.
- **Consequence:** after pruning, the clusters can represent hypotheses that one list had discarded (Decision 4).

## Risks / Trade-offs

- **[A large group is still one list]** Dense targets or clutter with wide gates can connect most of the scene. `k_best` must then exceed the detections that this group receives. → Documented with measured scenes. The result is about today's.
- **[A long line of young tracks is one group for a scan]** Unknown targets 400 m apart are linked through tracks that missed a scan, whose gate reaches about 460 m. 200 of them were one group at scans 3, 6, 9, 12 and 15, and were all confirmed only at scans 17 to 18; 400 at scans 28 to 32. At 1000 m, 400 were confirmed at scans 6 to 9. → Documented with these numbers. Between such scans the clusters separate again, because they split on kept decisions.
- **[A merge drops hypotheses]** Two lists of 50 become one of 50 → exact selection; the best survives; stated in the spec.
- **[Longest scans]** 57 ms was seen for 50 Aircraft 200 m apart [P], when many lists merged → recorded by the bench, documented, no bound promised.
- **[Changes in `tree.rs` alter `MhtTree`]** → Its tests, the conformance tests and the ranking reference pass unedited. The one allowed edit is a type signature.
- **[The generated-scene test proves too little]** → It counts what it exercised and requires minimum numbers. Two deliberate defects must make it fail (task 4.4).
- **[#176 is open]** It edits other live specs. → This change touches `mht-tracking` only. The trial archive is repeated before the archive pull request.

## Migration Plan

One pull request, then a separate archive pull request. Rollback: revert the pull request.

For callers of `AssociationStrategy::Mht`, nothing needs to change. A `k_best` chosen for the number of detections in the scene can be lowered to what one group needs. Code that builds a `TrackRecord` itself must set `score`.
