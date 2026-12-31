#!/usr/bin/env python3
# /// script
# requires-python = "==3.10.*"
# dependencies = [
#   "nuscenes-devkit==1.2.0",
#   "motmetrics==1.4.0",
#   "numpy==1.26.4",
#   "pandas==2.2.3",
#   "scipy==1.13.1",
#   "trackeval @ git+https://github.com/JonathonLuiten/TrackEval@12c8791b303e0a0b50f753af204249e622d0281a",
# ]
# ///
"""Golden-fixture generator for `test-data/golden/evaluation/identity-amota.json`:
reference values for IDF1, AMOTA and AMOTP. MANUAL-ONLY, never runs in CI.

Regenerate from the repository root with:

    uv run python/scripts/gen_identity_amota_fixtures.py

IDF1 comes from TrackEval's `Identity` metric, AMOTA and AMOTP from the
nuScenes devkit's `TrackingEvaluation`, at the versions pinned above. The
sequences are made up here; no data of either project is used. The Rust tests
only read the JSON file, so CI does not need this script.
"""

import json
import math
import random
from pathlib import Path

import numpy as np

# TrackEval still uses the aliases that NumPy 1.24 removed.
np.int, np.float = int, float

import nuscenes.eval.tracking.data_classes as nuscenes_classes  # noqa: E402
from nuscenes.eval.common.utils import center_distance  # noqa: E402
from nuscenes.eval.tracking.algo import TrackingEvaluation  # noqa: E402
from nuscenes.eval.tracking.data_classes import TrackingBox  # noqa: E402
from trackeval.metrics.identity import Identity  # noqa: E402

# The devkit sets both when it reads its configuration file.
nuscenes_classes.TRACKING_NAMES = ["car"]
nuscenes_classes.TrackingMetricData.nelem = 40

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = REPO_ROOT / "test-data/golden/evaluation/identity-amota.json"

THRESHOLD = 2.0
# `configs/tracking_nips_2019.json` of the devkit.
WORST = {
    "amota": 0.0, "amotp": 2.0, "recall": 0.0, "motar": 0.0, "mota": 0.0,
    "motp": 2.0, "mt": 0.0, "ml": -1.0, "faf": 500, "gt": -1, "tp": 0.0,
    "fp": -1.0, "fn": -1.0, "ids": -1.0, "frag": -1.0, "tid": 20, "lgd": 20,
}  # fmt: skip


def boxes(objects, scores=None):
    return [
        TrackingBox(
            sample_token="",
            translation=(x, y, z),
            tracking_id=str(i),
            tracking_name="car",
            tracking_score=scores[i] if scores else -1.0,
        )
        for i, x, y, z in objects
    ]


def amota(frames, scores):
    gt = {"scene": {k: boxes(g) for k, (g, _) in enumerate(frames)}}
    pred = {"scene": {k: boxes(t, scores) for k, (_, t) in enumerate(frames)}}
    data = TrackingEvaluation(
        gt, pred, "car", center_distance, THRESHOLD, 0.1, 40, WORST, verbose=False
    ).accumulate()
    out = []
    # The averages of `TrackingEval.evaluate`, which itself needs the dataset.
    for metric, worst in (("motar", "amota"), ("motp", "amotp")):
        values = np.array(data.get_metric(metric), dtype=float)
        values[np.isnan(values)] = WORST[worst]
        out.append(float(np.mean(values)))
    thresholds = np.array(data.confidence, dtype=float)
    reached = thresholds[~np.isnan(thresholds)]
    return {
        "amota": out[0],
        "amotp": out[1],
        "reached_points": len(reached),
        "score_thresholds": len(np.unique(reached)),
    }


def identity(frames):
    gt_ids = sorted({o[0] for g, _ in frames for o in g})
    tr_ids = sorted({o[0] for _, t in frames for o in t})
    data = {
        "num_gt_ids": len(gt_ids),
        "num_tracker_ids": len(tr_ids),
        "num_gt_dets": sum(len(g) for g, _ in frames),
        "num_tracker_dets": sum(len(t) for _, t in frames),
        "gt_ids": [np.array([gt_ids.index(o[0]) for o in g], int) for g, _ in frames],
        "tracker_ids": [np.array([tr_ids.index(o[0]) for o in t], int) for _, t in frames],
        # `Identity` accepts a similarity of at least 0.5; thresh a distance below 2 m.
        "similarity_scores": [
            np.array([[float(math.dist(a[1:], b[1:]) < THRESHOLD) for b in t] for a in g]).reshape(
                len(g), len(t)
            )
            for g, t in frames
        ],
    }
    res = Identity({"PRINT_CONFIG": False}).eval_sequence(data)
    out = {k.lower(): int(res[k]) for k in ("IDTP", "IDFN", "IDFP")}
    out["idf1"] = float(res["IDF1"])
    return out


def at(i, x, y=0.0, z=0.0):
    return [i, round(x, 3), round(y, 3), round(z, 3)]


def hand_made():
    """Cases with values that can be derived by hand."""
    n = range(100)
    yield "fragments", [([at(1, k)], [at(10 + (k >= 40) + (k >= 70), k)]) for k in n], {}
    yield (
        "swap",
        [([at(1, k), at(2, k, 50)], [at(10 + (k >= 50), k), at(11 - (k >= 50), k, 50)]) for k in n],
        {},
    )
    # Overlaps: A-X 5, A-Y 4, B-X 4. The largest single overlap is a trap.
    yield (
        "largest_overlap_first_is_wrong",
        [([at(1, 0)], [at(10, 0)])] * 5 + [([at(1, 0), at(2, 50)], [at(11, 0), at(10, 50)])] * 4,
        {},
    )
    yield (
        "misses_and_false_track",
        [([at(1, k)], [at(10, k)] * (k % 5 != 0) + [at(99, k, 30)] * (k % 4 == 0)) for k in n],
        {10: 0.7, 99: 0.4},
    )
    yield (
        "low_score_false_track",
        [
            ([at(1, 0), at(2, 100)], [at(9, 0.5)] + [at(8, 100.5)] * (k >= 20) + [at(7, 50)])
            for k in n
        ],
        {9: 0.9, 8: 0.6, 7: 0.2},
    )
    yield (
        "high_score_false_track",
        [([at(1, 0), at(2, 100)], [at(9, 0.5), at(8, 100.5), at(7, 50)]) for _ in n],
        {9: 0.9, 8: 0.6, 7: 0.95},
    )
    yield "equal_scores", [([at(1, 0)], [at(9, 0.5)] * (k >= 5)) for k in n], {}
    yield "ten_successive_tracks", [([at(1, 0)], [at(10 + k // 10, 0.5)]) for k in n], {}
    # Track 11 is closer from the second frame on, but track 10 stays valid.
    yield (
        "previous_match_is_kept",
        [([at(1, 0)], [at(10, 0.5 if k == 0 else 1.5), at(11, 1.0 if k == 0 else 0.1)]) for k in n],
        {10: 0.8, 11: 0.5},
    )
    # Two pairs of 1.2 m and 1.91 m win over one pair at 0 m.
    yield (
        "most_pairs_first",
        [([at(1, 0), at(2, 1.2)], [at(10, 1.2), at(11, 1.0, 1.9)]) for _ in n],
        {10: 0.8, 11: 0.5},
    )
    # The target is away in the second half; the track goes on.
    yield "target_leaves", [([at(1, 0)] * (k < 50), [at(10, 0)]) for k in n], {}
    yield (
        "more_false_tracks_than_matches",
        [([at(1, 0)], [at(10, 0), at(11, 50), at(12, 100), at(13, 150)]) for _ in n],
        {},
    )
    yield "nothing_close", [([at(1, 0)], [at(10, 30)]) for _ in n], {}
    yield "ground_plane_only", [([at(1, 0)], [at(10, 0.5, 0, 5)]) for _ in n], {}


def random_scene(seed):
    """Targets that wander among each other, with every kind of tracking error."""
    rng = random.Random(seed)
    targets = {i: [rng.uniform(0, 8), rng.uniform(0, 8)] for i in range(1, 6)}
    owner = {i: 100 + i for i in targets}
    clutter = {900 + i: [rng.uniform(0, 8), rng.uniform(0, 8)] for i in range(3)}
    next_id, frames, seen = 200, [], set()
    for _ in range(30):
        for p in [*targets.values(), *clutter.values()]:
            p[0] += rng.gauss(0, 0.6)
            p[1] += rng.gauss(0, 0.6)
        if rng.random() < 0.15:
            a, b = rng.sample(sorted(targets), 2)
            owner[a], owner[b] = owner[b], owner[a]
        if rng.random() < 0.15:
            owner[rng.choice(sorted(targets))] = next_id
            next_id += 1
        gt = [at(i, *p, 1.0) for i, p in targets.items() if rng.random() < 0.95]
        tracks = [
            at(owner[i], p[0] + rng.gauss(0, 0.5), p[1] + rng.gauss(0, 0.5), 1.4)
            for i, p in targets.items()
            if rng.random() < 0.8
        ]
        tracks += [at(i, *p, 1.0) for i, p in clutter.items() if rng.random() < 0.6]
        seen |= {t[0] for t in tracks}
        frames.append((gt, tracks))
    # Half of the scenes use few different scores, so that tracks tie.
    grid = 4 if seed % 2 else 1000
    return frames, {i: rng.randint(1, grid) / grid for i in sorted(seen)}


def main():
    cases = [*hand_made()]
    cases += [(f"random_{s}", *random_scene(s)) for s in range(12)]
    out = []
    for name, frames, scores in cases:
        ids = {o[0] for _, t in frames for o in t}
        scores = {i: scores.get(i, 1.0) for i in sorted(ids)}
        out.append(
            {
                "name": name,
                "frames": [{"gt": g, "tracks": t} for g, t in frames],
                "scores": sorted(scores.items()),
                "identity": identity(frames),
                "nuscenes": amota(frames, scores),
            }
        )
        print(name, out[-1]["identity"], out[-1]["nuscenes"])
    header = {
        "generator": "python/scripts/gen_identity_amota_fixtures.py",
        "identity": "TrackEval 12c8791b303e0a0b50f753af204249e622d0281a, metrics/identity.py",
        "nuscenes": "nuscenes-devkit 1.2.0, eval/tracking/algo.py, with motmetrics 1.4.0",
        "distance_threshold_m": THRESHOLD,
    }
    lines = ",\n".join(json.dumps(c, separators=(",", ":")) for c in out)
    text = json.dumps(header, indent=1)[:-2] + f',\n "cases": [\n{lines}\n]\n}}\n'
    json.loads(text)
    OUTPUT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
