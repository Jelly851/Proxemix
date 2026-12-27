"""Does the detector find the people a human annotated? — Grand Central.

The question this answers
-------------------------
Every accuracy number Proxemix has reported so far was either self-graded
(the plaza tiling calibration counted its own boxes) or measured on SALSA,
which is 18 people in a lab room. This module scores the detector against
**Grand Central Station**: 6,001 published 1920x1080 frames at a 20-frame
stride across 120,000 frames of concourse footage (80 minutes at the
dataset's stated 25 fps), carrying 456,410 pedestrian positions placed by
hand by Yi, Li and Wang for CVPR 2015. Median 76 annotated people per frame, up
to 289. Nothing about the number this prints comes from Proxemix's own
opinion of itself.

What the ground truth is, exactly — and what it is not
------------------------------------------------------
One annotation is a **head point** in pixels, not a box: verified by overlay
on frame 40000, the dots sit on the crown of the head. So a detection is
credited when the annotated head falls **inside** its box. There is no tuned
radius to argue with; see `MATCH_RULES` for the two rules reported side by
side.

The annotation is **walking pedestrians only**. Measured over all 12,675
multi-sample tracks: median speed 38.9 px/s, and only 13 tracks sit below
5 px/s. People standing still in the concourse are real and are *not*
labelled. Two consequences, and both are reported rather than hidden:

* **Recall is honest.** Of the people a human marked, how many did we find.
* **Precision is not measurable here.** A detection with no annotation under
  it is very often a real person who was standing still. This module counts
  those as `surplus_detections` and never as false positives. Precision
  belongs to SALSA, whose annotation is exhaustive.

Detection costs money; scoring does not
---------------------------------------
Two commands, deliberately split. `detect` spends (image endpoint, $2.50 per
1,000 calls) and writes every box to a cache keyed by the arm's full config.
`score` reads the cache and costs nothing, so the matching rule, the strata
and the confidence interval can all be re-cut for free, and so the whole
measurement can be re-run after every engine change by re-detecting only.

    py -m proxemix.gc_eval                      # self-test, no key, no network
    py -m proxemix.gc_eval plan --frames 200    # what it would cost, spends nothing
    py -m proxemix.gc_eval detect --frames 90 --arm grid4 --max-usd 4.0
    py -m proxemix.gc_eval score  --frames 90 --arm grid4
    py -m proxemix.gc_eval compare --frames 90 --arms baseline,grid2,grid4

The confidence interval is bootstrapped over **frames**, not over people:
76 people in one frame share that frame's lighting, crowding and camera
distance, so treating them as independent draws would print an interval
several times too narrow.

Citation the dataset's authors require
--------------------------------------
Shuai Yi, Hongsheng Li, Xiaogang Wang. *Understanding Pedestrian Behaviors
from Stationary Crowd Groups.* CVPR 2015.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

# --- where the data lives ----------------------------------------------------
# Outside OneDrive on purpose: 2.9 GB inside it would sync forever.
DEFAULT_GC_ROOT = os.environ.get("PROXEMIX_GC_ROOT",
                                 os.path.expanduser("~/proxemix-data/gc"))
CACHE_DIR = pathlib.Path("data/cache/gc_eval")
OUT_DIR = pathlib.Path("outputs/gc_eval")

FRAME_W, FRAME_H = 1920, 1080
NATIVE_FPS = 25.0
SAMPLE_STRIDE = 20             # the dataset's own stride: one frame per 0.8 s

# The head centre of a standing person sits roughly a fifteenth of their height
# below the top of a tight full-body box (head height is about 1/7.5 of stature,
# so its centre is about 1/15 down). Used only to break ties between boxes that
# both contain the point, never to decide whether a match is allowed.
HEAD_ANCHOR_FRAC = 0.07

# Two rules, both reported, so the headline number is not a knife edge.
#   inside    the annotated head point falls within the box. No free parameter.
#   inside10  the same with the box grown 10% in each direction, which forgives
#             a box that clips the crown of the head.
MATCH_RULES = {"inside": 0.0, "inside10": 0.10}
DEFAULT_RULE = "inside"


# --- ground truth ------------------------------------------------------------

def _annotation_dir(root):
    for name in ("Annotation", "annotation", "Annotations"):
        p = pathlib.Path(root) / name
        if p.is_dir():
            return p
    raise FileNotFoundError(f"no Annotation/ directory under {root}")


def _frame_dir(root):
    for name in ("Frame", "frame", "Frames"):
        p = pathlib.Path(root) / name
        if p.is_dir():
            return p
    raise FileNotFoundError(f"no Frame/ directory under {root}")


def load_annotations(root=DEFAULT_GC_ROOT, use_cache=True):
    """Every annotated head point as (track_id, frame, x, y).

    Reading 12,684 text files takes the better part of a minute, and this is
    called by every scoring run, so the parsed table is cached to one file
    keyed by the directory's file count and newest mtime.
    """
    adir = _annotation_dir(root)
    files = sorted(glob.glob(str(adir / "*.txt")))
    if not files:
        raise FileNotFoundError(f"no .txt annotation files under {adir}")

    stamp = hashlib.sha1(
        f"{len(files)}:{max(os.path.getmtime(f) for f in files):.0f}".encode()
    ).hexdigest()[:12]
    # Cached as .npz with allow_pickle off, not as a pickle: a cache file is
    # the kind of thing that gets copied between machines, and a pickle that
    # executes code on load is not worth the few seconds it saves.
    cache = CACHE_DIR / f"gt_{stamp}.npz"
    if use_cache and cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as z:
                return pd.DataFrame({"track_id": z["track_id"].astype(str),
                                     "frame": z["frame"].astype(int),
                                     "x": z["x"], "y": z["y"]})
        except Exception:
            pass                      # a corrupt cache is re-read, never fatal

    tid, fr, xs, ys = [], [], [], []
    for fp in files:
        name = os.path.splitext(os.path.basename(fp))[0]
        vals = np.loadtxt(fp)
        if vals.size == 0:
            continue
        vals = vals.reshape(-1, 3)
        tid.extend([name] * len(vals))
        xs.extend(vals[:, 0].tolist())
        ys.extend(vals[:, 1].tolist())
        fr.extend(np.rint(vals[:, 2]).astype(int).tolist())

    gt = pd.DataFrame({"track_id": tid, "frame": fr,
                       "x": np.asarray(xs, float), "y": np.asarray(ys, float)})
    gt = gt.sort_values(["frame", "track_id"]).reset_index(drop=True)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            np.savez_compressed(cache,
                                track_id=gt["track_id"].to_numpy().astype("U8"),
                                frame=gt["frame"].to_numpy(np.int64),
                                x=gt["x"].to_numpy(float),
                                y=gt["y"].to_numpy(float))
        except Exception:
            pass                      # an unwritable cache is slow, not broken
    return gt


def available_frames(root=DEFAULT_GC_ROOT):
    """{frame number: path} for every extracted JPG."""
    out = {}
    for p in glob.glob(str(_frame_dir(root) / "*.jpg")):
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            out[int(stem)] = p
        except ValueError:
            continue
    return out


def sample_frames(gt, frames_on_disk, n, offset=0):
    """`n` frames spread evenly across the hour, deterministic, annotated only.

    Evenly spread rather than the first n: the first n frames are one minute of
    one morning, and recall in a quiet minute is not recall in a rush. 260 of
    the 6,001 extracted frames carry no annotation at all (they cluster near
    the end of the hour) and are excluded here, since a frame with no ground
    truth can neither be passed nor failed.
    """
    usable = sorted(set(int(f) for f in gt["frame"].unique())
                    .intersection(frames_on_disk))
    if not usable:
        raise ValueError("no frame is both extracted and annotated")
    n = max(1, min(int(n), len(usable)))
    # Evenly spaced indices across the whole range, inclusive of both ends.
    idx = np.unique(np.rint(np.linspace(0, len(usable) - 1, n)).astype(int))
    idx = (idx + int(offset)) % len(usable)
    return sorted({usable[i] for i in idx})


# --- matching ----------------------------------------------------------------

def head_anchors(boxes):
    """(cx, y1 + HEAD_ANCHOR_FRAC*h) for an (N,4+) array of boxes."""
    b = np.asarray(boxes, float)
    if b.size == 0:
        return np.zeros((0, 2))
    cx = (b[:, 0] + b[:, 2]) / 2.0
    cy = b[:, 1] + HEAD_ANCHOR_FRAC * (b[:, 3] - b[:, 1])
    return np.column_stack([cx, cy])


def _contains(boxes, pts, dilate=0.0):
    """(N_boxes, M_points) boolean: does box i hold point j, grown by `dilate`?"""
    b = np.asarray(boxes, float)
    p = np.asarray(pts, float)
    if b.size == 0 or p.size == 0:
        return np.zeros((len(b), len(p)), bool)
    w = (b[:, 2] - b[:, 0]) * dilate
    h = (b[:, 3] - b[:, 1]) * dilate
    x1, y1 = b[:, 0] - w, b[:, 1] - h
    x2, y2 = b[:, 2] + w, b[:, 3] + h
    return ((p[None, :, 0] >= x1[:, None]) & (p[None, :, 0] <= x2[:, None]) &
            (p[None, :, 1] >= y1[:, None]) & (p[None, :, 1] <= y2[:, None]))


def match_frame(boxes, pts, dilate=0.0):
    """One-to-one assignment of boxes to annotated heads in a single frame.

    One-to-one is the whole point. In a concourse at 76 people a frame the
    boxes overlap heavily, so nearest-neighbour would let two boxes on one
    person both claim that person and print a recall above what was found.

    Returns (pairs, dists) where pairs is a list of (box_index, point_index).
    """
    from scipy.optimize import linear_sum_assignment

    b = np.asarray(boxes, float)
    p = np.asarray(pts, float)
    if b.size == 0 or p.size == 0:
        return [], np.zeros(0)

    feasible = _contains(b, p, dilate)
    if not feasible.any():
        return [], np.zeros(0)

    anchors = head_anchors(b)
    d = np.hypot(anchors[:, None, 0] - p[None, :, 0],
                 anchors[:, None, 1] - p[None, :, 1])
    big = 1e9
    cost = np.where(feasible, d, big)
    ri, ci = linear_sum_assignment(cost)
    pairs, dists = [], []
    for r, c in zip(ri, ci):
        if cost[r, c] >= big:
            continue
        pairs.append((int(r), int(c)))
        dists.append(float(d[r, c]))
    return pairs, np.asarray(dists)


# --- scoring -----------------------------------------------------------------

def _quintile_labels(values, n=5):
    """Equal-count bands, returned as integer band indices 0..n-1."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return np.zeros(0, int)
    edges = np.quantile(v, np.linspace(0, 1, n + 1)[1:-1])
    return np.searchsorted(edges, v, side="right")


def score(detections, gt, rule=DEFAULT_RULE, frames=None):
    """Recall of the annotated heads, with the per-frame detail kept.

    `detections` is a DataFrame with frame, x1, y1, x2, y2 (conf optional).
    `frames` restricts scoring to exactly those frames, so a thin or failed
    detection run cannot quietly shrink the denominator and flatter itself.
    """
    dilate = MATCH_RULES[rule]
    if frames is None:
        frames = sorted(set(int(f) for f in detections["frame"])) if len(detections) else []
    frames = sorted(int(f) for f in frames)
    fset = set(frames)

    det_by_frame = ({int(f): g for f, g in detections.groupby("frame")}
                    if len(detections) else {})
    gt_by_frame = {int(f): g for f, g in gt[gt["frame"].isin(fset)].groupby("frame")}

    per_frame = []
    match_dists, matched_heights = [], []
    gt_rows_y, gt_rows_hit, gt_rows_density = [], [], []

    for f in frames:
        g = gt_by_frame.get(f)
        n_gt = 0 if g is None else len(g)
        if n_gt == 0:
            continue                               # nothing to be right about
        d = det_by_frame.get(f)
        n_det = 0 if d is None else len(d)
        pts = g[["x", "y"]].to_numpy()
        if n_det == 0:
            per_frame.append({"frame": f, "gt": n_gt, "det": 0, "matched": 0})
            gt_rows_y.extend(pts[:, 1].tolist())
            gt_rows_hit.extend([0] * n_gt)
            gt_rows_density.extend([n_gt] * n_gt)
            continue
        boxes = d[["x1", "y1", "x2", "y2"]].to_numpy()
        pairs, dists = match_frame(boxes, pts, dilate)
        hit = np.zeros(n_gt, int)
        for (bi, pi) in pairs:
            hit[pi] = 1
            matched_heights.append(float(boxes[bi, 3] - boxes[bi, 1]))
        match_dists.extend(dists.tolist())
        gt_rows_y.extend(pts[:, 1].tolist())
        gt_rows_hit.extend(hit.tolist())
        gt_rows_density.extend([n_gt] * n_gt)
        per_frame.append({"frame": f, "gt": n_gt, "det": n_det,
                          "matched": int(hit.sum())})

    pf = pd.DataFrame(per_frame)
    total_gt = int(pf["gt"].sum()) if len(pf) else 0
    total_hit = int(pf["matched"].sum()) if len(pf) else 0
    total_det = int(pf["det"].sum()) if len(pf) else 0

    hits = np.asarray(gt_rows_hit, int)
    ys = np.asarray(gt_rows_y, float)
    dens = np.asarray(gt_rows_density, float)

    def banded(values, label):
        if len(values) == 0:
            return []
        bands = _quintile_labels(values)
        rows = []
        for b in range(int(bands.max()) + 1):
            m = bands == b
            if not m.any():
                continue
            rows.append({label: [round(float(values[m].min()), 1),
                                 round(float(values[m].max()), 1)],
                         "gt": int(m.sum()),
                         "recall_pct": round(100.0 * hits[m].sum() / max(1, m.sum()), 1)})
        return rows

    return {
        "rule": rule,
        "dilate": dilate,
        "frames_scored": int(len(pf)),
        "gt_person_frames": total_gt,
        "matched_person_frames": total_hit,
        "recall_pct": round(100.0 * total_hit / max(1, total_gt), 2),
        "detections": total_det,
        # Named surplus, never false positives: the annotation is walking
        # pedestrians only, so most of these are people standing still.
        "surplus_detections": int(max(0, total_det - total_hit)),
        "median_match_dist_px": (round(float(np.median(match_dists)), 1)
                                 if match_dists else None),
        "median_matched_box_height_px": (round(float(np.median(matched_heights)), 1)
                                         if matched_heights else None),
        "recall_by_image_row": banded(ys, "head_y_px"),
        "recall_by_crowd_size": banded(dens, "people_in_frame"),
        "per_frame": per_frame,
    }


def bootstrap_recall_ci(per_frame, n_boot=4000, seed=0, alpha=0.05):
    """A 95% interval for recall, resampling **frames** with replacement.

    People inside one frame are not independent draws — they share the hour,
    the crowding and the camera. Resampling frames keeps that dependence
    inside the unit being resampled, which is what makes the interval honest;
    resampling people would print one several times too narrow.
    """
    rows = [r for r in per_frame if r.get("gt", 0) > 0]
    if len(rows) < 2:
        return None
    gt = np.array([r["gt"] for r in rows], float)
    hit = np.array([r["matched"] for r in rows], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rows), size=(int(n_boot), len(rows)))
    boot = hit[idx].sum(axis=1) / np.maximum(1.0, gt[idx].sum(axis=1))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"recall_pct": round(100.0 * hit.sum() / max(1.0, gt.sum()), 2),
            "ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            "n_frames": len(rows), "n_boot": int(n_boot)}


def paired_gain_ci(per_frame_a, per_frame_b, n_boot=4000, seed=0, alpha=0.05):
    """The recall difference B - A on the **same** frames, with its interval.

    Paired on the frame, because the two arms were run on identical frames and
    the frame-to-frame variation is far larger than the gain being measured.
    An unpaired comparison of the same two runs would hide a real gain inside
    the noise of which frames happened to be busy.
    """
    a = {r["frame"]: r for r in per_frame_a if r.get("gt", 0) > 0}
    b = {r["frame"]: r for r in per_frame_b if r.get("gt", 0) > 0}
    shared = sorted(set(a) & set(b))
    if len(shared) < 2:
        return None
    gt = np.array([a[f]["gt"] for f in shared], float)
    ha = np.array([a[f]["matched"] for f in shared], float)
    hb = np.array([b[f]["matched"] for f in shared], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(shared), size=(int(n_boot), len(shared)))
    denom = np.maximum(1.0, gt[idx].sum(axis=1))
    boot = 100.0 * (hb[idx].sum(axis=1) - ha[idx].sum(axis=1)) / denom
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    point = 100.0 * (hb.sum() - ha.sum()) / max(1.0, gt.sum())
    return {"gain_pp": round(point, 2), "ci95_pp": [round(lo, 2), round(hi, 2)],
            "n_shared_frames": len(shared),
            "significant": bool(lo > 0 or hi < 0)}


# --- detection, cached -------------------------------------------------------

def arm_key(arm, concept, params):
    """A short stable name for one detection configuration.

    The config goes into the hash, so changing the tiling plan or the concept
    writes to a different cache rather than silently mixing two runs' boxes
    into one number.
    """
    blob = json.dumps({"arm": arm, "concept": concept, "params": params},
                      sort_keys=True)
    return f"{arm}_{hashlib.sha1(blob.encode()).hexdigest()[:10]}"


def _cache_path(key, frame):
    return CACHE_DIR / key / f"{int(frame):06d}.json"


def load_cached(key, frames):
    """Boxes already paid for, as a DataFrame, plus the frames still missing."""
    rows, missing = [], []
    for f in frames:
        p = _cache_path(key, f)
        if not p.exists():
            missing.append(int(f))
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            missing.append(int(f))
            continue
        for b in rec.get("boxes", []):
            rows.append({"frame": int(f), "x1": b[0], "y1": b[1],
                         "x2": b[2], "y2": b[3],
                         "conf": b[4] if len(b) > 4 else 0.0})
    cols = ["frame", "x1", "y1", "x2", "y2", "conf"]
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    return df, missing


def save_cached(key, frame, boxes, meta=None):
    p = _cache_path(key, frame)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"frame": int(frame),
                             "boxes": [list(map(float, b)) for b in boxes],
                             "meta": meta or {}}), encoding="utf-8")


def estimate_cost(n_frames, calls_per_frame=1):
    from proxemix.sam_video import image_cost_usd
    return image_cost_usd(n_frames * calls_per_frame)


# --- self-test ---------------------------------------------------------------

def _selftest():
    """Everything above, proven with no key and no network."""
    global CACHE_DIR

    # 1. matching is one-to-one even when boxes pile up on one person
    boxes = [[100, 100, 140, 220], [105, 102, 145, 225], [300, 100, 340, 220]]
    pts = [[120, 108], [320, 108]]
    pairs, dists = match_frame(boxes, pts)
    assert len(pairs) == 2, pairs
    assert len({p[1] for p in pairs}) == 2, "a point was claimed twice"
    assert len({p[0] for p in pairs}) == 2, "a box was used twice"

    # 2. a point outside every box matches nothing, and dilation can rescue a
    #    head the box clipped by a hair
    assert match_frame([[100, 100, 140, 220]], [[120, 96]])[0] == []
    assert len(match_frame([[100, 100, 140, 220]], [[120, 96]], dilate=0.10)[0]) == 1

    # 3. recall arithmetic, on a two-frame fixture with a known answer
    det = pd.DataFrame([{"frame": 0, "x1": 100, "y1": 100, "x2": 140, "y2": 220},
                        {"frame": 0, "x1": 300, "y1": 100, "x2": 340, "y2": 220},
                        {"frame": 1, "x1": 100, "y1": 100, "x2": 140, "y2": 220}])
    gt = pd.DataFrame([{"track_id": "a", "frame": 0, "x": 120, "y": 108},
                       {"track_id": "b", "frame": 0, "x": 320, "y": 108},
                       {"track_id": "c", "frame": 0, "x": 900, "y": 500},
                       {"track_id": "a", "frame": 1, "x": 120, "y": 108},
                       {"track_id": "c", "frame": 1, "x": 900, "y": 500}])
    s = score(det, gt, frames=[0, 1])
    assert s["gt_person_frames"] == 5 and s["matched_person_frames"] == 3, s
    assert abs(s["recall_pct"] - 60.0) < 1e-6, s
    assert s["surplus_detections"] == 0, s

    # 4. a frame with no annotation cannot change the score
    s2 = score(det, gt, frames=[0, 1, 2])
    assert s2["recall_pct"] == s["recall_pct"] and s2["frames_scored"] == 2, s2

    # 5. the interval brackets the point estimate and widens with fewer frames
    pf = [{"frame": i, "gt": 50, "matched": 30 + (i % 7)} for i in range(40)]
    ci = bootstrap_recall_ci(pf, n_boot=800, seed=1)
    assert ci["ci95_pct"][0] <= ci["recall_pct"] <= ci["ci95_pct"][1], ci
    narrow = ci["ci95_pct"][1] - ci["ci95_pct"][0]
    wide = bootstrap_recall_ci(pf[:6], n_boot=800, seed=1)
    assert (wide["ci95_pct"][1] - wide["ci95_pct"][0]) > narrow, (ci, wide)

    # 6. the paired test finds a real gain and refuses a nil one
    a = [{"frame": i, "gt": 50, "matched": 30} for i in range(30)]
    b = [{"frame": i, "gt": 50, "matched": 40} for i in range(30)]
    g = paired_gain_ci(a, b, n_boot=800, seed=2)
    assert abs(g["gain_pp"] - 20.0) < 1e-6 and g["significant"], g
    assert not paired_gain_ci(a, a, n_boot=800, seed=2)["significant"]

    # 7. the cache round-trips and the config decides the key
    k1 = arm_key("tiled", "person", {"depth": 2})
    k2 = arm_key("tiled", "person", {"depth": 3})
    assert k1 != k2, "two tiling depths must not share a cache"
    import tempfile
    old = CACHE_DIR
    try:
        CACHE_DIR = pathlib.Path(tempfile.mkdtemp(prefix="gc_eval_test_"))
        save_cached(k1, 60, [[1, 2, 3, 4, 0.9]])
        df, missing = load_cached(k1, [60, 80])
        assert len(df) == 1 and missing == [80], (df, missing)
    finally:
        CACHE_DIR = old

    # 8. the sampler spreads, stays inside the annotated set, and repeats
    gtf = pd.DataFrame({"frame": list(range(0, 2000, 20))})
    disk = {f: "" for f in range(0, 2000, 20)}
    picked = sample_frames(gtf, disk, 10)
    assert len(picked) == 10 and picked == sample_frames(gtf, disk, 10)
    assert picked[0] == 0 and picked[-1] == 1980, picked
    assert all(f in disk for f in picked)

    # 9. cost arithmetic matches the published price
    assert abs(estimate_cost(1000, 1) - 2.50) < 1e-9
    assert abs(estimate_cost(200, 6) - 3.00) < 1e-9

    print("gc_eval self-test: 9 groups passed, no key and no network used")
    return 0


# --- commands ----------------------------------------------------------------

# The arms, and why these four.
#
# `baseline` is one full-frame call, which is what the engine did before any
# of the tiling work. `grid2` and `grid4` cut the frame into a uniform 2x2 and
# 4x4 with the standard overlap, so the ablation is a **scale curve at known
# cost** — 1, 4 and 16 calls a frame — rather than the uninteresting claim
# that paying more finds more.
#
# `tiled` is Proxemix's adaptive planner. On Grand Central it is worth naming
# what it does: planning on frame 94040 (273 annotated people) it split every
# region at both depths and returned the complete 4x4 grid, so here `tiled`
# and `grid4` are the same 16 tiles. The planner earns its keep on a scene
# whose crowding is uneven, which a rush-hour concourse is not.
ARMS = ("baseline", "grid2", "grid4", "tiled")
GRID_N = {"grid2": 2, "grid4": 4}
CALLS_PER_FRAME = {"baseline": 1, "grid2": 4, "grid4": 16}


def _tiling_params(args, arm):
    if arm == "baseline":
        return {}
    if arm in GRID_N:
        return {"grid": GRID_N[arm]}
    return {"depth": args.depth, "min_tile": args.min_tile,
            "yield_gain": args.yield_gain}


def _resolve(args):
    gt = load_annotations(args.root)
    disk = available_frames(args.root)
    frames = sample_frames(gt, disk, args.frames, offset=args.offset)
    return gt, disk, frames


def cmd_plan(args):
    gt, disk, frames = _resolve(args)
    g = gt[gt["frame"].isin(set(frames))]
    print(f"dataset   : {args.root}")
    print(f"            {len(disk)} frames extracted, "
          f"{gt['frame'].nunique()} annotated, {len(gt):,} head points total")
    print(f"sample    : {len(frames)} frames, {frames[0]} to {frames[-1]} "
          f"(spanning {(frames[-1]-frames[0])/NATIVE_FPS/60:.0f} minutes "
          f"of footage)")
    print(f"ground truth in sample: {len(g):,} annotated people "
          f"(median {int(g.groupby('frame').size().median())} per frame)")
    total = 0.0
    for arm, per in CALLS_PER_FRAME.items():
        key = arm_key(arm, args.concept, _tiling_params(args, arm))
        _, missing = load_cached(key, frames)
        owed = estimate_cost(len(missing), per)
        total += owed
        print(f"{arm:<9}: {per:>2} call(s)/frame, "
              f"{len(frames)-len(missing)}/{len(frames)} already cached, "
              f"${owed:.3f} still owed "
              f"(${estimate_cost(len(frames), per):.3f} from cold)")
    print(f"total still owed across the three arms: ${total:.3f}")
    return 0


def cmd_detect(args):
    from proxemix import sam_video
    from proxemix.tiling import (detect_in_tiles, merge_tile_detections,
                                 refine_by_yield, uniform_grid)

    gt, disk, frames = _resolve(args)
    params = _tiling_params(args, args.arm)
    key = arm_key(args.arm, args.concept, params)
    _, missing = load_cached(key, frames)

    # Sharding exists because the 4x4 arm is 16 calls a frame at about two
    # seconds each, which is an hour in one line. Shards take every nth frame
    # of the same sample, write to the same per-frame cache, and each carries
    # its own spend cap — so four shards at $1.00 can never spend more than
    # $4.00 between them, whatever happens to any one of them.
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        missing = missing[i - 1::n]
        print(f"shard {i} of {n}: {len(missing)} frames", flush=True)

    if not missing:
        print(f"all {len(frames)} frames already cached under {key} — "
              f"nothing to spend")
        return 0

    client = sam_video.SamVideoClient(max_usd=args.max_usd)
    if not client.key_present():
        print("no API key on disk — detection needs one", file=sys.stderr)
        return 1

    if args.arm == "baseline":
        tiles = [(0, 0, FRAME_W, FRAME_H)]
    elif args.arm in GRID_N:
        tiles = uniform_grid(FRAME_W, FRAME_H, GRID_N[args.arm])
    else:
        counts = gt[gt["frame"].isin(set(frames))].groupby("frame").size()
        busiest = int(counts.idxmax())
        print(f"planning tiles on frame {busiest}, the busiest sampled frame "
              f"({int(counts.max())} annotated people)", flush=True)
        plan = refine_by_yield(disk[busiest], client, max_depth=args.depth,
                               min_tile_px=args.min_tile,
                               yield_gain=args.yield_gain,
                               frame_size=(FRAME_W, FRAME_H))
        tiles = plan["tiles"]
        print(f"  {len(tiles)} tiles, {plan['n_calls']} planning calls, "
              f"${client.spent_usd:.3f}", flush=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"tiles_{key}.json").write_text(
            json.dumps({"tiles": [list(t) for t in tiles],
                        "planned_on_frame": busiest,
                        "rounds": plan.get("rounds")}, default=str, indent=1),
            encoding="utf-8")

    owed = estimate_cost(len(missing), len(tiles))
    print(f"detecting {len(missing)} frames x {len(tiles)} tile(s), "
          f"arm={args.arm}, about ${owed:.3f}, cap ${args.max_usd}", flush=True)
    done = skipped = 0
    for f in missing:
        try:
            per_tile, failures = detect_in_tiles(disk[f], tiles, client,
                                                 concept=args.concept)
            if len(tiles) == 1:
                boxes = per_tile[0][1]
            else:
                boxes, _ = merge_tile_detections(per_tile)
            if failures:
                # Not cached. A frame whose tiles partly failed holds fewer
                # boxes than the arm actually produces, and caching it would
                # quietly lower this arm's recall with no sign in the output.
                # Leaving it missing means the next run simply retries it.
                print(f"  frame {f}: {len(failures)} tile(s) failed — "
                      f"not cached, retry it", flush=True)
                skipped += 1
                continue
        except Exception as e:
            print(f"  frame {f}: {type(e).__name__}: {e}", file=sys.stderr)
            break                       # a spend cap or a dead key stops the run
        save_cached(key, f, boxes, {"arm": args.arm, "concept": args.concept,
                                    "params": params, "n_tiles": len(tiles)})
        done += 1
        if done % 10 == 0:
            print(f"  {done}/{len(missing)} frames, ${client.spent_usd:.3f}",
                  flush=True)
    print(f"cached {done} new frames, skipped {skipped} with failed tiles, "
          f"spent ${client.spent_usd:.4f}")
    return 0


def _score_arm(arm, args, gt, frames):
    params = _tiling_params(args, arm)
    key = arm_key(arm, args.concept, params)
    det, missing = load_cached(key, frames)
    scored = sorted(set(frames) - set(missing))
    by_rule = {r: score(det, gt, rule=r, frames=scored) for r in MATCH_RULES}
    head = by_rule[DEFAULT_RULE]
    head["ci"] = bootstrap_recall_ci(head["per_frame"], seed=args.seed)
    head["frames_requested"] = len(frames)
    head["frames_with_detections"] = len(scored)
    head["cache_key"] = key
    head["recall_pct_by_rule"] = {r: by_rule[r]["recall_pct"] for r in MATCH_RULES}
    return head


def _print_arm(name, r):
    ci = r.get("ci")
    band = f" (95% CI {ci['ci95_pct'][0]}–{ci['ci95_pct'][1]})" if ci else ""
    print(f"\n{name}: recall {r['recall_pct']}%{band}")
    print(f"  {r['matched_person_frames']:,} of {r['gt_person_frames']:,} "
          f"annotated people found across {r['frames_scored']} frames")
    print(f"  {r['detections']:,} detections, {r['surplus_detections']:,} with no "
          f"annotation under them (standers, not false positives)")
    print(f"  sensitivity to the match rule: {r['recall_pct_by_rule']}")
    if r["recall_by_image_row"]:
        print("  by image row (far to near):")
        for b in r["recall_by_image_row"]:
            print(f"    y {b['head_y_px'][0]:>6}–{b['head_y_px'][1]:<6} "
                  f"n={b['gt']:>6}  recall {b['recall_pct']}%")
    if r["recall_by_crowd_size"]:
        print("  by crowd size:")
        for b in r["recall_by_crowd_size"]:
            print(f"    {b['people_in_frame'][0]:>5}–{b['people_in_frame'][1]:<5} "
                  f"people  n={b['gt']:>6}  recall {b['recall_pct']}%")


def cmd_score(args):
    gt, disk, frames = _resolve(args)
    res = _score_arm(args.arm, args, gt, frames)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"score_{args.arm}_{len(frames)}f.json"
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    _print_arm(args.arm, res)
    print(f"written: {path}")
    return 0


def cmd_compare(args):
    gt, disk, frames = _resolve(args)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = {a: _score_arm(a, args, gt, frames) for a in arms}
    for a in arms:
        _print_arm(a, results[a])
    out = {"frames_requested": len(frames), "arms": results, "gains": {}}
    # Every later arm against the first, paired on the frame. The first arm is
    # the reference on purpose: "what did this change buy" is the question, and
    # it is only answerable against the thing it replaced.
    ref = arms[0]
    for a in arms[1:]:
        g = paired_gain_ci(results[ref]["per_frame"], results[a]["per_frame"],
                           seed=args.seed)
        out["gains"][f"{a}_vs_{ref}"] = g
        if g:
            verdict = ("a real gain" if g["significant"]
                       else "not distinguishable from zero")
            print(f"\n{a} minus {ref}: {g['gain_pp']:+} points "
                  f"(95% CI {g['ci95_pp'][0]:+} to {g['ci95_pp'][1]:+}, "
                  f"{g['n_shared_frames']} shared frames) — {verdict}")
    print("\ncost curve — recall against calls per frame:")
    for a in arms:
        per = CALLS_PER_FRAME.get(a)
        print(f"  {a:<9} {str(per)+' call(s)/frame' if per else '':<16} "
              f"recall {results[a]['recall_pct']:>6}%  "
              f"${estimate_cost(results[a]['frames_scored'], per or 1):.2f} "
              f"for {results[a]['frames_scored']} frames")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"compare_{'_'.join(arms)}_{len(frames)}f.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"written: {path}")
    return 0


def _common_options(p):
    """The options every subcommand takes.

    Added to the top-level parser *and* to each subcommand, so that both
    `gc_eval --frames 200 plan` and `gc_eval plan --frames 200` work. Writing
    the flag on the wrong side of the verb is the kind of thing that wastes a
    minute every time, and the docstring above shows the second form.
    """
    p.add_argument("--root", default=DEFAULT_GC_ROOT)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--concept", default="person")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--min-tile", type=int, default=320)
    p.add_argument("--yield-gain", type=float, default=0.15)
    p.add_argument("--max-usd", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    return p


# --- figures -----------------------------------------------------------------
# Dark enough to sit in a README without glaring, and the four colours are
# distinguishable under the common red-green colour blindness: the found/missed
# pair is green against red *and* filled against hollow, so shape carries the
# distinction on its own.
COL_FOUND = (64, 220, 140)        # an annotated person the detector found
COL_MISSED = (255, 86, 86)        # an annotated person it did not
COL_BOX_HIT = (80, 170, 255)      # a box holding an annotated person
COL_BOX_SURPLUS = (255, 190, 60)  # a box with no annotation under it


def _font(size):
    from PIL import ImageFont
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_frame(frame, image_path, boxes, pts, dilate=0.0, caption=None):
    """One frame with its boxes, its annotations, and which of them were found.

    This is the picture that makes the number checkable: anyone can look at it
    and see whether a red dot really has no person under a box.
    """
    from PIL import Image, ImageDraw

    img = Image.open(image_path).convert("RGB")
    dr = ImageDraw.Draw(img)
    pairs, _ = match_frame(boxes, pts, dilate)
    hit = {p[1] for p in pairs}
    used = {p[0] for p in pairs}

    for i, b in enumerate(np.asarray(boxes, float)):
        dr.rectangle([b[0], b[1], b[2], b[3]],
                     outline=COL_BOX_HIT if i in used else COL_BOX_SURPLUS,
                     width=2)
    for j, (x, y) in enumerate(np.asarray(pts, float)):
        if j in hit:
            dr.ellipse([x - 5, y - 5, x + 5, y + 5], fill=COL_FOUND)
        else:
            dr.ellipse([x - 7, y - 7, x + 7, y + 7], outline=COL_MISSED, width=3)

    bar_h = 86
    out = Image.new("RGB", (img.width, img.height + bar_h), (16, 18, 22))
    out.paste(img, (0, 0))
    dr = ImageDraw.Draw(out)
    big, small = _font(26), _font(19)
    head = caption or f"frame {frame}"
    dr.text((22, img.height + 14), head, font=big, fill=(238, 240, 245))
    line = (f"{len(hit)} of {len(pts)} annotated people found   ·   "
            f"{len(boxes)} detections, {len(boxes)-len(used)} with no "
            f"annotation under them (people standing still are not annotated)")
    dr.text((22, img.height + 50), line, font=small, fill=(150, 158, 172))
    return out


def cmd_visualize(args):
    gt, disk, frames = _resolve(args)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    target = int(args.frame) if args.frame is not None else None
    if target is None:
        # The busiest frame every requested arm actually has boxes for: the
        # picture should show the hard case, not a quiet corridor.
        have = set(frames)
        for a in arms:
            _, missing = load_cached(arm_key(a, args.concept,
                                             _tiling_params(args, a)), frames)
            have -= set(missing)
        if not have:
            print("no frame is cached for every requested arm", file=sys.stderr)
            return 1
        counts = gt[gt["frame"].isin(have)].groupby("frame").size()
        target = int(counts.idxmax())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g = gt[gt["frame"] == target]
    pts = g[["x", "y"]].to_numpy()
    panels = []
    for a in arms:
        det, _ = load_cached(arm_key(a, args.concept, _tiling_params(args, a)),
                             [target])
        boxes = det[["x1", "y1", "x2", "y2"]].to_numpy()
        n = CALLS_PER_FRAME.get(a)
        cap = f"{a} — {n} API call{'s' if n != 1 else ''} per frame" if n else a
        panels.append(draw_frame(target, disk[target], boxes, pts,
                                 MATCH_RULES[DEFAULT_RULE], cap))
        p = OUT_DIR / f"frame{target}_{a}.png"
        panels[-1].save(p)
        print(f"written: {p}")

    if len(panels) > 1:
        from PIL import Image
        gap = 10
        w = max(p.width for p in panels)
        h = sum(p.height for p in panels) + gap * (len(panels) - 1)
        stack = Image.new("RGB", (w, h), (16, 18, 22))
        y = 0
        for p in panels:
            stack.paste(p, (0, y))
            y += p.height + gap
        p = OUT_DIR / f"frame{target}_{'_vs_'.join(arms)}.png"
        stack.save(p)
        print(f"written: {p}")
    return 0


def main(argv=None):
    ap = _common_options(argparse.ArgumentParser(
        description="score Proxemix detections against Grand Central's "
                    "human annotations"))
    sub = ap.add_subparsers(dest="cmd")
    _common_options(sub.add_parser("plan"))
    d = _common_options(sub.add_parser("detect"))
    d.add_argument("--arm", default="baseline", choices=list(ARMS))
    d.add_argument("--shard", default=None,
                   help="i/n — take every nth missing frame, for parallel runs")
    s = _common_options(sub.add_parser("score"))
    s.add_argument("--arm", default="baseline", choices=list(ARMS))
    c = _common_options(sub.add_parser("compare"))
    c.add_argument("--arms", default="baseline,grid2,grid4")
    v = _common_options(sub.add_parser("visualize"))
    v.add_argument("--arms", default="baseline,grid4")
    v.add_argument("--frame", type=int, default=None,
                   help="which frame to draw; default is the busiest one "
                        "every requested arm has boxes for")
    args = ap.parse_args(argv)

    if args.cmd is None:
        return _selftest()
    return {"plan": cmd_plan, "detect": cmd_detect, "score": cmd_score,
            "compare": cmd_compare, "visualize": cmd_visualize}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
