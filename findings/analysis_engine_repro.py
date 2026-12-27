"""Engine reproduction of the o-space scaling law (findings_report.md section 2.2).

Section 2.2 fitted  o-space radius = a * size^b  on SALSA's *human* ground truth:
annotated positions and annotated F-formations. The claim a resume would make is
"built an engine and discovered this with it", which is only literally true if the
engine's own pipeline reproduces the law from its own channels. That is what this
script tests, channel by channel, from cached artifacts only — it spends no API money
and fetches nothing.

Three channels feed the fit. For each, what the cached engine can supply:

  positions         SALSA's annotated floor positions in the main reproduction
                    (the engine's SALSA harness has always been fed those); plus a
                    separate fully-engine variant in stage 4 that derives floor
                    positions from the cached SAM person boxes through the real
                    camera model, with no annotation touched at all.
  facing            engine-derived, both parts: SAM 3.1 person+face detections on
                    SALSA's own four cameras, fused by the cross-fitted von Mises
                    posterior (scratch/_ps_fusion/salsa_both_posterior_k0.csv).
                    Cached; the $12.905 was spent on 2026-12-26 before this run.
  group membership  engine-derived: the o-space grouper (proxemix/groups.py) and the
                    learned pairwise grouper (proxemix/learned_groups.py, trained on
                    one part and applied to the other), never SALSA's f-formation GT.

Run:  python analysis_engine_repro.py  (redirect stdout to run_engine_repro.txt)
Needs the repo importable (it inserts the repo root on sys.path itself) and
scikit-learn, which proxemix already requires for the learned grouper.
"""
import collections
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from proxemix import facing as facing_mod          # noqa: E402
from proxemix import groups as groups_mod          # noqa: E402
from proxemix import learned_groups as learned_mod  # noqa: E402
from proxemix import salsa_validation as sv        # noqa: E402
from proxemix.salsa_adapter import (               # noqa: E402
    PART_LABELS, SALSA_PARTS, load_salsa_fformations, load_salsa_tracks)

import analysis_groups as ag                       # noqa: E402  (GT baseline, unmodified)
import salsa_io as sio                             # noqa: E402

SALSA_ROOT = os.path.join(REPO, "data", "salsa")
POSTERIOR_CSV = os.path.join(REPO, "scratch", "_ps_fusion", "salsa_both_posterior_k0.csv")
DETECTIONS = {  # part -> CAM1 detections jsonl, as cached by proxemix.salsa_sam_facing
    "salsa_cpp": os.path.join(REPO, "scratch", "_salsa_sam", "detections.jsonl"),
    "salsa_ps": os.path.join(REPO, "scratch", "_salsa_fusion", "cam1_ps_detections.jsonl"),
}
CALIB = os.path.join(REPO, "data", "salsa", "calibration")

RULE = "=" * 78
SUB = "-" * 78


# ---------------------------------------------------------------------------
# the fit, identical in form to section 2.2
# ---------------------------------------------------------------------------

def power_fit(sizes, radii, label, indent=4):
    """log-log OLS of radius on size. Prints b, its 95% CI, a, r^2, n, and the
    two-sided z test of b = 1 (the fixed-arc-per-member exponent 2.2 rejects)."""
    k = np.asarray(sizes, float)
    r = np.asarray(radii, float)
    ok = np.isfinite(k) & np.isfinite(r) & (k >= 2) & (r > 0)
    k, r = k[ok], r[ok]
    if len(k) < 3 or len(set(k.tolist())) < 2:
        print(" " * indent + "%-34s : not fittable (n=%d, %d distinct sizes)"
              % (label, len(k), len(set(k.tolist()))))
        return None
    res = stats.linregress(np.log(k), np.log(r))
    lo, hi = res.slope - 1.96 * res.stderr, res.slope + 1.96 * res.stderr
    z1 = (res.slope - 1.0) / res.stderr if res.stderr > 0 else np.nan
    p1 = 2 * stats.norm.sf(abs(z1)) if np.isfinite(z1) else np.nan
    print(" " * indent + "%-34s : b=%.3f (95%% CI %.3f..%.3f)  a=%.3f  r^2=%.3f  n=%d"
          % (label, res.slope, lo, hi, np.exp(res.intercept), res.rvalue ** 2, len(k)))
    print(" " * (indent + 36) + "b=1 test: z=%+.1f  p=%s  -> %s"
          % (z1, ("%.3g" % p1) if p1 > 1e-300 else "<1e-300",
             "REJECTED" if (hi < 1.0 or lo > 1.0) else "not rejected"))
    return dict(label=label, b=float(res.slope), ci_lo=float(lo), ci_hi=float(hi),
                a=float(np.exp(res.intercept)), r2=float(res.rvalue ** 2), n=int(len(k)),
                z_vs_1=float(z1), p_vs_1=float(p1))


def o_radius(px, py):
    cx, cy = px.mean(), py.mean()
    return float(np.sqrt((px - cx) ** 2 + (py - cy) ** 2).mean())


def groups_to_instances(clusters, pos_lookup):
    """clusters (frame, group_key, n_members) + {(frame, id) -> (x, y)}
    -> list of dicts with size, o_radius, member-set key, frame."""
    out = []
    if clusters is None or not len(clusters):
        return out
    for row in clusters.itertuples(index=False):
        ids = str(row.group_key).split(",")
        pts = [pos_lookup.get((int(row.frame), i)) for i in ids]
        if any(p is None for p in pts):
            continue
        px = np.array([p[0] for p in pts], float)
        py = np.array([p[1] for p in pts], float)
        if not (np.isfinite(px).all() and np.isfinite(py).all()):
            continue
        out.append(dict(frame=int(row.frame), size=len(ids),
                        members=str(row.group_key), o_radius=o_radius(px, py)))
    return out


def report_instances(rows, results, tag):
    """Print the size table, the all-samples fit, the temporal holdout and the
    member-set-level refit for one set of detected groups."""
    if not rows:
        print("    no groups of size>=2 with usable positions")
        return
    by = collections.defaultdict(list)
    for r in rows:
        by[r["size"]].append(r["o_radius"])
    print("    o-space radius by DETECTED group size")
    print("      %5s %7s %9s" % ("size", "n_obs", "mean_m"))
    for k in sorted(by):
        print("      %5d %7d %9.3f" % (k, len(by[k]), float(np.mean(by[k]))))
    sizes = np.array([r["size"] for r in rows], float)
    radii = np.array([r["o_radius"] for r in rows], float)
    f = power_fit(sizes, radii, "all detected group-samples")
    if f:
        results[tag + "/all"] = f
    frames = np.array([r["frame"] for r in rows], float)
    cut = np.median(frames)
    for nm, m in (("first half of recording", frames <= cut),
                  ("second half (holdout)", frames > cut)):
        if m.sum() > 3:
            f2 = power_fit(sizes[m], radii[m], nm)
            if f2:
                results[tag + "/" + nm.split()[0]] = f2
    per_set = collections.defaultdict(list)
    for r in rows:
        per_set[r["members"]].append(r["o_radius"])
    ek = np.array([len(m.split(",")) for m in per_set], float)
    er = np.array([float(np.mean(v)) for v in per_set.values()], float)
    f3 = power_fit(ek, er, "one row per member-set (n=%d)" % len(ek))
    if f3:
        results[tag + "/memberset"] = f3


# ---------------------------------------------------------------------------
# stage 0 — what the cached pipeline can actually supply, per channel
# ---------------------------------------------------------------------------

def stage0():
    print(RULE)
    print("STAGE 0 - channel inventory: what the cached engine can supply, per channel")
    print(RULE)
    inv = {}

    print("\nPOSITIONS")
    for p in SALSA_PARTS:
        tr = load_salsa_tracks(SALSA_ROOT, p)
        print("  %-10s salsa_adapter.load_salsa_tracks -> %d valid person-frames, "
              "%d timestamps" % (p, len(tr), tr["frame"].nunique()))
        inv.setdefault("positions_gt", {})[p] = dict(rows=int(len(tr)),
                                                     frames=int(tr["frame"].nunique()))
    print("  PROVENANCE: SALSA's annotated geometryGT. The engine's SALSA harness has")
    print("  always been fed annotated positions - person identity and location both.")
    for p, path in DETECTIONS.items():
        ok = os.path.exists(path)
        n = 0
        if ok:
            with open(path, "r", encoding="utf-8") as f:
                n = sum(1 for line in f if line.strip())
        print("  %-10s cached CAM1 SAM detections: %s (%d frame-records)"
              % (p, "present" if ok else "MISSING", n))
    print("  -> stage 4 derives floor positions from those boxes through")
    print("     salsa_camera.SalsaCamera.to_floor, with no annotation involved.")

    print("\nFACING")
    if not os.path.exists(POSTERIOR_CSV):
        print("  MISSING: %s" % POSTERIOR_CSV)
        return inv
    post = pd.read_csv(POSTERIOR_CSV, dtype={"track_id": str})
    for p in SALSA_PARTS:
        sub = post[post["part"] == p]
        tr = load_salsa_tracks(SALSA_ROOT, p)
        ann = len(tr)
        print("  %-10s posterior fused facing: %d person-frames = %.1f%% of %d annotated; "
              "sources %s" % (p, len(sub), 100.0 * len(sub) / max(1, ann), ann,
                              dict(sub["facing_source"].value_counts())))
        inv.setdefault("facing_engine", {})[p] = dict(
            rows=int(len(sub)),
            pct_of_annotated=round(100.0 * len(sub) / max(1, ann), 1))
    print("  PROVENANCE: SAM 3.1 person+face boxes on SALSA's own four cameras, fused by")
    print("  facing_multiview's cross-fitted von Mises posterior. ENGINE-SENSED, but its")
    print("  visibility logistic and bias/concentration are fitted against SALSA's")
    print("  annotated body pose (cross-fitted, out-of-fold) - not a from-scratch estimator.")
    print("  Also: the per-box facing is keyed to a person by matching the box to the")
    print("  nearest annotated position, so identity on this channel is annotation too.")
    print("  Both SALSA parts are covered - the October run was cocktail-party-only, the")
    print("  poster session's four cameras were detected and fused on 2026-12-26.")
    print("  Cached here; this script spends nothing.")

    print("\nGROUP MEMBERSHIP")
    print("  o-space grouper   proxemix/groups.py detect_frame_clusters, shipped defaults")
    print("                    (eps_m=%.2f, method=%s, build=%s) - pure geometry+facing, no GT"
          % (groups_mod.DEFAULT_EPS_M, groups_mod.DEFAULT_METHOD, groups_mod.DEFAULT_BUILD))
    print("  learned grouper   proxemix/learned_groups.py pairwise classifier + divisive")
    print("                    clustering, TRAINED ON ONE PART and applied to the other, so")
    print("                    the groups it predicts on a part are out-of-sample. Its")
    print("                    training labels are the other part's f-formation GT.")
    print("  Neither reads the scored part's own f-formation annotation at prediction time.")
    print("  Scored F1 (docs/salsa_grouping_validation.md s.28-33, cross-part, T=2/3):")
    print("    o-space + posterior facing  0.485 | learned logreg 0.640 | learned hgb 0.610")
    return inv


# ---------------------------------------------------------------------------
# stage 1 — the ground-truth baseline this has to be compared against
# ---------------------------------------------------------------------------

def stage1(results):
    print("\n" + RULE)
    print("STAGE 1 - the ground-truth baseline (findings_report.md 2.2), recomputed here")
    print(RULE)
    for sc in sio.SCENARIOS:
        rows = [r for r in ag.group_instances(sc) if r["size"] >= 2]
        print("\n  %s : %d GT group-samples" % (sc, len(rows)))
        results["gt/%s/all" % sc] = power_fit(
            np.array([r["size"] for r in rows], float),
            np.array([r["o_radius"] for r in rows], float),
            "GT positions + GT f-formations")
        per_set = collections.defaultdict(list)
        for r in rows:
            per_set[r["members"]].append(r["o_radius"])
        results["gt/%s/memberset" % sc] = power_fit(
            np.array([len(m) for m in per_set], float),
            np.array([float(np.mean(v)) for v in per_set.values()], float),
            "one row per member-set (n=%d)" % len(per_set))


# ---------------------------------------------------------------------------
# stage 2 — engine groups on annotated positions
# ---------------------------------------------------------------------------

def build_tracks(part, facing_mode, post):
    tracks = load_salsa_tracks(SALSA_ROOT, part)
    sam = None
    if facing_mode == "sam":
        sam = post[post["part"] == part].reset_index(drop=True)
    tracks, cov = sv.add_facing_column(tracks, facing_mode, sam_facing=sam)
    return tracks, cov


def pos_lookup_from_tracks(tracks):
    return {(int(f), str(t)): (float(x), float(y)) for f, t, x, y in
            zip(tracks["frame"], tracks["track_id"], tracks["x_m"], tracks["y_m"])}


def stage2(results, post):
    print("\n" + RULE)
    print("STAGE 2 - engine-derived GROUPS on annotated positions (o-space grouper)")
    print(RULE)
    cache = {}
    for part in SALSA_PARTS:
        for facing_mode in ("sam", "motion"):
            tracks, cov = build_tracks(part, facing_mode, post)
            cache[(part, facing_mode)] = (tracks, cov)
            print("\n" + SUB)
            print("%s (%s) | facing=%s | facing known for %.1f%% of person-frames"
                  % (part, PART_LABELS[part], facing_mode, cov.get("pct_known", 0.0)))
            print(SUB)
            clusters = groups_mod.detect_frame_clusters(
                tracks, eps_m=groups_mod.DEFAULT_EPS_M, min_samples=2,
                x_col="x_m", y_col="y_m", method=groups_mod.DEFAULT_METHOD)
            clusters = clusters[clusters["n_members"] >= 2]
            print("  o-space grouper detected %d groups of size>=2 over %d frames"
                  % (len(clusters), clusters["frame"].nunique()))
            rows = groups_to_instances(clusters, pos_lookup_from_tracks(tracks))
            report_instances(rows, results, "ospace/%s/%s" % (part, facing_mode))
    return cache


def stage3(results, cache):
    print("\n" + RULE)
    print("STAGE 3 - engine-derived GROUPS from the LEARNED grouper (cross-part)")
    print(RULE)
    for facing_mode in ("sam", "motion"):
        prepared, gts = {}, {}
        for part in SALSA_PARTS:
            tracks, _ = cache[(part, facing_mode)]
            prepared[part] = learned_mod.prepare_tracks(tracks)
            gts[part] = load_salsa_fformations(SALSA_ROOT, part, min_cardinality=2)
        for train_p, test_p in ((SALSA_PARTS[0], SALSA_PARTS[1]),
                                (SALSA_PARTS[1], SALSA_PARTS[0])):
            for kind in ("logreg", "hgb"):
                out = learned_mod.cross_part_direction(
                    prepared[train_p], gts[train_p], prepared[test_p], gts[test_p], kind)
                cl = out["clusters"]
                cl = cl[cl["n_members"] >= 2] if len(cl) else cl
                print("\n" + SUB)
                print("%s | facing=%s | train=%s -> predict=%s | tau_edge=%.2f tau_group=%.2f"
                      % (kind, facing_mode, train_p, test_p,
                         out["tau_edge"], out["tau_group"]))
                print(SUB)
                print("  %d predicted groups of size>=2" % len(cl))
                rows = groups_to_instances(cl, pos_lookup_from_tracks(prepared[test_p]))
                report_instances(rows, results,
                                 "learned-%s/%s/%s" % (kind, test_p, facing_mode))


# ---------------------------------------------------------------------------
# stage 4 — positions derived from the cached detections, no annotation at all
# ---------------------------------------------------------------------------

WORLD_NMS_M = 0.25   # two boxes closer than this on the floor are one person
ROOM_MARGIN_M = 1.0  # how far outside the room footprint a floor point may land


def engine_positions(part, room_bbox):
    """Cached CAM1 SAM person boxes -> floor-plane positions, through the real
    camera model. No annotation is read: the box's feet point is inverted onto
    z = 0 by salsa_camera.SalsaCamera.to_floor, kept if it lands inside the room
    footprint, and de-duplicated in world coordinates (two boxes on one person
    otherwise become a 0.1 m "dyad"). track_id is the detector's own per-frame
    object id, which carries no identity across frames - that is the point."""
    from proxemix.salsa_sam_facing import load_detections
    from proxemix.salsa_camera import SalsaCamera

    cam = SalsaCamera.cam(1, CALIB)
    df, failures = load_detections(DETECTIONS[part])
    per = df[df["concept"] == "person"].copy()
    n_raw = len(per)
    feet = np.column_stack([(per["x1"].to_numpy() + per["x2"].to_numpy()) / 2.0,
                            per["y2"].to_numpy()])
    fl = cam.to_floor(feet)
    per["x_m"], per["y_m"] = fl[:, 0], fl[:, 1]
    ok = np.isfinite(per["x_m"]) & np.isfinite(per["y_m"])
    x0, x1, y0, y1 = room_bbox
    inroom = (ok & (per["x_m"] >= x0 - ROOM_MARGIN_M) & (per["x_m"] <= x1 + ROOM_MARGIN_M)
              & (per["y_m"] >= y0 - ROOM_MARGIN_M) & (per["y_m"] <= y1 + ROOM_MARGIN_M))
    per = per[inroom].copy()
    n_inroom = len(per)

    keep = []
    for frame, g in per.groupby("frame"):
        g = g.sort_values("conf", ascending=False)
        px = g["x_m"].to_numpy(); py = g["y_m"].to_numpy()
        taken = []
        for i in range(len(g)):
            if all((px[i] - px[j]) ** 2 + (py[i] - py[j]) ** 2 > WORLD_NMS_M ** 2
                   for j in taken):
                taken.append(i)
        keep.append(g.iloc[taken])
    per = pd.concat(keep, ignore_index=True) if keep else per
    per["track_id"] = ["d%03d" % i for i in range(len(per))]
    per["t"] = per["frame"] / 15.0
    per["x"], per["y"] = per["x_m"], per["y_m"]
    print("  %s: %d person boxes -> %d inside the room footprint (+%.0f m) -> "
          "%d after %.2f m world de-duplication; %.1f people/frame detected "
          "against 18 participants" % (part, n_raw, n_inroom, ROOM_MARGIN_M, len(per),
                                       WORLD_NMS_M, len(per) / max(1, per["frame"].nunique())))
    if failures:
        print("  (%d detector failure records in the cache)" % len(failures))
    return per[["track_id", "frame", "t", "x", "y", "x_m", "y_m", "conf"]]


def stage4(results):
    print("\n" + RULE)
    print("STAGE 4 - FULLY engine-derived: positions from the cached SAM boxes too")
    print(RULE)
    print("Every channel here is the engine's own. Positions come from CAM1 person")
    print("boxes inverted onto the floor plane by the calibrated camera model; grouping")
    print("is the o-space grouper. No annotated position, identity or f-formation is")
    print("read - the only annotation-derived input is the room's own footprint, used")
    print("as a bound on where a floor point may land (an operator draws that zone).")
    print("FACING IS ABSENT by necessity: the cached facing table is keyed to a person")
    print("by matching each box to the nearest annotated position, so using it here")
    print("would re-admit annotation through the back door. The grouper falls back to")
    print("its distance-plus-transitivity path, which is what it does on any scene with")
    print("no orientation channel.")
    print("No member-set refit is possible: the detector's object ids carry no identity")
    print("across frames, so there is no repeated 'same conversation' unit to collapse.")
    print()
    out_rows = {}
    for part in SALSA_PARTS:
        gt = load_salsa_tracks(SALSA_ROOT, part)
        bbox = (float(gt["x_m"].min()), float(gt["x_m"].max()),
                float(gt["y_m"].min()), float(gt["y_m"].max()))
        det = engine_positions(part, bbox)
        print("\n" + SUB)
        print("%s (%s) | positions=ENGINE (CAM1 + camera model) | facing=none | "
              "groups=o-space grouper" % (part, PART_LABELS[part]))
        print(SUB)
        clusters = groups_mod.detect_frame_clusters(
            det, eps_m=groups_mod.DEFAULT_EPS_M, min_samples=2,
            x_col="x_m", y_col="y_m", method=groups_mod.DEFAULT_METHOD)
        clusters = clusters[clusters["n_members"] >= 2]
        print("  o-space grouper detected %d groups of size>=2 over %d frames"
              % (len(clusters), clusters["frame"].nunique()))
        lookup = {(int(f), str(t)): (float(x), float(y)) for f, t, x, y in
                  zip(det["frame"], det["track_id"], det["x_m"], det["y_m"])}
        rows = groups_to_instances(clusters, lookup)
        by = collections.defaultdict(list)
        for r in rows:
            by[r["size"]].append(r["o_radius"])
        print("    o-space radius by DETECTED group size")
        print("      %5s %7s %9s" % ("size", "n_obs", "mean_m"))
        for k in sorted(by):
            print("      %5d %7d %9.3f" % (k, len(by[k]), float(np.mean(by[k]))))
        sizes = np.array([r["size"] for r in rows], float)
        radii = np.array([r["o_radius"] for r in rows], float)
        f = power_fit(sizes, radii, "all detected group-samples")
        if f:
            results["fullengine/%s/all" % part] = f
        frames = np.array([r["frame"] for r in rows], float)
        cut = np.median(frames)
        for nm, m in (("first half of recording", frames <= cut),
                      ("second half (holdout)", frames > cut)):
            if m.sum() > 3:
                f2 = power_fit(sizes[m], radii[m], nm)
                if f2:
                    results["fullengine/%s/%s" % (part, nm.split()[0])] = f2
        out_rows[part] = rows
    return out_rows


# ---------------------------------------------------------------------------
# stage 5 — the summary, the honesty table, and the price of the remaining gap
# ---------------------------------------------------------------------------

HEADLINE = [
    # (label, result key for cpp, result key for ps)
    ("GT positions + GT f-formations (section 2.2)",
     "gt/salsa_cpp/all", "gt/salsa_ps/all"),
    ("engine groups: learned logreg + engine facing",
     "learned-logreg/salsa_cpp/sam/all", "learned-logreg/salsa_ps/sam/all"),
    ("engine groups: learned hgb + engine facing",
     "learned-hgb/salsa_cpp/sam/all", "learned-hgb/salsa_ps/sam/all"),
    ("engine groups: o-space grouper + engine facing",
     "ospace/salsa_cpp/sam/all", "ospace/salsa_ps/sam/all"),
    ("engine groups: o-space grouper, no facing channel",
     "ospace/salsa_cpp/motion/all", "ospace/salsa_ps/motion/all"),
    ("engine groups: learned logreg, no facing channel",
     "learned-logreg/salsa_cpp/motion/all", "learned-logreg/salsa_ps/motion/all"),
    ("FULL engine: engine positions + o-space grouper",
     "fullengine/salsa_cpp/all", "fullengine/salsa_ps/all"),
]

MEMBERSET = [
    ("GT positions + GT f-formations", "gt/salsa_cpp/memberset", "gt/salsa_ps/memberset"),
    ("learned logreg + engine facing", "learned-logreg/salsa_cpp/sam/memberset",
     "learned-logreg/salsa_ps/sam/memberset"),
    ("o-space grouper + engine facing", "ospace/salsa_cpp/sam/memberset",
     "ospace/salsa_ps/sam/memberset"),
]


def _cell(results, key):
    f = results.get(key)
    if not f:
        return "%-26s" % "—"
    return "%.3f (%.3f..%.3f) %s" % (f["b"], f["ci_lo"], f["ci_hi"],
                                     "rej" if (f["ci_hi"] < 1 or f["ci_lo"] > 1) else "NOT")


def stage5(results):
    print("\n" + RULE)
    print("STAGE 5 - the comparison, the channel table, and the price of the gap")
    print(RULE)
    print("\nEXPONENT b, all group-samples  (b, 95% CI, and whether b=1 is rejected)")
    print("  %-50s %-30s %-30s" % ("configuration", "cocktail party (cpp)", "poster session (ps)"))
    for label, kc, kp in HEADLINE:
        print("  %-50s %-30s %-30s" % (label, _cell(results, kc), _cell(results, kp)))
    print("\nEXPONENT b, one row per member-set (the independent unit)")
    print("  %-50s %-30s %-30s" % ("configuration", "cocktail party (cpp)", "poster session (ps)"))
    for label, kc, kp in MEMBERSET:
        print("  %-50s %-30s %-30s" % (label, _cell(results, kc), _cell(results, kp)))

    print("\nCHANNEL PROVENANCE - what was engine-derived and what was ground truth")
    print("  %-22s %-34s %s" % ("channel", "headline reproduction", "full-engine variant (stage 4)"))
    for ch, a, b in (
        ("positions", "GROUND TRUTH (geometryGT)", "ENGINE (SAM box -> camera model)"),
        ("person identity", "GROUND TRUTH (annotation ids)", "none needed (per-frame only)"),
        ("facing", "ENGINE-SENSED, GT-CALIBRATED", "absent by necessity"),
        ("group membership", "ENGINE (grouper output)", "ENGINE (grouper output)"),
        ("grouper training", "other part's f-formation GT", "none (rule-based grouper)"),
        ("the statistic itself", "this script, same form as 2.2", "this script, same form as 2.2"),
    ):
        print("  %-22s %-34s %s" % (ch, a, b))

    print("\nPRICE OF CLOSING THE REMAINING GAP - reported, not spent")
    print("  Unit cost from the 2026-12-26 poster-session run: $12.905 for 5,160 image")
    print("  calls = 645 frames x 4 cameras x 2 concepts -> $0.0025 per call.")
    print("  (a) Multi-camera engine positions at the annotated timestamps: $0.00. All")
    print("      four cameras' detections at those frames are already cached; what is")
    print("      missing is cross-camera association code, which is CPU work, not spend.")
    print("  (b) Engine identity across time, which the learned grouper's velocity")
    print("      features need: SALSA's 3 s stride is too coarse to track through, so")
    print("      this means detecting denser frames. At 5 fps over both recordings")
    print("      (1,497 s + 1,932 s = 3,429 s -> 17,145 frames) on four cameras and two")
    print("      concepts: 137,160 calls x $0.0025 = $342.90. One camera only: $85.73.")
    print("  (c) A tracker over the ALREADY CACHED 3 s detections, re-identifying people")
    print("      by position continuity and appearance, is the cheap alternative to (b)")
    print("      at $0.00 of API - unwritten, and a real research risk at a 3 s stride")
    print("      in a milling crowd.")
    print("  Nothing above was bought. This run's spend is $0.00.")


def make_figure(results, full_rows):
    """One figure, two panels: the GT fit against the engine fits, log-log."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    series = [
        ("GT positions + GT f-formations", "gt/%s/all", "#111111", "-", 2.2),
        ("engine groups (learned logreg + engine facing)", "learned-logreg/%s/sam/all",
         "#1f77b4", "-", 1.8),
        ("engine groups (o-space grouper + engine facing)", "ospace/%s/sam/all",
         "#2ca02c", "--", 1.5),
        ("full engine (engine positions, no facing)", "fullengine/%s/all",
         "#d62728", ":", 1.8),
    ]
    for ax, part in zip(axes, ("salsa_cpp", "salsa_ps")):
        ks = np.linspace(2, 8, 50)
        for label, keyfmt, colour, ls, lw in series:
            f = results.get(keyfmt % part)
            if not f:
                continue
            ax.plot(ks, f["a"] * ks ** f["b"], ls, color=colour, lw=lw,
                    label="%s\n  b=%.3f (%.3f-%.3f)" % (label, f["b"], f["ci_lo"], f["ci_hi"]))
        ax.plot(ks, 0.28 * ks ** 1.0, "-", color="#999999", lw=1.0,
                label="b = 1 (fixed arc per member)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([2, 3, 4, 5, 6, 8]); ax.set_xticklabels(["2", "3", "4", "5", "6", "8"])
        ax.set_xlabel("group size (members)")
        ax.set_ylabel("o-space radius (m)")
        ax.set_title("%s — %s" % (part, PART_LABELS[part]))
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=6.2, loc="upper left", framealpha=0.9)
    fig.suptitle("o-space radius vs group size: human ground truth against the engine's own channels",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(HERE, "engine_repro_scaling.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("\nwrote %s" % os.path.basename(path))


def main():
    print(RULE)
    print("ENGINE REPRODUCTION OF THE O-SPACE SCALING LAW")
    print("radius = a * size^b, refit with the most engine-derived channels the cache holds")
    print(RULE)
    results = {}
    inv = stage0()
    stage1(results)
    post = pd.read_csv(POSTERIOR_CSV, dtype={"track_id": str})
    cache = stage2(results, post)
    stage3(results, cache)
    full_rows = stage4(results)
    stage5(results)
    make_figure(results, full_rows)
    with open(os.path.join(HERE, "engine_repro_fits.json"), "w") as f:
        json.dump({"inventory": inv, "fits": results}, f, indent=2)
    print("wrote engine_repro_fits.json")


if __name__ == "__main__":
    main()
