"""Four cameras instead of one — the experiment the CAM1 ceiling asked for.

The question
------------
`outputs/salsa_validation.md` and the 2026-10-28 facing run left a decomposition
that points at exactly one thing:

| what the grouper is given | F1 |
|---|---|
| no usable facing | 0.551 |
| SAM-derived facing from CAM1 | 0.566 |
| true orientation on exactly the rows CAM1 covered | 0.577 |
| true orientation on every CAM1-matched person | 0.612 |
| SALSA's own annotation, every person | 0.721 |

Read down that column. Handing CAM1 a *perfect* angle estimator buys 0.011, and
handing it perfect angles for everyone it matched buys 0.046. The remaining
0.109 is people CAM1 never saw. **The wall is coverage, not accuracy** — and
SALSA ships four synchronised views, so the wall is testable rather than
permanent.

What is fused, and what is not
------------------------------
Each camera runs the CAM1 pipeline unchanged: detect "person" and "face",
project feet to the shared floor plane through that camera's own calibration,
match one-to-one against the annotated participants, and read a yaw from where
the face box sits inside the body box. That produces four facing tables keyed
`(track_id, frame)`, all in the same floor frame because all four cameras
project into it.

Fusing them is then a merge on that key, not a cross-camera association
problem. **This is a deliberate limit and the write-up must state it**: person
identity comes from the annotation, exactly as it did for CAM1, so what is
measured is whether four views give the *orientation channel* better coverage
and better angles. A deployable system would have to associate people across
cameras itself, and that is not what this scores.

Two fusion rules, both measured rather than assumed
---------------------------------------------------
* **pick-best** — per person-frame, keep the single highest-confidence estimate.
  Because the "no face box, so facing away" fallback carries a deliberately low
  confidence, this prefers a camera that actually saw a face over one that
  guessed.
* **circular-mean** — per person-frame, average every camera's angle as unit
  vectors weighted by confidence. Angles are directions, so they average on the
  circle; averaging the raw radians would put the mean of 179 degrees and -179
  degrees at zero, pointing the person exactly backwards.

Which one wins is an empirical question about whether two coarse views beat one
good one, and `compare` answers it against SALSA's annotated body pose.

Run it:
    py -m proxemix.salsa_fusion                      # self-test, no key
    py -m proxemix.salsa_fusion plan                 # what detection would cost
    py -m proxemix.salsa_fusion detect --cams 2,3,4 --max-usd 8.0
    py -m proxemix.salsa_fusion build --cams 1,2,3,4
    py -m proxemix.salsa_fusion compare

Citation: X. Alameda-Pineda et al., "SALSA: A Novel Dataset for Multimodal
Group Behavior Analysis", IEEE TPAMI 2015. CC BY-NC-SA 3.0, non-commercial.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from proxemix import sam_video
from proxemix import salsa_sam_facing as S
from proxemix.salsa_adapter import load_salsa_tracks
from proxemix.salsa_camera import SalsaCamera

# Frames and video sit outside OneDrive — 450 MB of video and 150 MB of frames
# inside a synced folder would upload forever for no gain. The calibration and
# the annotations stay in the repo, where they are small and wanted.
DEFAULT_FRAME_ROOT = os.environ.get(
    "PROXEMIX_SALSA_FRAMES", os.path.expanduser("~/proxemix-data/salsa/frames"))
DEFAULT_SALSA_ROOT = S.DEFAULT_SALSA_ROOT
DEFAULT_PART = S.DEFAULT_PART
CAMS = (1, 2, 3, 4)

DET_DIR = pathlib.Path("scratch/_salsa_fusion")
OUT_DIR = pathlib.Path("outputs/salsa_fusion")
FUSED_CSV = pathlib.Path("outputs/salsa_fused_facing.csv")

# CAM1's 1,000 calls were paid for on 2026-10-28 and are still on disk. Reusing
# them is the difference between $7.50 and $10.00 for this experiment.
CAM1_DETECTIONS = pathlib.Path(S.DEFAULT_DETECTIONS)

RULES = ("pick_best", "circular_mean", "face_first")

# `groups.py` only believes a facing estimate at or above this. It matters here
# because a fusion rule that dilutes confidence silently throws estimates away:
# the first version of `circular_mean` set confidence to the *mean* of the
# cameras' confidences, and a clear face reading averaged with another camera's
# "no face, so facing away" guess came out less confident than the clear
# reading alone. Rows over the gate fell from 49% (CAM1) to 23% (fused), and
# grouping F1 fell with them, 0.566 -> 0.551. More evidence must never mean
# less confidence, so confidence is now the best camera's, scaled by how much
# the cameras agreed.
FACING_MIN_CONF = 0.3


def frames_dir(cam, root=DEFAULT_FRAME_ROOT):
    return os.path.join(root, f"cam{int(cam)}_cpp")


def detections_path(cam):
    if int(cam) == 1 and CAM1_DETECTIONS.exists():
        return CAM1_DETECTIONS
    return DET_DIR / f"cam{int(cam)}_detections.jsonl"


# --- per-camera ---------------------------------------------------------------

def build_camera(cam, salsa_root=DEFAULT_SALSA_ROOT, part=DEFAULT_PART,
                 max_match_m=S.DEFAULT_MAX_MATCH_M, include_absent=True):
    """One camera's facing table and its coverage report. No network, no spend."""
    path = detections_path(cam)
    if not pathlib.Path(path).exists():
        raise FileNotFoundError(f"no detections for CAM{cam} at {path} — "
                                f"run `detect --cams {cam}` first")
    camera = SalsaCamera.cam(int(cam), os.path.join(salsa_root, "calibration"))
    gt = load_salsa_tracks(salsa_root, part)
    det, failures = S.load_detections(str(path))
    person = det[det.concept == sam_video.DEFAULT_PERSON_CONCEPT].reset_index(drop=True)
    face = det[det.concept == sam_video.DEFAULT_FACE_CONCEPT].reset_index(drop=True)

    matched, mstats = S.match_to_participants(person, gt, camera, max_match_m)
    facing, pairings = S.derive_facing(matched, face, camera,
                                       include_absent=include_absent)
    facing = facing.copy()
    facing["cam"] = int(cam)

    covered = set(zip(matched.loc[matched.track_id.notna(), "track_id"],
                      matched.loc[matched.track_id.notna(), "frame"]))
    gt_frames = gt[gt.frame.isin(set(person["frame"]))]
    report = {
        "cam": int(cam),
        "frames_detected": int(person["frame"].nunique()),
        "person_boxes": int(len(person)),
        "face_boxes": int(len(face)),
        "detection_failures": len(failures),
        "gt_person_frames": int(len(gt_frames)),
        "matched_person_frames": len(covered),
        "pct_annotated_people_found": round(
            100.0 * len(covered) / max(1, len(gt_frames)), 1),
        "facing_rows": int(len(facing)),
        "facing_by_source": ({str(k): int(v) for k, v in
                              facing["facing_source"].value_counts().items()}
                             if len(facing) else {}),
        "angular_error_vs_body_pose": S.angular_error(facing, gt),
    }
    return facing, report


# --- fusion -------------------------------------------------------------------

def fuse(tables, rule="pick_best"):
    """Four per-camera facing tables -> one, keyed (track_id, frame).

    `tables` is a list of DataFrames each carrying track_id, frame, facing_rad,
    facing_conf, facing_source and cam.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    allrows = pd.concat([t for t in tables if len(t)], ignore_index=True) \
        if any(len(t) for t in tables) else pd.DataFrame(
            columns=["track_id", "frame", "facing_rad", "facing_conf",
                     "facing_source", "cam"])
    if not len(allrows):
        return allrows

    if rule == "pick_best":
        out = (allrows.sort_values("facing_conf", ascending=False)
                      .drop_duplicates(subset=["track_id", "frame"])
                      .sort_values(["track_id", "frame"])
                      .reset_index(drop=True))
        out["n_cams"] = (allrows.groupby(["track_id", "frame"])["cam"]
                                .nunique()
                                .reindex(pd.MultiIndex.from_frame(
                                    out[["track_id", "frame"]]))
                                .to_numpy())
        return out

    rows = allrows
    if rule == "face_first":
        # A measurement beats a guess. "No face box, so facing away" is a
        # hemisphere rather than an angle, and averaging it into a camera that
        # actually saw the face drags a real reading toward a guess. So for any
        # person-frame where at least one camera saw a face, only those cameras
        # vote; the guess survives only where nobody saw a face.
        seen = rows["facing_source"].to_numpy() == "face"
        keys_with_face = set(map(tuple,
                                 rows.loc[seen, ["track_id", "frame"]].to_numpy()))
        keep = np.array([(t, f) in keys_with_face for t, f in
                         zip(rows["track_id"], rows["frame"])])
        rows = rows[seen | ~keep]

    # Directions average as unit vectors, never as radians. The mean of +179
    # and -179 degrees is 180, not 0; averaging the numbers would point the
    # person exactly backwards.
    g = rows.assign(
        _w=rows["facing_conf"].astype(float).clip(lower=0.0),
        _c=np.cos(rows["facing_rad"].astype(float)),
        _s=np.sin(rows["facing_rad"].astype(float)))
    g["_wc"] = g["_w"] * g["_c"]
    g["_ws"] = g["_w"] * g["_s"]
    agg = g.groupby(["track_id", "frame"]).agg(
        _wc=("_wc", "sum"), _ws=("_ws", "sum"), _w=("_w", "sum"),
        _best=("_w", "max"), n_cams=("cam", "nunique")).reset_index()
    agg["facing_rad"] = np.arctan2(agg["_ws"], agg["_wc"])
    # The resultant length over the summed weight is how much the cameras
    # agreed: 1.0 is perfect agreement, 0 is two cameras pointing opposite ways.
    r = np.hypot(agg["_wc"], agg["_ws"]) / agg["_w"].replace(0, np.nan)
    agg["agreement"] = r.fillna(0.0)
    # The best camera's confidence, discounted by disagreement. One clear
    # reading is never made less credible by a second camera that agrees, and
    # cameras pointing opposite ways still cancel to near zero.
    agg["facing_conf"] = agg["_best"] * agg["agreement"]
    best_src = (rows.sort_values("facing_conf", ascending=False)
                    .drop_duplicates(subset=["track_id", "frame"])
                    [["track_id", "frame", "facing_source"]])
    out = agg.merge(best_src, on=["track_id", "frame"], how="left")
    out["cam"] = 0                       # 0 means "fused", not any one camera
    return out[["track_id", "frame", "facing_rad", "facing_conf",
                "facing_source", "cam", "n_cams", "agreement"]] \
        .sort_values(["track_id", "frame"]).reset_index(drop=True)


def coverage(table, gt, frames):
    """What fraction of the annotated person-frames this table speaks for."""
    denom = len(gt[gt.frame.isin(set(frames))])
    have = len(table.drop_duplicates(subset=["track_id", "frame"])) if len(table) else 0
    return {"rows": int(have), "gt_person_frames": int(denom),
            "pct": round(100.0 * have / max(1, denom), 1)}


# --- self-test ----------------------------------------------------------------

def _selftest():
    # 1. circular mean does not average +179 and -179 into zero
    t = [pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": np.radians(179),
                        "facing_conf": 0.5, "facing_source": "face", "cam": 1}]),
         pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": np.radians(-179),
                        "facing_conf": 0.5, "facing_source": "face", "cam": 2}])]
    f = fuse(t, "circular_mean")
    assert len(f) == 1
    got = abs(np.degrees(float(f["facing_rad"].iloc[0])))
    assert got > 179.0, f"circular mean collapsed to {got} degrees"

    # 2. two cameras pointing opposite ways are *less* confident than one
    opposed = [pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 0.0,
                              "facing_conf": 0.8, "facing_source": "face", "cam": 1}]),
               pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": np.pi,
                              "facing_conf": 0.8, "facing_source": "face", "cam": 2}])]
    assert float(fuse(opposed, "circular_mean")["facing_conf"].iloc[0]) < 0.05

    # 3. two cameras that agree keep their confidence
    agreed = [pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 0.3,
                             "facing_conf": 0.8, "facing_source": "face", "cam": 1}]),
              pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 0.3,
                             "facing_conf": 0.8, "facing_source": "face", "cam": 2}])]
    assert abs(float(fuse(agreed, "circular_mean")["facing_conf"].iloc[0]) - 0.8) < 1e-6

    # 3b. a second camera that agrees must never make the estimate less
    #     credible than the first alone — the defect that cost 0.015 of F1
    one = [pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 0.3,
                          "facing_conf": 0.6, "facing_source": "face", "cam": 1}])]
    two = one + [pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 0.3,
                                "facing_conf": 0.25, "facing_source": "face_absent",
                                "cam": 2}])]
    for rule in ("circular_mean", "face_first"):
        c1 = float(fuse(one, rule)["facing_conf"].iloc[0])
        c2 = float(fuse(two, rule)["facing_conf"].iloc[0])
        assert c2 >= c1 - 1e-9, f"{rule}: a second camera lowered {c1} to {c2}"

    # 3c. face_first drops the "facing away" guess when a camera saw the face
    mix = [pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 0.0,
                          "facing_conf": 0.6, "facing_source": "face", "cam": 1}]),
           pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": np.pi,
                          "facing_conf": 0.25, "facing_source": "face_absent",
                          "cam": 2}]),
           pd.DataFrame([{"track_id": "b", "frame": 3, "facing_rad": 1.0,
                          "facing_conf": 0.25, "facing_source": "face_absent",
                          "cam": 2}])]
    ff = fuse(mix, "face_first").set_index("track_id")
    assert abs(float(ff.loc["a", "facing_rad"])) < 1e-9, "the guess polluted a face"
    assert abs(float(ff.loc["b", "facing_rad"]) - 1.0) < 1e-9, "the guess was lost"

    # 4. pick-best takes the confident camera and counts how many saw the person
    mixed = [pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 1.0,
                            "facing_conf": 0.2, "facing_source": "face_absent",
                            "cam": 1}]),
             pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 2.0,
                            "facing_conf": 0.7, "facing_source": "face", "cam": 3}])]
    pb = fuse(mixed, "pick_best")
    assert float(pb["facing_rad"].iloc[0]) == 2.0 and int(pb["n_cams"].iloc[0]) == 2

    # 5. fusion is a union: coverage never falls below the best single camera
    a = pd.DataFrame([{"track_id": "a", "frame": 3, "facing_rad": 0.1,
                       "facing_conf": 0.5, "facing_source": "face", "cam": 1}])
    b = pd.DataFrame([{"track_id": "b", "frame": 3, "facing_rad": 0.2,
                       "facing_conf": 0.5, "facing_source": "face", "cam": 2}])
    for rule in RULES:
        assert len(fuse([a, b], rule)) == 2, rule

    # 6. an empty camera cannot break the fusion
    empty = pd.DataFrame(columns=["track_id", "frame", "facing_rad",
                                  "facing_conf", "facing_source", "cam"])
    for rule in RULES:
        assert len(fuse([a, empty], rule)) == 1, rule
    assert len(fuse([empty, empty], "pick_best")) == 0

    # 7. the frame directory and detection paths are where the docstring says
    assert frames_dir(3).replace("\\", "/").endswith("cam3_cpp")
    assert str(detections_path(2)).replace("\\", "/").endswith(
        "_salsa_fusion/cam2_detections.jsonl")

    print("salsa_fusion self-test: 9 groups passed, no key and no network used")
    return 0


# --- commands -----------------------------------------------------------------

def _cam_list(s):
    return [int(v) for v in str(s).split(",") if str(v).strip()]


def cmd_plan(args):
    total = 0.0
    for cam in _cam_list(args.cams):
        d = frames_dir(cam, args.frame_root)
        n = len(S.list_frames(d)) if os.path.isdir(d) else 0
        have = 0
        p = detections_path(cam)
        if pathlib.Path(p).exists():
            have = len(S._load_done(str(p)))
        owed = max(0, n * S.IMAGE_CALLS_PER_FRAME - have)
        usd = sam_video.image_cost_usd(owed)
        total += usd
        print(f"CAM{cam}: {n} frames, {owed} call(s) still owed, ${usd:.2f} "
              f"({have} already on disk)")
    print(f"total still owed: ${total:.2f}")
    return 0


def cmd_detect(args):
    DET_DIR.mkdir(parents=True, exist_ok=True)
    cams = _cam_list(args.cams)
    per_cam = args.max_usd / max(1, len(cams))
    for cam in cams:
        d = frames_dir(cam, args.frame_root)
        if not os.path.isdir(d):
            print(f"CAM{cam}: no frames at {d} — extract them first",
                  file=sys.stderr)
            return 1
        print(f"\n=== CAM{cam} ===", flush=True)
        S.detect(frames_dir=d, out_path=str(detections_path(cam)),
                 max_usd=per_cam, workers=args.workers)
    return 0


def cmd_build(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cams = _cam_list(args.cams)
    gt = load_salsa_tracks(args.salsa_root, args.part)
    tables, reports = [], {}
    for cam in cams:
        t, r = build_camera(cam, args.salsa_root, args.part)
        tables.append(t)
        reports[f"cam{cam}"] = r
        print(f"CAM{cam}: {r['pct_annotated_people_found']}% of annotated "
              f"people matched, {r['facing_rows']} facing rows, median angular "
              f"error {r['angular_error_vs_body_pose'].get('all', {}).get('median_deg')}°",
              flush=True)

    frames = sorted({int(f) for t in tables if len(t) for f in t["frame"]})
    FUSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    for rule in RULES:
        f = fuse(tables, rule)
        cov = coverage(f, gt, frames)
        err = S.angular_error(f, gt)
        # Rows at or above the grouper's gate are the ones that will actually
        # be used. Coverage that sits under the gate changes nothing, which is
        # the trap the first version of this fell into.
        usable = int((f["facing_conf"] >= FACING_MIN_CONF).sum()) if len(f) else 0
        reports[rule] = {
            "coverage": cov, "angular_error_vs_body_pose": err,
            "rows": int(len(f)), "rows_above_gate": usable,
            "pct_above_gate": round(100.0 * usable / max(1, len(f)), 1)}
        print(f"\nfused[{rule}]: {cov['pct']}% coverage ({cov['rows']} rows), "
              f"{usable} above the {FACING_MIN_CONF} gate, median angular "
              f"error {err.get('all', {}).get('median_deg')}°")
        out = f.copy()
        out.insert(0, "part", args.part)
        out.to_csv(FUSED_CSV.with_name(f"salsa_fused_{rule}.csv"), index=False)

    # Deliberately no automatic winner. Angular error picked `circular_mean`
    # the first time and grouping F1 got *worse*, so the rule is chosen by
    # scoring each one through `salsa_validation`, which is the thing the
    # project actually cares about.
    (OUT_DIR / "fusion_report.json").write_text(
        json.dumps(reports, indent=2, default=str), encoding="utf-8")
    print(f"\nwritten: one CSV per rule beside {FUSED_CSV.name}, and "
          f"{OUT_DIR / 'fusion_report.json'}")
    print("score each with: py -m proxemix.salsa_validation --facing sam "
          "--sam-facing-csv outputs/salsa_fused_<rule>.csv --parts salsa_cpp")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="fuse SALSA's four cameras into one facing channel")
    ap.add_argument("--salsa-root", default=DEFAULT_SALSA_ROOT)
    ap.add_argument("--frame-root", default=DEFAULT_FRAME_ROOT)
    ap.add_argument("--part", default=DEFAULT_PART)
    ap.add_argument("--cams", default="1,2,3,4")
    ap.add_argument("--max-usd", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=6)
    sub = ap.add_subparsers(dest="cmd")
    for name in ("plan", "detect", "build"):
        p = sub.add_parser(name)
        p.add_argument("--salsa-root", default=DEFAULT_SALSA_ROOT)
        p.add_argument("--frame-root", default=DEFAULT_FRAME_ROOT)
        p.add_argument("--part", default=DEFAULT_PART)
        p.add_argument("--cams", default="1,2,3,4")
        p.add_argument("--max-usd", type=float, default=8.0)
        p.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    if args.cmd is None:
        return _selftest()
    return {"plan": cmd_plan, "detect": cmd_detect, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
