"""Poster-session facing: the cocktail party's pipeline, pointed at ps.

Nothing in proxemix/ is modified. The two things that are cocktail-party-specific
in `salsa_fusion` are module-level and swapped here at the call site:

  * `detections_path(cam)` hardcodes the cpp JSONL names (and short-circuits CAM1
    to the 2026-10-28 cached cocktail-party run);
  * the per-rule CSVs are written into `outputs/`.

Everything that decides a number -- matching, yaw derivation, the three fusion
rules, the posterior, the confidence gate -- is the published code called
unchanged. Outputs go to scratch/, mirroring where the cpp equivalents live in
outputs/.
"""
import json
import pathlib
import sys
import types

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from proxemix import salsa_fusion as FU
from proxemix import salsa_sam_facing as S
from proxemix import facing_multiview as MV
from proxemix.salsa_adapter import load_salsa_tracks

PART = "salsa_ps"
ROOT = "data/salsa"
OUT = pathlib.Path("scratch/_ps_fusion")
OUT.mkdir(parents=True, exist_ok=True)

# --- the one swap: where this part's detections live -------------------------
FU.detections_path = lambda cam: pathlib.Path(
    "scratch/_salsa_fusion/cam%d_ps_detections.jsonl" % int(cam))
MV.FU = FU

report = {"part": PART}
gt = load_salsa_tracks(ROOT, PART)

tables = []
for cam in FU.CAMS:
    t, r = FU.build_camera(cam, ROOT, PART)
    tables.append(t)
    report["cam%d" % cam] = r
    e = r["angular_error_vs_body_pose"]
    print("CAM%d: %s%% of annotated people matched (%d/%d), %d person boxes, "
          "%d face boxes, %d facing rows, median angular error %sdeg "
          "(face_seen %sdeg, n=%s)"
          % (cam, r["pct_annotated_people_found"], r["matched_person_frames"],
             r["gt_person_frames"], r["person_boxes"], r["face_boxes"],
             r["facing_rows"], e.get("all", {}).get("median_deg"),
             e.get("face_seen", {}).get("median_deg"),
             e.get("face_seen", {}).get("n")), flush=True)

frames = sorted({int(f) for t in tables if len(t) for f in t["frame"]})
print("\n%d distinct detected frames across the four cameras" % len(frames))

for rule in FU.RULES:
    f = FU.fuse(tables, rule)
    cov = FU.coverage(f, gt, frames)
    err = S.angular_error(f, gt)
    usable = int((f["facing_conf"] >= FU.FACING_MIN_CONF).sum()) if len(f) else 0
    report[rule] = {"coverage": cov, "angular_error_vs_body_pose": err,
                    "rows": int(len(f)), "rows_above_gate": usable,
                    "pct_above_gate": round(100.0 * usable / max(1, len(f)), 1)}
    print("fused[%s]: %s%% coverage (%d of %d rows), %d above the %s gate, "
          "median angular error %sdeg"
          % (rule, cov["pct"], cov["rows"], cov["gt_person_frames"], usable,
             FU.FACING_MIN_CONF, err.get("all", {}).get("median_deg")),
          flush=True)
    out = f.copy()
    out.insert(0, "part", PART)
    out.to_csv(OUT / ("salsa_ps_fused_%s.csv" % rule), index=False)

# --- the posterior, cross-fitted exactly as the cpp run did ------------------
print("\n=== posterior ===", flush=True)
MV.OUT_CSV = OUT / "salsa_ps_multiview_facing.csv"
MV.OUT_DIR = OUT
args = types.SimpleNamespace(salsa_root=ROOT, part=PART, folds=2,
                             single_fold=False, min_cams_seen=0)
MV.cmd_build(args)

(OUT / "ps_fusion_report.json").write_text(
    json.dumps(report, indent=2, default=str), encoding="utf-8")
print("\nwritten: %s" % OUT)
