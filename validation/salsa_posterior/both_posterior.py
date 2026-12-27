"""Build the posterior facing table for BOTH parts at the same setting.

Why this exists: `outputs/salsa_multiview_facing.csv`, the committed cocktail-party
posterior table, is the `--min-cams-seen 3` variant -- 757 of 8,336 rows carry a
confidence above groups.py's 0.3 gate, i.e. 9.1% effective coverage, not the 96%
the write-up's full-coverage row scored. Handing that to one method and the ps
table (min-cams-seen 0, 100% trusted) to the other would compare two different
channels, which is the one thing the rematch must not do.

So both parts are rebuilt here from cached detections at identical settings, and
written to scratch/. Nothing in proxemix/ or outputs/ is touched; the cocktail
party's detections cost nothing to re-read.
"""
import pathlib
import sys
import types

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from proxemix import salsa_fusion as FU
from proxemix import facing_multiview as MV

OUT = pathlib.Path("scratch/_ps_fusion")
OUT.mkdir(parents=True, exist_ok=True)
_CPP_PATH = FU.detections_path


def _ps_path(cam):
    return pathlib.Path("scratch/_salsa_fusion/cam%d_ps_detections.jsonl" % int(cam))


for k in (0, 2):
    frames = {}
    for part in ("salsa_cpp", "salsa_ps"):
        FU.detections_path = _ps_path if part == "salsa_ps" else _CPP_PATH
        MV.FU = FU
        MV.OUT_CSV = OUT / ("_mv_%s_k%d.csv" % (part, k))
        MV.OUT_DIR = OUT / ("_mvreport_%s_k%d" % (part, k))
        print("\n===== %s, min_cams_seen=%d =====" % (part, k), flush=True)
        MV.cmd_build(types.SimpleNamespace(
            salsa_root="data/salsa", part=part, folds=2,
            single_fold=False, min_cams_seen=k))
        frames[part] = pd.read_csv(MV.OUT_CSV, dtype={"track_id": str})
    both = pd.concat([frames["salsa_cpp"], frames["salsa_ps"]], ignore_index=True)
    p = OUT / ("salsa_both_posterior_k%d.csv" % k)
    both.to_csv(p, index=False)
    print("\n-> %s: %d cpp + %d ps = %d rows, %d above the 0.3 gate"
          % (p, len(frames["salsa_cpp"]), len(frames["salsa_ps"]), len(both),
             int((both.facing_conf >= 0.3).sum())), flush=True)
