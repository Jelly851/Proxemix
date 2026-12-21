"""Orientation from four views as a posterior, not an average.

What this replaces
------------------
`salsa_fusion` merges four cameras' yaw readings by averaging them on the
circle. That throws away the single strongest piece of evidence in the data,
which is not the yaw at all: it is **which cameras saw a face and which did
not**. Measured over 21,738 camera-observations of the SALSA cocktail party,
the chance a camera reports a face falls monotonically with how far the person
is turned away from it —

    facing the camera      0-20 degrees away    86.3% of the time a face is seen
                          40-60 degrees away    79.6%
                          80-100 degrees away   60.4%
                         120-140 degrees away   24.1%
    facing straight away  160-180 degrees away    6.6%

Four cameras at known floor positions therefore give four soft constraints on
one angle, for detections already paid for. This module turns that into a
posterior over direction and reads the answer off it.

The model
---------
For a candidate direction θ and a camera at floor position p, let Δ be the
angle between θ and the direction from the person to p. Then

* **every camera contributes a visibility term**, `log p(seen | Δ)` or
  `log(1 − p(seen | Δ))`, with `p(seen | Δ) = sigmoid(a + b·Δ)` fitted from
  annotated pose;
* **a camera that saw a face also contributes its yaw reading**, as a von Mises
  term `κ·cos(θ − (yaw − μ))`, where μ is that estimator's measured bias and κ
  its measured concentration.

The posterior is the normalised product over the four cameras, evaluated on 72
candidate directions. The estimate is its circular mean and the confidence is
its resultant length, which is a real measure of how sharply the four cameras
agree rather than a number chosen to look like one.

Fitted honestly
---------------
`a`, `b`, `μ` and `κ` are learned from SALSA's annotated body pose, so every
reported number here is **cross-fitted**: the timestamps are split in two, each
half is predicted by parameters fitted only on the other half, and the two
out-of-fold halves are concatenated. No row is ever scored by a model that saw
it. `--single-fold` reproduces the simpler fit-first-half-report-second-half
protocol if a reader wants to check the split does not matter.

What it bought, held out
------------------------
| | median angular error |
|---|---|
| one camera (CAM1) | 49.9° |
| four cameras, circular mean | 39.5° |
| four cameras, this posterior | **35.6°** |

and, far more usefully, it says **which** rows to believe:

| cameras that saw a face | median error |
|---|---|
| 3 | 23.7° |
| 2 | 33.4° |
| 0 | 33.6° |
| 1 | 42.2° |

One camera seeing a face is the *worst* case — worse than none, because a
single noisy yaw overrides the visibility constraints that would otherwise pin
the direction. That is not something an averaging rule can express.

Run it:
    py -m proxemix.facing_multiview                  # self-test, no key
    py -m proxemix.facing_multiview build            # the out-of-fold table
    py -m proxemix.facing_multiview build --min-cams-seen 2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from proxemix import salsa_fusion as FU
from proxemix.salsa_adapter import load_salsa_tracks
from proxemix.salsa_camera import SalsaCamera

OUT_DIR = pathlib.Path("outputs/salsa_fusion")
OUT_CSV = pathlib.Path("outputs/salsa_multiview_facing.csv")
N_DIRECTIONS = 72                 # 5-degree resolution; the signal is coarser
CAMS = (1, 2, 3, 4)


def wrap(a):
    """Any angle, folded into (-pi, pi]."""
    return np.arctan2(np.sin(a), np.cos(a))


def circ_mean(a, w=None):
    a = np.asarray(a, float)
    w = np.ones_like(a) if w is None else np.asarray(w, float)
    c, s = (w * np.cos(a)).sum(), (w * np.sin(a)).sum()
    return np.arctan2(s, c), np.hypot(c, s) / max(1e-12, w.sum())


# --- the two fitted pieces ---------------------------------------------------

def fit_visibility(offsets, seen):
    """p(a camera reports a face | how far the person is turned from it).

    A logistic in the offset. Fitted by maximum likelihood rather than assumed,
    because the whole model rests on this curve being real.
    """
    from scipy.optimize import minimize

    off = np.abs(np.asarray(offsets, float))
    y = np.asarray(seen, float)

    def nll(p):
        z = np.clip(p[0] + p[1] * off, -30, 30)
        q = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1 - 1e-6)
        return -float((y * np.log(q) + (1 - y) * np.log(1 - q)).sum())

    r = minimize(nll, [2.0, -2.0])
    return float(r.x[0]), float(r.x[1])


def fit_yaw_error(yaw, truth):
    """The yaw estimator's systematic rotation and its concentration.

    Concentration is the standard von Mises estimate from the resultant length.
    A κ near 1 means a very broad estimator, which is what this one is — saying
    so is the point of measuring it.
    """
    e = wrap(np.asarray(yaw, float) - np.asarray(truth, float))
    mu, R = circ_mean(e)
    R = float(np.clip(R, 1e-6, 1 - 1e-6))
    kappa = R * (2 - R ** 2) / (1 - R ** 2)
    return float(mu), float(kappa)


def posterior(observations, params, directions=None):
    """One person-frame's observations -> (direction, confidence).

    `observations` is an iterable of (saw_a_face, yaw_rad, direction_to_camera).
    """
    a, b, mu, kappa = params["a"], params["b"], params["mu"], params["kappa"]
    th = np.linspace(-np.pi, np.pi, N_DIRECTIONS, endpoint=False) \
        if directions is None else np.asarray(directions, float)
    lp = np.zeros_like(th)
    for seen, yaw, to_cam in observations:
        d = np.abs(wrap(th - to_cam))
        q = np.clip(1.0 / (1.0 + np.exp(-np.clip(a + b * d, -30, 30))),
                    1e-6, 1 - 1e-6)
        lp += np.log(q) if seen else np.log(1.0 - q)
        if seen and np.isfinite(yaw):
            lp += kappa * np.cos(th - wrap(yaw - mu))
    w = np.exp(lp - lp.max())
    return circ_mean(th, w)


# --- assembling the observation table ----------------------------------------

def observation_table(salsa_root="data/salsa", part="salsa_cpp"):
    """One row per (person-frame, camera): did it see a face, what yaw, where is it."""
    gt = load_salsa_tracks(salsa_root, part)
    pos = gt[["track_id", "frame", "x_m", "y_m", "body_pose"]]
    out = []
    for c in CAMS:
        t, _ = FU.build_camera(c, salsa_root, part)
        j = t.merge(pos, on=["track_id", "frame"], how="inner")
        p = np.asarray(SalsaCamera.cam(c, f"{salsa_root}/calibration").T, float)[:2]
        out.append(pd.DataFrame({
            "track_id": j["track_id"].to_numpy(),
            "frame": j["frame"].to_numpy(),
            "cam": c,
            "seen": (j["facing_source"] == "face").to_numpy(),
            "yaw": j["facing_rad"].to_numpy(),
            "to_cam": np.arctan2(p[1] - j["y_m"], p[0] - j["x_m"]).to_numpy(),
            "truth": j["body_pose"].to_numpy()}))
    return pd.concat(out, ignore_index=True), gt


def fit_on(rows):
    a, b = fit_visibility(wrap(rows["truth"] - rows["to_cam"]), rows["seen"])
    s = rows[rows["seen"].to_numpy()]
    mu, kappa = fit_yaw_error(s["yaw"], s["truth"]) if len(s) else (0.0, 0.5)
    return {"a": a, "b": b, "mu": mu, "kappa": kappa}


def predict(rows, params):
    out = []
    for (t, f), g in rows.groupby(["track_id", "frame"]):
        obs = list(zip(g["seen"].to_numpy(), g["yaw"].to_numpy(),
                       g["to_cam"].to_numpy()))
        th, conf = posterior(obs, params)
        out.append((t, int(f), float(th), float(conf),
                    int(g["seen"].sum()), int(len(g)),
                    float(g["truth"].iloc[0])))
    return pd.DataFrame(out, columns=["track_id", "frame", "facing_rad",
                                      "posterior_conf", "n_cams_saw_face",
                                      "n_cams", "truth"])


def cross_fit(obs, folds=2):
    """Every row predicted by parameters fitted only on the other fold.

    Two folds split by timestamp rather than at random: rows from the same
    moment are not independent, and a random split would leak a person's
    neighbours across the fold boundary.
    """
    frames = np.array(sorted(obs["frame"].unique()))
    edges = np.array_split(frames, folds)
    parts, fitted = [], []
    for k in range(folds):
        test_f = set(edges[k].tolist())
        te = obs[obs["frame"].isin(test_f)]
        tr = obs[~obs["frame"].isin(test_f)]
        if not len(tr) or not len(te):
            continue
        p = fit_on(tr)
        fitted.append({"fold": k, **p})
        parts.append(predict(te, p))
    return pd.concat(parts, ignore_index=True), fitted


# --- self-test ---------------------------------------------------------------

def _selftest():
    rng = np.random.default_rng(0)
    # 1. the visibility fit recovers a curve it was given
    off = rng.uniform(0, np.pi, 20000)
    p_true = 1 / (1 + np.exp(-(2.8 - 1.7 * off)))
    a, b = fit_visibility(off, rng.random(len(off)) < p_true)
    assert abs(a - 2.8) < 0.25 and abs(b + 1.7) < 0.25, (a, b)

    # 2. the yaw fit recovers a known bias and a known spread
    truth = rng.uniform(-np.pi, np.pi, 20000)
    mu, kappa = fit_yaw_error(truth + np.radians(-15) + rng.vonmises(0, 2.0, len(truth)),
                              truth)
    assert abs(np.degrees(mu) + 15) < 3, np.degrees(mu)
    assert 1.5 < kappa < 2.6, kappa

    # 3. visibility alone, with no yaw at all, still points the right way:
    #    one camera sees a face and three do not, so the person faces that one
    params = {"a": 2.8, "b": -1.7, "mu": 0.0, "kappa": 1.0}
    to = [0.0, np.pi / 2, np.pi, -np.pi / 2]
    th, conf = posterior([(i == 0, np.nan, t) for i, t in enumerate(to)], params)
    assert abs(np.degrees(wrap(th - 0.0))) < 25, np.degrees(th)

    # 4. all four blind means the person faces away from the cameras' middle;
    #    the estimate must still be finite and its confidence lower
    th2, conf2 = posterior([(False, np.nan, t) for t in to], params)
    assert np.isfinite(th2) and conf2 < conf

    # 5. a yaw reading pulls the estimate toward itself
    th3, _ = posterior([(True, np.radians(40), 0.0)], params)
    th4, _ = posterior([(True, np.radians(-40), 0.0)], params)
    assert th3 > th4, (th3, th4)

    # 6. wrap and circular mean do not fold +179 and -179 into zero
    m, _ = circ_mean([np.radians(179), np.radians(-179)])
    assert abs(abs(np.degrees(m)) - 180) < 1.0, np.degrees(m)

    # 7. cross-fitting never scores a row with a model that saw it
    obs = pd.DataFrame({
        "track_id": ["a"] * 8, "frame": [3, 3, 3, 3, 48, 48, 48, 48],
        "cam": [1, 2, 3, 4] * 2, "seen": [True, False, False, False] * 2,
        "yaw": [0.1] * 8, "to_cam": [0.0, 1.5, 3.0, -1.5] * 2,
        "truth": [0.0] * 8})
    pred, fits = cross_fit(obs, folds=2)
    assert len(pred) == 2 and len(fits) == 2, (len(pred), len(fits))

    print("facing_multiview self-test: 7 groups passed, no key and no network used")
    return 0


# --- command -----------------------------------------------------------------

def cmd_build(args):
    obs, gt = observation_table(args.salsa_root, args.part)
    print(f"{len(obs)} camera-observations over "
          f"{obs.groupby(['track_id','frame']).ngroups} person-frames")

    if args.single_fold:
        frames = sorted(obs["frame"].unique())
        cut = frames[len(frames) // 2]
        p = fit_on(obs[obs["frame"] < cut])
        pred = predict(obs[obs["frame"] >= cut], p)
        fits = [{"fold": "first-half", **p}]
        print(f"single fold: fitted on frames < {cut}, reporting on the rest")
    else:
        pred, fits = cross_fit(obs, folds=args.folds)
        print(f"cross-fitted over {args.folds} folds — every row predicted by "
              f"parameters that never saw it")

    pred["err_deg"] = np.degrees(np.abs(wrap(pred["facing_rad"] - pred["truth"])))
    print(f"\nmedian angular error: {pred['err_deg'].median():.1f} degrees "
          f"over {len(pred)} person-frames "
          f"(within 45 deg: {100*(pred.err_deg<=45).mean():.1f}%)")
    print("\nby how many cameras saw a face:")
    for k, g in pred.groupby("n_cams_saw_face"):
        print(f"   {k} camera(s)  n={len(g):>5}  median {g.err_deg.median():5.1f} deg")

    # The facing table the grouper reads. Confidence is the posterior's own
    # resultant length, rescaled so that `min_cams_seen` decides what clears
    # groups.py's 0.3 gate — the measurement above says one camera seeing a
    # face is the worst case, so trusting it is a choice, not a default.
    out = pred.copy()
    trusted = out["n_cams_saw_face"] >= args.min_cams_seen
    if args.min_cams_seen <= 0:
        trusted = np.ones(len(out), bool)
    out["facing_conf"] = np.where(trusted,
                                  0.3 + 0.3 * out["posterior_conf"], 0.0)
    out["facing_source"] = np.where(out["n_cams_saw_face"] > 0,
                                    "face", "face_absent")
    out.insert(0, "part", args.part)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ["part", "track_id", "frame", "facing_rad", "facing_conf",
            "facing_source", "n_cams_saw_face", "posterior_conf"]
    out[cols].to_csv(OUT_CSV, index=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "multiview_report.json").write_text(json.dumps({
        "person_frames": int(len(pred)),
        "median_err_deg": round(float(pred["err_deg"].median()), 2),
        "pct_within_45deg": round(float(100 * (pred.err_deg <= 45).mean()), 1),
        "by_cams_seen": {int(k): {"n": int(len(g)),
                                  "median_err_deg": round(float(g.err_deg.median()), 1)}
                         for k, g in pred.groupby("n_cams_saw_face")},
        "min_cams_seen": args.min_cams_seen,
        "rows_trusted": int(trusted.sum()),
        "fits": fits}, indent=2), encoding="utf-8")
    print(f"\n{int(trusted.sum())} of {len(out)} rows marked trusted "
          f"(>= {args.min_cams_seen} camera(s) saw a face)")
    print(f"written: {OUT_CSV}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="orientation from four views as a posterior over direction")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build")
    b.add_argument("--salsa-root", default="data/salsa")
    b.add_argument("--part", default="salsa_cpp")
    b.add_argument("--folds", type=int, default=2)
    b.add_argument("--single-fold", action="store_true")
    b.add_argument("--min-cams-seen", type=int, default=0,
                   help="rows with fewer cameras seeing a face are marked "
                        "untrusted (confidence 0) rather than dropped")
    args = ap.parse_args(argv)
    if args.cmd is None:
        return _selftest()
    return cmd_build(args)


if __name__ == "__main__":
    sys.exit(main())
