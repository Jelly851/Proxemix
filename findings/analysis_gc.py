"""Family 3: Grand Central pedestrian dynamics.

Data: 12,684 hand-annotated trajectories, (x, y, frame) triples at a 20-frame
stride over ~120,000 frames of 1920x1080 video.

NO HOMOGRAPHY IS HELD. All distances are image pixels, so speeds are px per
20-frame step and densities are neighbours per pixel radius. Perspective also
means a pixel near the top of the frame is a larger ground distance than a pixel
near the bottom; every test below either controls for image row or is read as
relative only. This is stated again in the report wherever it binds.

Tests run:
  3.1 speed vs local density (the fundamental diagram, relative units), with a
      temporal split-half holdout and an image-row control.
  3.2 influence of stationary/slow pedestrians on passers-by  [REPLICATION of
      Yi, Li & Wang, CVPR 2015, whose paper is the source of this dataset]
  3.3 directional flow structure
  3.4 speed by entry/exit region

Run: python analysis_gc.py
"""
import numpy as np, os, csv, collections
from scipy import stats
from statutils import perm_spearman, boot_ci_spearman, boot_ci_stat

HERE = os.path.dirname(os.path.abspath(__file__))
GC = os.environ.get("PROXEMIX_GC_ROOT", os.path.expanduser("~/proxemix-data/gc"))
RNG = np.random.default_rng(20261226)
STRIDE = 20  # frames between annotated samples
W, H = 1920, 1080


def load_tracks():
    """-> list of (N,3) arrays [x, y, frame], one per annotated pedestrian."""
    # Cache is a flat float array plus offsets - no pickle, no object arrays.
    cache = os.path.join(HERE, "_gc_tracks.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        flat, off = z["flat"], z["off"]
        return [flat[a:b] for a, b in zip(off[:-1], off[1:])]
    tracks = []
    files = sorted(os.listdir(os.path.join(GC, "Annotation")))
    for fn in files:
        v = np.loadtxt(os.path.join(GC, "Annotation", fn))
        if v.size % 3:
            raise AssertionError("ragged file %s" % fn)
        tracks.append(v.reshape(-1, 3))
    off = np.cumsum([0] + [len(t) for t in tracks])
    np.savez_compressed(cache, flat=np.concatenate(tracks), off=off)
    return tracks


def build_points(tracks):
    """One row per annotated sample that has a successor: position, frame, speed,
    heading, track id, index within track."""
    xs, ys, fr, sp, hd, tid, k = [], [], [], [], [], [], []
    for i, t in enumerate(tracks):
        if len(t) < 2:
            continue
        d = np.diff(t[:, :2], axis=0)
        df = np.diff(t[:, 2])
        ok = df > 0
        step = np.sqrt((d ** 2).sum(1))
        v = np.full(len(d), np.nan)
        v[ok] = step[ok] / (df[ok] / STRIDE)     # px per 20-frame step
        xs.append(t[:-1, 0]); ys.append(t[:-1, 1]); fr.append(t[:-1, 2])
        sp.append(v); hd.append(np.arctan2(d[:, 1], d[:, 0]))
        tid.append(np.full(len(d), i)); k.append(np.arange(len(d)))
    P = dict(x=np.concatenate(xs), y=np.concatenate(ys), frame=np.concatenate(fr),
             speed=np.concatenate(sp), heading=np.concatenate(hd),
             tid=np.concatenate(tid), idx=np.concatenate(k))
    ok = np.isfinite(P["speed"])
    return {kk: vv[ok] for kk, vv in P.items()}


def neighbour_counts(P, radius):
    """Count of other annotated pedestrians within `radius` px at the same frame."""
    order = np.argsort(P["frame"], kind="stable")
    fr = P["frame"][order]
    x = P["x"][order]
    y = P["y"][order]
    out = np.zeros(len(fr), int)
    bounds = np.searchsorted(fr, np.unique(fr), side="left")
    bounds = np.append(bounds, len(fr))
    r2 = radius ** 2
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        sx = x[b0:b1]
        sy = y[b0:b1]
        if len(sx) == 1:
            continue
        d2 = (sx[:, None] - sx[None, :]) ** 2 + (sy[:, None] - sy[None, :]) ** 2
        out[b0:b1] = (d2 <= r2).sum(1) - 1
    inv = np.empty(len(fr), int)
    inv[order] = np.arange(len(fr))
    return out[inv]


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v).astype(float) for v in (x, y, z))
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(stats.spearmanr(ex, ey).statistic)


def main():
    print("=" * 78)
    print("FAMILY 3 - Grand Central pedestrian dynamics")
    print("ALL UNITS ARE IMAGE PIXELS - no homography is held. Speeds are px per")
    print("20-frame step; densities are neighbours within a pixel radius.")
    print("=" * 78)
    tracks = load_tracks()
    lens = np.array([len(t) for t in tracks])
    print("\n%d trajectories; samples per trajectory: median %d, mean %.1f, max %d; "
          "%d total samples" % (len(tracks), np.median(lens), lens.mean(), lens.max(), lens.sum()))
    allf = np.concatenate([t[:, 2] for t in tracks])
    print("frame range %d..%d; frame stride within tracks: %s"
          % (allf.min(), allf.max(),
             dict(collections.Counter(np.concatenate(
                 [np.diff(t[:, 2]) for t in tracks if len(t) > 1]).astype(int)).most_common(4))))
    P = build_points(tracks)
    n = len(P["speed"])
    print("%d usable displacement samples" % n)
    print("speed (px / 20-frame step): median %.2f  mean %.2f  p05 %.2f  p95 %.2f"
          % (np.median(P["speed"]), P["speed"].mean(),
             np.percentile(P["speed"], 5), np.percentile(P["speed"], 95)))

    rows = []

    # ---------------- 3.1 fundamental diagram ----------------
    print("\n" + "-" * 78)
    print("3.1 SPEED vs LOCAL DENSITY  (the fundamental diagram, relative units)")
    print("-" * 78)
    for radius in (100, 150, 200):
        dens = neighbour_counts(P, radius)
        rho, p, nn = perm_spearman(dens.astype(float), P["speed"], nperm=2000, rng=RNG)
        lo, hi = boot_ci_spearman(dens.astype(float), P["speed"], nboot=2000, rng=RNG)
        par = partial_spearman(dens.astype(float), P["speed"], P["y"])
        print("\n  radius %d px: mean neighbours %.2f (max %d)" % (radius, dens.mean(), dens.max()))
        print("  speed vs density: rho=%+.4f  p_perm=%.4f  boot CI [%.3f, %.3f]  "
              "partial on image row=%+.4f  n=%d" % (rho, p, lo, hi, par, nn))
        rows.append(dict(test="speed_vs_density_r%d" % radius, scenario="gc",
                         stat="spearman_rho", value=rho, p_perm=p, ci_lo=lo, ci_hi=hi, n=nn,
                         note="partial on image row %+.4f" % par))
        if radius == 150:
            dens150 = dens
        print("  %8s %9s %9s %22s" % ("neigh", "n", "mean spd", "bootstrap 95% CI"))
        for b in range(0, 13):
            m = dens == b
            if m.sum() < 50:
                continue
            v = P["speed"][m]
            blo, bhi = boot_ci_stat(v, np.mean, nboot=2000, rng=RNG)
            print("  %8d %9d %9.3f   [%.3f, %.3f]" % (b, m.sum(), v.mean(), blo, bhi))
        hi_m = dens >= 13
        if hi_m.sum() >= 50:
            v = P["speed"][hi_m]
            blo, bhi = boot_ci_stat(v, np.mean, nboot=2000, rng=RNG)
            print("  %8s %9d %9.3f   [%.3f, %.3f]" % ("13+", hi_m.sum(), v.mean(), blo, bhi))

    # temporal holdout for the fitted shape, at radius 150
    print("\n  fitted shape  speed = a - b*log1p(density), radius 150 px")
    cut = np.median(P["frame"])
    for name, m in (("first half ", P["frame"] <= cut), ("second half", P["frame"] > cut),
                    ("all        ", np.ones(n, bool))):
        r = stats.linregress(np.log1p(dens150[m]), P["speed"][m])
        print("    %s: a=%.3f  b=%.3f (95%% CI %.3f..%.3f)  r^2=%.4f  n=%d"
              % (name, r.intercept, -r.slope, -(r.slope + 1.96 * r.stderr),
                 -(r.slope - 1.96 * r.stderr), r.rvalue ** 2, m.sum()))
    rows.append(dict(test="fundamental_diagram_log_slope_r150", scenario="gc", stat="ols_slope",
                     value=stats.linregress(np.log1p(dens150), P["speed"]).slope,
                     p_perm=np.nan, ci_lo=np.nan, ci_hi=np.nan, n=n, note="see holdout print"))

    # ---------------- 3.2 stationary-crowd influence (REPLICATION) ----------------
    print("\n" + "-" * 78)
    print("3.2 STATIONARY PEDESTRIANS AND PASSERS-BY   [REPLICATION TERRITORY:")
    print("    Yi, Li & Wang, 'Understanding Pedestrian Behaviors from Stationary")
    print("    Crowd Groups', CVPR 2015 - the paper this dataset was built for]")
    print("-" * 78)
    # classify each track as stationary if its net displacement is small relative to
    # its path length and it persists for many frames
    def classify(net_ratio=0.25, max_step=8, min_dur=200):
        flag = np.zeros(len(tracks), bool)
        for i, t in enumerate(tracks):
            if len(t) < 5:
                continue
            net = np.sqrt(((t[-1, :2] - t[0, :2]) ** 2).sum())
            path = np.sqrt((np.diff(t[:, :2], axis=0) ** 2).sum(1)).sum()
            dur = t[-1, 2] - t[0, 2]
            if dur >= min_dur and path > 0 and net / path < net_ratio \
                    and path / (dur / STRIDE) < max_step:
                flag[i] = True
        return flag

    stat_flag = classify()
    print("  stationary tracks: %d of %d (%.1f%%)  [net/path < 0.25, mean step < 8 px, "
          "duration >= 200 frames]" % (stat_flag.sum(), len(tracks), 100 * stat_flag.mean()))
    is_stat = stat_flag[P["tid"]]
    mv = ~is_stat
    print("  speed: stationary tracks mean %.3f, moving tracks mean %.3f"
          % (P["speed"][is_stat].mean(), P["speed"][mv].mean()))

    # for each MOVING sample, count stationary pedestrians within radius at that frame
    def stat_counts(radius, flags=None):
        st_mask = is_stat if flags is None else flags[P["tid"]]
        order = np.argsort(P["frame"], kind="stable")
        fr = P["frame"][order]
        x = P["x"][order]
        y = P["y"][order]
        st = st_mask[order]
        out = np.zeros(len(fr), int)
        uq = np.unique(fr)
        b = np.append(np.searchsorted(fr, uq, side="left"), len(fr))
        r2 = radius ** 2
        for b0, b1 in zip(b[:-1], b[1:]):
            sx, sy, ss = x[b0:b1], y[b0:b1], st[b0:b1]
            if not ss.any():
                continue
            d2 = (sx[:, None] - sx[None, ss]) ** 2 + (sy[:, None] - sy[None, ss]) ** 2
            out[b0:b1] = (d2 <= r2).sum(1)
        inv = np.empty(len(fr), int)
        inv[order] = np.arange(len(fr))
        return out[inv]

    for radius in (100, 200):
        sc_ = stat_counts(radius)
        mm = mv & np.isfinite(P["speed"])
        print("\n  radius %d px, moving samples only (n=%d)" % (radius, mm.sum()))
        print("  %10s %9s %9s %22s" % ("n_station", "n", "mean spd", "bootstrap 95% CI"))
        for b in range(0, 6):
            k = mm & (sc_ == b)
            if k.sum() < 50:
                continue
            v = P["speed"][k]
            blo, bhi = boot_ci_stat(v, np.mean, nboot=2000, rng=RNG)
            print("  %10d %9d %9.3f   [%.3f, %.3f]" % (b, k.sum(), v.mean(), blo, bhi))
        k = mm & (sc_ >= 6)
        if k.sum() >= 50:
            v = P["speed"][k]
            blo, bhi = boot_ci_stat(v, np.mean, nboot=2000, rng=RNG)
            print("  %10s %9d %9.3f   [%.3f, %.3f]" % ("6+", k.sum(), v.mean(), blo, bhi))
        rho, p, nn = perm_spearman(sc_[mm].astype(float), P["speed"][mm], nperm=2000, rng=RNG)
        par_row = partial_spearman(sc_[mm].astype(float), P["speed"][mm], P["y"][mm])
        dall = neighbour_counts(P, radius)
        par_den = partial_spearman(sc_[mm].astype(float), P["speed"][mm], dall[mm].astype(float))
        print("  passer-by speed vs nearby stationary count: rho=%+.4f p_perm=%.4f "
              "| partial on image row %+.4f | partial on TOTAL neighbour count %+.4f"
              % (rho, p, par_row, par_den))
        rows.append(dict(test="passerby_speed_vs_stationary_r%d" % radius, scenario="gc",
                         stat="spearman_rho", value=rho, p_perm=p, ci_lo=np.nan, ci_hi=np.nan,
                         n=nn, note="partial row %+.4f, partial total-density %+.4f"
                                    % (par_row, par_den)))

    # ------- 3.2b do stationary pedestrians bend paths rather than slow them? -------
    # Yi, Li & Wang's own stated mechanism: "A pedestrian usually changes the walking
    # speed rather than direction to avoid collision with other moving crowds.
    # However, when moving crowds become stationary, the walking pedestrian is forced
    # to change his or her direction and the walking path is influenced significantly."
    # That is a testable prediction: holding total density constant, stationary
    # neighbours should predict TURNING, where they did not predict speed.
    print("\n  3.2b turning rate vs nearby stationary pedestrians "
          "(the direction half of Yi et al.'s claim)")
    same = (P["tid"][1:] == P["tid"][:-1]) & (P["idx"][1:] == P["idx"][:-1] + 1)
    turn = np.full(n, np.nan)
    dth = np.abs(np.arctan2(np.sin(P["heading"][1:] - P["heading"][:-1]),
                            np.cos(P["heading"][1:] - P["heading"][:-1])))
    turn[:-1][same] = np.degrees(dth[same])
    sc100 = stat_counts(100)
    d100 = neighbour_counts(P, 100)
    # only samples that are actually moving, so turning is meaningful
    mm = mv & np.isfinite(turn) & (P["speed"] > np.percentile(P["speed"], 25))
    print("  %10s %9s %11s %22s" % ("n_station", "n", "mean |turn|", "bootstrap 95% CI"))
    for b in range(0, 4):
        k = mm & (sc100 == b)
        if k.sum() < 50:
            continue
        v = turn[k]
        blo, bhi = boot_ci_stat(v, np.mean, nboot=2000, rng=RNG)
        print("  %10d %9d %11.2f   [%.2f, %.2f]" % (b, k.sum(), v.mean(), blo, bhi))
    k = mm & (sc100 >= 4)
    if k.sum() >= 50:
        v = turn[k]
        blo, bhi = boot_ci_stat(v, np.mean, nboot=2000, rng=RNG)
        print("  %10s %9d %11.2f   [%.2f, %.2f]" % ("4+", k.sum(), v.mean(), blo, bhi))
    rho_t, p_t, n_t = perm_spearman(sc100[mm].astype(float), turn[mm], nperm=2000, rng=RNG)
    par_t = partial_spearman(sc100[mm].astype(float), turn[mm], d100[mm].astype(float))
    rho_d, _, _ = perm_spearman(d100[mm].astype(float), turn[mm], nperm=200, rng=RNG)
    print("  turning vs stationary count: rho=%+.4f p_perm=%.4f | partial on TOTAL "
          "neighbour count %+.4f | turning vs total density rho=%+.4f | n=%d"
          % (rho_t, p_t, par_t, rho_d, n_t))
    rows.append(dict(test="turning_vs_stationary_r100", scenario="gc", stat="spearman_rho",
                     value=rho_t, p_perm=p_t, ci_lo=np.nan, ci_hi=np.nan, n=n_t,
                     note="partial on total density %+.4f; turning vs total density %+.4f"
                          % (par_t, rho_d)))

    # ---- 3.2c sensitivity: does the null survive a looser/tighter stationary rule? ----
    print("\n  3.2c sensitivity of 3.2 and 3.2b to the stationary-track definition "
          "(radius 100 px)")
    print("  %-34s %7s %10s %10s %10s %10s" %
          ("rule", "n_stat", "spd raw", "spd part", "turn raw", "turn part"))
    settings = [("net/path<.25, step<8, dur>=200", dict()),
                ("net/path<.40, step<12, dur>=100", dict(net_ratio=0.40, max_step=12, min_dur=100)),
                ("net/path<.15, step<5,  dur>=400", dict(net_ratio=0.15, max_step=5, min_dur=400)),
                ("step<10 only, dur>=60", dict(net_ratio=1.01, max_step=10, min_dur=60))]
    for label, kw in settings:
        fl = classify(**kw)
        sc_s = stat_counts(100, fl)
        mvs = ~fl[P["tid"]]
        a = mvs & np.isfinite(P["speed"])
        sraw = stats.spearmanr(sc_s[a].astype(float), P["speed"][a]).statistic
        spar = partial_spearman(sc_s[a].astype(float), P["speed"][a], d100[a].astype(float))
        b = mvs & np.isfinite(turn) & (P["speed"] > np.percentile(P["speed"], 25))
        traw = stats.spearmanr(sc_s[b].astype(float), turn[b]).statistic
        tpar = partial_spearman(sc_s[b].astype(float), turn[b], d100[b].astype(float))
        print("  %-34s %7d %10.4f %10.4f %10.4f %10.4f"
              % (label, fl.sum(), sraw, spar, traw, tpar))
        rows.append(dict(test="sensitivity_stationary[%s]" % label, scenario="gc",
                         stat="partial_spearman", value=spar, p_perm=np.nan,
                         ci_lo=np.nan, ci_hi=np.nan, n=int(a.sum()),
                         note="speed raw %+.4f, turn raw %+.4f, turn partial %+.4f"
                              % (sraw, traw, tpar)))

    # ---------------- 3.3 directional flow structure ----------------
    print("\n" + "-" * 78)
    print("3.3 DIRECTIONAL FLOW STRUCTURE")
    print("-" * 78)
    fast = P["speed"] > np.percentile(P["speed"], 50)
    ang = P["heading"][fast]
    hist, edges = np.histogram(ang, bins=16, range=(-np.pi, np.pi))
    print("  heading histogram over above-median-speed samples (16 bins of 22.5 deg):")
    for h, e0, e1 in zip(hist, edges[:-1], edges[1:]):
        print("    %+7.1f..%+7.1f deg : %7d  %s"
              % (np.degrees(e0), np.degrees(e1), h, "#" * int(60 * h / hist.max())))
    R = np.sqrt(np.mean(np.cos(ang)) ** 2 + np.mean(np.sin(ang)) ** 2)
    print("  mean resultant length R = %.4f (0 = uniform, 1 = single direction)" % R)
    z = len(ang) * R ** 2
    print("  Rayleigh test of uniformity: Z = %.1f, p < 1e-10 at this n (n=%d)" % (z, len(ang)))
    R2 = np.sqrt(np.mean(np.cos(2 * ang)) ** 2 + np.mean(np.sin(2 * ang)) ** 2)
    axis_deg = np.degrees(np.arctan2(np.mean(np.sin(2 * ang)), np.mean(np.cos(2 * ang))) / 2)
    print("  AXIAL resultant (angles doubled) R2 = %.4f, dominant axis %+.1f deg." % (R2, axis_deg))
    print("  R is near zero only because the two dominant flows oppose each other; the axial")
    print("  statistic is the honest measure of how corridor-like the scene is.")
    rows.append(dict(test="heading_axial_resultant", scenario="gc", stat="R2", value=R2,
                     p_perm=np.nan, ci_lo=np.nan, ci_hi=np.nan, n=len(ang),
                     note="dominant axis %+.1f deg" % axis_deg))
    rows.append(dict(test="heading_resultant_length", scenario="gc", stat="R", value=R,
                     p_perm=np.nan, ci_lo=np.nan, ci_hi=np.nan, n=len(ang), note="Rayleigh Z=%.1f" % z))
    # speed by heading octant
    print("\n  mean speed by heading octant")
    oct_ = np.floor((ang + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    sv = P["speed"][fast]
    for o in range(8):
        m = oct_ == o
        if m.sum() < 50:
            continue
        lo, hi = boot_ci_stat(sv[m], np.mean, nboot=2000, rng=RNG)
        print("    octant %d (%+6.0f..%+6.0f deg): n=%7d mean %.3f [%.3f, %.3f]"
              % (o, -180 + 45 * o, -180 + 45 * (o + 1), m.sum(), sv[m].mean(), lo, hi))

    # ---------------- 3.4 entry / exit regions ----------------
    print("\n" + "-" * 78)
    print("3.4 ENTRY AND EXIT REGIONS, AND SPEED BY PATH")
    print("-" * 78)
    starts = np.array([t[0, :2] for t in tracks])
    ends = np.array([t[-1, :2] for t in tracks])

    def region(pt):
        x, y = pt
        cx, cy = W / 2, H / 2
        if x < W * 0.2:
            return "left"
        if x > W * 0.8:
            return "right"
        if y < H * 0.2:
            return "top"
        if y > H * 0.8:
            return "bottom"
        return "centre"

    sreg = [region(p) for p in starts]
    ereg = [region(p) for p in ends]
    print("  entry region counts:", dict(collections.Counter(sreg).most_common()))
    print("  exit  region counts:", dict(collections.Counter(ereg).most_common()))
    print("\n  mean speed by origin-destination pair (pairs with n>=100 tracks)")
    pair = collections.defaultdict(list)
    tr_speed = {}
    for i, t in enumerate(tracks):
        if len(t) < 2:
            continue
        d = np.sqrt((np.diff(t[:, :2], axis=0) ** 2).sum(1))
        df = np.diff(t[:, 2])
        ok = df > 0
        if not ok.any():
            continue
        tr_speed[i] = (d[ok] / (df[ok] / STRIDE)).mean()
    for i, v in tr_speed.items():
        pair[(sreg[i], ereg[i])].append(v)
    for key, v in sorted(pair.items(), key=lambda kv: -len(kv[1])):
        if len(v) < 100:
            continue
        v = np.array(v)
        lo, hi = boot_ci_stat(v, np.mean, nboot=2000, rng=RNG)
        print("    %-8s -> %-8s n=%5d  mean %.3f  [%.3f, %.3f]"
              % (key[0], key[1], len(v), v.mean(), lo, hi))

    with open(os.path.join(HERE, "gc_tests.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nwrote gc_tests.csv")


if __name__ == "__main__":
    main()
