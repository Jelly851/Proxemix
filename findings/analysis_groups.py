"""Family 2: SALSA group structure and proxemics.

Group-level geometry and dynamics from the F-formation + position ground truth,
both scenarios, with bootstrap CIs. Nothing here uses personality.

Tests run (each printed with effect size and CI):
  2.1 o-space geometry vs group size: nearest-neighbour spacing, mean pairwise
      distance, fitted o-space radius, o-space area, area per member.
  2.2 Power-law fit of o-space radius on group size, per scenario, with a
      first-half / second-half temporal split as a holdout.
  2.3 Group lifetime vs size (censoring handled explicitly).
  2.4 Join/leave dynamics: per-group-sample change rate by size.
  2.5 Solo-time distribution per person and per scenario.

Run: python analysis_groups.py
"""
import numpy as np, csv, os, collections
from scipy import stats
import salsa_io as sio
from statutils import perm_spearman, boot_ci_spearman, boot_ci_stat, bh

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(20261226)


def group_instances(scenario):
    """Every (timestamp, group) with size>=2 and all members' positions valid,
    with its geometry. Returns a list of dicts."""
    ts, X, Y, BODY, HEAD, VALID = sio.load_geometry(scenario)
    ff = sio.load_fformations(scenario)
    idx = {pid: j for j, pid in enumerate(sio.PIDS)}
    out = []
    for i, t in enumerate(ts):
        for g in ff.get(t, []):
            if len(g) < 2:
                continue
            cols = [idx[p] for p in sorted(g)]
            if not all(VALID[i, c] for c in cols):
                continue
            px = X[i, cols]
            py = Y[i, cols]
            k = len(cols)
            # pairwise distances
            dm = np.sqrt((px[:, None] - px[None, :]) ** 2 + (py[:, None] - py[None, :]) ** 2)
            iu = np.triu_indices(k, 1)
            pw = dm[iu]
            # nearest neighbour inside the group
            np.fill_diagonal(dm, np.inf)
            nn = dm.min(1)
            # o-space: best-fit circle centre = centroid; radius = mean distance to centroid
            cx, cy = px.mean(), py.mean()
            rad = np.sqrt((px - cx) ** 2 + (py - cy) ** 2)
            out.append(dict(
                t=t, size=k, members=tuple(sorted(g)),
                mean_pairwise=float(pw.mean()), min_pairwise=float(pw.min()),
                mean_nn=float(nn.mean()), median_nn=float(np.median(nn)),
                o_radius=float(rad.mean()), o_radius_sd=float(rad.std()),
                o_area=float(np.pi * rad.mean() ** 2),
                area_per_member=float(np.pi * rad.mean() ** 2 / k),
                arc_per_member=float(2 * np.pi * rad.mean() / k),
                cx=cx, cy=cy))
    return out


def table_by_size(rows, field, label, maxsize=8):
    """Print mean of `field` by group size with bootstrap CI and n."""
    print("\n  %s by group size" % label)
    print("  %5s %7s %9s %22s" % ("size", "n_obs", "mean", "bootstrap 95% CI"))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["size"]].append(r[field])
    for k in sorted(by):
        if k > maxsize:
            continue
        v = np.array(by[k])
        lo, hi = boot_ci_stat(v, np.mean, rng=RNG)
        print("  %5d %7d %9.3f   [%.3f, %.3f]" % (k, len(v), v.mean(), lo, hi))
    return by


def effective_n_note(rows):
    """Group instances are repeated over time, so n_obs is not independent.
    Report how many distinct (member-set) episodes underlie them."""
    eps = set((r["members"],) for r in rows)
    return len(eps)


def episodes(scenario):
    """Contiguous runs of an identical member set = one group episode.

    Returns dicts with size, duration_s, n_samples, censored (touches either end
    of the recording), and the member set.
    """
    ts, G = sio.membership(scenario)
    ff = sio.load_fformations(scenario)
    # build the set of groups present at each timestamp (size>=2)
    present = []
    for t in ts:
        present.append(set(g for g in ff.get(t, []) if len(g) >= 2))
    runs = {}
    out = []
    for i, groups in enumerate(present):
        for g in groups:
            if g not in runs:
                runs[g] = i
        for g in list(runs):
            if g not in groups:
                start = runs.pop(g)
                out.append(dict(members=tuple(sorted(g)), size=len(g), start_i=start,
                                n_samples=i - start,
                                duration_s=(i - start) * sio.DT,
                                censored=(start == 0)))
    n = len(present)
    for g, start in runs.items():
        out.append(dict(members=tuple(sorted(g)), size=len(g), start_i=start,
                        n_samples=n - start, duration_s=(n - start) * sio.DT,
                        censored=True))
    return out


def transitions(scenario):
    """Per (timestamp, group) sample of size k, did the member set change at the
    next timestamp, and was the change a join, a leave, or both?"""
    ts, G = sio.membership(scenario)
    ff = sio.load_fformations(scenario)
    by_t = {t: [g for g in ff.get(t, []) if len(g) >= 2] for t in ts}
    recs = []
    for i in range(len(ts) - 1):
        nxt = by_t[ts[i + 1]]
        for g in by_t[ts[i]]:
            if g in nxt:
                recs.append(dict(size=len(g), changed=0, joined=0, left=0, dissolved=0))
                continue
            # find the successor group with the largest overlap
            best, bestov = None, 0
            for h in nxt:
                ov = len(g & h)
                if ov > bestov:
                    best, bestov = h, ov
            if best is None:
                recs.append(dict(size=len(g), changed=1, joined=0, left=0, dissolved=1))
            else:
                recs.append(dict(size=len(g), changed=1,
                                 joined=len(best - g), left=len(g - best), dissolved=0))
    return recs


def geometric_null(rows, rng):
    """Is the drop in nearest-neighbour distance with group size real, or an
    order-statistic artifact?

    mean_nn is a mean of minima over k-1 candidates, so it falls with k even for a
    fixed spatial arrangement. Null model: place the same k members at uniformly
    random angles on a circle of the group's OWN observed o-space radius, and
    compute the expected mean_nn. The observed/expected ratio removes both the
    order-statistic effect and the radius growth, leaving only behaviour.
    """
    print("\n  geometric null for nearest-neighbour spacing "
          "(k points at random angles on a circle of the observed radius)")
    print("  %5s %7s %9s %9s %9s %9s" %
          ("size", "n_obs", "obs_nn", "null_nn", "ratio", "equal-sp"))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["size"]].append(r)
    ratios, sizes = [], []
    for k in sorted(by):
        sub = by[k]
        if len(sub) < 5:
            continue
        obs = np.array([r["mean_nn"] for r in sub])
        rad = np.array([r["o_radius"] for r in sub])
        # 200 random-angle draws per group sample
        ang = rng.random((len(sub), 200, k)) * 2 * np.pi
        ang = np.sort(ang, axis=2)
        gaps = np.diff(ang, axis=2)
        wrap_gap = (ang[:, :, 0] + 2 * np.pi - ang[:, :, -1])[:, :, None]
        allgaps = np.concatenate([gaps, wrap_gap], axis=2)        # k gaps per draw
        # nearest neighbour on a circle = min of the two adjoining gaps, as a chord
        left = allgaps
        right = np.roll(allgaps, 1, axis=2)
        nn_ang = np.minimum(left, right)
        chord = 2 * rad[:, None, None] * np.sin(nn_ang / 2)
        null = chord.mean(axis=2).mean(axis=1)
        equal = 2 * rad * np.sin(np.pi / k)   # perfectly even spacing on that circle
        ratios.extend(list(obs / null))
        sizes.extend([k] * len(sub))
        print("  %5d %7d %9.3f %9.3f %9.3f %9.3f"
              % (k, len(sub), obs.mean(), null.mean(), (obs / null).mean(), equal.mean()))
    ratios = np.array(ratios)
    sizes = np.array(sizes, float)
    rho, p, n = perm_spearman(sizes, ratios, rng=rng)
    lo, hi = boot_ci_spearman(sizes, ratios, rng=rng)
    print("  size vs (observed / null) ratio: rho=%+.3f p_perm=%.4f CI [%.2f, %.2f] n=%d"
          % (rho, p, lo, hi, n))
    print("  -> a ratio with no trend means the raw mean_nn decline is geometry, not behaviour.")
    return rho, p, lo, hi, n


def partial_spearman(x, y, z):
    """Spearman partial correlation of x,y controlling for z (residualised ranks)."""
    rx, ry, rz = (stats.rankdata(v).astype(float) for v in (x, y, z))
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(stats.spearmanr(ex, ey).statistic)


def crowding_control(scenario, rows, rng):
    """Alternative explanation: bigger groups form where the room is locally more
    crowded, so the compression could be ambient density rather than group size.
    Control for the number of NON-members within 3 m of the group centroid.
    """
    ts, X, Y, _, _, VALID = sio.load_geometry(scenario)
    tidx = {t: i for i, t in enumerate(ts)}
    idx = {pid: j for j, pid in enumerate(sio.PIDS)}
    ext = []
    for r in rows:
        i = tidx[r["t"]]
        mem = set(idx[p] for p in r["members"])
        c = 0
        for j in range(18):
            if j in mem or not VALID[i, j]:
                continue
            if np.hypot(X[i, j] - r["cx"], Y[i, j] - r["cy"]) <= 3.0:
                c += 1
        ext.append(c)
    ext = np.array(ext, float)
    size = np.array([r["size"] for r in rows], float)
    print("\n  crowding control: non-members within 3 m of the group centroid, "
          "mean %.2f (range %d-%d)" % (ext.mean(), ext.min(), ext.max()))
    print("  size vs external crowding: rho=%+.3f" % stats.spearmanr(size, ext).statistic)
    out = {}
    for field in ("mean_nn", "o_radius", "area_per_member"):
        v = np.array([r[field] for r in rows])
        raw = stats.spearmanr(size, v).statistic
        par = partial_spearman(size, v, ext)
        print("  size vs %-16s raw rho=%+.3f  partial rho (crowding held)=%+.3f"
              % (field, raw, par))
        out[field] = (raw, par)
    return out


def facing(scenario, rng):
    """Do members actually face the o-space centre, and does that degrade with size?

    Uses the GT head pose (body + relative head, both unwrapped in the raw file and
    wrapped here). This is the one test Proxemix's own facing pipeline could be run
    against head to head, since that pipeline produces exactly this quantity.
    """
    ts, X, Y, BODY, HEAD, VALID = sio.load_geometry(scenario)
    ff = sio.load_fformations(scenario)
    idx = {pid: j for j, pid in enumerate(sio.PIDS)}
    recs = []
    for i, t in enumerate(ts):
        for g in ff.get(t, []):
            if len(g) < 2:
                continue
            cols = [idx[p] for p in sorted(g)]
            if not all(VALID[i, c] for c in cols):
                continue
            px = X[i, cols]
            py = Y[i, cols]
            cx, cy = px.mean(), py.mean()
            for m, c in enumerate(cols):
                to_c = np.arctan2(cy - py[m], cx - px[m])
                dev_h = abs(sio.wrap(HEAD[i, c] - to_c))
                dev_b = abs(sio.wrap(BODY[i, c] - to_c))
                others = [q for q in range(len(cols)) if q != m]
                dn = np.argmin((px[others] - px[m]) ** 2 + (py[others] - py[m]) ** 2)
                to_n = np.arctan2(py[others][dn] - py[m], px[others][dn] - px[m])
                recs.append((len(g), np.degrees(dev_h), np.degrees(dev_b),
                             np.degrees(abs(sio.wrap(HEAD[i, c] - to_n)))))
    R = np.array(recs)
    print("\n  do members face the o-space centre?  (GT head pose vs bearing to centroid)")
    print("  %5s %8s %12s %12s %14s" %
          ("size", "n", "head dev", "body dev", "head-to-NN dev"))
    for k in range(2, 9):
        m = R[:, 0] == k
        if m.sum() < 20:
            continue
        print("  %5d %8d %12.1f %12.1f %14.1f"
              % (k, m.sum(), R[m, 1].mean(), R[m, 2].mean(), R[m, 3].mean()))
    lo, hi = boot_ci_stat(R[:, 1], np.mean, rng=rng)
    print("  all sizes: mean head deviation from centroid %.1f deg [%.1f, %.1f]; "
          "a uniform-random head direction would average 90.0 deg"
          % (R[:, 1].mean(), lo, hi))
    rho, p, n = perm_spearman(R[:, 0], R[:, 1], rng=rng)
    print("  size vs head deviation: rho=%+.3f p_perm=%.4f n=%d" % (rho, p, n))
    print("  size vs body deviation: rho=%+.3f" % stats.spearmanr(R[:, 0], R[:, 2]).statistic)
    # For a dyad the centroid bearing IS the partner bearing, so the comparison is
    # degenerate there and must be reported separately or it dilutes the figure.
    big = R[:, 0] >= 3
    print("  head points nearer the CENTROID than the nearest member in %.1f%% of all cases, "
          "%.1f%% among groups of 3+ (for a dyad the two bearings are identical, so dyads "
          "can never count and drag the all-sizes figure down)"
          % (100 * (R[:, 1] < R[:, 3]).mean(), 100 * (R[big, 1] < R[big, 3]).mean()))
    print("  mean head deviation among groups of 3+: %.1f deg (n=%d)"
          % (R[big, 1].mean(), big.sum()))
    # annotation resolution of the pose columns
    q = np.unique(np.round(np.diff(np.unique(np.round(BODY[VALID].ravel(), 4))), 4))
    print("  (pose annotation step observed in this scenario: min non-zero diff %.3f rad "
          "= %.1f deg)" % (q[q > 0].min(), np.degrees(q[q > 0].min())))
    return rho, p, n, R[:, 1].mean()


def make_figure(allrows):
    """One figure for the headline result: o-space radius vs group size, both
    scenarios, against the two competing predictions."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                     # plotting is optional
        print("\n(figure skipped: %s)" % e)
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, sc, col in zip(axes, sio.SCENARIOS, ("#1f77b4", "#d62728")):
        rows = allrows[sc]
        by = collections.defaultdict(list)
        for r in rows:
            by[r["size"]].append(r["o_radius"])
        ks = sorted(k for k in by if len(by[k]) >= 5)
        means = [np.mean(by[k]) for k in ks]
        los, his = [], []
        for k in ks:
            lo, hi = boot_ci_stat(np.array(by[k]), np.mean, nboot=2000,
                                  rng=np.random.default_rng(5))
            los.append(lo)
            his.append(hi)
        ax.errorbar(ks, means, yerr=[np.array(means) - los, np.array(his) - means],
                    fmt="o", color=col, capsize=3, label="observed (95% CI)")
        size = np.array([r["size"] for r in rows], float)
        lr = stats.linregress(np.log(size), np.log([r["o_radius"] for r in rows]))
        kk = np.linspace(min(ks), max(ks), 50)
        ax.plot(kk, np.exp(lr.intercept) * kk ** lr.slope, "-", color=col,
                label="fit  b=%.2f" % lr.slope)
        anchor = means[0] / ks[0] ** 0.5
        ax.plot(kk, anchor * kk ** 0.5, "--", color="grey",
                label="b=0.5 (area/person fixed)")
        anchor1 = means[0] / ks[0]
        ax.plot(kk, anchor1 * kk, ":", color="black",
                label="b=1 (arc/person fixed)")
        ax.set_title(sc.replace("salsa_", "SALSA "))
        ax.set_xlabel("group size")
        ax.set_ylabel("o-space radius (m)")
        ax.set_ylim(0, max(his) * 2.2)
        ax.legend(fontsize=8)
    fig.suptitle("Conversational o-space grows as about the square root of group size")
    fig.tight_layout()
    out = os.path.join(HERE, "ospace_scaling.png")
    fig.savefig(out, dpi=150)
    print("\nwrote ospace_scaling.png")


def main():
    print("=" * 78)
    print("FAMILY 2 - SALSA group structure and proxemics")
    print("=" * 78)
    allrows = {}
    summary = []
    for sc in sio.SCENARIOS:
        rows = group_instances(sc)
        allrows[sc] = rows
        print("\n" + "-" * 78)
        print("%s : %d group-samples of size>=2 with all positions valid, "
              "%d distinct member-sets" % (sc, len(rows), effective_n_note(rows)))
        print("-" * 78)

        # ---- 2.1 geometry by size ----
        for field, label in (("mean_nn", "mean nearest-neighbour distance inside group (m)"),
                             ("mean_pairwise", "mean pairwise distance (m)"),
                             ("o_radius", "o-space radius = mean distance to centroid (m)"),
                             ("o_area", "o-space area (m^2)"),
                             ("area_per_member", "o-space area per member (m^2)"),
                             ("arc_per_member", "o-space circumference per member (m)")):
            table_by_size(rows, field, label)

        size = np.array([r["size"] for r in rows], float)
        for field in ("mean_nn", "mean_pairwise", "o_radius", "o_area",
                      "area_per_member", "arc_per_member"):
            v = np.array([r[field] for r in rows])
            rho, p, n = perm_spearman(size, v, rng=RNG)
            lo, hi = boot_ci_spearman(size, v, rng=RNG)
            summary.append(dict(scenario=sc, test="size_vs_" + field, stat="spearman_rho",
                                value=rho, p_perm=p, ci_lo=lo, ci_hi=hi, n=n))
            print("  size vs %-18s : rho=%+.3f  p_perm=%.4f  boot CI [%.2f, %.2f]  (n=%d)"
                  % (field, rho, p, lo, hi, n))

        # ---- 2.2 power law o_radius ~ a * k^b ----
        print("\n  power-law fit  o_radius = a * size^b  (log-log OLS)")
        lk = np.log(size)
        lr = np.log(np.array([r["o_radius"] for r in rows]))
        res = stats.linregress(lk, lr)
        b_lo, b_hi = res.slope - 1.96 * res.stderr, res.slope + 1.96 * res.stderr
        print("    all samples : b=%.3f (95%% CI %.3f..%.3f)  a=%.3f  r^2=%.3f  n=%d"
              % (res.slope, b_lo, b_hi, np.exp(res.intercept), res.rvalue ** 2, len(lk)))
        summary.append(dict(scenario=sc, test="oradius_powerlaw_exponent", stat="ols_slope",
                            value=res.slope, p_perm=res.pvalue, ci_lo=b_lo, ci_hi=b_hi, n=len(lk)))
        # temporal holdout
        tcut = np.median([r["t"] for r in rows])
        early = np.array([r["t"] <= tcut for r in rows])
        for name, m in (("first half ", early), ("second half", ~early)):
            r2 = stats.linregress(lk[m], lr[m])
            print("    %s : b=%.3f (95%% CI %.3f..%.3f)  a=%.3f  r^2=%.3f  n=%d"
                  % (name, r2.slope, r2.slope - 1.96 * r2.stderr, r2.slope + 1.96 * r2.stderr,
                     np.exp(r2.intercept), r2.rvalue ** 2, m.sum()))
        # episode-level fit: one row per distinct member-set episode (independence)
        per_ep = collections.defaultdict(list)
        for r in rows:
            per_ep[r["members"]].append(r["o_radius"])
        ek = np.log([len(m) for m in per_ep])
        er = np.log([np.mean(v) for v in per_ep.values()])
        r3 = stats.linregress(ek, er)
        print("    one row per member-set (n=%d, the independent unit): b=%.3f "
              "(95%% CI %.3f..%.3f)  r^2=%.3f"
              % (len(ek), r3.slope, r3.slope - 1.96 * r3.stderr,
                 r3.slope + 1.96 * r3.stderr, r3.rvalue ** 2))
        summary.append(dict(scenario=sc, test="oradius_powerlaw_exponent_episode_level",
                            stat="ols_slope", value=r3.slope, p_perm=r3.pvalue,
                            ci_lo=r3.slope - 1.96 * r3.stderr, ci_hi=r3.slope + 1.96 * r3.stderr,
                            n=len(ek)))

        # ---- 2.3 lifetime vs size ----
        eps = episodes(sc)
        print("\n  group episodes: %d total, %d uncensored" % (len(eps), sum(1 for e in eps if not e["censored"])))
        print("  %5s %6s %6s %10s %10s %24s" % ("size", "n_all", "n_unc", "med_all_s", "med_unc_s", "bootstrap CI (unc med)"))
        for k in range(2, 9):
            al = [e["duration_s"] for e in eps if e["size"] == k]
            un = [e["duration_s"] for e in eps if e["size"] == k and not e["censored"]]
            if not al:
                continue
            if len(un) >= 3:
                lo, hi = boot_ci_stat(np.array(un), np.median, rng=RNG)
                ci = "[%.0f, %.0f]" % (lo, hi)
            else:
                ci = "n/a"
            print("  %5d %6d %6d %10.0f %10s %24s"
                  % (k, len(al), len(un), np.median(al),
                     "%.0f" % np.median(un) if un else "-", ci))
        un_sz = np.array([e["size"] for e in eps if not e["censored"]], float)
        un_du = np.array([e["duration_s"] for e in eps if not e["censored"]], float)
        rho, p, n = perm_spearman(un_sz, un_du, rng=RNG)
        lo, hi = boot_ci_spearman(un_sz, un_du, rng=RNG)
        print("  size vs episode duration (uncensored only): rho=%+.3f p_perm=%.4f "
              "CI [%.2f, %.2f] n=%d" % (rho, p, lo, hi, n))
        summary.append(dict(scenario=sc, test="size_vs_episode_duration_uncensored",
                            stat="spearman_rho", value=rho, p_perm=p, ci_lo=lo, ci_hi=hi, n=n))

        # ---- 2.4 join/leave dynamics ----
        tr = transitions(sc)
        print("\n  per-sample membership change rate by size (3 s steps)")
        print("  %5s %8s %10s %10s %10s %22s" % ("size", "n", "P(change)", "E[joins]", "E[leaves]", "bootstrap CI P(change)"))
        for k in range(2, 9):
            sub = [r for r in tr if r["size"] == k]
            if len(sub) < 5:
                continue
            ch = np.array([r["changed"] for r in sub], float)
            lo, hi = boot_ci_stat(ch, np.mean, rng=RNG)
            print("  %5d %8d %10.3f %10.3f %10.3f   [%.3f, %.3f]"
                  % (k, len(sub), ch.mean(),
                     np.mean([r["joined"] for r in sub]),
                     np.mean([r["left"] for r in sub]), lo, hi))
        tsz = np.array([r["size"] for r in tr], float)
        tch = np.array([r["changed"] for r in tr], float)
        rho, p, n = perm_spearman(tsz, tch, rng=RNG)
        print("  size vs P(change): rho=%+.3f p_perm=%.4f n=%d" % (rho, p, n))
        summary.append(dict(scenario=sc, test="size_vs_P_change", stat="spearman_rho",
                            value=rho, p_perm=p, ci_lo=np.nan, ci_hi=np.nan, n=n))

        # ---- 2.6 / 2.7 robustness on the headline result ----
        gr = geometric_null(rows, RNG)
        summary.append(dict(scenario=sc, test="size_vs_nn_over_geometric_null",
                            stat="spearman_rho", value=gr[0], p_perm=gr[1],
                            ci_lo=gr[2], ci_hi=gr[3], n=gr[4]))
        fc = facing(sc, RNG)
        summary.append(dict(scenario=sc, test="size_vs_head_deviation_from_centroid",
                            stat="spearman_rho", value=fc[0], p_perm=fc[1],
                            ci_lo=np.nan, ci_hi=np.nan, n=fc[2]))
        cc = crowding_control(sc, rows, RNG)
        for field, (raw, par) in cc.items():
            summary.append(dict(scenario=sc, test="size_vs_%s_partial_on_crowding" % field,
                                stat="partial_spearman_rho", value=par, p_perm=np.nan,
                                ci_lo=np.nan, ci_hi=np.nan, n=len(rows)))

        # ---- 2.5 solo time ----
        ts, G = sio.membership(sc)
        solo = []
        for j, pid in enumerate(sio.PIDS):
            pres = [G[i, j] for i in range(len(ts)) if G[i, j] is not None]
            solo.append(sum(1 for g in pres if len(g) == 1) / len(pres))
        solo = np.array(solo)
        lo, hi = boot_ci_stat(solo, np.mean, rng=RNG)
        print("\n  solo time per person: mean %.3f (boot CI [%.3f, %.3f]) median %.3f "
              "min %.3f max %.3f" % (solo.mean(), lo, hi, np.median(solo), solo.min(), solo.max()))
        summary.append(dict(scenario=sc, test="mean_solo_fraction", stat="mean",
                            value=solo.mean(), p_perm=np.nan, ci_lo=lo, ci_hi=hi, n=18))

    # ---- cross-scenario comparison of the headline quantities ----
    print("\n" + "=" * 78)
    print("CROSS-SCENARIO COMPARISON")
    print("=" * 78)
    for field in ("mean_nn", "o_radius", "area_per_member", "arc_per_member"):
        a = np.array([r[field] for r in allrows["salsa_cpp"]])
        b = np.array([r[field] for r in allrows["salsa_ps"]])
        print("  %-16s cpp mean %.3f  ps mean %.3f  diff %+.3f  "
              "Mann-Whitney p=%.2g" % (field, a.mean(), b.mean(), b.mean() - a.mean(),
                                       stats.mannwhitneyu(a, b).pvalue))
    print("\n  size-matched comparison (same group size, both scenarios):")
    print("  %5s %12s %12s %10s" % ("size", "cpp mean_nn", "ps mean_nn", "diff"))
    for k in range(2, 8):
        a = np.array([r["mean_nn"] for r in allrows["salsa_cpp"] if r["size"] == k])
        b = np.array([r["mean_nn"] for r in allrows["salsa_ps"] if r["size"] == k])
        if len(a) < 5 or len(b) < 5:
            continue
        print("  %5d %12.3f %12.3f %+10.3f" % (k, a.mean(), b.mean(), b.mean() - a.mean()))

    make_figure(allrows)

    with open(os.path.join(HERE, "group_tests.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(HERE, "group_instances.csv"), "w", newline="") as fh:
        keys = ["t", "size", "mean_pairwise", "min_pairwise", "mean_nn", "median_nn",
                "o_radius", "o_radius_sd", "o_area", "area_per_member", "arc_per_member"]
        w = csv.writer(fh)
        w.writerow(["scenario"] + keys)
        for sc in sio.SCENARIOS:
            for r in allrows[sc]:
                w.writerow([sc] + ["%.5f" % r[k] for k in keys])
    print("\nwrote group_tests.csv, group_instances.csv")


if __name__ == "__main__":
    main()
