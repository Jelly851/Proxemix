"""Family 1: SALSA personality x spatial behaviour.

Per-person spatial/interaction features computed separately for each scenario,
Spearman-correlated against the Big Five, with permutation p-values and
Benjamini-Hochberg correction. n=18, so the real test is cross-scenario
replication, printed as its own table.

Run: python analysis_personality.py
"""
import numpy as np, csv, os
from scipy import stats
import salsa_io as sio
from statutils import perm_spearman as _perm, boot_ci_spearman as _boot, bh

HERE = os.path.dirname(os.path.abspath(__file__))
NPERM = 10000
RNG = np.random.default_rng(20261226)


def perm_spearman(x, y):
    return _perm(x, y, nperm=NPERM, rng=RNG)


def boot_ci(x, y):
    return _boot(x, y, nboot=10000, rng=RNG)

# features entering the multiple-comparison grid (frac_solo excluded: exact complement)
GRID = ["frac_grouped", "n_partners", "mean_group_size", "median_group_size",
        "switch_rate_hr", "dist_travelled_m", "median_nn_dist_m",
        "eig_centrality", "strength_frac", "mean_abs_head_offset_deg",
        "radius_gyration_m"]


def features(scenario, half=None):
    """half=None uses all timestamps; half=0/1 uses the first/second half
    (used for the split-half reliability check)."""
    ts, X, Y, BODY, HEAD, VALID = sio.load_geometry(scenario)
    _, G = sio.membership(scenario)
    if half is not None:
        mid = len(ts) // 2
        sl = slice(0, mid) if half == 0 else slice(mid, len(ts))
        ts, X, Y, BODY, HEAD, VALID, G = ts[sl], X[sl], Y[sl], BODY[sl], HEAD[sl], VALID[sl], G[sl]
    n_t = len(ts)
    f = {k: np.zeros(18) for k in GRID + ["frac_solo", "n_present", "mean_speed_ms"]}

    # --- co-group weight matrix (person-samples shared) ---
    W = np.zeros((18, 18))
    for i in range(n_t):
        for j, pid in enumerate(sio.PIDS):
            g = G[i, j]
            if g is None or len(g) < 2:
                continue
            for q in g:
                if q != pid:
                    W[j, sio.PIDS.index(q)] += 1

    for j, pid in enumerate(sio.PIDS):
        present = np.array([G[i, j] is not None for i in range(n_t)])
        npres = int(present.sum())
        f["n_present"][j] = npres
        sizes = np.array([len(G[i, j]) if G[i, j] is not None else 0 for i in range(n_t)])
        grouped = present & (sizes >= 2)
        f["frac_grouped"][j] = grouped.sum() / npres
        f["frac_solo"][j] = (present & (sizes == 1)).sum() / npres
        f["mean_group_size"][j] = sizes[grouped].mean() if grouped.any() else np.nan
        f["median_group_size"][j] = np.median(sizes[grouped]) if grouped.any() else np.nan
        partners = set()
        for i in range(n_t):
            g = G[i, j]
            if g is not None and len(g) > 1:
                partners |= set(g) - {pid}
        f["n_partners"][j] = len(partners)
        # switches: consecutive present timestamps where the member set changes
        sw = 0
        comps = 0
        for i in range(n_t - 1):
            a, b = G[i, j], G[i + 1, j]
            if a is None or b is None:
                continue
            comps += 1
            if a != b:
                sw += 1
        f["switch_rate_hr"][j] = sw / (comps * sio.DT / 3600.0)
        # motion over valid consecutive pairs
        v = VALID[:, j]
        pair = v[:-1] & v[1:]
        d = np.sqrt(np.diff(X[:, j]) ** 2 + np.diff(Y[:, j]) ** 2)
        f["dist_travelled_m"][j] = np.nansum(d[pair])
        f["mean_speed_ms"][j] = f["dist_travelled_m"][j] / (pair.sum() * sio.DT)
        # nearest-neighbour distance across timestamps where self and >=1 other are valid
        nn = []
        for i in range(n_t):
            if not v[i]:
                continue
            others = [k for k in range(18) if k != j and VALID[i, k]]
            if not others:
                continue
            dd = np.sqrt((X[i, others] - X[i, j]) ** 2 + (Y[i, others] - Y[i, j]) ** 2)
            nn.append(dd.min())
        f["median_nn_dist_m"][j] = np.median(nn)
        # head offset from body, wrapped
        off = np.abs(sio.wrap(HEAD[:, j] - BODY[:, j]))
        f["mean_abs_head_offset_deg"][j] = np.degrees(np.nanmean(off))
        # radius of gyration about own mean position
        xs, ys = X[v, j], Y[v, j]
        f["radius_gyration_m"][j] = np.sqrt(np.mean((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))

    # eigenvector centrality of W (power iteration) and weighted-degree share
    deg = W.sum(1)
    f["strength_frac"] = deg / deg.sum()
    vec = np.ones(18) / 18
    for _ in range(2000):
        nv = W @ vec
        nrm = np.linalg.norm(nv)
        if nrm == 0:
            break
        nv = nv / nrm
        if np.allclose(nv, vec, atol=1e-12):
            vec = nv
            break
        vec = nv
    f["eig_centrality"] = np.abs(vec)
    return f


def identity_check():
    """Are IDs 1-18 the same people in both scenarios?

    The two recordings are consecutive parts of one event, so if IDs are shared the
    last positions of one scenario should sit near the first positions of the other.
    Tested both orderings, against a permutation baseline and a Hungarian assignment.
    """
    from scipy.optimize import linear_sum_assignment
    print("\n" + "=" * 78)
    print("VALIDITY CHECK - are participant IDs shared across the two scenarios?")
    print("=" * 78)
    pos = {}
    for sc in sio.SCENARIOS:
        ts, X, Y, _, _, V = sio.load_geometry(sc)
        first = np.full((18, 2), np.nan)
        last = np.full((18, 2), np.nan)
        for j in range(18):
            iv = np.where(V[:, j])[0]
            first[j] = [X[iv[0], j], Y[iv[0], j]]
            last[j] = [X[iv[-1], j], Y[iv[-1], j]]
        pos[sc] = (first, last)
    rng = np.random.default_rng(7)
    for a, b, label in (("salsa_ps", "salsa_cpp", "ps ends  -> cpp starts"),
                        ("salsa_cpp", "salsa_ps", "cpp ends -> ps starts")):
        A = pos[a][1]
        B = pos[b][0]
        D = np.sqrt((A[:, None, 0] - B[None, :, 0]) ** 2 + (A[:, None, 1] - B[None, :, 1]) ** 2)
        matched = np.diag(D).mean()
        null = np.array([np.mean(D[np.arange(18), rng.permutation(18)]) for _ in range(10000)])
        p = (np.sum(null <= matched) + 1) / 10001
        r, c = linear_sum_assignment(D)
        n_opt = int((c == np.arange(18)).sum())
        print("%s : mean matched-ID distance %.2f m, random-pairing null mean %.2f m, p=%.4f; "
              "optimal assignment agrees with identity on %d/18"
              % (label, matched, null.mean(), p, n_opt))
    print("Read this as: a small matched distance and a high identity agreement support shared IDs;")
    print("if both orderings look random, the cross-scenario replication test below is untrustworthy.")


def split_half(feats_half):
    """Within-scenario split-half reliability of each feature."""
    print("\n" + "=" * 78)
    print("ROBUSTNESS - WITHIN-SCENARIO SPLIT-HALF RELIABILITY OF EACH FEATURE")
    print("=" * 78)
    out = []
    for sc in sio.SCENARIOS:
        a, b = feats_half[sc]
        for feat in GRID:
            rho, p, n = perm_spearman(a[feat], b[feat])
            out.append(dict(scenario=sc, feature=feat, rho_split_half=rho, p_perm=p))
    print("%-10s %-26s %7s %8s" % ("scenario", "feature", "rho", "p_perm"))
    for r in out:
        print("%-10s %-26s %7.3f %8.4f" %
              (r["scenario"].replace("salsa_", ""), r["feature"], r["rho_split_half"], r["p_perm"]))
    return out


def omnibus(feats, P, traits):
    """Global test: is there ANY personality-behaviour signal in the grid?

    Permutes the person labels of the whole trait matrix jointly (preserving the
    traits' covariance), recomputes all 55 correlations, and compares the observed
    max |rho| and mean rho^2 against the null.
    """
    print("\n" + "=" * 78)
    print("OMNIBUS TEST - any personality signal at all in the 55-cell grid?")
    print("=" * 78)
    rng = np.random.default_rng(99)
    for sc in sio.SCENARIOS:
        F = np.column_stack([stats.rankdata(feats[sc][f]) for f in GRID]).astype(float)
        T = np.column_stack([stats.rankdata(P[i]) for i in range(len(traits))]).astype(float)
        Fc = F - F.mean(0)
        Fc /= np.sqrt((Fc ** 2).sum(0))
        maxs, msq = [], []
        Tc0 = T - T.mean(0)
        Tc0 /= np.sqrt((Tc0 ** 2).sum(0))
        obs = Fc.T @ Tc0
        for _ in range(10000):
            Tp = Tc0[rng.permutation(18)]
            R = Fc.T @ Tp
            maxs.append(np.abs(R).max())
            msq.append((R ** 2).mean())
        maxs = np.array(maxs)
        msq = np.array(msq)
        p_max = (np.sum(maxs >= np.abs(obs).max()) + 1) / 10001
        p_msq = (np.sum(msq >= (obs ** 2).mean()) + 1) / 10001
        print("%-10s observed max|rho| = %.3f (null mean %.3f, p=%.4f) | "
              "mean rho^2 = %.4f (null mean %.4f, p=%.4f)"
              % (sc.replace("salsa_", ""), np.abs(obs).max(), maxs.mean(), p_max,
                 (obs ** 2).mean(), msq.mean(), p_msq))


def main():
    traits, P = sio.load_personality()
    feats = {sc: features(sc) for sc in sio.SCENARIOS}

    print("=" * 78)
    print("FAMILY 1 - SALSA personality x spatial behaviour   (n=18 per scenario)")
    print("=" * 78)
    for sc in sio.SCENARIOS:
        f = feats[sc]
        print("\n--- per-person features, %s ---" % sc)
        hdr = ["pid"] + GRID + ["frac_solo", "mean_speed_ms"]
        print(",".join(hdr))
        for j, pid in enumerate(sio.PIDS):
            print(",".join(["%02d" % pid] + ["%.4f" % f[k][j] for k in hdr[1:]]))
        print("summary %s: mean frac_grouped=%.3f  mean group size=%.2f  "
              "median NN=%.2f m  mean travel=%.1f m  mean speed=%.3f m/s"
              % (sc, f["frac_grouped"].mean(), np.nanmean(f["mean_group_size"]),
                 np.median(f["median_nn_dist_m"]), f["dist_travelled_m"].mean(),
                 f["mean_speed_ms"].mean()))

    # ---------- the grid ----------
    rows = []
    for sc in sio.SCENARIOS:
        f = feats[sc]
        for feat in GRID:
            for ti, tr in enumerate(traits):
                rho, p, n = perm_spearman(f[feat], P[ti])
                lo, hi = boot_ci(f[feat], P[ti])
                rows.append(dict(scenario=sc, feature=feat, trait=tr, n=n,
                                 rho=rho, p_perm=p, ci_lo=lo, ci_hi=hi))
    q_all = bh([r["p_perm"] for r in rows])
    for r, q in zip(rows, q_all):
        r["q_bh_all110"] = q
    for sc in sio.SCENARIOS:
        sub = [r for r in rows if r["scenario"] == sc]
        for r, q in zip(sub, bh([r["p_perm"] for r in sub])):
            r["q_bh_within55"] = q

    print("\n" + "=" * 78)
    print("ALL %d TESTS (11 features x 5 traits x 2 scenarios), sorted by raw p" % len(rows))
    print("=" * 78)
    print("%-10s %-24s %-22s %6s %8s %8s %8s  %s" %
          ("scenario", "feature", "trait", "rho", "p_perm", "q_in55", "q_all110", "boot 95% CI"))
    for r in sorted(rows, key=lambda r: r["p_perm"]):
        print("%-10s %-24s %-22s %6.3f %8.4f %8.3f %8.3f  [%.2f, %.2f]" %
              (r["scenario"].replace("salsa_", ""), r["feature"], r["trait"], r["rho"],
               r["p_perm"], r["q_bh_within55"], r["q_bh_all110"], r["ci_lo"], r["ci_hi"]))

    # ---------- replication table ----------
    print("\n" + "=" * 78)
    print("CROSS-SCENARIO REPLICATION (same sign in cpp and ps)")
    print("=" * 78)
    print("%-24s %-22s %7s %7s %7s %7s %5s %s" %
          ("feature", "trait", "rho_cpp", "p_cpp", "rho_ps", "p_ps", "sign", "verdict"))
    repl = []
    for feat in GRID:
        for tr in traits:
            a = next(r for r in rows if r["scenario"] == "salsa_cpp"
                     and r["feature"] == feat and r["trait"] == tr)
            b = next(r for r in rows if r["scenario"] == "salsa_ps"
                     and r["feature"] == feat and r["trait"] == tr)
            same = np.sign(a["rho"]) == np.sign(b["rho"])
            if same and a["p_perm"] < 0.05 and b["p_perm"] < 0.05:
                verdict = "REPLICATED (both p<.05)"
            elif same and min(a["p_perm"], b["p_perm"]) < 0.05 and max(a["p_perm"], b["p_perm"]) < 0.20:
                verdict = "partial (one sig, other same-sign trend)"
            elif a["p_perm"] < 0.05 or b["p_perm"] < 0.05:
                verdict = "single-scenario only"
            else:
                verdict = "-"
            repl.append(dict(feature=feat, trait=tr, rho_cpp=a["rho"], p_cpp=a["p_perm"],
                             rho_ps=b["rho"], p_ps=b["p_perm"], same_sign=same, verdict=verdict))
    for r in sorted(repl, key=lambda r: (r["verdict"] == "-", max(r["p_cpp"], r["p_ps"]))):
        if r["verdict"] == "-":
            continue
        print("%-24s %-22s %7.3f %7.4f %7.3f %7.4f %5s %s" %
              (r["feature"], r["trait"], r["rho_cpp"], r["p_cpp"], r["rho_ps"], r["p_ps"],
               "same" if r["same_sign"] else "flip", r["verdict"]))
    print("(rows with no nominal hit in either scenario omitted from the print; all %d are in "
          "personality_grid.csv)" % len(repl))

    # ---------- cross-context reliability of the behaviour itself ----------
    print("\n" + "=" * 78)
    print("CROSS-CONTEXT RELIABILITY OF THE FEATURES THEMSELVES (cpp vs ps, n=18)")
    print("=" * 78)
    rel = []
    for feat in GRID + ["frac_solo", "mean_speed_ms"]:
        rho, p, n = perm_spearman(feats["salsa_cpp"][feat], feats["salsa_ps"][feat])
        lo, hi = boot_ci(feats["salsa_cpp"][feat], feats["salsa_ps"][feat])
        rel.append(dict(feature=feat, rho=rho, p_perm=p, ci_lo=lo, ci_hi=hi))
    for r, q in zip(rel, bh([r["p_perm"] for r in rel])):
        r["q_bh"] = q
    print("%-26s %7s %8s %7s  %s" % ("feature", "rho", "p_perm", "q_bh", "boot 95% CI"))
    for r in sorted(rel, key=lambda r: r["p_perm"]):
        print("%-26s %7.3f %8.4f %7.3f  [%.2f, %.2f]" %
              (r["feature"], r["rho"], r["p_perm"], r["q_bh"], r["ci_lo"], r["ci_hi"]))

    # ---------- dumps ----------
    with open(os.path.join(HERE, "personality_grid.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(HERE, "personality_replication.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(repl[0].keys()))
        w.writeheader()
        w.writerows(repl)
    with open(os.path.join(HERE, "reliability.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rel[0].keys()))
        w.writeheader()
        w.writerows(rel)
    with open(os.path.join(HERE, "person_features.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        cols = GRID + ["frac_solo", "mean_speed_ms", "n_present"]
        w.writerow(["scenario", "pid"] + cols)
        for sc in sio.SCENARIOS:
            f = feats[sc]
            for j, pid in enumerate(sio.PIDS):
                w.writerow([sc, pid] + ["%.6f" % f[k][j] for k in cols])
    # ---------- validity and robustness ----------
    identity_check()
    feats_half = {sc: (features(sc, 0), features(sc, 1)) for sc in sio.SCENARIOS}
    sh = split_half(feats_half)
    omnibus(feats, P, traits)

    with open(os.path.join(HERE, "split_half.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sh[0].keys()))
        w.writeheader()
        w.writerows(sh)
    print("\nwrote personality_grid.csv, personality_replication.csv, reliability.csv, "
          "person_features.csv, split_half.csv")


if __name__ == "__main__":
    main()
