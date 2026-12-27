"""Section 7: the DYNAMIC test of the o-space scaling law.

Section 2.2 fitted  o_radius = a * size^b  across group-samples and got b = 0.459
(cpp) / 0.596 (ps) — sublinear, rejecting the constant-arc exponent of 1. That is a
*between-group* association measured at one instant: big groups are compressed
relative to small ones. It does not say that a *particular* group compresses when it
grows. This file tests the within-group version.

The question, concretely: when one person joins a conversation, does the circle open
up to make room (radius rises by the amount the static law predicts, incumbents keep
their spacing) or do the incumbents squeeze (radius roughly held, the newcomer wedges
in, everyone's spacing falls)? And the mirror on leaves: does the circle relax back?

What gets measured, per event (all from the GT positions, no detector output):
  R_full   mean distance of members to their centroid, over whatever the member set
           is on that side of the event (k before a join, k+1 after)
  R_inc    the same, but over INCUMBENTS only — the people present on both sides —
           about the incumbents' own centroid. Fixed point set, so a change here is
           movement, not bookkeeping.
  PW_inc   mean pairwise distance among incumbents. Radius-free, no order statistics.
  NN_full  mean nearest-neighbour distance over the full member set — the quantity
           section 2.1 found falling with size. The squeeze symptom.
  drift    distance the incumbent centroid moved. A group could neither expand nor
           squeeze but simply translate toward the newcomer; this catches that.

Three comparisons, each with a bootstrap CI and, where a null is needed, a
size-stratified permutation test against a matched control:
  joins, leaves, and no-change controls (same size, same window length, membership
  unchanged across the boundary) which give the drift/noise floor.

Headline statistic: the DYNAMIC EXPONENT
    b_dyn = argmin || dlog(R_full) - b * dlog(k) ||   (OLS through the origin,
                                                       joins and leaves pooled)
which is on exactly the same scale as the static b, so the two can be compared
directly. b_dyn ~ 0 is pure squeeze; b_dyn ~ b_static means the between-group law is
also the within-group response; b_dyn ~ 1 is constant-arc expansion.

Run: python analysis_joins.py > run_joins.txt
"""
import collections
import os

import numpy as np
from scipy import stats

import salsa_io as sio
from statutils import boot_ci_stat, bh

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(20261226)
NPERM = 10000
W_PRIMARY = 1          # see 7.2 in the report for why
W_SENSITIVITY = (1, 2, 3, 4)
# static exponents from analysis_groups.py (section 2.2, all-samples fit)
B_STATIC = {"salsa_cpp": 0.459, "salsa_ps": 0.596}


# ---------------------------------------------------------------- geometry ----

def frame_measures(px, py):
    """Geometry of one set of people at one timestamp."""
    k = len(px)
    cx, cy = float(px.mean()), float(py.mean())
    radius = float(np.hypot(px - cx, py - cy).mean())
    dm = np.hypot(px[:, None] - px[None, :], py[:, None] - py[None, :])
    iu = np.triu_indices(k, 1)
    meanpw = float(dm[iu].mean())
    np.fill_diagonal(dm, np.inf)
    meannn = float(dm.min(1).mean())
    return dict(radius=radius, meanpw=meanpw, meannn=meannn, cx=cx, cy=cy)


class Ctx:
    """Everything one scenario's event detection needs, loaded once."""

    def __init__(self, scenario):
        self.scenario = scenario
        self.ts, self.X, self.Y, _, _, self.VALID = sio.load_geometry(scenario)
        ff = sio.load_fformations(scenario)
        self.by_t = {t: [g for g in ff.get(t, []) if len(g) >= 2] for t in self.ts}
        self.idx = {pid: j for j, pid in enumerate(sio.PIDS)}

    def window(self, i, W, side, present_set, measure_set):
        """Mean geometry of `measure_set` over the usable timestamps of one window.

        side 'b': the W timestamps ending at i (inclusive).
        side 'a': the W timestamps starting at i.
        Returns None if `present_set` is not annotated as a group at every timestamp
        in the window (membership must be stable across the window, or the event is
        not cleanly bracketed), or if no timestamp in it has every member of
        `measure_set` flagged valid. Timestamps where a member's position is invalid
        are skipped rather than interpolated — fformationGT and geometryGT are both
        per-timestamp and the frozen-position quirk (report section 0) makes
        invalid rows unusable, not merely noisy.
        """
        n = len(self.ts)
        rng = range(i - W + 1, i + 1) if side == "b" else range(i, i + W)
        if rng[0] < 0 or rng[-1] >= n:
            return None
        cols = [self.idx[p] for p in sorted(measure_set)]
        acc = []
        for j in rng:
            if present_set not in self.by_t[self.ts[j]]:
                return None
            if not all(self.VALID[j, c] for c in cols):
                continue
            acc.append(frame_measures(self.X[j, cols], self.Y[j, cols]))
        if not acc:
            return None
        out = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
        out["n_used"] = len(acc)
        return out


def pure_events(ctx):
    """Membership changes of exactly one person, with nobody else moving in or out.

    A join is g at t_i, h at t_{i+1} with g subset h and |h| = |g| + 1.
    A leave is the mirror, requiring the remainder to still be a group (size >= 2) —
    a dyad losing a member becomes two singletons, which has no o-space at all.
    Simultaneous join-and-leave, merges and splits are all excluded: they are not
    one-person perturbations and would not be comparable to the +1 the static law
    speaks about.
    """
    ev = []
    for i in range(len(ctx.ts) - 1):
        nxt = ctx.by_t[ctx.ts[i + 1]]
        for g in ctx.by_t[ctx.ts[i]]:
            for h in nxt:
                if h > g and len(h) == len(g) + 1:
                    ev.append(("join", i, g, h))
                elif h < g and len(h) == len(g) - 1 and len(h) >= 2:
                    ev.append(("leave", i, g, h))
    return ev


def measure_event(ctx, kind, i, g, h, W):
    """-> dict of before/after contrasts for one event, or None if unmeasurable."""
    inc = g & h
    full_b = ctx.window(i, W, "b", g, g)
    full_a = ctx.window(i + 1, W, "a", h, h)
    inc_b = ctx.window(i, W, "b", g, inc)
    inc_a = ctx.window(i + 1, W, "a", h, inc)
    if full_b is None or full_a is None or inc_b is None or inc_a is None:
        return None
    rec = dict(kind=kind, i=i, t=float(ctx.ts[i]), k_before=len(g), k_after=len(h),
               members_before=tuple(sorted(g)), n_inc=len(inc),
               dlog_k=float(np.log(len(h) / len(g))),
               dlog_R_full=float(np.log(full_a["radius"] / full_b["radius"])),
               dlog_R_inc=float(np.log(inc_a["radius"] / inc_b["radius"])),
               dlog_PW_inc=float(np.log(inc_a["meanpw"] / inc_b["meanpw"])),
               dlog_NN_full=float(np.log(full_a["meannn"] / full_b["meannn"])),
               drift_m=float(np.hypot(inc_a["cx"] - inc_b["cx"], inc_a["cy"] - inc_b["cy"])),
               R_full_before=full_b["radius"], R_full_after=full_a["radius"],
               R_inc_before=inc_b["radius"], R_inc_after=inc_a["radius"],
               n_used_b=full_b["n_used"], n_used_a=full_a["n_used"])
    # where does the mover stand? (joiner for a join, leaver for a leave)
    mover = (h - g) if kind == "join" else (g - h)
    mp = next(iter(mover))
    jc = ctx.idx[mp]
    # the mover's distance from the incumbent centroid, on each side of the event
    for side, i0, s, wn in (("before", i, "b", inc_b), ("after", i + 1, "a", inc_a)):
        rngs = range(i0 - W + 1, i0 + 1) if s == "b" else range(i0, i0 + W)
        d = [np.hypot(ctx.X[j, jc] - wn["cx"], ctx.Y[j, jc] - wn["cy"])
             for j in rngs if ctx.VALID[j, jc]]
        rec["mover_dist_" + side] = float(np.mean(d)) if d else np.nan
    return rec


def frozen_null(ctx, kind, i, g, h):
    """What would the full-group radius be if NOBODY moved?

    The dynamic exponent in 7.4 is computed on R_full, whose member set differs
    on the two sides of the event. Adding a person outside the existing ring
    raises mean-distance-to-centroid arithmetically, with zero accommodation by
    anyone. This is that counterfactual, and it is the test of whether b_dyn is
    behaviour or bookkeeping.

      frozen : incumbents held at their PRE-event positions; for a join the
               newcomer is added at the position they actually occupied in the
               first post-event frame, for a leave the departer is simply removed.
      ring   : as frozen, but the newcomer is instead placed on the incumbents'
               own ring — same bearing from the incumbent centroid, radius equal
               to the incumbent mean radius. This is what "the newcomer took a
               place in the circle, and nobody made room" looks like.

    W = 1 only: the counterfactual needs single frames, not window means.
    Returns None if any required position is invalid.
    """
    inc = sorted(g & h)
    cols = [ctx.idx[p] for p in inc]
    if not all(ctx.VALID[i, c] for c in cols) or len(inc) < 2:
        return None
    px = ctx.X[i, cols].copy()
    py = ctx.Y[i, cols].copy()
    r_before = frame_measures(ctx.X[i, [ctx.idx[p] for p in sorted(g)]],
                              ctx.Y[i, [ctx.idx[p] for p in sorted(g)]])["radius"] \
        if all(ctx.VALID[i, ctx.idx[p]] for p in g) else None
    if r_before is None:
        return None
    if kind == "leave":
        return dict(frozen=frame_measures(px, py)["radius"], ring=np.nan,
                    r_before=r_before)
    mp = next(iter(h - g))
    jc = ctx.idx[mp]
    if not ctx.VALID[i + 1, jc]:
        return None
    jx, jy = ctx.X[i + 1, jc], ctx.Y[i + 1, jc]
    frozen = frame_measures(np.append(px, jx), np.append(py, jy))["radius"]
    cx, cy = px.mean(), py.mean()
    r_inc = float(np.hypot(px - cx, py - cy).mean())
    th = np.arctan2(jy - cy, jx - cx)
    ring = frame_measures(np.append(px, cx + r_inc * np.cos(th)),
                          np.append(py, cy + r_inc * np.sin(th)))["radius"]
    return dict(frozen=frozen, ring=ring, r_before=r_before)


def signflip_p(d, rng, nperm=NPERM):
    """Paired one-sample permutation test: H0 the per-event difference is
    symmetric about zero, so each event's sign is exchangeable."""
    d = np.asarray([x for x in d if np.isfinite(x)], float)
    obs = float(d.mean())
    S = rng.integers(0, 2, (nperm, len(d))) * 2 - 1
    null = (S * d).mean(1)
    return obs, (int((np.abs(null) >= abs(obs) - 1e-12).sum()) + 1) / (nperm + 1), len(d)


def controls(ctx, W):
    """Matched no-change controls: a group of size k whose member set is unchanged
    across a boundary of the same shape, measured over the same two windows.

    Gives the drift and measurement-noise floor that any before/after contrast has
    to clear. Overlapping windows across consecutive i are not pruned — a control is
    a noise estimate, not an independent observation, and the permutation test below
    is stratified by size, not by control count.
    """
    out = []
    for i in range(len(ctx.ts) - 1):
        for g in ctx.by_t[ctx.ts[i]]:
            b = ctx.window(i, W, "b", g, g)
            a = ctx.window(i + 1, W, "a", g, g)
            if b is None or a is None:
                continue
            out.append(dict(kind="control", i=i, t=float(ctx.ts[i]), k_before=len(g),
                            k_after=len(g), n_inc=len(g), dlog_k=0.0,
                            dlog_R_full=float(np.log(a["radius"] / b["radius"])),
                            dlog_R_inc=float(np.log(a["radius"] / b["radius"])),
                            dlog_PW_inc=float(np.log(a["meanpw"] / b["meanpw"])),
                            dlog_NN_full=float(np.log(a["meannn"] / b["meannn"])),
                            drift_m=float(np.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])),
                            R_full_before=b["radius"], R_full_after=a["radius"]))
    return out


# ------------------------------------------------------------------ stats ----

def strat_perm(ev, ctrl, field, rng, nperm=NPERM):
    """Size-stratified permutation test: is the mean `field` among events different
    from the mean among same-size controls?

    Statistic = sum_k w_k (mean_event_k - mean_control_k), w_k = n_event_k / n_event,
    i.e. the control mean is reweighted to the events' own size composition, so the
    comparison is not contaminated by the two samples having different size mixes.
    Labels are shuffled inside each size stratum only.
    """
    strata = {}
    for r in ev:
        strata.setdefault(r["k_before"], ([], []))[0].append(r[field])
    for r in ctrl:
        if r["k_before"] in strata:
            strata[r["k_before"]][1].append(r[field])
    strata = {k: (np.array(a, float), np.array(b, float))
              for k, (a, b) in strata.items() if len(b) > 0 and len(a) > 0}
    if not strata:
        return np.nan, np.nan, 0, 0, {}
    n_ev = sum(len(a) for a, _ in strata.values())
    w = {k: len(a) / n_ev for k, (a, _) in strata.items()}

    def stat(draws):
        return sum(w[k] * (draws[k][0].mean(axis=-1) - draws[k][1].mean(axis=-1))
                   for k in strata)

    obs = stat({k: (a, b) for k, (a, b) in strata.items()})
    # vectorised null: per stratum, shuffle the pooled values nperm times
    nulls = np.zeros(nperm)
    for k, (a, b) in strata.items():
        pool = np.concatenate([a, b])
        na = len(a)
        P = rng.permuted(np.tile(pool, (nperm, 1)), axis=1)
        nulls += w[k] * (P[:, :na].mean(1) - P[:, na:].mean(1))
    p = (int((np.abs(nulls) >= abs(obs) - 1e-12).sum()) + 1) / (nperm + 1)
    ctrl_matched = sum(w[k] * b.mean() for k, (a, b) in strata.items())
    return float(obs), float(p), n_ev, sum(len(b) for _, b in strata.values()), \
        dict(ctrl_matched=float(ctrl_matched),
             by_size={k: (len(a), len(b), float(a.mean()), float(b.mean()))
                      for k, (a, b) in strata.items()})


def origin_slope(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return float((x * y).sum() / (x * x).sum())


def boot_origin_slope(x, y, rng, nboot=10000):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    idx = rng.integers(0, n, (nboot, n))
    xs, ys = x[idx], y[idx]
    s = (xs * ys).sum(1) / (xs * xs).sum(1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def perm_origin_slope(x, y, rng, nperm=NPERM):
    """H0: no relation between dlog(k) and dlog(R) — shuffle the pairing."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    obs = origin_slope(x, y)
    Y = rng.permuted(np.tile(y, (nperm, 1)), axis=1)
    null = (Y * x).sum(1) / (x * x).sum()
    p = (int((np.abs(null) >= abs(obs) - 1e-12).sum()) + 1) / (nperm + 1)
    return obs, float(p)


def mean_ci(vals, rng):
    v = np.array([x for x in vals if np.isfinite(x)], float)
    if len(v) < 2:
        return (np.nan, np.nan, np.nan, len(v))
    lo, hi = boot_ci_stat(v, np.mean, rng=rng)
    return float(v.mean()), lo, hi, len(v)


# ----------------------------------------------------------------- report ----

METRICS = [
    ("dlog_R_full", "dlog R_full   (whole member set)"),
    ("dlog_R_inc", "dlog R_inc    (incumbents only)"),
    ("dlog_PW_inc", "dlog PW_inc   (incumbent pairwise)"),
    ("dlog_NN_full", "dlog NN_full  (nearest-neighbour)"),
    ("drift_m", "centroid drift (m)"),
]


def event_profile(ctx, events, offsets=range(-4, 5)):
    """Incumbent-set radius at event time, normalised by its pre-event level.

    Offset 0 is the last pre-event timestamp, +1 the first post-event one. Group
    membership is NOT required away from the event itself: this traces what the
    incumbent point-set does, including after it stops being annotated as that group.
    """
    prof = collections.defaultdict(list)
    for kind, i, g, h in events:
        inc = sorted(g & h)
        cols = [ctx.idx[p] for p in inc]
        vals = {}
        for o in offsets:
            j = i + o if o <= 0 else i + o
            if j < 0 or j >= len(ctx.ts):
                continue
            if not all(ctx.VALID[j, c] for c in cols):
                continue
            vals[o] = frame_measures(ctx.X[j, cols], ctx.Y[j, cols])["radius"]
        base = [vals[o] for o in offsets if o <= 0 and o in vals]
        if not base or 1 not in vals:
            continue
        b0 = float(np.mean(base))
        for o, v in vals.items():
            prof[o].append(v / b0)
    return prof


def mover_profile(ctx, events, offsets=range(-4, 9)):
    """The mover's distance from the incumbent centroid, in units of the
    incumbents' own radius, through event time. 1.0 means standing on the ring.

    Tells you whether a newcomer annotated as a member has physically taken a
    place in the circle yet, and whether they converge to it afterwards.
    """
    prof = collections.defaultdict(list)
    for kind, i, g, h in events:
        inc = sorted(g & h)
        cols = [ctx.idx[p] for p in inc]
        mp = next(iter((h - g) if kind == "join" else (g - h)))
        jc = ctx.idx[mp]
        for o in offsets:
            j = i + o
            if j < 0 or j >= len(ctx.ts):
                continue
            if not all(ctx.VALID[j, c] for c in cols) or not ctx.VALID[j, jc]:
                continue
            m = frame_measures(ctx.X[j, cols], ctx.Y[j, cols])
            if m["radius"] <= 1e-6:
                continue
            d = np.hypot(ctx.X[j, jc] - m["cx"], ctx.Y[j, jc] - m["cy"])
            prof[o].append(float(d / m["radius"]))
    return prof


def make_figure(allev, allctrl, profiles, bdyn):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                   # pragma: no cover
        print("\n  [figure skipped: %s]" % e)
        return
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))

    ax = axes[0]
    for sc, mk, col in (("salsa_cpp", "o", "#2b6cb0"), ("salsa_ps", "s", "#c05621")):
        ev = [r for r in allev[sc] if r["kind"] in ("join", "leave")]
        ax.scatter([r["dlog_k"] for r in ev], [r["dlog_R_full"] for r in ev],
                   s=18, marker=mk, alpha=.45, color=col, label=sc.replace("salsa_", ""))
        xs = np.linspace(-0.45, 0.45, 2)
        ax.plot(xs, bdyn[sc] * xs, color=col, lw=2)
        ax.plot(xs, B_STATIC[sc] * xs, color=col, lw=1.2, ls="--")
    ax.plot([-0.45, 0.45], [-0.45, 0.45], color="#888", lw=1, ls=":")
    ax.axhline(0, color="#bbb", lw=.8)
    ax.axvline(0, color="#bbb", lw=.8)
    ax.set_xlabel("dlog(group size)   (leaves < 0 < joins)")
    ax.set_ylabel("dlog(o-space radius)")
    ax.set_title("dynamic exponent: solid = fitted b_dyn,\ndashed = static b, dotted = b=1")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    for sc, col in (("salsa_cpp", "#2b6cb0"), ("salsa_ps", "#c05621")):
        for kind, ls in (("join", "-"), ("leave", "--")):
            p = profiles[(sc, kind)]
            os_ = sorted(p)
            m = [np.mean(p[o]) for o in os_]
            se = [np.std(p[o], ddof=1) / np.sqrt(len(p[o])) if len(p[o]) > 1 else 0
                  for o in os_]
            ax.errorbar(os_, m, yerr=se, ls=ls, color=col, marker=".", capsize=2,
                        label="%s %s" % (sc.replace("salsa_", ""), kind))
    ax.axvline(0.5, color="#444", lw=1)
    ax.axhline(1.0, color="#bbb", lw=.8)
    ax.set_xlabel("timestamps from the event (0 = last frame before)")
    ax.set_ylabel("incumbent radius / pre-event level")
    ax.set_title("event-time profile of the incumbents' own ring")
    ax.legend(fontsize=7)

    ax = axes[2]
    labels, means, los, his, cols = [], [], [], [], []
    for sc, col in (("salsa_cpp", "#2b6cb0"), ("salsa_ps", "#c05621")):
        for kind in ("join", "leave", "control"):
            src = allctrl[sc] if kind == "control" else \
                [r for r in allev[sc] if r["kind"] == kind]
            m, lo, hi, n = mean_ci([r["dlog_PW_inc"] for r in src],
                                   np.random.default_rng(7))
            labels.append("%s %s\nn=%d" % (sc.replace("salsa_", ""), kind, n))
            means.append(m)
            los.append(m - lo)
            his.append(hi - m)
            cols.append(col if kind != "control" else "#999")
    ax.bar(range(len(means)), means, color=cols,
           yerr=[los, his], capsize=3)
    ax.axhline(0, color="#444", lw=.9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7, rotation=40, ha="right")
    ax.set_ylabel("dlog(incumbent pairwise distance)")
    ax.set_title("did the incumbents move apart?\n(bootstrap 95% CI)")

    ax = axes[3]
    for sc, col in (("salsa_cpp", "#2b6cb0"), ("salsa_ps", "#c05621")):
        for kind, ls in (("join", "-"), ("leave", "--")):
            p = profiles.get((sc, kind, "mover"))
            if not p:
                continue
            os_ = sorted(p)
            m = [np.mean(p[o]) for o in os_]
            se = [np.std(p[o], ddof=1) / np.sqrt(len(p[o])) if len(p[o]) > 1 else 0
                  for o in os_]
            ax.errorbar(os_, m, yerr=se, ls=ls, color=col, marker=".", capsize=2,
                        label="%s %s" % (sc.replace("salsa_", ""), kind))
    ax.axvline(0.5, color="#444", lw=1)
    ax.axhline(1.0, color="#2f855a", lw=1.2)
    ax.text(-3.8, 1.04, "on the ring", color="#2f855a", fontsize=8)
    ax.set_xlabel("timestamps from the event (0 = last frame before)")
    ax.set_ylabel("mover distance / incumbent radius")
    ax.set_title("does the newcomer actually take a place\nin the circle?")
    ax.legend(fontsize=7)

    fig.tight_layout()
    out = os.path.join(HERE, "join_dynamics.png")
    fig.savefig(out, dpi=140)
    print("\n  figure written: join_dynamics.png")


def main():
    print("=" * 78)
    print("SECTION 7 — dynamic test of the o-space scaling law (join / leave events)")
    print("=" * 78)
    print("static between-group exponents being tested against: cpp b=%.3f  ps b=%.3f"
          % (B_STATIC["salsa_cpp"], B_STATIC["salsa_ps"]))
    print("primary window W=%d timestamp(s) = %.0f s each side; sensitivity at W=%s"
          % (W_PRIMARY, W_PRIMARY * sio.DT, list(W_SENSITIVITY)))

    allev, allctrl, profiles, bdyn = {}, {}, {}, {}
    ptests = []          # (label, p) for the BH correction over the whole family

    for sc in sio.SCENARIOS:
        ctx = Ctx(sc)
        raw = pure_events(ctx)
        njoin_raw = sum(1 for e in raw if e[0] == "join")
        nleave_raw = sum(1 for e in raw if e[0] == "leave")
        print("\n" + "-" * 78)
        print("%s — %d timestamps at %.0f s, %d pure joins and %d pure leaves detected"
              % (sc, len(ctx.ts), sio.DT, njoin_raw, nleave_raw))
        print("-" * 78)

        # ---- 7.2 window sensitivity: how many events survive each W ----
        print("\n  [7.2] events measurable at each window length")
        print("  %4s %10s %10s %12s" % ("W", "joins", "leaves", "controls"))
        for W in W_SENSITIVITY:
            nj = sum(1 for k, i, g, h in raw if k == "join"
                     and measure_event(ctx, k, i, g, h, W) is not None)
            nl = sum(1 for k, i, g, h in raw if k == "leave"
                     and measure_event(ctx, k, i, g, h, W) is not None)
            print("  %4d %10d %10d %12d" % (W, nj, nl, len(controls(ctx, W))))

        W = W_PRIMARY
        ev = [r for r in (measure_event(ctx, *e, W) for e in raw) if r is not None]
        ct = controls(ctx, W)
        allev[sc] = ev
        allctrl[sc] = ct
        joins = [r for r in ev if r["kind"] == "join"]
        leaves = [r for r in ev if r["kind"] == "leave"]
        print("\n  primary sample at W=%d: %d joins, %d leaves, %d controls"
              % (W, len(joins), len(leaves), len(ct)))
        print("  joins by pre-event size : %s"
              % dict(sorted(collections.Counter(r["k_before"] for r in joins).items())))
        print("  leaves by pre-event size: %s"
              % dict(sorted(collections.Counter(r["k_before"] for r in leaves).items())))
        print("  controls by size        : %s"
              % dict(sorted(collections.Counter(r["k_before"] for r in ct).items())))

        # ---- 7.1b is this event sample representative? refit the static law on it ----
        print("\n  [7.1b] the static law refitted on the PRE-event frames of this sample")
        print("         (if the events came from an atypical subpopulation, the")
        print("          between-group exponent would not reproduce here)")
        for nm, src in (("events only  ", ev), ("controls only", ct), ("both        ", ev + ct)):
            kx = np.log([r["k_before"] for r in src])
            ry0 = np.log([r["R_full_before"] for r in src])
            lr = stats.linregress(kx, ry0)
            print("    %s (n=%4d): b=%.3f (95%% CI %.3f..%.3f)  a=%.3f  r^2=%.3f"
                  % (nm, len(src), lr.slope, lr.slope - 1.96 * lr.stderr,
                     lr.slope + 1.96 * lr.stderr, np.exp(lr.intercept), lr.rvalue ** 2))
        print("    section 2.2 all-samples value for this scenario: b=%.3f" % B_STATIC[sc])

        # ---- 7.3 every metric, each arm, with bootstrap CIs ----
        for kind, src in (("JOIN", joins), ("LEAVE", leaves), ("CONTROL", ct)):
            print("\n  [7.3] %s — before/after contrasts (bootstrap 95%% CI)" % kind)
            print("  %-34s %7s %9s %22s" % ("metric", "n", "mean", "95% CI"))
            for f, lab in METRICS:
                m, lo, hi, n = mean_ci([r[f] for r in src], RNG)
                print("  %-34s %7d %9.4f   [%+.4f, %+.4f]" % (lab, n, m, lo, hi))
            rb, _, _, _ = mean_ci([r["R_full_before"] for r in src], RNG)
            ra, _, _, _ = mean_ci([r["R_full_after"] for r in src], RNG)
            print("  %-34s %7s %9.4f -> %.4f m" % ("mean R_full before -> after", "", rb, ra))

        # ---- 7.5 join/leave vs the matched control ----
        for kind, src in (("JOIN", joins), ("LEAVE", leaves)):
            print("\n  [7.5] %s vs size-matched no-change control "
                  "(stratified permutation, %d draws)" % (kind, NPERM))
            print("  %-34s %9s %9s %9s %9s" %
                  ("metric", "event", "control", "diff", "p_perm"))
            for f, lab in METRICS:
                diff, p, n_e, n_c, extra = strat_perm(src, ct, f, RNG)
                if not np.isfinite(diff):
                    print("  %-34s %9s  (no matched stratum)" % (lab, "-"))
                    continue
                em = extra["ctrl_matched"] + diff
                print("  %-34s %9.4f %9.4f %9.4f %9.4f   (n_ev=%d, n_ctrl=%d)"
                      % (lab, em, extra["ctrl_matched"], diff, p, n_e, n_c))
                ptests.append(("%s %s %s" % (sc, kind, f), p))
            diff, p, n_e, n_c, extra = strat_perm(src, ct, "dlog_R_inc", RNG)
            if extra:
                print("    dlog R_inc by size stratum "
                      "(k: n_ev, n_ctrl, event mean, control mean)")
                for k in sorted(extra["by_size"]):
                    a, b, ma, mb = extra["by_size"][k]
                    print("      k=%d: %3d %5d  %+.4f  %+.4f" % (k, a, b, ma, mb))

        # ---- the mover's own position ----
        print("\n  [7.5b] where the mover stands, relative to the incumbent centroid")
        for kind, src in (("JOIN", joins), ("LEAVE", leaves)):
            mb, lob, hib, nb = mean_ci([r["mover_dist_before"] for r in src], RNG)
            ma, loa, hia, na = mean_ci([r["mover_dist_after"] for r in src], RNG)
            ri, _, _, _ = mean_ci([r["R_inc_before"] for r in src], RNG)
            ro, _, _, _ = mean_ci([r["R_inc_after"] for r in src], RNG)
            print("  %-7s mover dist before %.4f m [%+.4f, %+.4f] n=%d | "
                  "after %.4f m [%+.4f, %+.4f] n=%d"
                  % (kind, mb, lob, hib, nb, ma, loa, hia, na))
            print("  %-7s incumbent R_inc   %.4f m -> %.4f m" % ("", ri, ro))

        # ---- 7.4 the dynamic exponent ----
        print("\n  [7.4] dynamic exponent  dlog(R_full) = b_dyn * dlog(k)  "
              "(OLS through the origin)")
        pooled = joins + leaves
        x = np.array([r["dlog_k"] for r in pooled])
        y = np.array([r["dlog_R_full"] for r in pooled])
        b_obs, p_slope = perm_origin_slope(x, y, RNG)
        lo, hi = boot_origin_slope(x, y, RNG)
        bdyn[sc] = b_obs
        print("    joins+leaves (n=%d): b_dyn=%.3f  95%% CI [%.3f, %.3f]  "
              "p_perm(b=0)=%.4f" % (len(x), b_obs, lo, hi, p_slope))
        print("      static b=%.3f is %s the CI;  b=1 is %s the CI;  b=0 is %s the CI"
              % (B_STATIC[sc],
                 "INSIDE" if lo <= B_STATIC[sc] <= hi else "OUTSIDE",
                 "INSIDE" if lo <= 1 <= hi else "OUTSIDE",
                 "INSIDE" if lo <= 0 <= hi else "OUTSIDE"))
        for nm, sub in (("joins only ", joins), ("leaves only", leaves)):
            xs = np.array([r["dlog_k"] for r in sub])
            ys = np.array([r["dlog_R_full"] for r in sub])
            bb = origin_slope(xs, ys)
            l2, h2 = boot_origin_slope(xs, ys, RNG)
            print("    %s (n=%d): b_dyn=%.3f  95%% CI [%.3f, %.3f]"
                  % (nm, len(xs), bb, l2, h2))
        # drift-corrected: subtract the same-size control mean from each event
        cmean = collections.defaultdict(list)
        for r in ct:
            cmean[r["k_before"]].append(r["dlog_R_full"])

        cmean = {k: float(np.mean(v)) for k, v in cmean.items()}
        xd, yd = [], []
        for r in pooled:
            if r["k_before"] in cmean:
                xd.append(r["dlog_k"])
                yd.append(r["dlog_R_full"] - cmean[r["k_before"]])
        bc = origin_slope(xd, yd)
        l3, h3 = boot_origin_slope(np.array(xd), np.array(yd), RNG)
        print("    drift-corrected (control mean removed per size, n=%d): "
              "b_dyn=%.3f  95%% CI [%.3f, %.3f]" % (len(xd), bc, l3, h3))
        # per-event ratio, as a distribution rather than a fit
        ratios = np.array([r["dlog_R_full"] / r["dlog_k"] for r in pooled])
        med = float(np.median(ratios))
        rl, rh = boot_ci_stat(ratios, np.median, rng=RNG)
        print("    per-event ratio dlogR/dlogk: median=%.3f  95%% CI [%.3f, %.3f]  "
              "(IQR %.3f..%.3f)"
              % (med, rl, rh, float(np.percentile(ratios, 25)),
                 float(np.percentile(ratios, 75))))
        # residual against the static law
        resid = np.array([r["dlog_R_full"] - B_STATIC[sc] * r["dlog_k"] for r in pooled])
        m, lo2, hi2, n2 = mean_ci(resid, RNG)
        print("    residual dlogR - b_static*dlogk: mean=%+.4f  95%% CI [%+.4f, %+.4f]  n=%d"
              % (m, lo2, hi2, n2))
        print("      -> %s; zero would mean the between-group law also describes "
              "the within-group response."
              % ("CI excludes zero, the static law over/under-predicts the response"
                 if not (lo2 <= 0 <= hi2) else "CI includes zero"))
        # sensitivity of b_dyn to the window
        print("    window sensitivity of b_dyn (joins+leaves pooled):")
        for Wi in W_SENSITIVITY:
            evi = [r for r in (measure_event(ctx, *e, Wi) for e in raw) if r is not None]
            xi = np.array([r["dlog_k"] for r in evi])
            yi = np.array([r["dlog_R_full"] for r in evi])
            if len(xi) < 5:
                continue
            bi = origin_slope(xi, yi)
            li, hi3 = boot_origin_slope(xi, yi, RNG)
            print("      W=%d (n=%d): b_dyn=%.3f  95%% CI [%.3f, %.3f]"
                  % (Wi, len(xi), bi, li, hi3))

        # ---- 7.5c does the ring expand LATER? the same contrast at every W ----
        print("\n  [7.5c] delayed accommodation: the incumbent-only contrasts at each")
        print("         window length, each against its own matched control. W=4 means")
        print("         12 s averaged either side. Sensitivity analysis, not in the BH family.")
        print("  %-6s %-7s %-13s %8s %9s %9s %8s" %
              ("W", "event", "metric", "n_ev", "event", "control", "p_perm"))
        for Wi in W_SENSITIVITY:
            evi = [r for r in (measure_event(ctx, *e, Wi) for e in raw) if r is not None]
            cti = controls(ctx, Wi)
            for kind in ("join", "leave"):
                src = [r for r in evi if r["kind"] == kind]
                if len(src) < 5:
                    continue
                for f, short in (("dlog_R_inc", "R_inc"), ("dlog_PW_inc", "PW_inc")):
                    diff, p, n_e, n_c, extra = strat_perm(src, cti, f, RNG)
                    if not np.isfinite(diff):
                        continue
                    print("  %-6d %-7s %-13s %8d %9.4f %9.4f %8.4f"
                          % (Wi, kind, short, n_e, extra["ctrl_matched"] + diff,
                             extra["ctrl_matched"], p))

        # ---- 7.4c is the dynamic exponent behaviour, or bookkeeping? ----
        print("\n  [7.4c] frozen-incumbent null: the radius change with NOBODY moving")
        fx, fy, oy, ry, kk = [], [], [], [], []
        for kind, i, g, h in raw:
            m = measure_event(ctx, kind, i, g, h, W)
            if m is None:
                continue
            fn = frozen_null(ctx, kind, i, g, h)
            if fn is None:
                continue
            dk = m["dlog_k"]
            fx.append(dk)
            fy.append(float(np.log(fn["frozen"] / fn["r_before"])))
            oy.append(m["dlog_R_full"])
            kk.append(kind)
            ry.append(float(np.log(fn["ring"] / fn["r_before"]))
                      if np.isfinite(fn["ring"]) else np.nan)
        fx = np.array(fx)
        fy = np.array(fy)
        oy = np.array(oy)
        ry = np.array(ry)
        b_fro = origin_slope(fx, fy)
        lf, hf = boot_origin_slope(fx, fy, RNG)
        b_obs2 = origin_slope(fx, oy)
        lo4, hi4 = boot_origin_slope(fx, oy, RNG)
        print("    on the %d events where the counterfactual is computable:" % len(fx))
        print("      observed              b_dyn=%.3f  95%% CI [%.3f, %.3f]"
              % (b_obs2, lo4, hi4))
        print("      frozen incumbents     b_dyn=%.3f  95%% CI [%.3f, %.3f]"
              % (b_fro, lf, hf))
        jm = np.array([k == "join" for k in kk])
        if jm.sum() > 3 and np.isfinite(ry[jm]).all():
            b_ring = origin_slope(fx[jm], ry[jm])
            lr2, hr2 = boot_origin_slope(fx[jm], ry[jm], RNG)
            print("      newcomer on the ring  b_dyn=%.3f  95%% CI [%.3f, %.3f]  "
                  "(joins only, n=%d)" % (b_ring, lr2, hr2, int(jm.sum())))
        d = oy - fy
        obs, p, nd = signflip_p(d, RNG)
        lo5, hi5 = boot_ci_stat(d, np.mean, rng=RNG)
        print("      observed minus frozen, per event: mean=%+.4f  95%% CI [%+.4f, %+.4f]"
              "  p_signflip=%.4f  n=%d" % (obs, lo5, hi5, p, nd))
        print("      -> %s: the measured radius change is %s by the member set "
              "changing with nobody accommodating."
              % ("CI includes zero" if lo5 <= 0 <= hi5 else "CI EXCLUDES zero",
                 "fully accounted for" if lo5 <= 0 <= hi5 else "NOT fully accounted for"))
        ptests.append(("%s BOTH observed_vs_frozen" % sc, p))

        # ---- event-time profiles for the figure ----
        for kind in ("join", "leave"):
            profiles[(sc, kind)] = event_profile(
                ctx, [e for e in raw if e[0] == kind])
            p = profiles[(sc, kind)]
            print("\n  [7.4b] %s event-time profile of the incumbent ring "
                  "(radius / pre-event level)" % kind)
            print("    %7s %7s %9s" % ("offset", "n", "mean"))
            for o in sorted(p):
                print("    %7d %7d %9.4f" % (o, len(p[o]), float(np.mean(p[o]))))
            mv = mover_profile(ctx, [e for e in raw if e[0] == kind])
            profiles[(sc, kind, "mover")] = mv
            print("    mover distance from the incumbent centroid, "
                  "in units of the incumbent radius (1.0 = on the ring)")
            print("    %7s %7s %9s" % ("offset", "n", "mean"))
            for o in sorted(mv):
                print("    %7d %7d %9.4f" % (o, len(mv[o]), float(np.mean(mv[o]))))

    # ---- multiplicity over the whole permutation family ----
    print("\n" + "=" * 78)
    print("BH correction over all %d permutation tests in section 7" % len(ptests))
    print("=" * 78)
    qs = bh([p for _, p in ptests])
    order = np.argsort([p for _, p in ptests])
    print("  %-44s %9s %9s" % ("test", "p_perm", "q_BH"))
    for j in order:
        print("  %-44s %9.4f %9.4f" % (ptests[j][0], ptests[j][1], qs[j]))
    print("  tests with q < 0.05: %d of %d" % (int((qs < 0.05).sum()), len(qs)))

    make_figure(allev, allctrl, profiles, bdyn)

    # ---- machine-readable dump ----
    import csv
    with open(os.path.join(HERE, "join_events.csv"), "w", newline="") as f:
        rows = [dict(scenario=sc, **r) for sc in sio.SCENARIOS for r in allev[sc]]
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)
    print("\n  wrote join_events.csv (%d rows)" % len(rows))


if __name__ == "__main__":
    main()
