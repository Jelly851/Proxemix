"""Vectorised permutation / bootstrap / BH helpers shared by the three analyses.

Spearman is Pearson on ranks; permuting one rank vector leaves its norm unchanged,
so a whole permutation null is one matrix product. Bootstrap re-ranks inside each
resample (ties averaged) because resampling creates ties.
"""
import numpy as np
from scipy import stats

NPERM = 10000
NBOOT = 10000


def _rho_from_ranks(rx, ry):
    a = rx - rx.mean()
    b = ry - ry.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return np.nan if den == 0 else float((a * b).sum() / den)


def perm_spearman(x, y, nperm=NPERM, rng=None):
    """-> (rho, two-sided permutation p, n). p = (#|rho*| >= |rho| + 1) / (nperm + 1)."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rho = _rho_from_ranks(rx, ry)
    if not np.isfinite(rho):
        return np.nan, np.nan, n
    a = rx - rx.mean()
    b = ry - ry.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    # chunk the permutation null so memory stays bounded at large n
    per_chunk = max(1, int(2e7 // max(n, 1)))
    cnt = 0
    done = 0
    while done < nperm:
        m = min(per_chunk, nperm - done)
        B = rng.permuted(np.tile(b, (m, 1)), axis=1)
        null = (B @ a) / den
        cnt += int((np.abs(null) >= abs(rho) - 1e-12).sum())
        done += m
    return rho, (cnt + 1) / (nperm + 1), n


BOOT_MAX_N = 5000  # above this, resampling ranks is pointless and slow -> Fisher z


def boot_ci_spearman(x, y, nboot=NBOOT, rng=None, pct=(2.5, 97.5)):
    """Percentile bootstrap CI for Spearman rho (pairs resampled).

    For n > BOOT_MAX_N the CI is the Fisher z-transform interval
    (SE = 1/sqrt(n-3)) instead; at that n the bootstrap and the analytic
    interval agree to three decimals and the bootstrap costs minutes.
    """
    rng = rng or np.random.default_rng(1)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n > BOOT_MAX_N:
        rho = _rho_from_ranks(stats.rankdata(x), stats.rankdata(y))
        z = np.arctanh(np.clip(rho, -0.999999, 0.999999))
        se = 1.0 / np.sqrt(n - 3)
        return float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))
    idx = rng.integers(0, n, (nboot, n))
    XR = stats.rankdata(x[idx], axis=1).astype(float)
    YR = stats.rankdata(y[idx], axis=1).astype(float)
    XC = XR - XR.mean(1, keepdims=True)
    YC = YR - YR.mean(1, keepdims=True)
    den = np.sqrt((XC * XC).sum(1) * (YC * YC).sum(1))
    good = den > 0
    r = (XC * YC).sum(1)[good] / den[good]
    return float(np.percentile(r, pct[0])), float(np.percentile(r, pct[1]))


def boot_ci_stat(vals, fn=np.mean, nboot=NBOOT, rng=None, pct=(2.5, 97.5)):
    """Percentile bootstrap CI for a one-sample statistic, chunked for memory."""
    rng = rng or np.random.default_rng(2)
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    n = len(v)
    per_chunk = max(1, int(2e7 // max(n, 1)))
    out = []
    done = 0
    while done < nboot:
        m = min(per_chunk, nboot - done)
        idx = rng.integers(0, n, (m, n))
        out.append(fn(v[idx], axis=1))
        done += m
    s = np.concatenate(out)
    return float(np.percentile(s, pct[0])), float(np.percentile(s, pct[1]))


def bh(pvals):
    """Benjamini-Hochberg q-values; NaN p-values pass through as NaN."""
    p = np.asarray(pvals, float)
    q = np.full_like(p, np.nan)
    idx = np.where(np.isfinite(p))[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        prev = min(prev, p[order[rank]] * m / (rank + 1))
        q[order[rank]] = prev
    return q
