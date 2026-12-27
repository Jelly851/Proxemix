"""Shared SALSA ground-truth loader for the finding hunt.

Handles the three quirks documented in findings_report.md section 0:
unwrapped pose columns, frozen positions on valid=0 rows, and the
F-formation file's duplicate rows / spurious singletons.
"""
import os, collections
import numpy as np

ANN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "data", "salsa", "Annotation")
SCENARIOS = ("salsa_cpp", "salsa_ps")
PIDS = list(range(1, 19))
DT = 3.0  # seconds between samples


def wrap(a):
    """Wrap angles to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def load_geometry(scenario):
    """-> dict pid -> structured arrays, plus the shared timestamp vector.

    Returns (ts, X, Y, BODY, HEAD, VALID) where each matrix is (n_t, 18),
    columns ordered by PIDS. Invalid samples are NaN in X/Y/BODY/HEAD.
    """
    cols = {}
    ts_ref = None
    for pid in PIDS:
        a = np.loadtxt(os.path.join(ANN, scenario, "geometryGT", "%02d.csv" % pid),
                       delimiter=",")
        t = np.round(a[:, 0], 3)
        if ts_ref is None:
            ts_ref = t
        elif not np.array_equal(ts_ref, t):
            raise AssertionError("timestamp mismatch in %s p%02d" % (scenario, pid))
        cols[pid] = a
    n = len(ts_ref)
    X = np.full((n, 18), np.nan); Y = np.full((n, 18), np.nan)
    BODY = np.full((n, 18), np.nan); HEAD = np.full((n, 18), np.nan)
    VALID = np.zeros((n, 18), bool)
    for j, pid in enumerate(PIDS):
        a = cols[pid]
        v = a[:, 6].astype(bool)
        VALID[:, j] = v
        X[v, j] = a[v, 1]; Y[v, j] = a[v, 2]
        BODY[v, j] = wrap(a[v, 4])
        HEAD[v, j] = wrap(a[v, 4] + a[v, 5])  # absolute head pose per README
    return ts_ref, X, Y, BODY, HEAD, VALID


def load_fformations(scenario):
    """-> dict timestamp -> list of frozensets (groups), cleaned.

    Dedupes identical rows and drops a singleton row for a person who also
    appears in a larger group at the same timestamp (3 such rows in ps).
    """
    rows = set()
    with open(os.path.join(ANN, scenario, "fformationGT.csv")) as f:
        for line in f:
            p = [x.strip() for x in line.strip().split(",") if x.strip()]
            if not p:
                continue
            rows.add((round(float(p[0]), 3), frozenset(int(x) for x in p[1:])))
    by_t = collections.defaultdict(list)
    for t, m in rows:
        by_t[t].append(m)
    out = {}
    for t, gs in by_t.items():
        multi = set().union(*[g for g in gs if len(g) > 1]) if any(len(g) > 1 for g in gs) else set()
        keep = [g for g in gs if len(g) > 1 or not (set(g) & multi)]
        flat = [p for g in keep for p in g]
        assert len(flat) == len(set(flat)), "still duplicated at t=%s" % t
        out[t] = keep
    return out


def membership(scenario):
    """-> (ts, G) where G[i, j] is the frozenset person PIDS[j] belongs to at ts[i],
    or None if that person is absent from the F-formation GT at that timestamp."""
    ts, *_ = load_geometry(scenario)
    ff = load_fformations(scenario)
    G = np.empty((len(ts), 18), object)
    for i, t in enumerate(ts):
        gs = ff.get(t, [])
        lookup = {}
        for g in gs:
            for p in g:
                lookup[p] = g
        for j, pid in enumerate(PIDS):
            G[i, j] = lookup.get(pid)
    return ts, G


def load_personality():
    """-> (trait_names, M) with M[trait, person] aligned to PIDS."""
    path = os.path.join(ANN, "PersonalityScoresSALSA.csv")
    names, vals = [], []
    with open(path) as f:
        hdr = f.readline().strip().split(",")
        ids = [int(x) for x in hdr[1:]]
        assert ids == PIDS, ids
        for line in f:
            p = line.strip().split(",")
            if not p or not p[0]:
                continue
            names.append(p[0])
            vals.append([float(x) for x in p[1:]])
    return names, np.array(vals)
