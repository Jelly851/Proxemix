"""Checks that the headline numbers quoted in findings_report.md actually appear in
the three run logs. Run after re-running the analyses:

    python analysis_personality.py > run_personality.txt
    python analysis_groups.py     > run_groups.txt
    python analysis_gc.py         > run_gc.txt
    python analysis_joins.py      > run_joins.txt
    python analysis_engine_repro.py > run_engine_repro.txt
    python verify_report.py
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(fn):
    return open(os.path.join(HERE, fn), encoding="utf-8", errors="replace").read()


REPORT = load("findings_report.md")
LOGS = {"p": load("run_personality.txt"), "g": load("run_groups.txt"), "c": load("run_gc.txt"),
        "j": load("run_joins.txt"), "e": load("run_engine_repro.txt")}

# (log, regex that must match in that log, label)
CHECKS = [
    ("p", r"median_nn_dist_m\s+Agreeableness\s+-0\.658\s+0\.0049", "F1 top hit rho/p"),
    ("p", r"dist_travelled_m\s+Extroversion\s+0\.599\s+0\.0105", "F1 ps extraversion"),
    ("p", r"observed max\|rho\| = 0\.658 \(null mean 0\.575, p=0\.1647\)", "F1 omnibus cpp"),
    ("p", r"observed max\|rho\| = 0\.599 \(null mean 0\.571, p=0\.3546\)", "F1 omnibus ps"),
    ("p", r"mean matched-ID distance 2\.94 m.*null mean 3\.67 m, p=0\.0017", "F1 seam test"),
    ("p", r"cpp\s+mean_abs_head_offset_deg\s+0\.546", "F1 split-half cpp head"),
    ("p", r"ps\s+median_nn_dist_m\s+0\.808", "F1 split-half ps nn"),
    ("g", r"salsa_cpp : 2306 group-samples", "F2 cpp n"),
    ("g", r"salsa_ps : 2845 group-samples", "F2 ps n"),
    ("g", r"all samples : b=0\.459 \(95% CI 0\.424\.\.0\.493\)", "F2 cpp exponent"),
    ("g", r"all samples : b=0\.596 \(95% CI 0\.581\.\.0\.611\)", "F2 ps exponent"),
    ("g", r"one row per member-set \(n=108.*b=0\.461", "F2 cpp episode refit"),
    ("g", r"one row per member-set \(n=86.*b=0\.550", "F2 ps episode refit"),
    ("g", r"size vs area_per_member\s+raw rho=\+0\.218\s+partial rho \(crowding held\)=-0\.077",
     "F2 ps crowding control"),
    ("g", r"size vs \(observed / null\) ratio: rho=\+0\.287", "F2 cpp geometric null"),
    ("g", r"size vs \(observed / null\) ratio: rho=\+0\.272", "F2 ps geometric null"),
    ("g", r"mean head deviation from centroid 29\.5 deg", "F2 cpp facing"),
    ("g", r"mean head deviation from centroid 36\.2 deg", "F2 ps facing"),
    ("g", r"nearer the CENTROID than the nearest member in 70\.1%", "F2 cpp centroid share"),
    ("g", r"nearer the CENTROID than the nearest member in 79\.0%", "F2 ps centroid share"),
    ("g", r"size vs episode duration \(uncensored only\): rho=\+0\.098", "F2 cpp lifetime"),
    ("g", r"size vs episode duration \(uncensored only\): rho=-0\.215", "F2 ps lifetime"),
    ("c", r"443726 usable displacement samples", "F3 n samples"),
    ("c", r"radius 100 px.*\n\s+speed vs density: rho=-0\.3180", "F3 density r100"),
    ("c", r"partial on image row=-0\.0105", "F3 perspective control"),
    ("c", r"first half : a=42\.278  b=7\.669", "F3 holdout"),
    ("c", r"partial on TOTAL neighbour count -0\.0043", "F3 stationary speed partial"),
    ("c", r"partial on TOTAL neighbour count \+0\.0066", "F3 stationary turn partial"),
    ("c", r"AXIAL resultant \(angles doubled\) R2 = 0\.3298", "F3 axial"),
    ("c", r"stationary tracks: 85 of 12684", "F3 stationary count"),
    # --- section 7, the dynamic test (analysis_joins.py) ---
    ("j", r"salsa_cpp — 500 timestamps at 3 s, 53 pure joins and 62 pure leaves",
     "F7 cpp event count"),
    ("j", r"salsa_ps — 645 timestamps at 3 s, 43 pure joins and 36 pure leaves",
     "F7 ps event count"),
    ("j", r"primary sample at W=1: 49 joins, 48 leaves, 2059 controls", "F7 cpp sample"),
    ("j", r"primary sample at W=1: 42 joins, 34 leaves, 2692 controls", "F7 ps sample"),
    # the headline: whole-group radius moves, incumbent-only radius does not
    ("j", r"dlog R_full   \(whole member set\)      0\.2207    0\.0048    0\.2159    0\.0001",
     "F7 cpp join R_full vs control"),
    ("j", r"dlog R_inc    \(incumbents only\)       0\.0022    0\.0048   -0\.0026    0\.9074",
     "F7 cpp join R_inc null"),
    ("j", r"dlog PW_inc   \(incumbent pairwise\)    0\.0024    0\.0049   -0\.0024    0\.9123",
     "F7 cpp join PW_inc null"),
    ("j", r"dlog NN_full  \(nearest-neighbour\)    -0\.0639    0\.0046   -0\.0684    0\.0077",
     "F7 cpp join NN_full"),
    ("j", r"dlog R_full   \(whole member set\)      0\.1188    0\.0007    0\.1180    0\.0001",
     "F7 ps join R_full vs control"),
    ("j", r"dlog R_inc    \(incumbents only\)      -0\.0120    0\.0007   -0\.0128    0\.3587",
     "F7 ps join R_inc null"),
    ("j", r"dlog PW_inc   \(incumbent pairwise\)   -0\.0107    0\.0006   -0\.0113    0\.4009",
     "F7 ps join PW_inc null"),
    ("j", r"dlog NN_full  \(nearest-neighbour\)    -0\.0565    0\.0005   -0\.0571    0\.0008",
     "F7 ps join NN_full"),
    # the dynamic exponent and its verdicts against b=0, b=1 and the static b
    ("j", r"joins\+leaves \(n=97\): b_dyn=0\.573  95% CI \[0\.396, 0\.745\]  p_perm\(b=0\)=0\.0001",
     "F7 cpp b_dyn"),
    ("j", r"joins\+leaves \(n=76\): b_dyn=0\.569  95% CI \[0\.282, 0\.879\]  p_perm\(b=0\)=0\.0001",
     "F7 ps b_dyn"),
    ("j", r"static b=0\.459 is INSIDE the CI;  b=1 is OUTSIDE the CI;  b=0 is OUTSIDE",
     "F7 cpp b_dyn verdicts"),
    ("j", r"static b=0\.596 is INSIDE the CI;  b=1 is OUTSIDE the CI;  b=0 is OUTSIDE",
     "F7 ps b_dyn verdicts"),
    # the frozen-incumbent null is what makes the verdict 'squeeze' rather than 'expand'
    ("j", r"frozen incumbents     b_dyn=0\.611  95% CI \[0\.457, 0\.773\]",
     "F7 cpp frozen null"),
    ("j", r"frozen incumbents     b_dyn=0\.575  95% CI \[0\.327, 0\.863\]",
     "F7 ps frozen null"),
    ("j", r"observed minus frozen, per event: mean=\+0\.0079.*p_signflip=0\.7312",
     "F7 cpp observed==frozen"),
    ("j", r"observed minus frozen, per event: mean=-0\.0096.*p_signflip=0\.3911",
     "F7 ps observed==frozen"),
    # the event sample reproduces the static law of section 2.2
    ("j", r"controls only \(n=2059\): b=0\.462 \(95% CI 0\.428\.\.0\.496\)",
     "F7 cpp control refit of 2.2"),
    ("j", r"controls only \(n=2692\): b=0\.603 \(95% CI 0\.588\.\.0\.618\)",
     "F7 ps control refit of 2.2"),
    # no delayed accommodation at any window
    ("j", r"4      join    R_inc               13    0\.0029    0\.0106   0\.8190",
     "F7 cpp no delayed expansion (W=4)"),
    ("j", r"4      join    R_inc               19   -0\.0033    0\.0029   0\.7090",
     "F7 ps no delayed expansion (W=4)"),
    ("j", r"BH correction over all 22 permutation tests", "F7 BH family size"),
    ("j", r"tests with q < 0\.05: 10 of 22", "F7 BH survivors"),
    # --- section 8, the engine reproduction (analysis_engine_repro.py) ---
    ("e", r"all detected group-samples         : b=0\.704 \(95% CI 0\.680\.\.0\.728\)", "F8 ps full-engine exponent"),
    ("e", r"all detected group-samples         : b=0\.697 \(95% CI 0\.668\.\.0\.726\)", "F8 cpp full-engine exponent"),
    ("e", r"15\.7 people/frame detected against 18 participants", "F8 ps detection coverage"),
    ("e", r"14\.7 people/frame detected against 18 participants", "F8 cpp detection coverage"),
    ("e", r"FULL engine: engine positions \+ o-space grouper    0\.697 \(0\.668\.\.0\.726\) rej       0\.704 \(0\.680\.\.0\.728\) rej", "F8 summary table row"),
    ("e", r"137,160 calls x \$0\.0025 = \$342\.90\. One camera only: \$85\.73", "F8 price of the gap"),
    ("e", r"This run's spend is \$0\.00", "F8 zero spend"),
]

# Automated sweep: every number in the report written to 3+ decimal places should be
# a value copied from a log, so it must appear verbatim in one of them. Numbers with
# fewer decimals are deliberately rounded prose and are skipped. Anything genuinely
# derived in the report (not printed by a script) goes in DERIVED with a reason.
DERIVED = {
    "0.0001": "permutation floor quoted as a threshold, printed as 0.0001 in logs anyway",
}


def sweep():
    allogs = "\n".join(LOGS.values())
    lognums = [float(x) for x in re.findall(r"(?<![\w.])\d+\.\d+(?![\w])", allogs)]
    bad = []
    seen = set()
    for m in re.finditer(r"(?<![\w.])(\d+\.\d{3,})(?![\w])", REPORT):
        v = m.group(1)
        if v in seen:
            continue
        seen.add(v)
        if v in DERIVED or v in allogs:
            continue
        if m.start() and REPORT[m.start() - 1] == "/":
            continue                                   # an arXiv id inside a URL path
        # tolerate deliberate rounding: some logged number rounds to this one
        d = len(v.split(".")[1])
        f = float(v)
        if any(abs(round(x, d) - f) < 1e-9 for x in lognums):
            continue
        bad.append(v)
    return sorted(set(bad))


fails = []
for log, pat, label in CHECKS:
    if not re.search(pat, LOGS[log], re.MULTILINE):
        fails.append(label)
    else:
        print("ok   %s" % label)

orphans = sweep()
print("\nautomated sweep: %d distinct 3+decimal numbers in the report, %d not found in any log"
      % (len(set(re.findall(r"(?<![\w.])\d+\.\d{3,}(?![\w])", REPORT))), len(orphans)))
if orphans:
    print("  not found: " + ", ".join(orphans))
    fails.append("%d report numbers absent from the logs" % len(orphans))

# report must not still contain placeholder sections
if "*(pending)*" in REPORT:
    fails.append("report still has a *(pending)* section")

print("\n%d/%d checks passed" % (len(CHECKS) - len([f for f in fails if "pending" not in f]),
                                 len(CHECKS)))
if fails:
    print("FAILED: " + "; ".join(fails))
    sys.exit(1)
print("findings_report.md is consistent with the five run logs.")
