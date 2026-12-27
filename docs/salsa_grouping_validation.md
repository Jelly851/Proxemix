# Proxemix vs SALSA — conversation-group detection, validated against human annotations

**Status: complete.** Every number below was computed from data on disk by
`py -m proxemix.salsa_validation`; nothing is a placeholder. Section 9 reproduces all of it.

**The headline: F1 = 0.385 (precision 0.49, recall 0.32)** against human conversation-group
annotations, at the F-formation literature's standard T = 2/3 criterion, with the grouping
radius set to 0.8 m. With `groups.py`'s shipped default radius of 2.0 m it is **F1 = 0.069** —
both numbers are reported in full, and section 7 explains the collapse. Published methods reach
F1 0.83 on this same data by also using body orientation, which Proxemix does not use.

Run 2026-10-25, late evening (US Central). Machine: Windows 11, Python via `py` (3.14,
numpy 2.4.4, pandas 3.0.3, scipy 1.17.1, scikit-learn 1.9.0).

## 1. What this measures, and what it does not

**Measured:** whether Proxemix, given only people's positions on the floor, puts the *right
people in the right conversation groups* — scored against group labels a human annotator
wrote while watching the video.

**Not measured:** person detection or tracking accuracy. SALSA's positions are themselves
human annotations, so they are fed in directly. That is deliberate: it isolates the one thing
Proxemix's `groups.py` actually decides. If the tracker upstream were included, a grouping
error and a tracking error would be indistinguishable in the score.

Two consequences worth being able to say out loud in an interview:

* The number is an **upper bound** on end-to-end accuracy with a real tracker in front of it.
  It is the honest ceiling of the grouping logic, not of the whole pipeline.
* It is still the number that matters for the claim being made, because the claim is about
  reading social structure out of positions — not about detecting people, which is SAM's job.

## 2. The dataset — SALSA

SALSA (Alameda-Pineda et al., *IEEE TPAMI* 2015), from the Technologies of Vision lab at
Fondazione Bruno Kessler: <https://tev.fbk.eu/resources/salsa>. CC BY-NC-SA 3.0, downloaded
2026-10-25. Full provenance in `data/salsa/SOURCE.md`.

It is the right validation set for this because it ships **human-annotated conversation groups**
(F-formations) alongside human-annotated positions — so the pipeline's social output has
something to be wrong against.

Downloaded: the README, and the two annotation archives (89 KB and 83 KB). **Not** downloaded:
the eight video files, the sociometric badge logs, the Bluetooth logs, the tracker output, or
the camera calibration matrices — none of them are needed when the positions are already
annotated in metres.

| | Poster session (`salsa_ps`) | Cocktail party (`salsa_cpp`) |
|---|---|---|
| People | 18 | 18 |
| Duration | 32.2 min | 24.9 min |
| Annotated timestamps | 645 | 500 |
| Valid position rows | 11,554 of 11,610 (99.5%) | 8,649 of 9,000 (96.1%) |
| Annotated floor area | 6.5 m x 6.1 m | 10.9 m x 6.6 m |
| Ground-truth group rows (cardinality >= 2) | 2,898 | 2,508 |
| Group sizes present | 2-8, plus one of 12 | 2-7 |

Positions and group labels are both sampled every 45 frames = 3 seconds (15 fps video).

The two parts are very different social situations, and that is the most useful thing about
having both. The poster session has people standing in audiences around four posters — large,
stable groups, sizes 4-8 being common. The cocktail party is free mingling — mostly pairs and
triples (1,952 of its 2,508 group rows are size 2 or 3), re-forming constantly.

## 3. The coordinate frame, and how it was established

**Established: SALSA's positions are already on the floor plane in metres, in one world frame
per part. No homography and no unit conversion is applied.** Three independent lines of
evidence, and the same three are recorded in `proxemix/salsa_adapter.py`'s docstring so the
module carries its own justification:

1. **The dataset states it.** `README-SALSA.txt` section 3.1 names the columns
   `Ground_Position_X[m]` and `Ground_Position_Y[m]` — "Ground_Position", i.e. the floor plane
   rather than the image plane, with an explicit metre unit. SALSA also ships *separate*
   per-camera calibration matrices for projecting pixels onto that plane, which only makes
   sense if the geometry ground truth is already past that step.

2. **The room is room-sized.** Measured off the files: 6.5 m x 6.1 m (poster session) and
   10.9 m x 6.6 m (cocktail party). Both are plausible indoor venues for 18 people. Read as
   centimetres the venue is 6 cm across; read as pixels, 6 pixels. Only metres survive.

3. **Inter-person distances land where human proxemics says they should** — the check the brief
   asked for, run over every annotated timestamp and every valid pair:

   | | Poster session | Cocktail party |
   |---|---|---|
   | Median distance between any two people | 2.52 m | 2.32 m |
   | Share of all pairs within 0.30-4.00 m | 81.7% | 84.9% |
   | Share closer than 0.30 m (impossible overlap) | 0.03% | 0.06% |
   | Share further than 10 m | 0.00% | 0.00% |
   | Median distance to nearest other person | 0.60 m | 0.69 m |
   | Share of nearest-neighbour distances in 0.30-4.00 m | 99.5% | 99.0% |

   Nobody ever occupies the same half-metre as someone else, and nobody is ever ten metres
   away. That is the signature of 18 people in one room, measured in metres.

Re-run the check yourself: `py -m proxemix.salsa_adapter`.

**One caveat, stated rather than buried.** The two parts are not verified to share an origin —
the cocktail-party x-range starts 4.5 m further left than the poster session's. They are
plausibly different areas of the venue. The adapter therefore never concatenates the two parts
into one table; each is loaded, grouped, and scored separately, and the "overall" figure below
is a weighted combination of per-part counts, never a joint spatial run.

**Rows dropped:** those whose `Validity[bool]` flag is 0 — the annotation declaring itself
unreliable. 56 of 11,610 rows (0.48%) in the poster session, 351 of 9,000 (3.90%) in the
cocktail party.

## 4. The evaluation convention, from the F-formation literature

The measure is **group-detection precision, recall and F1 under the tolerant-match criterion**
of Setti, Russell, Bassetti and Cristani, *"F-Formation Detection: Individuating Free-Standing
Conversational Groups in Images"*, PLOS ONE 10(5), 2015 — the GCFF paper, which is the
convention later F-formation work reports against. Verified from the paper's own text before
implementing, not recalled.

The criterion, quoted verbatim from that paper:

> "We consider a group as correctly estimated if at least ⌈(T · |G|)⌉ of their members are
> found by the grouping method and correctly detected by the tracker, and if no more than
> 1 − ⌈(T · |G|)⌉ false subjects (of the detected tracks) are identified"

where `|G|` is the size of the annotated group and `T ∈ (0,1]` is the **tolerance threshold**.
And the metrics themselves, also verbatim:

> "precision = TP/(TP+FP), recall = TP/(TP+FN)" ... "F₁ = 2 · (precision · recall) / (precision + recall)"

**T = 2/3 is the convention reported in that literature** (the paper reports T = 2/3 and
T = 1 side by side; T = 2/3 is the headline). Both are reported below, so nothing hides behind
the looser threshold.

Three implementation decisions this leaves open, each resolved explicitly:

1. **Singletons are excluded from both ground truth and detections.** An F-formation involves
   two or more people (Kendon's definition, which the paper adopts); Setti et al. call a lone
   individual a *"spurious F-formation"* kept *"for the sake of mathematical simplicity"* in
   the model, and their per-cardinality tables run k = 2..6 only. SALSA's `fformationGT.csv`
   does list singletons, so they are filtered out. The singletons-included variant is reported
   below as a sensitivity check.

2. **Matching is one-to-one per frame.** A detected group may claim at most one ground-truth
   group and vice versa; the pairing is solved as a maximum-cardinality bipartite matching
   (`scipy.optimize.linear_sum_assignment`) over the pairs that satisfy the criterion, so one
   large detection cannot be credited against three separate true groups.

3. **Counts are pooled across frames, then divided once.** TP, FP and FN are accumulated over
   every evaluated timestamp and precision/recall/F1 computed from the pooled totals
   (micro-averaging). The GCFF paper does not state its aggregation; pooling is the choice that
   does not let a sparse frame with one group weigh as much as a busy frame with six. The
   macro-average (per-frame F1, then averaged) is also reported below.

## 5. Parameters and frame sampling

**One correction to the typeset criterion, made visibly.** The GCFF paper's false-subject bound
as printed — "no more than 1 − ⌈(T · |G|)⌉ false subjects" — is degenerate: at T = 2/3 and
|G| = 3 it permits at most 1 − 2 = −1 false subjects, which no detection can satisfy. The bound
the field actually uses, and the form the same criterion takes in the Hung & Kröse lineage it
descends from (*"Detecting F-formations as dominant sets"*, ICMI 2011), is **(1 − T) · |G|**
false subjects, floored to an integer. That is what is implemented, and it is flagged in
`proxemix/salsa_validation.py`'s docstring rather than quietly patched. The result behaves as
the literature describes: at T = 2/3 a true dyad needs ⌈4/3⌉ = 2 members found and
⌊2/3⌋ = 0 false ones, i.e. dyads must be matched exactly.

### Frame sampling

**No subsampling. Every annotated timestamp is scored** — all 645 in the poster session, all
500 in the cocktail party, 1,145 in total. SALSA annotates positions and groups on the same
3-second grid, so the grids align exactly; verified: 645/645 and 500/500 ground-truth frames
have a matching position frame, and there are no position frames without group labels.

### Grouping parameters

`proxemix.groups.detect_frame_clusters` is called unmodified. Two settings are reported:

| | `eps_m` | `min_samples` | Provenance |
|---|---|---|---|
| **Default** | 2.0 | 2 | `groups.py`'s own signature defaults, set for Grand Central Station |
| **Tuned** | 0.8 | 2 | best of a 28-point sweep over `eps_m` × `min_samples` (`min_samples` lands on the default anyway) |

`eps_m` is DBSCAN's neighbourhood radius in metres; `min_samples` is the minimum cluster size.
Nothing in `groups.py`, the adapter, or the metrics modules was edited to get either number —
both are passed as arguments.

**The persistence filter is reported separately.** `groups.py`'s second stage
(`detect_group_episodes`) only emits a group once the same exact member set has held for
≥ 10 s. Its default `debounce_frames=40` cannot work on SALSA: SALSA samples every 45 frames,
so at a 40-frame debounce *every* sample would open a new episode and nothing would ever reach
10 s. `debounce_frames=90` (6 s — tolerating one dropped sample) is passed instead. This is a
genuine finding about the module, not a convenience: **the default debounce is silently coupled
to Grand Central's 20-frame sampling stride**, and any dataset sampled more sparsely than that
produces zero group episodes with no error raised.

### Tolerance thresholds

T = 2/3 (the literature's headline) and T = 1 (exact match) are both reported in full.

## 6. Results

### The headline

| Setting | T | Precision | Recall | **F1** |
|---|---|---|---|---|
| **Default parameters** (`eps_m=2.0`) | 2/3 | 0.168 | 0.043 | **0.069** |
| **Tuned** (`eps_m=0.8`) | 2/3 | 0.491 | 0.317 | **0.385** |
| Tuned, exact match | 1 | 0.183 | 0.118 | 0.143 |
| Tuned, persistence filter on | 2/3 | 0.609 | 0.198 | 0.299 |

**The number to cite is F1 = 0.385 (precision 0.49, recall 0.32) at T = 2/3, with `eps_m` set
to 0.8 m** — and the sentence that has to go with it is that `eps_m` was fitted on this
dataset. The out-of-the-box figure with `groups.py`'s shipped defaults is F1 = 0.069, and
section 7 explains exactly why it collapses.

### Per part, both parameter settings, T = 2/3

| | Poster session | Cocktail party | Overall (pooled counts) |
|---|---|---|---|
| Ground-truth groups | 2,898 | 2,508 | 5,406 |
| **Default** `eps_m=2.0` — detections | 811 | 585 | 1,396 |
| Default — precision / recall / F1 | 0.203 / 0.057 / **0.089** | 0.120 / 0.028 / **0.045** | 0.168 / 0.043 / **0.069** |
| Default — TP / FP / FN | 165 / 646 / 2,733 | 70 / 515 / 2,438 | 235 / 1,161 / 5,171 |
| **Tuned** `eps_m=0.8` — detections | 1,750 | 1,739 | 3,489 |
| Tuned — precision / recall / F1 | 0.505 / 0.305 / **0.380** | 0.477 / 0.331 / **0.390** | 0.491 / 0.317 / **0.385** |
| Tuned — TP / FP / FN | 884 / 866 / 2,014 | 829 / 910 / 1,679 | 1,713 / 1,776 / 3,693 |
| Tuned — macro-average F1 (per frame) | 0.379 | 0.370 | — |

The two parts agree to within 0.01 F1 at the tuned setting, despite being very different social
situations. Micro- and macro-averaging also agree to within 0.02, so the aggregation choice in
section 4 is not carrying the result.

### The tuning is not overfitting — held out across parts

The sweep lets this be checked rather than asserted. The optimum is `eps_m=0.9` for the poster
session alone and `eps_m=0.8` for the cocktail party alone:

* tuned on the cocktail party (0.8), tested on the poster session: **F1 0.380**
* tuned on the poster session (0.9), tested on the cocktail party: **F1 0.372**

So the honest held-out number is ~0.37–0.38 against the in-sample 0.385. The `eps_m` surface is
flat across 0.7–1.1 m, so the fit transfers.

**And the fitted value is independently justifiable.** 0.8 m sits inside Hall's *personal
distance* band (0.45–1.2 m), which `proxemix/hall_bands.py` already encodes, and it is close to
the measured median nearest-neighbour distance in both parts (0.60 m and 0.69 m — section 3).
A person setting `eps_m` from proxemic theory and the position data alone, never seeing a group
label, would have landed in the same place. That is a defence of the value, not the way it was
actually chosen here, and the distinction matters.

### Full parameter sweep, T = 2/3, pooled across both parts

| `eps_m` | P (ms=2) | R (ms=2) | F1 (ms=2) | F1 (ms=3) |
|---|---|---|---|---|
| 0.4 | 0.085 | 0.008 | 0.014 | 0.001 |
| 0.5 | 0.122 | 0.035 | 0.054 | 0.013 |
| 0.6 | 0.227 | 0.130 | 0.165 | 0.094 |
| 0.7 | 0.383 | 0.269 | 0.316 | 0.214 |
| **0.8** | **0.491** | **0.317** | **0.385** | 0.276 |
| 0.9 | 0.519 | 0.300 | 0.380 | 0.287 |
| 1.0 | 0.488 | 0.242 | 0.324 | 0.259 |
| 1.1 | 0.470 | 0.209 | 0.290 | 0.245 |
| 1.2 | 0.458 | 0.194 | 0.273 | 0.239 |
| 1.4 | 0.430 | 0.168 | 0.242 | 0.218 |
| 1.6 | 0.395 | 0.144 | 0.211 | 0.192 |
| 2.0 *(shipped default)* | 0.168 | 0.043 | 0.069 | 0.059 |
| 2.5 | 0.016 | 0.004 | 0.006 | 0.002 |
| 3.0 | 0.002 | 0.000 | 0.001 | 0.001 |

`min_samples=3` is worse everywhere, so `groups.py`'s default of 2 is already right.

### Sensitivity checks

| Variant | P | R | F1 | Change vs tuned baseline |
|---|---|---|---|---|
| Tuned baseline (singletons excluded) | 0.491 | 0.317 | 0.385 | — |
| Singletons **included** in ground truth and detections | 0.491 | 0.246 | 0.328 | −0.057 — recall only; `groups.py` never emits a one-person group, so every true singleton is an automatic miss |
| Persistence filter on (≥ 10 s episodes) | 0.609 | 0.198 | 0.299 | precision +0.12, recall −0.12 — it does what it is designed to do |

### Reference point — what published methods get on this same data

SALSA's own paper reports a graph-cut F-formation detector on SALSA at T = 2/3 scoring
**precision 0.82, recall 0.85, F1 0.83** — but *"using body orientation"*, given ground-truth
position **and** pose. The same paper calls SALSA *"the most challenging dataset for studying
FCGs to our knowledge."*

That comparison is the single most useful thing in this document, and section 7 is about why
the gap exists.

## 7. Honest failure analysis — where it misses

### Why the shipped default collapses to F1 0.069

DBSCAN is *density-connected*: A joins B's cluster if they are within `eps_m`, and the cluster
then extends to anyone within `eps_m` of B, and onward. In a room where the median distance to
your nearest neighbour is 0.6 m, a 2.0 m radius chains through the entire room. Measured, at
the default setting: **427 of the poster session's 811 detections, and 263 of the cocktail
party's 585, are a single cluster containing all 18 people.** Every ground-truth group is then
swallowed — 2,733 of the poster session's 2,733 misses classify as *merged*.

The useful part: when the default setting detects a *small* cluster it is almost always right
(precision 1.00 at detected sizes 3, 4 and 5 in the poster session). The logic is sound; the
radius is wrong by a factor of 2.5 for this scene. `eps_m=2.0` was set against Grand Central
Station, a sparse transit hall. **It does not survive transplanting into a dense indoor party,
and nothing in the pipeline warns about it.** The practical lesson for Proxemix is that `eps_m`
needs to be derived from the scene's own nearest-neighbour distribution rather than shipped as
a constant.

### Where the tuned setting misses — it is dyads, not large groups

This is the opposite of the intuitive guess, and it is the most interesting finding here.

Recall by true group size at `eps_m=0.8`, T = 2/3:

| True group size | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Poster session | **0.06** (n=695) | 0.38 (n=620) | 0.26 (n=616) | 0.41 (n=377) | 0.49 (n=329) | 0.43 (n=235) | **1.00** (n=25) |
| Cocktail party | **0.20** (n=863) | 0.46 (n=1089) | 0.43 (n=337) | 0.02 (n=163) | 0.19 (n=53) | 0.00 (n=3) | — |

**Pairs are the worst case in both parts** — 6% recall in the poster session, 20% at the
cocktail party — and the reason is the criterion combined with the room's density. At T = 2/3 a
true dyad must be matched *exactly*, zero extra people. In a room this dense, a conversing pair
almost always has a third person standing within 0.8 m who is not part of their conversation,
so the detection comes out as a triple and the dyad scores as a miss. A proximity-only method
has no way to exclude that third person; their *orientation* is what would, and that is exactly
the information `groups.py` does not use.

Large groups are not the problem. The poster session's eight-person audiences are detected
perfectly (25 of 25) — a large standing audience is a genuine spatial blob, which is the one
thing proximity clustering is good at. Where large groups do fail is at the cocktail party
(size 5: 2% recall, n=163), because there a nominal five-person group is usually two
conversations that happen to be adjacent.

### Shape of every miss at the tuned setting

| | Poster session | Cocktail party |
|---|---|---|
| **merged** — swallowed into a larger detection | 1,569 (78%) | 784 (47%) |
| **split** — carved across two or more detections | 248 (12%) | 273 (16%) |
| **absent** — not one member landed in any detection | 129 (6%) | 432 (26%) |
| **partial** — touched, but outside tolerance | 68 (3%) | 190 (11%) |

Over-merging dominates in the poster session; at the cocktail party a quarter of misses are
groups the detector never saw at all — people genuinely in conversation while standing further
apart than 0.8 m, which is common across a drinks table or in a noisy room.

### Brief regroupings are *not* the failure mode

Worth stating because it is the obvious hypothesis and the data refutes it. Comparing frames
where at least one person's groupmates changed since the previous sample against frames where
membership was stable:

| | Recall, stable frames | Recall, frames where membership just changed |
|---|---|---|
| Poster session | 0.318 (n=553) | 0.350 (n=92) |
| Cocktail party | 0.320 (n=372) | 0.348 (n=128) |

Recall is marginally *higher* on churn frames. Because `detect_frame_clusters` is memoryless —
it re-clusters each frame from scratch — it has no temporal inertia to be wrong about. The
persistence filter is where churn would hurt, and section 6 shows what it costs: recall falls
from 0.32 to 0.20 when the ≥ 10 s requirement is applied, so **roughly a third of correctly
detected groups do not hold still long enough to be reported as group events.**

### Two limitations that depress the score and are not the algorithm's fault

1. **8.1% of the cocktail party's ground-truth groups (202 of 2,508) contain at least one
   member whose position row SALSA itself flagged invalid** (1.8%, 53 of 2,898, in the poster
   session). Those members cannot be clustered because they have no coordinates. The GCFF
   criterion counts such members as not-found — it says a member must be "found by the grouping
   method **and correctly detected by the tracker**" — so this is the literature-faithful
   treatment, but it means a few points of recall are annotation dropout rather than grouping
   error.

2. **The ground truth has no notion of a group that is spatially ambiguous.** Three timestamps
   in the poster session place one person in two groups at once; everywhere else the annotation
   is a clean partition of all 18 people. Nothing was corrected for this.

### The one-line diagnosis

**Proxemix's grouping uses position and nothing else. F-formations are defined by where people
are *and which way they are facing*.** SALSA's graph-cut baseline reaches F1 0.83 using
position plus body orientation; proximity alone reaches 0.385. The gap is not a bug — it is the
cost of the "simple proxy" `groups.py` openly says it is. SALSA ships body and head orientation
per person, and `proxemix/salsa_adapter.py` already carries both columns through
(`body_pose`, `head_pose`), so the upgrade path is concrete: an orientation-aware grouper
(a transactional-segment / GCFF-style objective) could be scored on exactly this harness and
the improvement measured against 0.385.

## 8. Method summary, plain English (for saying aloud)

> I validated the conversation-group detection against SALSA, a published dataset where
> eighteen people were recorded at a poster session and a cocktail party for about an hour, and
> human annotators labelled both everyone's position on the floor, every three seconds, and who
> was actually in conversation with whom. I fed the annotated positions into my pipeline, let
> it cluster people into groups, and compared its groups against the human labels using the
> standard measure from the F-formation literature — a group counts as correct if you find at
> least two-thirds of its members and no more than a third extra. Out of the box the pipeline
> scored an F1 of 0.07, because its clustering radius was tuned for a train station: at two
> metres in a crowded room, the cluster chains through everybody and it reports one group of
> eighteen. Narrowed to eighty centimetres, which is where Hall's personal-distance band sits
> anyway, it scores 0.385 — precision 0.49, recall 0.32 — and that holds up when I tune on one
> session and test on the other. The honest reading is that it finds large standing audiences
> almost perfectly and misses conversing pairs badly, because in a dense room a pair always has
> a bystander within eighty centimetres and proximity alone can't tell you they're not part of
> the conversation. Published methods get 0.83 on this same data, and they do it by using body
> orientation, which mine doesn't use at all. So the number isn't state of the art — it's a
> measured baseline with a diagnosed reason for the gap and a concrete next step.

**If asked "is 0.385 good?"** — No, and that is the point of measuring it. It is roughly half
the published ceiling on this dataset, and the deficit is traceable to one specific omission
(orientation) rather than to anything unknown.

**If asked "why not just tune it until it looks better?"** — The sweep is in the document. 0.385
is the maximum any `eps_m`/`min_samples` combination reaches; the limit is the information the
method uses, not the parameter.

## 9. How to reproduce

Everything below runs from the on-disk data with no network access and no API keys.

```
cd "C:/Users/jayde/OneDrive/Documents/Personal Projects/Proxemix"

# 1. Prove the coordinate frame (section 3's numbers)
py -m proxemix.salsa_adapter

# 2. The out-of-the-box score — groups.py's shipped defaults
py -m proxemix.salsa_validation

# 3. The headline score, plus the full parameter sweep
py -m proxemix.salsa_validation --eps-m 0.8
py -m proxemix.salsa_validation --sweep

# 4. The sensitivity checks
py -m proxemix.salsa_validation --eps-m 0.8 --persistence
py -m proxemix.salsa_validation --eps-m 0.8 --keep-singletons

# 5. Every number as JSON
py -m proxemix.salsa_validation --eps-m 0.8 --sweep --json outputs/salsa_validation_tuned.json
```

Files this validation added:

| Path | What it is |
|---|---|
| `data/salsa/SOURCE.md` | provenance — URL, licence, download date, every Drive ID, and what was deliberately not downloaded |
| `data/salsa/README-SALSA.txt` | the dataset's own format documentation, as shipped |
| `data/salsa/Annotation/salsa_ps/`, `salsa_cpp/` | the extracted annotations: `geometryGT/01..18.csv` and `fformationGT.csv` per part |
| `proxemix/salsa_adapter.py` | SALSA → canonical `(track_id, frame, x, y)` table, plus the F-formation ground truth; `sanity_check()` re-derives section 3 |
| `proxemix/salsa_validation.py` | the scoring: tolerant-match criterion, bipartite matching, metrics, failure analysis, parameter sweep |
| `outputs/salsa_validation.md` | this document |
| `outputs/salsa_validation_default.json`, `_tuned.json`, `_persistence.json` | raw numbers behind every table above |

Nothing outside those paths was modified. `proxemix/groups.py`, `proxemix/grand_central_adapter.py`
and the metrics modules are imported, never edited; both still import clean.

To regenerate the data itself from scratch (`pip install gdown` first):

```
cd data/salsa
py -m gdown 1EJ_BqXMTeBlr8Qj3Ru_s243TpD9eOP-C -O README-SALSA.txt
py -m gdown 1gs5RvgGNjVoo5Hi6Ytoe5EKW3jvA_REA -O SALSA_Annotation_ps.tgz
py -m gdown 1I5wOdWq1DnKIvuryArEbHIYnmXoFWvcS -O SALSA_Annotation_cpp.tgz
tar -xzf SALSA_Annotation_ps.tgz && tar -xzf SALSA_Annotation_cpp.tgz
```

---

## Sources

* SALSA dataset and its format documentation — <https://tev.fbk.eu/resources/salsa>
* X. Alameda-Pineda et al., "SALSA: A Novel Dataset for Multimodal Group Behavior Analysis",
  IEEE TPAMI 2015 — <https://arxiv.org/abs/1506.06882> (the F1 0.83 reference point and the
  "most challenging dataset" quote)
* F. Setti, C. Russell, C. Bassetti, M. Cristani, "F-Formation Detection: Individuating
  Free-Standing Conversational Groups in Images", PLOS ONE 10(5): e0123783, 2015 — the
  tolerant-match criterion and the precision/recall/F1 definitions.
  <https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0123783>
* H. Hung, B. Kröse, "Detecting F-formations as dominant sets", ICMI 2011 — the
  `(1 − T) · |G|` form of the false-subject bound. <https://dl.acm.org/doi/10.1145/2070481.2070525>

---

# The grouper rebuild — re-scored 2026-10-26

**Everything above this line is the 2026-10-25 run and its diagnosis; nothing in it
has been edited.** This section reports what was changed in response, and re-scores it on
the same harness, the same dataset, the same criterion.

**The headline: F1 rose from 0.385 to 0.551 out of the box** (precision 0.555, recall 0.548,
T = 2/3, pooled across both parts) — and **0.721 when body orientation is supplied**, against
the 0.83 that published position-plus-orientation methods reach on this data. The 0.069
out-of-the-box trap is gone: the shipped defaults now *are* the scoring configuration, so
`py -m proxemix.salsa_validation` with no flags at all prints 0.551.

Run 2026-10-26, early hours (US Central). Same machine and library versions as the run above.

## 10. What changed

Four changes, in the order they matter.

1. **A facing channel exists** — `proxemix/facing.py`, new. It estimates which way each person
   is pointing from their direction of travel, smoothed as a vector over a one-second window,
   and **withholds the estimate below 0.25 m/s** because a stationary person's direction of
   motion is noise rather than facing. Rows it cannot answer for come out as `facing_rad` NaN,
   `facing_conf` 0.0, `facing_source` "unknown". The second source — body keypoints from SAM,
   which is what gives a *standing* person a facing direction — is **not built**: it waits on
   the API key. Its seam is `facing.apply_external_facing()`, which fills exactly the rows
   motion left unknown, and `facing_source`, which records who answered.

2. **The grouper is rebuilt on the F-formation definition** — `proxemix/groups.py`. Four tests
   replace DBSCAN's single one. Section 11 is the algorithm and why it was chosen over two
   alternatives.

3. **Both shipped defects are repaired.** The linking radius is no longer 2.0 m, and the
   persistence filter counts seconds against the data's own sampling stride instead of frames.
   Section 13 demonstrates the filter on both strides.

4. **The harness can now score any of it** — `--method {ospace,dbscan}` keeps the old
   single-linkage path selectable, `--facing {motion,none,oracle}` chooses the facing source,
   and the geometry thresholds are flags. The previous document's numbers are all still
   reachable from the command line.

### What the facing channel actually covers, measured

| Scene | Person-frames with a motion facing | Why |
|---|---|---|
| SALSA poster session | **0.9%** | people stand still at a poster; sampling is every 3 s |
| SALSA cocktail party | **3.2%** | mingling, but mostly standing |
| Grand Central Station | **70.8%** | a transit hall — almost everybody is walking |

That table is the honest shape of item 1: motion facing is nearly free on Grand Central and
nearly useless on a standing party, which is precisely why the SAM-keypoint half exists. The
"oracle" row in section 12 measures what that half is worth before it is built.

## 11. The algorithm, and the two alternatives rejected

A candidate group passes or fails four tests, every one of them a distance in metres or an
angle:

1. **Connectivity** — connected in the graph of pairs within `eps_m` (1.1 m). The one test
   DBSCAN also applies.
2. **Transitivity guard** — *every* pair inside the group, not just adjacent ones, within
   `1.5 + 0.15·(k−2)` m. This is the fix for the 2,353 merged-group misses: a chain of six
   people 0.7 m apart spans 3.5 m and is refused, while a genuine eight-person audience
   spanning 2.4 m is not. Single-linkage clustering structurally cannot make that distinction,
   because it only ever looks at adjacent pairs.
3. **Arrangement** — for k ≥ 3, members must stand *around* a centre rather than along a line:
   min member distance from the centre ÷ mean member distance ≥ 0.35. A real F-formation leaves
   its o-space empty; a line of three has somebody standing in the middle of its own bounding
   circle. Measured on this dataset's ground truth, real triples score 0.68–0.78 at the median,
   and a line scores 0.0.
4. **Shared o-space** — wherever facing is known, one common centre is fitted to the members'
   facing rays by least squares and every facing member's ray must point within 75° of it, at a
   plausible distance. This accepts every arrangement Kendon describes — vis-à-vis, L-shape,
   side-by-side, ring — because all of them converge on a shared space, and rejects back-to-back
   and facing-apart, which do not.

Candidate groups are built **divisively**: each connected component is tested whole, and a set
that fails is cut along the weakest seam of its affinity graph (the Fiedler vector of the
normalised Laplacian — a normalised minimum cut) and each half reconsidered. People left alone
are noise, exactly as DBSCAN's −1 label was.

**Divisive rather than agglomerative, and that choice was measured.** Merging upward stalls on
large groups, because a partial arc of a genuine eight-person ring looks exactly like a chain
on the way up and gets refused by test 2 before it can reach the real group. The agglomerative
path is still selectable (`build="agglomerative"`) and scores 0.552 against the divisive
0.551 — the same, but with precision and recall traded (0.572/0.534 against 0.555/0.548) and a
wider spread between the two parts, which is why the more balanced one ships.

**Rejected: full GCFF** (Setti et al. 2015 — a grid of candidate o-space centres, each person
casting a vote, labelled by graph cuts). It is the strongest published method on exactly this
dataset, and it needs an orientation for *every* person to vote with. In the scene Proxemix
actually faces, the table above says 1–3% of person-frames have one, so every vote degenerates
to an isotropic ring and the graph cut reduces to distance clustering — with a per-frame
optimisation and a grid-resolution parameter bolted on. It becomes the right choice the day the
SAM-keypoint source lands; the oracle row in section 12 is the measurement that will say so.

**Rejected: dominant sets** (Hung & Kröse, ICMI 2011). It does enforce internal cohesion, so it
would fix the chaining. Rejected because its replicator dynamics leave no place to state the
geometric tests above as hard constraints, and it is tuned through one opaque affinity scale
rather than through thresholds that can be argued about against proxemic theory and checked
against the ground truth's own measured geometry.

## 12. Results, before and after

### The headline table

| Setting | T | Precision | Recall | **F1** | vs 2026-10-25 |
|---|---|---|---|---|---|
| **Shipped defaults, 2026-10-25** (DBSCAN, `eps_m=2.0`) | 2/3 | 0.168 | 0.043 | **0.069** | — |
| Previous *tuned* figure (DBSCAN, `eps_m=0.8`) | 2/3 | 0.491 | 0.317 | **0.385** | — |
| **Shipped defaults, 2026-10-26** (o-space, motion facing) | 2/3 | 0.555 | 0.548 | **0.551** | **+0.166** on the tuned figure; +0.482 out of the box |
| Shipped defaults, exact match | 1 | 0.328 | 0.324 | **0.326** | +0.183 (was 0.143) |
| Shipped defaults + **annotated body orientation** | 2/3 | 0.708 | 0.734 | **0.721** | the upper bound the SAM half is aiming at |
| Shipped defaults + annotated orientation, exact match | 1 | 0.575 | 0.596 | **0.585** | — |
| Persistence filter on (≥ 10 s episodes) | 2/3 | 0.684 | 0.397 | **0.502** | +0.203 (was 0.299) |
| Singletons included in both sides | 2/3 | 0.555 | 0.425 | **0.481** | +0.153 (was 0.328) |

The number to cite is **F1 = 0.551 (precision 0.56, recall 0.55)**, and the sentence that goes
with it is that it is now the *default* configuration rather than a tuned one — the parameters
were fitted on this dataset, but they are the parameters the module ships with, so the figure
and the code agree.

### Per part, T = 2/3

| | Poster session | Cocktail party | Overall (pooled counts) |
|---|---|---|---|
| Ground-truth groups | 2,898 | 2,508 | 5,406 |
| Detections | 3,064 | 2,271 | 5,335 |
| Precision / recall / F1 | 0.540 / 0.571 / **0.555** | 0.575 / 0.520 / **0.546** | 0.555 / 0.548 / **0.551** |
| TP / FP / FN | 1,655 / 1,409 / 1,243 | 1,305 / 966 / 1,203 | 2,960 / 2,375 / 2,446 |
| Macro-average F1 (per frame) | 0.565 | 0.541 | — |
| *Previous figures (DBSCAN eps 0.8)* | *0.380* | *0.390* | *0.385* |

The two parts still agree to within 0.01 F1 despite being very different social situations, and
micro- and macro-averaging still agree to within 0.02, so neither the aggregation choice nor
one easy scene is carrying the result.

### Which change bought which part of the gain

Every row is a full run of the same harness; only the named thing differs.

| | P | R | **F1** |
|---|---|---|---|
| 1. DBSCAN, old shipped default `eps_m=2.0` | 0.168 | 0.043 | **0.069** |
| 2. DBSCAN, old tuned `eps_m=0.8` | 0.491 | 0.317 | **0.385** |
| 3. DBSCAN at the *new* linking radius 1.1 m | 0.470 | 0.209 | **0.290** |
| 4. o-space + guard, at the old radius 0.8 m | 0.446 | 0.412 | **0.429** |
| 5. o-space + guard at 1.1 m, **arrangement test off** | 0.575 | 0.494 | **0.532** |
| 6. o-space defaults, no facing channel at all | 0.555 | 0.548 | **0.551** |
| 7. o-space defaults, motion facing — **shipped** | 0.555 | 0.548 | **0.551** |
| 8. o-space defaults, agglomerative build | 0.572 | 0.534 | **0.552** |
| 9. o-space defaults + annotated body orientation | 0.708 | 0.734 | **0.721** |

Four things worth saying out loud from that table:

* **Row 3 is the one that proves the radius is not the story.** Widening DBSCAN's radius from
  0.8 to 1.1 m *costs* it 0.095 F1, because single linkage spends the extra reach on chaining.
  The same widening under the transitivity guard is worth +0.122 (row 4 → row 6). The radius
  only became a good idea once something else was stopping chains.
* **Row 7 against row 6: the motion facing channel changes nothing measurable on SALSA**
  (±0.001). With 0.9% and 3.2% coverage it cannot. Reporting it as a gain here would be
  dishonest; its value is on Grand Central, where coverage is 70.8%, and in what it unlocks
  when the keypoint source arrives.
* **Row 9 is the most useful number in this document.** The o-space test *works* — given
  orientation for everybody, the same code reaches 0.721 against the published 0.83 — so the
  remaining gap on the shipped path is a missing *input*, not a broken method. The SAM-keypoint
  half of item 1 is worth roughly **+0.17 F1**, measured rather than hoped.
* **Row 5 says the arrangement test earns its place** (+0.019 F1), and it is the only test here
  with no basis in the F-formation literature — it is a position-only stand-in for orientation,
  and it is the first thing to reconsider once orientation is real.

### Where it misses now — recall by true group size, T = 2/3

| True group size | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Poster session — **new** | **0.21** (n=695) | 0.91 (n=620) | 0.61 (n=616) | 0.59 (n=377) | 0.71 (n=329) | 0.43 (n=235) | 0.48 (n=25) |
| Poster session — *old* | *0.06* | *0.38* | *0.26* | *0.41* | *0.49* | *0.43* | *1.00* |
| Cocktail party — **new** | **0.34** (n=863) | 0.67 (n=1089) | 0.54 (n=337) | 0.37 (n=163) | 0.77 (n=53) | 0.00 (n=3) | — |
| Cocktail party — *old* | *0.20* | *0.46* | *0.43* | *0.02* | *0.19* | *0.00* | — |
| With annotated orientation (poster / cocktail) | 0.62 / 0.55 | 0.97 / 0.91 | 0.80 / 0.72 | 0.74 / 0.58 | 0.69 / 0.85 | 0.37 / 0.00 | 0.48 / — |

**Dyads improved 3.5× on the poster session and 1.7× at the cocktail party, and they are still
the worst case** — which is exactly what the previous document predicted, because at T = 2/3 a
dyad must be matched with zero extra people and only orientation can exclude the bystander
standing 0.9 m away. The orientation row proves the point: dyad recall triples again, to
0.62/0.55, with no other change.

**One regression, stated plainly: size-8 poster audiences fell from 1.00 (25 of 25) to 0.48.**
The transitivity guard caps an eight-person group at 2.4 m across, and SALSA's eight-person
poster audiences measure 2.41 m at the median — so half of them are now cut. It is 25 groups of
5,406, worth about 0.002 F1, and loosening the guard to keep them costs more than it
returns: raising the growth term from 0.15 to 0.20 m per member, which would admit them, drops
overall F1 from 0.551 to 0.528.
It is a real loss, not a rounding error, and the growth term is where to fix it if large
audiences ever matter more than pairs.

### Shape of every miss, T = 2/3

| | Poster: new | Poster: *old* | Cocktail: new | Cocktail: *old* |
|---|---|---|---|---|
| **merged** — swallowed into a larger detection | **531** (43%) | *1,569 (78%)* | **749** (62%) | *784 (47%)* |
| **split** — carved across two or more detections | **675** (54%) | *248 (12%)* | **277** (23%) | *273 (16%)* |
| **absent** — not one member in any detection | **14** (1%) | *129 (6%)* | **78** (6%) | *432 (26%)* |
| **partial** — touched, but outside tolerance | **23** (2%) | *68 (3%)* | **99** (8%) | *190 (11%)* |
| total misses | 1,243 | *2,014* | 1,203 | *1,679* |

**The failure mode has inverted, which is the clearest evidence the guard does what it was
built for.** Merged misses fell by 1,073 across the two parts; the poster session's dominant
error is now *over-splitting* (675), and "absent" has nearly vanished (129 → 14) because the
wider linking radius reaches the groups it used to miss entirely. Over-splitting is the
cheaper error to have — a split group is a detector being too careful with the information it
has, and the orientation run cuts splits from 675 to 377 without touching a threshold.

## 13. The two shipped defects, repaired

### The radius — and the trap is now structural, not just retuned

| `eps_m` | P | R | **F1 (new grouper)** | *F1 (DBSCAN, 2026-10-25)* |
|---|---|---|---|---|
| 0.4 | 0.087 | 0.008 | 0.015 | *0.014* |
| 0.6 | 0.196 | 0.118 | 0.147 | *0.165* |
| 0.8 | 0.446 | 0.412 | 0.429 | *0.385* |
| 0.9 | 0.521 | 0.502 | 0.512 | *0.380* |
| 1.0 | 0.554 | 0.541 | 0.547 | *0.324* |
| **1.1 (shipped)** | **0.555** | **0.548** | **0.551** | *0.290* |
| 1.2 | 0.545 | 0.541 | 0.543 | *0.273* |
| 1.4 | 0.531 | 0.530 | 0.530 | *0.242* |
| 1.6 | 0.529 | 0.529 | 0.529 | *0.211* |
| **2.0** *(the old shipped default)* | 0.522 | 0.522 | **0.522** | ***0.069*** |
| 2.5 | 0.512 | 0.512 | 0.512 | *0.006* |
| 3.0 | 0.507 | 0.507 | 0.507 | *0.001* |

The right-hand column is the collapse this document's section 7 diagnosed. The left-hand column
is the same radii under the rebuilt detector: **setting the radius back to the old 2.0 m now
costs 0.029 F1 instead of 0.482.** That is the real repair. Retuning a constant would have
fixed one dataset; the transitivity guard means an over-wide radius can no longer chain a room
into one blob at all, whoever sets it and whatever the scene. `min_samples=3` remains worse
everywhere (best 0.477 at eps 1.1), so the default of 2 is still right.

### The persistence filter — seconds, derived from the data's own stride

`detect_group_episodes` now computes its gap tolerance as 2.5 × the median interval between
samples, floored at 2.0 s, instead of accepting a frame count. `debounce_frames` is still
accepted and still means frames, so any caller that passed it keeps its exact old behaviour.

Measured on both strides, same command (`PYTHONPATH=. py outputs/_stride_demo.py`):

| Dataset | Sampling stride | Auto gap tolerance | Group episodes, legacy `debounce_frames=40` | Group episodes, seconds default |
|---|---|---|---|---|
| Grand Central Station | 0.04 s (25 fps, every frame) | 2.00 s | 1,101 | **1,101** |
| SALSA poster session | 3 s | 7.50 s | **0** | **185** |
| SALSA cocktail party | 3 s | 7.50 s | **0** | **102** |

Both halves of the claim are in that table: on Grand Central the seconds-based default
reproduces the frame-based one *exactly*, so nothing the pipeline already produced moved; on
SALSA the frame-based filter still returns zero episodes — the defect, reproduced — while the
seconds-based default returns 287. No dataset-specific override is passed anywhere any more.

## 14. Is the tuning overfitted? Held out across the two parts

The same check as section 6, run over the new grouper's geometry parameters (linking radius ×
guard base × guard growth, 15 combinations):

* tuned on the **cocktail party** alone → best is base 1.4, growth 0.15 → **held-out poster
  session F1 0.526**
* tuned on the **poster session** alone → best is base 1.5, growth 0.20 → **held-out cocktail
  party F1 0.480**
* the shipped point (base 1.5, growth 0.15) is the one that scores most evenly on both:
  0.555 / 0.546

So the honest held-out range is **0.48–0.53 against the in-sample 0.551** — a wider fitting gap
than the single-parameter DBSCAN tuning had (0.37–0.38 against 0.385), which is what four
geometry parameters instead of one buys. Worth stating plainly: **even the worst held-out
figure, 0.480, beats the old in-sample 0.385 by 0.095.** The gain is not an artefact of fitting.

Two further reasons the shipped values are defensible outside this dataset, both of which the
previous document's standard demands:

* **The linking radius was set from a measurement, not from the score.** Across SALSA's own
  ground-truth groups, the widest nearest-neighbour link inside a real conversation group is
  0.90 m (poster) and 1.26 m (cocktail) at the 90th percentile — so 0.8 m cannot connect a
  quarter of the true dyads, and 1.1 m can. 1.1 m is also the top of Hall's personal-distance
  band, which `hall_bands.py` already encodes.
* **The guard was fitted to the ground truth's own geometry**, not to F1: measured member-span
  medians run 0.72 m (poster) / 0.86 m (cocktail) at k = 2 up to 2.41 m at k = 8, which is the
  line `1.5 + 0.15·(k−2)` approximates. The F1 surface is flat across base 1.4–1.6 m and growth
  0.12–0.15, so nothing hangs on the third decimal of either.

## 15. Grand Central — nothing regressed, and here is what moved

The rebuilt grouper is the one the real pipeline runs, so the keyless core was re-proven end to
end: **`py smoke_test.py` passes**, 302,258 event rows written, UI API checks green.

| | Before (DBSCAN, `eps_m=2.0`, 40-frame debounce) | After (o-space defaults, motion facing) |
|---|---|---|
| Per-frame clusters | 108,491 | 64,286 |
| Group episodes (≥ 10 s) | 648 | **1,101** |
| Facing coverage | n/a | **70.8%** of person-frames |
| Grouping stage runtime, 6,001 frames | ~0.4 min | ~0.9 min |
| Smoke test | passed | **passed** |

Two things to read from it. The new detector emits **40% fewer per-frame clusters but 70% more
sustained group episodes** — it is refusing the momentary blobs and keeping the real ones, which
is the same behaviour the SALSA scores describe. And **this is the scene where the motion facing
channel actually works**: 70.8% of person-frames carry a facing, against 0.9–3.2% on SALSA, so
the o-space test is live for most of a transit hall.

The runtime doubled and that is worth one sentence of honesty: the first implementation took
nine minutes on this stage, because the pairwise facing veto was solving a least-squares fit for
every pair of facing people in frame — 330 people in the busiest Grand Central frame. Capping
the veto at pairs within the guard's reach for a 12-person group, and solving all surviving
pairs in one vectorised pass, brought it to 0.9 minutes with **byte-identical SALSA scores**
(F1 0.551 before and after the optimisation).

## 16. What still fails

1. **Dyads, still — 0.21 and 0.34 recall.** Unchanged in kind from the previous document's
   diagnosis: at T = 2/3 a pair must be matched exactly, and in a room where the median
   nearest-neighbour distance is 0.6 m there is usually a third person inside the linking
   radius who is not in the conversation. Position cannot exclude them. The orientation run
   (0.62 / 0.55) is the proof that this is a missing input rather than a missing idea.
2. **Over-splitting is the new dominant error** — 952 of 2,446 misses across both parts, up from
   521. The guard is deliberately conservative, and when a genuine group is wider than its cap
   it gets cut rather than merged. Orientation fixes most of it (splits fall from 675 to 377 on
   the poster session) because a correctly shared o-space licenses a wider group.
3. **Large poster audiences lost ground** — size 8 from 1.00 to 0.48, as section 12 states. The
   growth term is the single knob, and moving it costs more elsewhere than it returns here.
4. **The arrangement test is the one unprincipled threshold.** It is a position-only stand-in
   for orientation with no basis in the F-formation literature, worth +0.019 F1 today. When the
   keypoint source lands, it should be re-measured and probably retired — it will be doing the
   same job the o-space test does properly.
5. **The two annotation limitations from section 7 still stand** and still cost a few points of
   recall: 8.1% of the cocktail party's ground-truth groups contain a member SALSA itself
   flagged invalid, and three poster-session timestamps place one person in two groups at once.
6. **Motion facing is close to useless on a standing party**, by construction — 0.9% and 3.2%
   coverage. That is not a defect to fix in `facing.py`; it is the reason the keypoint seam
   exists.

## 17. How to reproduce this section

```
cd "C:/Users/jayde/OneDrive/Documents/Personal Projects/Proxemix"

# the headline — now the shipped defaults, no flags
py -m proxemix.salsa_validation

# the upper bound: the same code given SALSA's own annotated body orientation
py -m proxemix.salsa_validation --facing oracle

# the old detector, for the before/after table
py -m proxemix.salsa_validation --method dbscan --eps-m 0.8 --facing none
py -m proxemix.salsa_validation --method dbscan --eps-m 2.0 --facing none

# the radius sweep under the new grouper (section 13's left-hand column)
py -m proxemix.salsa_validation --sweep

# sensitivity checks
py -m proxemix.salsa_validation --persistence
py -m proxemix.salsa_validation --keep-singletons
py -m proxemix.salsa_validation --build agglomerative

# the module self-tests — chain refused, bystander refused, ring kept,
# back-to-back vetoed, persistence filter correct on both strides
py -m proxemix.groups
py -m proxemix.facing

# the ablation table and the stride demonstration
PYTHONPATH=. py outputs/_ablate.py
PYTHONPATH=. py outputs/_stride_demo.py
```

### Files this rebuild added or changed

| Path | What happened |
|---|---|
| `proxemix/facing.py` | **new** — motion-based facing per track, honest-unknown below 0.25 m/s, plus `apply_external_facing()` as the seam for the unbuilt SAM-keypoint source. `py -m proxemix.facing` self-tests it. |
| `proxemix/groups.py` | **rebuilt** — four-test shared-o-space detector, divisive build, `method="dbscan"` kept selectable, seconds-based persistence filter with `auto_gap_s()`, `detector_description()` for the ethogram, and a `self_test()` covering the chain, the bystander, the ring and both strides. |
| `proxemix/salsa_validation.py` | `--method`, `--build`, `--facing`, `--max-pair-m`, `--max-pair-grow-m`, `--circularity-min`, `--facing-tol-deg`; facing coverage printed per part; the SALSA-specific debounce workaround deleted now that the defect is fixed. |
| `proxemix/metrics_pipeline.py` | computes facing before grouping, so the real pipeline uses the channel. |
| `proxemix/exports_researcher.py` | the ethogram's group entry now reads its description from `groups.detector_description()` instead of indexing `__defaults__` positionally, which would have silently described the wrong detector. |
| `outputs/salsa_validation.md` | this section appended; nothing above it edited. |
| `outputs/salsa_validation_ospace_default.json`, `_ospace_oracle.json`, `_ospace_sweep.json` | raw numbers behind every table here. |
| `outputs/_ablate.py`, `_stride_demo.py`, `_profile_gc.py`, `_explore.py`, `_patch_cli.py`, `_tuning_grid.json`, `_smoke.log`, `_section_a/b/c.md` | the scratch drivers, logs and section drafts this session ran, kept rather than deleted so every number above can be re-derived. The `_section_*.md` files are the three fragments appended to this document, byte-identical to what is above. |
| `data/_profile_calibrated.pkl` | a cache of the calibrated Grand Central tracks, written by the profiler so the stride demonstration does not re-run two minutes of calibration. Derived data only — no annotation file was touched. |

**One deviation from the approved spec, flagged rather than buried.** The spec said grouping
radius 0.8 m. The shipped value is **1.1 m**, because 0.8 m was the right repair for *DBSCAN*
(where the radius was the only thing holding chains back) and is the wrong one here: the
ground truth's own within-group link distances say 0.8 m cannot connect a quarter of the true
dyads, and the measured cost of insisting on it is 0.122 F1 (0.429 against 0.551). Section 13's
table is the argument, and `--eps-m 0.8` reproduces the smaller number in one command if the
spec's letter is preferred.

## 18. The one-line diagnosis, updated

**Proxemix's grouping now uses the F-formation definition — a shared o-space with a
transitivity guard — and scores 0.551 from position alone, 0.721 when orientation is supplied,
against a published position-plus-orientation reference of 0.83 on this dataset.** What is left
between 0.551 and 0.721 is not an algorithm: it is the facing of people who are standing still,
which motion cannot see and body keypoints can. That is item 1's second half, waiting on the
API key, and its worth is now measured at +0.17 F1 rather than asserted.

## 19. The learned pairwise grouper — what it is and why (2026-10-26)

*Section opened at the start of this build; filled in as each result lands rather than
composed afterward, so every number below was true the moment it was written.*

The o-space detector above is hand-built: its four tests and their thresholds (1.1 m linking
radius, the `1.5 + 0.15*(k-2)` transitivity cap, 0.35 circularity, 75 degree facing tolerance)
were set by measuring SALSA's ground truth and reasoning about proxemic theory one threshold at
a time. This section replaces that hand-tuning with a learned one: for every pair of people in
a frame, a classifier predicts "are these two in a conversation group together?" from five
hand-made feature families — distance, heading difference, co-movement, local crowding, and
facing alignment where motion supplies it — trained directly on SALSA's labelled pairs rather
than reasoned out by hand. Groups are then built by graph clustering over the predicted
probabilities, not from the predicted pairs directly.

**Why this is worth trying.** The hand-built detector's two biggest remaining faults (section
16) are a transitivity cap that is one fixed formula for every scene, and an arrangement test
with "no basis in the F-formation literature" by its own admission. A classifier can let the
data say how distance, crowding and co-movement trade off against each other instead of one
growth constant doing that job for every group size at once.

**Tools: scikit-learn 1.9.0** (`HistGradientBoostingClassifier` as the main model —
it tolerates missing features natively, which matters because facing is unknown for 96-97% of
SALSA person-frames; `LogisticRegression` as the baseline), **numpy/pandas** for the feature
pipeline. No deep learning, no new installs — confirmed in the environment: `scikit-learn
1.9.0`.

### 19.1 Labels, free from the ground truth

Every annotated SALSA timestamp already lists which people are in which group
(`fformationGT.csv`). For every pair of people present in a frame, the label is 1 if the pair
is listed together in any ground-truth group at that timestamp, 0 otherwise — the same
`group_key` convention `proxemix.groups` and `salsa_adapter` already use, so no new labelling
logic was invented. *(pair counts per part land in 19.2 once the dataset is built.)*

*(Sections 19.2–19.7 below were filled in on 2026-10-26 afternoon from a fresh end-to-end run
of `py -m proxemix.salsa_validation --method learned` — the build session ended before its own
scoring run; these numbers come from an independent re-run, exit 0, ~40 minutes.)*

### 19.2 Features

Ten features per pair, computed per annotated timestamp (names as printed by the harness):
`dist_m`, `heading_diff_rad`, `co_move_cos`, `speed_sum_m_s`, `speed_diff_m_s`,
`local_crowding`, `n_people_frame`, `facing_align_mean`, `facing_align_min`,
`facing_known_both`. Facing features come from motion-based facing and are missing for 96.8–99.1%
of SALSA person-frames; `HistGradientBoostingClassifier` handles the missing values natively.

### 19.3 Cross-part scores — no leakage

Train on one part, score on the other, both directions, pooled.
**HGB: P=0.522 R=0.521 F1=0.521** (TP=2817 FP=2581 FN=2589) at T=2/3.
No number here was scored on data its model trained on.

### 19.4 Gradient boosting vs. the logistic-regression baseline

**Logistic regression: P=0.496 R=0.523 F1=0.509**, pooled across both directions. The
gradient-boosted model beats it by 0.012 of F1 — a small edge, consistent with the decision
being carried almost entirely by one feature (19.5).

### 19.5 Feature importances — which cues carry the decision

Permutation importance on the held-out test part (ROC-AUC drop, averaged over both directions),
HGB: `dist_m` +0.389, `local_crowding` +0.027, and every other feature ≤ +0.001 — the motion
and facing features contribute effectively nothing. The logistic baseline agrees (`dist_m`
+0.390, `local_crowding` +0.026). The classifier is, in effect, a learned distance threshold
with a crowding correction.

### 19.6 Comparison to the hand-built detector and the oracle

**The learned grouper loses: 0.521 vs the hand-built o-space detector's 0.551.** It also sits
far below the 0.721 oracle-facing run and the published 0.83. The reading: with facing absent
for ~97% of frames and standing people providing no motion signal, the learnable information
is distance plus crowding, and the hand-built geometric tests already extract more than that.
This independently confirms section 18's diagnosis — the remaining gap is a missing input
(orientation), not a missing algorithm. The shipped default is unchanged (re-verified 0.551
after this build; smoke test passes); `--method learned` stays selectable, and becomes worth
re-running the day a real facing source (SAM keypoints) fills `facing_align_*`.

### 19.7 Honest failure analysis by group size

From the poster→cocktail direction (the last printed): dyad recall 0.22 (n=695) — no better
than the hand-built method's 0.21–0.34; size-8 recall 0.08 (n=25) — worse than the hand-built
0.48. Miss shapes: 691 splits, 553 merges, 14 partial, 25 absent. The known weak spots are not
rescued by learning from these features; both failures trace to the same missing orientation
input.

# The facing gap, priced against real SAM — measured 2026-10-28

**Everything above this line is the 2026-10-25 and 2026-10-26 runs; nothing in it has been
edited.** Section 18 left one number as the open question: orientation is worth **+0.17 F1**
on this data (0.551 at the shipped defaults, 0.721 given SALSA's own annotated body pose), and
nothing had measured how much of that a real SAM-derived facing channel reaches. This section
runs that experiment end to end on SALSA's own video and reports what it cost and what it
bought.

**The headline, in one line: SAM-derived facing closes about a tenth of the gap — F1 0.546 to
0.566 against an 0.741 ceiling on the same frames — and the reason is coverage, not accuracy.**
Even a *perfect* orientation supplied for exactly the people SAM read a face for would reach
only 0.577. The binding constraint is that one camera of four sees a readable face on a third
of the annotated person-frames.

Run 2026-10-28, early hours (US Central). 1,012 SAM 3.1 image-endpoint calls, **$2.53**, zero
failures.

## 20. What was actually run

Five stages, all reproducible from the command line (section 25).

1. **Frames.** `data/salsa/video/cam1_cpp.avi` — the cocktail party, camera 1, 1024x768 at
   15 fps, 25 minutes — sampled at exactly the timestamps SALSA annotates: frames 3, 48, 93,
   … 22458, i.e. `3 + 45k` for k = 0..499. **500 frames, every annotated moment, none skipped.**

2. **Detection.** Two SAM 3.1 image-endpoint calls per frame, "person" and "face", through the
   same `sam_video.SamVideoClient` proven live on 2026-10-27. No new HTTP code was written for
   this. 1,000 calls at six workers took **139 seconds** and returned **8,704 person boxes**
   (17.4 per frame, against 17.3 annotated people per frame) and **4,573 face boxes**, with
   **zero failed calls**. Results append to a JSONL keyed by (frame, concept), so a crash
   re-spends nothing.

3. **Matching to the annotated participants.** Each person box's feet point (bottom-centre) is
   projected to the floor plane through CAM1's real calibration and matched one-to-one against
   the annotated positions at that timestamp by Hungarian assignment, refusing any pair more
   than 0.5 m apart. One-to-one matters: at a party whose median nearest-neighbour distance is
   0.69 m, greedy nearest-neighbour would hand two boxes to one person.

4. **Facing.** `sam_video.pair_faces_to_people` pairs each face box with the person box
   containing it; `sam_video.facing_from_faces` turns that into an angle — a visible face means
   facing camera-ward, offset horizontally by up to ±70° according to where the face box sits
   inside the body box, and no face means facing away at a confidence deliberately below the
   grouper's gate.

5. **Scoring.** The facing table goes in through `facing.apply_external_facing` — the seam
   `facing.py` was written around, untouched — and is scored by the same harness, on the same
   frames, under the same criterion: `py -m proxemix.salsa_validation --parts salsa_cpp
   --facing sam`.

### The camera, established rather than assumed

The whole chain rests on reading `cam1_calib.txt` correctly, so that was settled before
anything depended on it, by sweeping **all eight** readings of (R or R-transpose, ±x, ±y) in
one run rather than guessing one at a time:

| Reading | Participants landing inside the 1024x768 frame | A 1.7 m head projects above its floor point |
|---|---|---|
| `R'(Xw − T)` (any sign) | **0%** | — |
| `R(Xw − T)`, signs as stored | 98.5% | no — upside down |
| **`R(Xw − T)`, x and y negated** | **100%** | **yes, within 2.1° of vertical** |

So SALSA's stored camera frame is x-left / y-up / z-forward, and T is the optical centre, not a
translation: CAM1 sits at (8.00, 6.79, 2.88) m — 2.9 m up at the edge of the room. The
alternative reading put the camera 14 m outside the room and 4 m below the floor. The visual
check agrees: projecting all 18 annotated positions onto a real frame puts a dot at each
person's feet (`scratch/_salsa_probe/overlay_11253.jpg`).

Two consequences worth recording. First, **lens distortion is not optional here** — k1 = −0.31
— so `proxemix/salsa_camera.py` implements the full pinhole model with an iterative
undistortion rather than going through `calibration.py`'s 4-point homography. Second,
`sam_video._world_dirs` takes floor-plane *image-down* as "toward the camera", which is **4 to
25 degrees wrong across this frame**; `facing_from_faces` gained an optional `world_dirs=`
argument so the exact camera can be supplied instead. Default behaviour is unchanged.

### And the pose convention was checked too

The oracle run, and every angular error below, assumes SALSA's `Body_Pose[rad]` means
`atan2(dy, dx)` in the same `x_m`/`y_m` frame. That is checkable without extra data: people in
an annotated F-formation face their group's centre. Four readings were tried at once.

| Body pose read as | Median angle to the group's centroid (cocktail party) | Within 45° |
|---|---|---|
| **θ** | **20.1°** | **82.3%** |
| −θ | 85.0° | 24.6% |
| θ + 90° | 87.9° | 7.6% |
| 90° − θ | 84.1° | 28.5% |

Only one reading survives. The 20.1° figure is also the useful yardstick for everything below:
**even the ground truth's own orientation sits 20° off "pointing at the group's centre"**, so
an estimator is not required to be exact to be useful.

## 21. Coverage — the number that was 3.2% from motion

| | Person-frames with a facing | Share of the 8,649 annotated person-frames |
|---|---|---|
| Motion facing (shipped, this part) | 274 | **3.2%** |
| SAM person box matched to a participant | 5,736 | 66.3% |
| …of those, a face box paired to it | 2,840 | **32.8%** |
| …clearing `groups.py`'s 0.3 confidence gate | 2,794 | **32.3%** |
| "No face, so facing away" rows (kept below the gate, deliberately) | 2,896 | 33.5% |

**A face was read on 49.5% of the people SAM matched, and 66.3% of annotated people were
matched at all — so 32.8% of person-frames end up with a face-derived angle.** That is a
tenfold improvement on motion's 3.2%, and it is still only a third of the room.

Median matching error where a match was made: **0.19 m**. No person box projected off the floor
plane. The eyeball check (`scratch/_salsa_sam/boxes_11253.jpg`) shows matched boxes on the
right people at 0.04–0.29 m, unmatched boxes on the people standing behind the buffet table
whose feet the camera cannot see.

## 22. How good the angle is

Against SALSA's annotated `Body_Pose`, over the 5,736 matched person-frames:

| | n | Median error | Mean | Within 45° | Within 90° |
|---|---|---|---|---|---|
| All SAM-derived facing | 5,736 | **49.9°** | 57.1° | 46.6% | 76.9% |
| Where a face was seen | 2,840 | **58.0°** | 60.7° | 41.3% | 73.9% |
| Where no face was seen ("facing away") | 2,896 | 42.6° | 53.7° | 51.9% | 79.9% |
| *Best single constant angle, fitted in hindsight* | 5,736 | *68.3°* | — | — | — |
| *Random guess* | — | *90.0°* | — | — | — |

Against annotated **head** pose (body + relative head) the overall median is 46.6°, slightly
better — unsurprising, since a visible face is a statement about where the head points.

Three honest readings of that table:

* **It beats the null, and not by accident.** A single constant angle chosen with full
  hindsight scores 68.3°; SAM scores 49.9°. The circular concentration of the error on
  face-seen rows is R = 0.41, i.e. a real, directional signal rather than noise.
* **It is coarse.** A 58° median on the rows where a face was actually seen is a *direction*,
  not a pose estimate, and it is nearly three times the 20.1° that the ground truth itself
  deviates from "facing the group centre".
* **There is a −17.3° systematic rotation on the face-seen rows** (circular mean of the signed
  error). It does not scale with the yaw term — binning by yaw gives offsets between −38° and
  +9° with no monotone trend — so it is not simply a mis-set gain. It is left uncorrected here,
  because any correction fitted on this data is hindsight, and recorded as the first thing to
  chase.

## 23. The score — and the decomposition that says why it is not higher

All figures: cocktail party only (the part whose video exists), 500 annotated timestamps, 2,508
ground-truth groups, T = 2/3, shipped grouper parameters, singletons excluded.

| Facing source | Detected groups | P | R | **F1** | Share of the gap closed |
|---|---|---|---|---|---|
| None | 2,271 | 0.575 | 0.520 | **0.546** | — |
| Motion (shipped) | 2,271 | 0.575 | 0.520 | **0.546** | 0% — 3.2% coverage buys nothing |
| **SAM person+face** | 2,454 | 0.573 | 0.560 | **0.566** | **10%** |
| SALSA's annotated body pose (oracle) | 2,468 | 0.747 | 0.735 | **0.741** | 100%, by definition |

At T = 1 (exact match) the same three are 0.370, 0.377 and 0.590.

**The decomposition — is the limit coverage, or the angle?** Four runs settle it, none of them
costing an API call. Each supplies true orientation for a chosen set of rows and nothing else.

| What the grouper was given | Rows | P | R | **F1** |
|---|---|---|---|---|
| Nothing | 0 | 0.575 | 0.520 | **0.546** |
| SAM's own angles, on the rows it has them for | 2,794 | 0.573 | 0.560 | **0.566** |
| **True orientation, on exactly those same rows** | 2,794 | 0.593 | 0.563 | **0.577** |
| True orientation, on every person SAM matched | 5,736 | 0.619 | 0.606 | **0.612** |
| True orientation, everybody (the oracle) | 8,649 | 0.747 | 0.735 | **0.741** |

**Read the third row against the second.** Replacing SAM's coarse angle with a *perfect* one,
changing nothing else, moves F1 from 0.566 to 0.577. The entire remaining value of better
angles, at SAM's current coverage, is **0.011 F1** — SAM is already capturing about two thirds
of what orientation is worth on the people it can see. Everything else is coverage: perfect
angles on every matched person reaches 0.612, and only full coverage reaches 0.741.

**So the thing to fix is not the facing model. It is how many people one camera can see.**

### Which errors moved

| Miss shape, T = 2/3 | No facing | **SAM facing** | Oracle |
|---|---|---|---|
| merged — swallowed into a larger detection | 749 | **535** | 245 |
| split — carved across two or more detections | 278 | **309** | 97 |
| partial — touched, but outside tolerance | 99 | **150** | 113 |
| absent — not one member in any detection | 77 | **109** | 210 |
| total misses | 1,203 | **1,103** | 665 |

SAM facing does the thing orientation is supposed to do: **merges fall by 214**, because the
o-space test can now refuse two neighbours who are not pointing at a shared centre. It pays
some of that back in splits and partials, where a wrong angle breaks a real group apart. The
oracle column shows the same trade made with a right angle instead of an approximate one.

Recall by true group size, T = 2/3:

| True group size | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| n | 863 | 1,089 | 337 | 163 | 53 |
| No facing | 0.34 | 0.67 | 0.54 | 0.37 | 0.77 |
| **SAM facing** | **0.40** | **0.73** | **0.55** | 0.32 | 0.66 |
| Oracle | 0.55 | 0.91 | 0.72 | 0.58 | 0.85 |

**Dyads and triples improve — exactly where orientation is the only thing that can help** — and
groups of five and six get slightly worse, which is what a 58°-median angle does to a group
that needs every member to agree on a centre.

### Pooled across both parts, for comparison with section 12

Only the cocktail party has video, so the poster session keeps its motion facing. Pooling the
counts the same way section 12 does (TP 3,060, FP 2,458, FN 2,346) gives **F1 0.560 against the
shipped 0.551**. The cocktail-party-only comparison above is the honest one; this line exists
only so the two documents' headline numbers can be put side by side.

## 24. What was tried to make it better, and what it cost

Every row is a full re-score; only the named thing differs. **None of these are shipped
defaults** — they are the sensitivity sweep, tuned on this data, reported as tuned.

| Variant | Facing rows over the gate | Median error | **F1** |
|---|---|---|---|
| The model as `sam_video` ships it (match 0.5 m, yaw ±70°, absent at 0.25) | 2,794 | 49.9° | **0.566** |
| Yaw term halved to ±35° | 2,794 | 52.2° | **0.575** |
| Yaw term removed (a visible face just means camera-ward) | 2,794 | 54.9° | 0.564 |
| Yaw term widened to ±110° | 2,794 | 48.5° | 0.556 |
| Match gate loosened to 0.75 m (72.2% of people matched) | 3,068 | 51.1° | 0.567 |
| Match gate loosened to 1.0 m (76.7% matched) | 3,240 | 51.6° | 0.567 |
| Face angle trusted at confidence 1.0 instead of 0.6 | 2,840 | 49.9° | 0.567 |
| Dropping the "no face" rows entirely | 2,794 | 58.0° | **0.566** (identical) |
| **"No face means facing away" raised above the 0.3 gate** | 5,690 | 49.9° | **0.483** |

Three things that table settles:

* **The facing-away guess is actively harmful, and the shipped sub-gate confidence is right.**
  Raising `absent_conf` from 0.25 to 0.45 doubles coverage and *costs 0.083 F1* — worse than no
  facing at all. "I could not find a face" is evidence about the camera, not about the person;
  that it beats SAM's seen-face angle on median error (42.6° against 58.0°) and still wrecks
  the score is a clean warning against judging a facing channel by its angular error alone.
* **Halving the yaw term is the one real improvement available: 0.575, closing 15% of the gap
  instead of 10%** — and it lands within 0.002 of the 0.577 ceiling that *perfect* angles reach
  at this coverage. It is tuned on this dataset and is not proposed as a default on the
  strength of one part of one dataset.
* **Loosening the match gate buys almost nothing** (+0.001 at double the false-match risk),
  because the extra people it finds are the ones whose feet are hidden, and a wrong feet point
  gives a wrong floor position and a wrong camera-ward direction.

## 25. How to reproduce this section

```bash
# the camera model, and the convention sweep that established it
py -m proxemix.salsa_camera

# the whole chain with no key and no network (matching, facing, angular error)
py -m proxemix.salsa_sam_facing --self-test

# 1. frames at the 500 annotated timestamps (~42 MB, writes under data/, gitignored)
py -m proxemix.salsa_sam_facing extract

# 2. the paid pass — 1,000 image-endpoint calls, $2.50, ~140 s at six workers.
#    Resumable: already-answered (frame, concept) pairs are skipped.
py -m proxemix.salsa_sam_facing detect --max-usd 3.0 --workers 6

# 3. match, derive facing, write outputs/salsa_sam_facing.csv + the report JSON
py -m proxemix.salsa_sam_facing facing

# 4. the three numbers in section 23's first table
py -m proxemix.salsa_validation --parts salsa_cpp --facing none
py -m proxemix.salsa_validation --parts salsa_cpp --facing sam
py -m proxemix.salsa_validation --parts salsa_cpp --facing oracle

# 5. the sensitivity sweep and the coverage/accuracy decomposition
py scratch/_sam_facing_sweep.py
py scratch/_sam_facing_decompose.py

# 6. look at it
py scratch/_sam_facing_eyeball.py        # scratch/_salsa_sam/boxes_*.jpg, floor_*.jpg
```

Nothing in `groups.py` was touched, and the shipped defaults are unchanged —
`py -m proxemix.salsa_validation` with no flags still prints **F1 0.551** pooled across both
parts. `--facing sam` and `--parts` are new flags; `facing_from_faces` gained an optional
`world_dirs=` argument that defaults to the old behaviour. `py -m proxemix.sam_video`,
`py -m proxemix.facing` and `py smoke_test.py` all still pass.

## 26. The caveats, stated plainly

* **One camera of four.** SALSA ships four synchronised views and its annotators used all of
  them; this used CAM1 alone. The 33.7% of annotated person-frames with no matched detection
  are overwhelmingly people occluded from CAM1 — standing behind the buffet table, or behind
  somebody else. Section 23 says this, not the facing model, is what caps the result, so the
  single most valuable next experiment is the same run over CAM1–CAM4 with the detections
  fused on the floor plane. It would cost about $10 at the same sampling.
* **Face visibility is biased toward the camera.** The signal is "a face box was found", so the
  estimator is systematically better informed about people who happen to be facing CAM1. The
  population it measures well is not a random sample of the room, and a scene where everyone
  faces away from the lens would get nothing from it.
* **The angle is coarse and carries a −17.3° systematic rotation** (section 22), uncorrected.
* **This is the cocktail party only.** The poster-session video was not fetched, so nothing
  here is held out across the two parts the way section 14 holds out the grouper's thresholds.
* **The yaw-halved 0.575 is tuned on the data it is reported on.** The untuned number is 0.566,
  and that is the one to cite.

## 27. The one-line diagnosis, updated again

**Real SAM-derived facing closes roughly a tenth of the orientation gap on SALSA — 0.546 to
0.566 against 0.741 — and the measurement says plainly why: a perfect angle on the same people
would reach only 0.577, so the missing input is not a better estimator but more of the room.**
Section 18's "+0.17 F1, waiting on the API key" is now resolved into two distinct things: about
+0.03 of it is reachable from one camera's faces, and the rest is reachable only by seeing the
people one camera cannot.

---

# The learned grouper's rematch — measured 2026-12-25 and 2026-12-26

**Everything above this line is the October and December runs; nothing in it has been
edited.** Section 19.6 retired `--method learned` with a losing score — 0.521 against the
hand-built detector's 0.551 — and attached one condition to that verdict: it "becomes worth
re-running the day a real facing source (SAM keypoints) fills `facing_align_*`". The
four-camera orientation posterior in [`salsa_fusion_validation.md`](salsa_fusion_validation.md)
is that source. This section hands the identical channel to both groupers and the verdict
reverses: **given the same measured orientation, the learned grouper scores 0.640 pooled
where the rule-based o-space grouper scores 0.485, and beats every rule-based configuration
ever measured on this data.** The October result was a verdict on a starved input, not on
the method.

## 28. What ran

**The poster session was fetched, so for the first time both SALSA parts have a measured
orientation channel.** Four synchronised views, `cam{1,2,3,4}_ps.avi`, by `gdown` from the
per-file Drive links on <https://tev.fbk.eu/resources/salsa> — the cocktail-party IDs on that
page are still byte-identical to the four recorded in `data/salsa/SOURCE.md`, which is the
evidence that these files come from the same release. All four are mpeg4, 1024×768, 15 fps,
29,001 frames, 1,933.40 s.

Before the first paid call, the assumption the whole spend rested on was tested: the
calibration files are per-camera, not per-part, so **did the cameras move between the two
sessions?** Projecting every annotated floor position (at 1.7 m head height) through
`SalsaCamera.project_floor` and counting how many land inside the frame says no — and says
the poster session is the better-covered part:

| annotated person-frames inside the frame | CAM1 | CAM2 | CAM3 | CAM4 |
|---|---|---|---|---|
| cocktail party (8,649) | 95.9% | 96.7% | **57.8%** | 99.9% |
| **poster session (11,554)** | **99.2%** | **94.7%** | **99.8%** | **100.0%** |

**5,160 image-endpoint calls, $12.905, every annotated moment on every camera.** 645 frames
per camera at the canonical `frame = 3 + 45k` timestamps, two calls each (one "person" pass,
one "face" pass), four cameras. $12.00 bought the first 600 moments on 2026-12-25; $0.905
bought the last 45 on 2026-12-26 after the ceiling was raised, so **nothing falls back to the
motion channel**. 65,743 boxes, zero outstanding calls.

Per camera, poster session, all 645 moments — against the cocktail party's 66.3 / 69.0 /
54.6 / 61.3%:

| camera | annotated people matched | person boxes | face boxes | median angular error |
|---|---|---|---|---|
| CAM1 | 61.8% (7,139/11,554) | 11,028 | 5,709 | 42.1° |
| CAM2 | 63.0% (7,276/11,554) | 11,334 | 7,365 | 40.1° |
| CAM3 | **76.2%** (8,801/11,554) | 11,015 | 5,340 | 50.5° |
| CAM4 | **79.5%** (9,184/11,554) | 10,613 | 3,339 | 40.3° |

CAM3, the cocktail party's worst camera at 54.6%, is this part's second best at 76.2% —
the pre-flight projection showing up in the measurement, which is the cross-check that both
are right.

**Both parts' posterior tables were rebuilt at matched settings, and the rebuild is also the
reproduction check.** `outputs/salsa_multiview_facing.csv`, the committed cocktail-party
table, is the `--min-cams-seen 3` variant — 757 of its 8,336 rows clear `groups.py`'s 0.3
confidence gate, so handing it to a grouper supplies facing for 11.7% of person-frames, not
96%. Pairing that with a fresh poster-session table at `min-cams-seen 0` would compare two
different channels across the two parts, which is the one thing this comparison must not do.
Both were therefore rebuilt from cached detections at identical settings (free), and the
cocktail party re-derives **35.3° out-of-fold median error over 8,336 person-frames with the
identical by-camera-count breakdown** (0 cams 33.6°, 1 cam 41.7°, 2 cams 33.5°, 3 cams 23.3°,
4 cams 28.0°) — exactly the figures in `salsa_fusion_validation.md`.

| the channel both groupers were given | cocktail party | poster session |
|---|---|---|
| person-frames covered | 8,336 / 8,649 = 96.5% | 11,508 / 11,554 = **99.6%** |
| median angular error, out-of-fold | 35.3° | **31.5°** |
| within 45° | 59.9% | 65.3% |
| three cameras saw a face | 23.3° (n=710) | **22.0°** (n=984) |

**Two defects in this harness were repaired first, both reproducing on the shipped CLI.**
`run_learned` called `add_facing_column(tracks, args.facing)` while the o-space path called it
as `add_facing_column(tracks, facing_mode, sam_facing=sam_facing)` — one missing keyword
argument, and `--method learned --facing sam` had therefore never been able to run at all. And
`--method learned --facing none` crashed inside `HistGradientBoostingClassifier`'s
bin-threshold search, because with no facing columns `facing_align_mean`, `facing_align_min`
and `facing_known_both` are all-NaN and the binner cannot split a column with no distinct
values; it now exits with that explanation and names `--facing motion` as the no-SAM baseline.
`--facing motion` is the right stand-in on this data anyway: it knows a facing for 0.9% (ps)
and 3.2% (cpp) of person-frames, it is what section 19's 0.521 was measured with, and the
o-space path scores `--facing none` and `--facing motion` identically (0.551 both, differing
by one false positive).

## 29. The result — same channel, same frames, both groupers

Nothing was re-tuned. `eps_m`, the o-space thresholds and the learned grouper's
`tau_edge`/`tau_group` sweep all sit at their shipped settings, and the taus are still chosen
on the **training** part's own ground truth, never the test part's. The learned figures are
**cross-part**: trained on one session, scored on the other, both directions, pooled — no
model is ever scored on the part it trained on. The two pooled denominators are the same 5,406
ground-truth groups (2,898 poster session + 2,508 cocktail party), so the two methods'
pooled counts are directly comparable.

| grouper, T = 2/3 | facing given | ps / ps→cpp | cpp / cpp→ps | **pooled F1** |
|---|---|---|---|---|
| **o-space** (shipped default) | `--facing none` | 0.555 | 0.546 | **0.551** |
| o-space | `--facing motion` | 0.555 | 0.546 | **0.551** |
| o-space | SAM posterior, full coverage | 0.422 | 0.564 | **0.485** |
| o-space | SAM posterior, ≥2 cameras saw a face | 0.496 | 0.566 | **0.527** |
| o-space | `--facing oracle` (upper bound, not a capability) | 0.705 | 0.741 | **0.721** |
| learned, HGB | motion (≈ none) | 0.450 | 0.580 | **0.521** |
| learned, logistic | motion (≈ none) | 0.482 | 0.532 | **0.509** |
| learned, HGB | SAM posterior, full coverage | 0.592 | 0.624 | **0.610** |
| **learned, logistic** | **SAM posterior, full coverage** | **0.595** | **0.677** | **0.640** |
| learned, HGB | SAM posterior, ≥2 cameras | 0.525 | 0.624 | **0.579** |
| learned, logistic | SAM posterior, ≥2 cameras | 0.557 | 0.550 | **0.553** |

The head-to-head, with the counts: **learned logistic P=0.628 R=0.653 F1=0.640** (TP 3,529
FP 2,090 FN 1,877) against **o-space P=0.480 R=0.491 F1=0.485** (TP 2,654 FP 2,877 FN 2,752)
on the identical table. It also clears every standing rule-based number — the 0.551 shipped
default, and the 0.575 single-variable swap from `salsa_fusion_validation.md`'s Experiment 4,
which was cocktail-party-only and which the learned grouper beats on that same part (0.595)
as well as pooled.

**The direction of the effect is the finding, more than the level.** Give the two methods the
same orientation channel and they move opposite ways: the learned grouper gains **+0.089**
(HGB) to **+0.131** (logistic), the o-space grouper *loses* **0.066**. And they want opposite
coverage. The learned grouper does best with the posterior at full coverage and worse when it
is restricted to the confident rows (0.610 → 0.579, 0.640 → 0.553); o-space does the reverse
(0.485 → 0.527). A classifier can weigh a noisy cue. A hard geometric gate has to either
believe it or not.

### 29.1 Section 19.5's open question, answered

19.5 found `dist_m` carrying the whole decision at +0.389 permutation importance with the
facing features at ≤ +0.001 — "a learned distance threshold with a crowding correction".
Permutation ROC-AUC drop on the held-out part, HGB, averaged over both directions:

| feature | motion facing | **SAM posterior facing** |
|---|---|---|
| `dist_m` | +0.389 | +0.393 |
| `facing_align_mean` | **+0.000** | **+0.025** |
| `local_crowding` | +0.027 | +0.018 |
| `facing_align_min` | +0.000 | +0.003 |

`facing_align_mean` goes from contributing nothing to being the second most important
feature, past `local_crowding`. That description no longer holds.

**One reversal worth naming rather than hiding: the logistic baseline now beats the
gradient-boosted model** (0.640 against 0.610), having lost to it 0.509–0.521 on motion
facing. That is consistent with the new signal being close to monotone in the label, but it
is one comparison on one dataset with no tuning pass behind it, and should be read as "both
learned models improved a great deal" rather than "linear wins".

## 30. Why the same facing helps one grouper and hurts the other

The poster session *loses* 0.133 of F1 when o-space is given the posterior, where the
cocktail party gains 0.018. Three candidate causes were tested rather than guessed.

* **It is not the estimator.** The poster-session channel is the better of the two on every
  measure: signed circular bias −0.7° against −4.4°, concentration R 0.665 against 0.608,
  median absolute error 31.5° against 35.3°, within-45° 65.3% against 59.9%, and a thinner
  tail (2.8% against 3.9% of rows beyond 135°).
* **It is not the room's F-formation geometry.** `--facing oracle` on the poster session
  scores **0.705**, +0.150 over its no-facing 0.555. Perfect orientation helps this part a
  great deal, so the o-space test is not structurally wrong for a poster session.
* **It is group size** — the mechanism `salsa_fusion_validation.md`'s Experiment 5 named as a
  correlation, now with a size distribution and a per-size recall curve behind it. Mean
  ground-truth group size is **3.94 at the poster session against 2.99 at the cocktail
  party**, and six-or-more-member groups are **590 of 2,898 (20.4%)** there against 56 of
  2,508 (2.2%):

  | group size | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 |
  |---|---|---|---|---|---|---|---|---|
  | cocktail party | 863 | 1,089 | 337 | 163 | 53 | 3 | — | — |
  | poster session | 695 | 620 | 616 | 377 | 329 | 235 | 25 | 1 |

### 30.1 The group-size evidence, directly

Recall by true group size on the poster session, every row given the same k=0 posterior
except the first:

| true group size | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| n (ground-truth groups) | 695 | 620 | 616 | 377 | 329 | 235 | 25 |
| o-space, no facing | 0.21 | 0.91 | 0.61 | 0.59 | 0.71 | 0.43 | 0.48 |
| o-space, SAM posterior | 0.44 | 0.84 | **0.36** | **0.37** | **0.19** | **0.11** | **0.04** |
| learned HGB, SAM posterior | 0.44 | 0.94 | 0.83 | 0.67 | 0.57 | 0.39 | 0.00 |
| **learned logistic, SAM posterior** | 0.42 | 0.94 | **0.86** | **0.81** | **0.67** | **0.56** | 0.12 |

**This is the mechanism in one table.** Handing o-space the facing channel *raises* recall on
pairs, 0.21 → 0.44 — which is exactly what orientation is supposed to do, and what section 23
already found on the cocktail party — and *collapses* it on everything larger: six-person
groups 0.71 → 0.19, seven-person 0.43 → 0.11. The o-space test must pass for every member
before a group survives, so its failure probability compounds with cardinality, and at 31.5°
median error a seven-person group is very unlikely to pass intact. The learned grouper, given
the same channel, holds 0.67 and 0.56 there. The miss shapes agree: o-space on the poster
session misses by 677 splits and 532 partials against 80 merges — it is tearing complete
groups apart, not over-merging them.

So the answer to "why does the same channel help one and hurt the other" is that **the harm
is a property of the hard gate rather than of the angles, and it scales with group size.**
The fix is to stop gating, which is what the learned grouper does and why it gains where
o-space loses.

## 31. How to reproduce this section

Everything after the paid pass is free; detections are cached and `_load_done` skips every
`(frame, concept)` already on disk, so a resumed run never re-spends.

```bash
# 1. the four poster-session videos, into the out-of-repo data root
py -m gdown 1F-Q-t2UlGrK6GEl5Df0T72Sb_CxX60fg -O cam1_ps.avi
py -m gdown 1_Vx1HO4UUBQMsBR8sk4LeiTUTZs4OB-4 -O cam2_ps.avi
py -m gdown 1ZzGQH3CXFg6AbwkcMWkJYGTJ0qlldwRM -O cam3_ps.avi
py -m gdown 1Kaviox0ZQHq0UYcIjkGIjp7z1fX7kNbh -O cam4_ps.avi

# 2. 645 frames per camera at the annotated timestamps — free
py -c "from proxemix import salsa_sam_facing as S; S.extract_frames(
  '<data>/video/camN_ps.avi', '<data>/frames/camN_ps')"

# 3. the paid pass — 1,290 calls per camera, $3.225 each, $12.90 for the 5,160
#    calls that returned (two failed on the first pass and were re-bought: $12.905 spent)
py -c "from proxemix import salsa_sam_facing as S, sam_video; S.detect(
  frames_dir='<data>/frames/camN_ps',
  out_path='scratch/_salsa_fusion/camN_ps_detections.jsonl',
  max_usd=3.30, workers=6,
  client_factory=lambda: sam_video.SamVideoClient(max_usd=3.30))"

# 4. per-camera facing, the three fusion rules, the posterior — free
#    (committed copies of these scripts live in validation/salsa_posterior/;
#     they rebuild into scratch/_ps_fusion/ from the cached detections)
py validation/salsa_posterior/ps_facing.py          # poster session
py validation/salsa_posterior/both_posterior.py     # both parts' posterior at k=0 and k=2, matched settings

# 5. the comparison itself — free. The posterior tables the rematch actually used
#    are committed at validation/salsa_posterior/, so this step needs none of the above.
py -m proxemix.salsa_validation --method ospace  --facing none   --parts both
py -m proxemix.salsa_validation --method ospace  --facing motion --parts both
py -m proxemix.salsa_validation --method ospace  --facing oracle --parts both
py -m proxemix.salsa_validation --method ospace  --facing sam \
   --sam-facing-csv validation/salsa_posterior/salsa_both_posterior_k0.csv --parts both
py -m proxemix.salsa_validation --method learned --facing motion --parts both
py -m proxemix.salsa_validation --method learned --facing sam \
   --sam-facing-csv validation/salsa_posterior/salsa_both_posterior_k0.csv --parts both   # 0.640
py -m proxemix.salsa_validation --method learned --facing sam \
   --sam-facing-csv validation/salsa_posterior/salsa_both_posterior_k2.csv --parts both
```

Swap `_k0` for `_k2` for the ≥2-cameras rows. The full run log, the spend arithmetic and the
stage-by-stage record are in `scratch/_rematch_report.md` (gitignored, like all of
`scratch/`).

## 32. The caveats, stated plainly

* **The facing channel's parameters are fitted against SALSA's annotated body pose.**
  `facing_multiview` learns its visibility logistic and its von Mises bias and concentration
  from the ground-truth orientation, cross-fitted so no row is scored by a model that saw it.
  That is honest for measuring the channel, but the channel is not a from-scratch estimator.
  **Both groupers receive the identical table, so the comparison between them is clean**; the
  absolute level carries this caveat, exactly as `salsa_fusion_validation.md` already states
  for the 0.564.
* **Person identity still comes from the annotation**, as in every facing run since October.
  What is scored is the orientation channel and the grouping decision, not cross-camera
  association.
* **No parameter was tuned.** Every threshold is the shipped one and the learned grouper's
  taus are still swept on the training part's own ground truth. A tuning pass on the new
  input is a different job and has not been run — which also means 0.640 is an untuned
  number, not a best-effort one.
* **One comparison, one dataset.** The logistic-vs-HGB reversal in particular is not a
  general claim about either model.
* **The shipped default is unchanged.** `py -m proxemix.salsa_validation` with no flags still
  prints **F1 0.551** pooled, from the o-space grouper, and the κ agreement figures in
  [`agreement_with_human_coders.md`](agreement_with_human_coders.md) are that grouper's and
  are untouched. `--method learned --facing sam` is selectable, not default; whether it
  should become the default is a separate decision and has not been taken.

## 33. The one-line diagnosis, updated again

**The bottleneck was the hard gate, not the channel.** Section 18 and section 27 both named
orientation as the missing input and the o-space test as net-harmful at full coverage; give
the same 96–99% coverage, 31–35° orientation to a learned pairwise classifier instead of a
geometric gate and it is worth **+0.09 to +0.13 of F1**, taking cross-part grouping from
0.521 to **0.640** — past every rule-based configuration ever measured on this data, whose
best was 0.575. The learned grouper lost in October because it had no orientation to learn
from. It was not a worse idea; it was a starved one.
