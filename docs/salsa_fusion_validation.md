# Four cameras instead of one — what fusing SALSA's views actually bought

*Run 2026-12-21. Every number below was produced by `proxemix.salsa_fusion` and
`proxemix.salsa_validation` and can be re-derived from the cached detections at
no further cost. $7.50 spent, on cameras 2, 3 and 4; camera 1's 1,000 calls
from 2026-10-28 were reused.*

---

## The short version

**The fusion did what it was built to do at the sensing level and did not move
the grouping score, and the reason is now measured rather than guessed.**

| | one camera | four cameras fused |
|---|---|---|
| Annotated people the detector matched | 66.3% | **96.4%** |
| Median angular error, all rows | 49.9° | **34.3°** |
| Median angular error, rows the grouper trusts | 57.7° | **32.7°** |
| Conversation-grouping F1 | 0.566 | 0.546 |

The last row is the one that matters and it went the wrong way. Five
experiments were run to find out why, and the answer is not in the fusion.

## 1. Why this was worth doing

The 2026-10-28 facing run left a decomposition that pointed at one thing:

| what the grouper was given | F1 |
|---|---|
| no usable facing | 0.551 |
| SAM-derived facing from CAM1 | 0.566 |
| true orientation on exactly the rows CAM1 covered | 0.577 |
| true orientation on every CAM1-matched person | 0.612 |
| SALSA's own annotation, every person | 0.721 |

A perfect angle estimator on CAM1's rows was worth 0.011. The remaining 0.109
was people CAM1 never saw. So the wall looked like coverage, and SALSA ships
four synchronised views.

## 2. What was built

Each camera runs the CAM1 pipeline unchanged — detect "person" and "face",
project feet to the shared floor plane through that camera's own calibration,
match one-to-one against the annotated participants, read a yaw from where the
face box sits inside the body box. Four facing tables keyed `(track_id, frame)`,
all in one floor frame, merged on that key.

**A limit stated before the results, not after.** Person identity comes from
the annotation, exactly as it did for CAM1. What is measured is whether four
views give the *orientation channel* better coverage and better angles. A
deployable system would have to associate people across cameras itself, and
this does not score that.

Per camera, on the cocktail-party part, 500 annotated timestamps each:

| camera | annotated people matched | facing rows | median angular error | signed bias |
|---|---|---|---|---|
| CAM1 | 66.3% | 5,736 | 49.9° | −17.3° |
| CAM2 | 69.0% | 5,971 | 45.2° | −17.1° |
| CAM3 | 54.6% | 4,726 | 43.2° | −13.1° |
| CAM4 | 61.3% | 5,305 | 51.9° | −2.1° |

No camera is mis-rotated — the signed biases sit between −22° and +6°, which
was the first thing checked and the first candidate cause ruled out.

## 3. The result, and the five experiments that explain it

Fused, the orientation channel is unambiguously better: 96.4% coverage and
32.7° median error on the rows the grouper trusts, against CAM1's 66.3% and
57.7°. Grouping F1 nonetheless fell to 0.546.

**Experiment 1 — is any camera's yaw systematically rotated?** No. Biases
−22° to +6°, concentrations 0.32 to 0.61. All four are weak but honest
estimators.

**Experiment 2 — is it the extra coverage?** No. Restricting the fused table
to exactly CAM1's 5,736 rows still scored 0.551, against CAM1's own 0.566 on
the identical rows.

**Experiment 3 — is CAM1's gain an artefact of camera geometry?** No. A control
channel built purely from each person's position relative to CAM1's optical
centre — containing no orientation information at all, 81.6° median error —
scored 0.519, well below the no-facing baseline. CAM1's facing is doing real
work.

**Experiment 4 — the single-variable swap.** Hold CAM1's confidences and its
exact choice of which rows to trust, and change *only the angles* to the fused
ones: **F1 0.566 → 0.575.** Better angles do help. The loss came from the
fusion's confidence formula selecting a different, worse set of rows to trust.

**Experiment 5 — does facing help or hurt as it is applied more widely?** This
is the finding. Across four facing tables, the more completely the facing
channel covers whole annotated groups, the *worse* the grouper does:

| facing table | groups with every member trusted | F1 |
|---|---|---|
| CAM1 | 3.2% | 0.566 |
| fused, top-2,794 most confident | 4.6% | 0.543 |
| fused, face-first | 20.0% | 0.546 |
| fused, best-camera confidence | 49.7% | 0.529 |

A tolerance sweep says the same thing from the other side: loosening the
o-space angular tolerance from 35° to 95° raises fused F1 monotonically from
0.526 to 0.553 — the grouper does better the more it is allowed to ignore the
facing it is given.

## 4. The specification that falls out of it

If the o-space test is harmful at full coverage with 33° angles and helpful
with perfect ones, there is a crossover, and it can be measured. SALSA's own
annotated body pose was corrupted with Gaussian noise of increasing width and
scored at full coverage:

| noise added (σ) | F1 |
|---|---|
| 0° | 0.741 |
| 10° | 0.731 |
| 20° | 0.715 |
| 30° | 0.657 |
| 45° | 0.589 |
| 60° | 0.531 |
| 90° | 0.434 |

The no-facing baseline is 0.551, so **full-coverage facing pays only while the
error stays under roughly 55° of standard deviation.** The four-camera channel
sits at about 48° (its 32.7° median absolute error implies σ ≈ 48° for a
Gaussian), which is just inside the crossover — exactly the "neither clearly
helps nor clearly hurts" behaviour observed.

That converts a disappointing number into a requirement for the next piece of
work, which is worth more than the number would have been:

> **Get median absolute angular error below about 25°, and full-coverage facing
> is worth +0.10 of F1 or more. Above about 37°, widening coverage makes things
> worse, and facing should stay a sparse tie-breaker.**

A caveat on that table: this harness's own `--facing oracle` path reports 0.721
where the zero-noise row above reports 0.741. The two differ in how confidence
is assigned, not in the angles, and the gap is about 0.02. Treat the curve's
shape as the result and its absolute level as good to two decimal places at
best.

## 5. What is now true that was not this morning

* **The orientation channel is no longer the bottleneck it was.** 96.4%
  coverage at 32.7° median error exists and is cached; any future fix to the
  grouper can be tested against it immediately and for free.
* **The bottleneck has moved and been named.** It is the o-space test in
  `groups.py`, which is net-harmful when it fires on complete groups at this
  angular accuracy.
* **One clean, pre-specified comparison did improve**: same rows, same
  confidences, fused angles — 0.566 → 0.575.
* **The claim that was not made.** "Four cameras raised grouping accuracy" is
  not true on this evidence and is not written anywhere in this repo.

## Reproducing it

```
py -m proxemix.salsa_fusion                            # self-test, no key
py -m proxemix.salsa_fusion plan                       # what detection costs
py -m proxemix.salsa_fusion detect --cams 2,3,4        # the paid pass, $7.50
py -m proxemix.salsa_fusion build  --cams 1,2,3,4      # one CSV per rule
py -m proxemix.salsa_validation --facing sam \
   --sam-facing-csv outputs/salsa_fused_face_first.csv --parts salsa_cpp
```

Citation: X. Alameda-Pineda, J. Staiano, R. Subramanian, L. Batrinca, E. Ricci,
B. Lepri, O. Lanz, N. Sebe. "SALSA: A Novel Dataset for Multimodal Group
Behavior Analysis." *IEEE TPAMI*, 2015. CC BY-NC-SA 3.0, non-commercial use.

---

# Addendum, same day — orientation as a posterior instead of an average

The fusion above averages four yaw readings. That throws away the strongest
signal in the data, which is not the yaw: it is **which cameras saw a face at
all**. Measured over 21,738 camera-observations, the chance a camera reports a
face falls monotonically with how far the person is turned away from it, from
86.3% when facing it to 6.6% when facing directly away.

`proxemix/facing_multiview.py` turns that into a posterior over direction. Each
camera contributes a visibility term — a logistic in the angle between the
candidate direction and the direction to that camera — and a camera that saw a
face also contributes its yaw as a von Mises term with that estimator's
measured bias and concentration. Every parameter is **cross-fitted**: the
timestamps are split in two and each half is predicted by parameters fitted
only on the other, so no row is scored by a model that saw it.

| orientation estimator | coverage | median angular error |
|---|---|---|
| one camera (CAM1) | 66.3% | 49.9° |
| four cameras, circular mean | 96.4% | 34.3° (in-sample) |
| **four cameras, posterior** | **96.4%** | **35.3° (out-of-fold)** |

The headline numbers are close; what changed is that the posterior knows which
rows to believe, and says something an averaging rule cannot express:

| cameras that saw a face | n | median error |
|---|---|---|
| 3 | 710 | **23.3°** |
| 4 | 47 | 28.0° |
| 2 | 2,634 | 33.5° |
| 0 | 1,471 | 33.6° |
| 1 | 3,474 | **41.7°** |

**One camera seeing a face is the worst case — worse than none.** A single
noisy yaw overrides the visibility constraints that would otherwise pin the
direction. Three cameras seeing a face lands at 23.3°, which is inside the
<25° target the noise sweep set.

### What it did to grouping

| facing given to the grouper | coverage | F1 |
|---|---|---|
| none | — | 0.551 |
| CAM1, published | 66% | 0.566 |
| four cameras, best-camera confidence | 96% | 0.529 |
| four cameras, circular mean | 96% | 0.546 |
| **four cameras, posterior** | **96%** | **0.564** |
| four cameras, posterior, ≥2 saw a face | 40% | 0.566 |
| CAM1's rows, fused angles (single-variable swap) | 66% | **0.575** |

The posterior does not beat 0.575, and the honest reading is that it was never
going to: the grouper's o-space test needs angles under about 25° and the best
full-coverage channel is at 35°. What the posterior *did* fix is the thing that
was broken — **full coverage is no longer harmful.** The naive fusion at 96%
coverage scored 0.529, below the no-facing baseline; the posterior at the same
coverage scores 0.564, above it. That is the difference between a channel that
cannot be switched on and one that can.

### The state of the orientation problem, in one line

Coverage is solved, calibration is solved, and accuracy is the open problem at
35° against a 25° requirement — and the requirement is now a measured number
rather than a guess.

---

# Second addendum, 2026-12-26 — the channel measured on the other part, and what it turned out to be worth

**Nothing above this line has been edited.** Two things happened after it was written: the
poster-session video was fetched and detected, so the fusion now exists on **both** SALSA
parts rather than the one with video; and the channel was handed to a learned grouper instead
of the o-space gate. The second changes the conclusion above; the first does not change a
single number in it.

**The cocktail-party figures all reproduce.** Rebuilt from the cached detections at matched
settings, the posterior re-derives 8,336 person-frames, **35.3° out-of-fold median error**,
59.9% within 45°, and the identical by-camera-count breakdown (0 cams 33.6°, 1 cam 41.7°,
2 cams 33.5°, 3 cams 23.3°, 4 cams 28.0°), scoring **0.564** at full coverage and **0.566** at
≥2 cameras. Coverage is 8,336 / 8,649 = 96.5% of annotated person-frames, which is the 96.4%
above to the nearest tenth of a point.

The poster session, 645 coded moments on four cameras, 5,160 image calls, $12.905:

| four-camera posterior | cocktail party | **poster session** |
|---|---|---|
| person-frames covered | 8,336 / 8,649 = 96.5% | **11,508 / 11,554 = 99.6%** |
| median angular error, out-of-fold | 35.3° | **31.5°** |
| within 45° | 59.9% | **65.3%** |
| signed circular bias | −4.4° | **−0.7°** |
| concentration R | 0.608 | **0.665** |
| rows beyond 135° | 3.9% | **2.8%** |
| three cameras saw a face | 23.3° (n = 710) | **22.0°** (n = 984) |

The channel is *better* on the second part on every axis, and the "one camera seeing a face is
the worst case" effect is present but much weaker (33.6° against 41.7°) — consistent with the
poster session's better geometric coverage leaving fewer person-frames where a single noisy
yaw is the only evidence. So the sensing result above replicates on an independent part.

**What changed is the requirement, not the channel.** The noise sweep's "get below about 25°,
and full-coverage facing is worth +0.10 of F1" was measured through `groups.py`'s o-space
test, and it is a property of *that gate* rather than of orientation. Given this same
posterior at 31–35°, the learned pairwise grouper in `proxemix/learned_groups.py` scores
**0.640 pooled across both parts, cross-part**, against the o-space grouper's 0.485 on the
identical table — past every rule-based configuration ever measured on this data, the 0.575
single-variable swap above included. Facing is worth +0.09 to +0.13 of F1 to the classifier
and −0.066 to the gate.

So the line "accuracy is the open problem at 35° against a 25° requirement" should be read as:
**35° is already enough, if what consumes the angle can weigh it instead of gating on it.**
The full measurement, the group-size mechanism and the commands are in
[`salsa_grouping_validation.md`](salsa_grouping_validation.md), sections 28–33.
