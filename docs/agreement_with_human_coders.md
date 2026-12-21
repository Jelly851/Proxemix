# Proxemix as an automated behavioural coder — agreement with human coders

*A methods note, not a study. Written 2026-12-21. Every figure is reproducible
from the commands at the end; nothing here is self-graded.*

---

## What this document is

Proxemix is a system that watches video of people and reports where they were,
who they were near, which direction they faced, and which of them were in
conversation. Those are **behavioural codes** — the same variables a research
assistant produces by hand from recorded sessions, at roughly one frame a
minute of their time.

A coder is only worth using if you know how far it agrees with the humans it
replaces. This note reports that, on two public datasets whose human coding was
done by other people for other purposes, so neither the system nor its author
could influence the ground truth.

Two things are deliberately not here. There is no claim that the system is
better than a human coder. And there is no behavioural finding — the question
is the instrument's reliability, not what pedestrians do.

## The headline

**On the judgment "are these two people in conversation?", the automated coder
agrees with the human coding at κ = 0.55 and κ = 0.62 across two sessions.**

| session | moments coded | pair judgments | observed agreement | expected by chance | Cohen's κ | 95% CI |
|---|---|---|---|---|---|---|
| Cocktail party | 500 | 70,715 | 88.5% | 74.4% | **0.551** | 0.535 – 0.567 |
| Poster session | 645 | 97,733 | 87.7% | 68.1% | **0.616** | 0.602 – 0.629 |

On the conventional reading of κ those fall in the *moderate* and *substantial*
bands. The interval is bootstrapped over **coded moments** rather than over
pairs, because the pairs within one moment are not independent observations —
they describe the same room at the same instant.

**On the prior judgment "is there a person here at all?", the coder finds
84.3% of the people a human marked** (95% CI 82.6 – 85.9) across 7,062
annotated pedestrians in a railway concourse.

## Why κ and not raw agreement

Raw agreement on this task is misleading, and the data shows exactly how. Most
pairs of people in a room are *not* in conversation with each other, so a coder
that said "not together" every time would score about 74% at the cocktail party
without looking at anything. κ removes that floor by subtracting the agreement
two coders would reach by chance alone given their marginal rates.

The point is not academic. Adding the orientation channel to the grouper raises
*raw* agreement from 88.5% to 91.8% and **lowers** κ from 0.551 to 0.505,
because it also raises the chance rate from 74.4% to 83.5%. On the uncorrected
number the change looks like an improvement. It is not one.

## The two instruments, and what each can show

### Detection — Grand Central Station

6,001 published frames at 1920×1080, sampled every 20th frame from an
80-minute recording of the main concourse, with 456,410 pedestrian positions
placed by hand (Yi, Li & Wang, CVPR 2015). A median of 76 annotated people are
in frame at once; the maximum is 289.

| | |
|---|---|
| Sensitivity (recall) | **84.25%**, 95% CI 82.61 – 85.91 |
| Sample | 90 frames spread evenly across the recording, 7,062 annotated people |
| Agreement rule | the annotated head point falls inside the detection box, assigned one-to-one |

**Specificity is not reportable on this dataset, and the reason is a property
of the ground truth rather than a limitation of the system.** The dataset's
authors annotated *walking* pedestrians: across all 12,675 trajectories the
median speed is 38.9 pixels per second and only 13 fall below 5 px/s. People
standing still in a concourse are real and unlabelled, so a detection with no
annotation under it is not evidence of a false positive. Those are counted and
reported as *surplus detections*, never as errors. Specificity belongs to the
second dataset, where the annotation is exhaustive.

### Interaction coding — SALSA

Eighteen participants across two social sessions, position and body
orientation hand-annotated every three seconds, and conversational groups
("F-formations") coded separately by the dataset's authors
(Alameda-Pineda et al., IEEE TPAMI 2015). This is the closer analogue to a lab
observation: a bounded room, known participants, a coding scheme with a
published definition.

The pairwise κ above is computed here. The unit of judgment is one **pair of
participants at one coded moment**, which is the natural unit because that is
what the coding scheme assigns: the human coder's output and the system's
output both reduce to a partition of the people present, and two partitions are
compared by asking, of every pair, whether both coders put them together.

## Where the disagreement is

Disagreement is not uniform, and saying where it lives is more useful than the
single number.

**Detection degrades with crowding, and the degradation is now removed.** With
a single model call per frame, sensitivity runs from 82.0% in the quietest
frames to 42.6% in the busiest fifth. Subdividing the frame into four and
coding each part separately holds it between 81% and 88% across the whole
density range. The cause was measured rather than assumed: the model returns a
bounded number of instances per call, so coverage falls as the room fills.
Enlarging the image does not help — the same frame at twice the resolution
found no additional people across 859 annotations.

**Interaction coding is hardest for pairs and for large groups.** Recall by
true group size runs 0.40 for dyads and 0.41 for triads, falling to 0.18 at
size five. The dominant error shape is *merging* two adjacent groups into one
(690 instances) followed by *splitting* one group into two (486).

**Orientation is the open problem, and its requirement is now quantified.**
Fusing four synchronised camera views raises orientation coverage from 66.3% to
96.4% of coded person-moments and lowers median angular error from 49.9° to
35.3°, cross-validated out-of-fold. That is still not accurate enough to help
the grouping stage: corrupting the human-annotated orientation with increasing
noise locates the crossover at roughly 55° of standard deviation, and the
requirement for a worthwhile gain at about 25° of median error. The instrument
knows what it needs next.

## Limitations, stated plainly

* **One automated coder against one human coding.** Neither dataset ships two
  independent human codings, so true inter-rater reliability between humans is
  unavailable and no human-human ceiling can be quoted. What is reported is the
  quantity a lab computes when validating a new coder against an established
  one.
* **Identity is supplied, not inferred, in the orientation work.** Participant
  identity comes from the annotation, so the orientation figures measure the
  orientation channel and not a complete tracking system.
* **Two sessions, two rooms, one concourse.** The crowding result should
  generalise because its mechanism is a property of the model's interface, but
  that is an argument rather than a measurement.
* **The grouping definition is the dataset's.** F-formations are coded by
  spatial arrangement, and two people silently sharing a bench are coded
  differently from two people talking. A study with a different construct would
  need its own validation.
* **No audio, no content, no identity.** The system codes spatial behaviour
  only.

## Reproducing every number

```
py -m proxemix.gc_eval compare --frames 90 --arms baseline,grid2,grid4
py -m proxemix.salsa_validation --parts salsa_cpp --facing none
py -m proxemix.facing_multiview build
```

The κ figures come from the pairwise agreement script recorded in
`outputs/salsa_fusion/agreement_kappa_ci.json`. Detection results and their
intervals are in `outputs/gc_eval/`, with full method in
`outputs/grand_central_validation.md`; the orientation work is in
`outputs/salsa_fusion_validation.md`.

**Datasets.** Shuai Yi, Hongsheng Li, Xiaogang Wang, *Understanding Pedestrian
Behaviors from Stationary Crowd Groups*, CVPR 2015. X. Alameda-Pineda,
J. Staiano, R. Subramanian, L. Batrinca, E. Ricci, B. Lepri, O. Lanz, N. Sebe,
*SALSA: A Novel Dataset for Multimodal Group Behavior Analysis*, IEEE TPAMI
2015 (CC BY-NC-SA 3.0, non-commercial use).
