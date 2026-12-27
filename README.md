# Proxemix

**Ask a video a question about how people moved, and get an answer with the frames to check it against.**

![Proxemix tracking a plaza crowd, every person given a stable identity](docs/figures/proxemix-demo.gif)

Drop in footage of a public space. Proxemix detects and tracks every person, projects
them onto the floor plane in real metres, and reports proximity, dwell, flow and
conversation groups — each one carrying the frame numbers it came from, so any claim can
be checked by looking.

It is built on Meta's SAM 3.1, and **every accuracy number below is measured against
public datasets annotated by hand by other people.** On Grand Central Station it finds
**84.3% of annotated pedestrians** (95% CI 82.6–85.9, n = 7,062). On SALSA it agrees with
human coders on who is in conversation at **Cohen's κ = 0.55 and 0.62** across two
sessions.

---

## What it scores

### Finding people — Grand Central Station

90 frames spread across an 80-minute recording of the main concourse, against 7,062
hand-placed pedestrian positions. Median 76 annotated people in frame; maximum 289.

| detection strategy | API calls per frame | recall | 95% CI |
|---|---|---|---|
| single full-frame call | 1 | 67.16% | 61.96 – 72.22 |
| **2×2 tiling** | **4** | **84.25%** | **82.61 – 85.91** |
| 4×4 tiling | 16 | 84.24% | 82.94 – 85.51 |

![Recall collapses with crowd density at one call a frame, and four calls is where paying more stops helping](docs/figures/grand-central-accuracy.png)

**The average hides the finding.** At one call a frame, recall runs 82.0% in a quiet
concourse and **42.6%** in the busiest fifth of frames — it fails exactly when you would
be asking. Tiling holds it between 81% and 88% across the whole density range.

**The cause is the API's per-call instance budget, not image resolution.** Feeding the
same frame upscaled 2× — four times the pixels per person, same number of people — found
*no* additional people across 10 frames and 859 annotations. A single call returns
between 43 and 121 boxes almost regardless of how full the station is, so recall is
bounded by that budget divided by the crowd size.

![One call versus four on the same frame: the baseline's detections all land on the large, near figures](docs/figures/grand-central-one-call-vs-four.jpg)

### Agreeing with human coders — SALSA

Eighteen participants across two social sessions, with conversational groups coded by
hand by the dataset's authors. The unit of judgment is one pair of people at one coded
moment.

| session | moments | pair judgments | raw agreement | expected by chance | Cohen's κ | 95% CI |
|---|---|---|---|---|---|---|
| Cocktail party | 500 | 70,715 | 88.5% | 74.4% | **0.551** | 0.535 – 0.567 |
| Poster session | 645 | 97,733 | 87.7% | 68.1% | **0.616** | 0.602 – 0.629 |

κ rather than raw agreement, because most pairs in a room are *not* talking and a coder
that always said "apart" would score 74% without looking. The bands those fall in —
"moderate" and "substantial" — are the Landis and Koch convention, which its own authors
called arbitrary; it is quoted here as a convention, not a law.

**Agreeing with a coding is one question; finding the groups is another.** Group-detection
F1 under the F-formation literature's tolerant-match criterion, with the grouper **trained
on one session and scored on the other, both directions pooled** — no number below was
scored on data its model trained on.

| grouper | orientation it was given | pooled F1 |
|---|---|---|
| rule-based o-space (the shipped default) | none, or motion-derived | 0.551 |
| rule-based o-space | four-camera SAM posterior | 0.485 |
| learned pairwise classifier | motion-derived | 0.521 *(0.509 logistic)* |
| **learned pairwise classifier** | **four-camera SAM posterior** | **0.640** *(0.610 boosted)* |

**The same orientation channel moves the two in opposite directions, and that is the
finding.** A classifier can weigh a noisy angle; a hard geometric test has to believe it or
not, and its failure probability compounds with group size — recall on six-person groups
falls from 0.71 to 0.19 when the o-space test is given the channel, and holds at 0.67 for
the classifier. The 0.640 is untuned, and it is **not the default**: `py -m
proxemix.salsa_validation` with no flags still runs the rule-based grouper, and the κ
figures above are that grouper's agreement with the human coding, unchanged by any of this.
(That the cocktail party's κ and the rule-based F1 are both 0.551 is a coincidence of two
different measures, not one number quoted twice.)

Every interval on this page is bootstrapped over **frames or coded moments**, never over
people, because the people in one frame are not independent observations.

---

## Run it

```bash
py -m pip install -r requirements.txt     # plus ffmpeg on PATH
py smoke_test.py                          # the whole pipeline end to end, no API key
```

`smoke_test.py` runs stages 1 through 10 on bundled sample data and needs no key, no
network and no download. It is the fastest way to see that this works.

For the interactive player, download `plaza_bundle.zip` from this repository's
Releases — a pre-analysed public-plaza clip, so the player opens on real footage with
no key and no spend — and unzip it so the files sit in `data/plaza_bundle/`. New
searches from the search box are the one thing that needs a Meta API key in
`meta-api-key.txt`; the bundled analysis and the cached search work without it.

```bash
py -m proxemix.serve --bundle data/plaza_bundle --port 8000
```

<p align="center">
  <img src="docs/figures/ui-review.jpg" width="860" alt="The review stage: tracked people, an event list, and a frame-stepping transport">
</p>

---

## How it works

Ten stages, each one able to run on the stage before it without the ones after.

1. **Ingest** — re-encode with dense keyframes, extract frames at a fixed rate.
2. **Detect and track** — SAM 3.1 over the image or video endpoint, producing a
   `(track_id, frame, x, y)` table that every later stage reads.
3. **Clean** — gap-fill, drop implausible tracks, smooth.
4. **Calibrate** — project feet points to the floor plane, so distances are metres.
5. **Metrics** — Hall proximity bands, zone dwell, origin–destination flow, density.
6. **Group** — conversation groups by shared o-space, with a transitivity guard.
7. **Facing** — direction of travel, or orientation read from face detections.
8. **Report** — facts with frame citations, and a verifier that drops any claim whose
   citation does not resolve.
9. **Export** — BORIS-schema event tables for behavioural research, Excel for operations.
10. **Review** — the browser player above, where every event seeks to its own frame.

Module-by-module detail is in [`docs/module-reference.md`](docs/module-reference.md).

---

## Reproducing the numbers

The datasets cannot be redistributed here — SALSA is CC BY-NC-SA 3.0 and the Grand
Central set ships under a research-only statement — so the evaluation code is in the
repository and the data is fetched.

```bash
py -m proxemix.gc_eval                                    # self-test, no key, no network
py -m proxemix.gc_eval plan --frames 90                   # what the run would cost
py -m proxemix.gc_eval detect --frames 90 --arm grid2     # the paid pass
py -m proxemix.gc_eval compare --frames 90 --arms baseline,grid2,grid4

py -m proxemix.salsa_validation                                  # the 0.551 default grouper
py -m proxemix.salsa_validation --method learned --facing sam    --sam-facing-csv validation/salsa_posterior/salsa_both_posterior_k0.csv --parts both     # 0.640
```

The four-camera orientation posterior that last line reads is committed at that path, with
the scripts that built it beside it; rebuilding it from cached SAM detections costs nothing,
and the whole chain, including the paid detection pass and what it cost, is in
[`docs/salsa_grouping_validation.md`](docs/salsa_grouping_validation.md) §31.

Detection and scoring are deliberately separate. `detect` spends money and caches every
box; `score` reads the cache and costs nothing, so the matching rule, the strata and the
intervals can be re-cut for free and the whole measurement re-run after any engine change.

Full method and failure analysis:

* [Grand Central validation](docs/grand_central_validation.md) — detection recall, the
  crowd-density collapse, and three ideas that were tested and died.
* [SALSA grouping validation](docs/salsa_grouping_validation.md) — conversation groups,
  and the learned-versus-rule-based comparison the orientation channel made possible.
* [Four-camera fusion](docs/salsa_fusion_validation.md) — orientation coverage, the
  negative result that set the target, and the target turning out to belong to the
  geometric test rather than to orientation.
* [Agreement with human coders](docs/agreement_with_human_coders.md) — the same work
  restated for a reader who cares about measurement rather than engineering.

---

## Limitations

* **Precision is not measurable on Grand Central.** Its authors annotated *walking*
  pedestrians — median track speed 38.9 px/s, only 13 of 12,675 tracks below 5 px/s — so
  people standing still are real and unlabelled. A detection with nothing under it is
  counted as a *surplus detection*, never as an error.
* **Orientation is coarse, and what consumes it matters more than its accuracy.** Fusing
  four camera views raises coverage from 66.3% to 96–99% of coded person-moments and cuts
  median angular error from 49.9° to 31–35°. That is not good enough for the rule-based
  grouper, whose geometric test scores *worse* when given it; it is enough for the learned
  grouper, which gains +0.09 to +0.13 of F1 from the identical channel. The roughly 25°
  requirement a noise sweep produced is a property of that geometric test, not of
  orientation.
* **Identity is supplied, not inferred, in the orientation work.** Those figures measure
  the orientation channel, not a complete multi-camera tracking system.
* **One concourse, two rooms.** The crowd-density result should generalise because its
  mechanism is a property of the model's interface rather than of the station, but that
  is an argument, not a measurement.
* **No human–human ceiling.** Neither dataset ships two independent human codings, so
  there is no measurement of how well two people agree with each other — which is the
  number κ should really be compared against.
* **No tracking metric yet.** Detection and grouping are scored; identity persistence
  across frames is not. HOTA with its detection and association components is the right
  next measurement.
* **Not for identification.** Proxemix reads spatial behaviour. It does no face
  recognition, stores no identities, and is not built for — and should not be used
  for — recognising who someone is.

---

## Licence and credits

This code is released under the [MIT License](LICENSE). Note that Proxemix *calls* Meta's SAM 3.1
rather than vendoring its code or weights; SAM 3 ships under Meta's bespoke SAM License
of 19 November 2025, which is royalty-free and permits commercial use but carries
pass-through and use restrictions.

**Datasets, with the citations their authors require.**

> Shuai Yi, Hongsheng Li, Xiaogang Wang. *Understanding Pedestrian Behaviors from
> Stationary Crowd Groups.* CVPR 2015.

> X. Alameda-Pineda, J. Staiano, R. Subramanian, L. Batrinca, E. Ricci, B. Lepri,
> O. Lanz, N. Sebe. *SALSA: A Novel Dataset for Multimodal Group Behavior Analysis.*
> IEEE TPAMI, 2015. CC BY-NC-SA 3.0, non-commercial use.
