# Grand Central validation — how many of the people a human marked does Proxemix find?

*Draft of 2026-12-21. The method below is final; the results sections are filled as each
arm's detection run completes. Every number here is produced by
`py -m proxemix.gc_eval`, and every number can be re-derived from the cached boxes at
no cost.*

---

## 1. Why this measurement exists

Proxemix had two accuracy claims before today and neither one was both independent and
at scale.

* **The plaza tiling calibration was self-graded.** It counted its own boxes going from
  65 to 167 as the frame was cut finer. Nothing in that number separates *found more
  people* from *cut the same people into more pieces*.
* **The SALSA validation was independent but tiny.** Eighteen people in one room,
  annotated exhaustively by hand. It is the right dataset for precision and for
  conversational grouping, and it is the wrong dataset for the question *does this hold
  up on a real crowd*.

Grand Central answers the second question. It is a public, hand-annotated dataset of a
genuinely hard scene: a railway concourse with a median of 76 annotated people in frame
and a maximum of 289, shot from a high corner at 1920×1080, where a person is about 69
pixels tall.

## 2. The data

| | |
|---|---|
| Source | Yi, Li & Wang, *Understanding Pedestrian Behaviors from Stationary Crowd Groups*, CVPR 2015 |
| Imagery | 6,001 JPEG frames, 1920×1080, every 20th frame of a 120,000-frame recording (80 minutes at the dataset's stated 25 fps) |
| Annotation | 12,684 pedestrian trajectories, 456,410 individual positions |
| Frames carrying annotation | 5,741 of the 6,001 |
| People per annotated frame | median 76, maximum 289 |

The annotations are distributed as one text file per pedestrian holding a flat list of
`x, y, frame` triples. `proxemix.gc_eval.load_annotations` parses all 12,684 into one
table and caches it.

**A trap worth recording.** The CUHK project page also offers `grandcentral.avi`. That
video is 720×480 and 50,010 frames; these annotations run to x = 1919, y = 1079 and
frame 120,000. Scoring against the wrong video would have produced a confidently wrong
recall figure with nothing to signal the error. The correct release is the CVPR 2015
pedestrian walking path dataset, 2.88 GB, linked from the same page.

## 3. What the ground truth is — and what it is not

### It is a head point, not a box

Each annotation is a single pixel coordinate. Overlaying frame 40000 and looking at it
settles what the coordinate marks: the dots sit on the crown of the head, not the feet
and not the body centre.

This is confirmed quantitatively by the detections themselves. Across matched pairs, the
annotated point sits at a **median 0.058 of the way down** the detection box — which is
where a head centre belongs on a standing person, since the head is roughly a seventh of
stature. Nothing was tuned to produce that agreement; it is the measured consequence of
two independent sources describing the same people.

### It covers walking pedestrians only

Over all 12,675 trajectories with more than one sample, the median speed is **38.9
pixels per second**, and only **13 tracks** fall below 5 px/s. A concourse always
contains people standing still — waiting under the clock, reading the board — and those
people are **not annotated**.

Two consequences follow, and both are reported rather than buried:

* **Recall is measurable and honest.** Of the people a human marked, how many did the
  detector find?
* **Precision is not measurable on this dataset.** A detection with no annotation under
  it is very often a real person who happened to be standing still. Calling those false
  positives would be false. This report counts them as **surplus detections** and never
  as errors. Precision belongs to SALSA, whose annotation is exhaustive.

## 4. The matching rule

A detection is credited with an annotated person when **the annotated head point falls
inside the detection box**. There is no distance threshold to argue about and no
parameter that could have been tuned to flatter the result.

Three details make the rule defensible rather than merely simple.

* **Assignment is one-to-one, by the Hungarian algorithm, within each frame.** At 76
  people a frame the boxes overlap heavily. Nearest-neighbour matching would let two
  boxes on one person both claim that person, and recall would read higher than what was
  actually found.
* **Ties are broken by distance to the box's head anchor**, taken as the horizontal
  centre at 7% of the way down the box. The constant was chosen from anthropometry before
  anything was measured; the measured value came back at 5.8%. The anchor only orders
  candidates that already satisfy containment, so it cannot change whether a person
  counts as found.
* **Sensitivity is reported, not assumed.** Every result is given under the strict rule
  and under the same rule with boxes grown 10% in each direction, which forgives a box
  that clips the crown of a head. If the two differ a great deal, the headline number is
  resting on a knife edge and the reader can see that.

## 5. The arms

The interesting question is not whether paying for more API calls finds more people — it
does, trivially. The question is what the recall-against-cost curve looks like, so three
arms run on **identical frames**:

| Arm | Calls per frame | What it is |
|---|---|---|
| `baseline` | 1 | One full-frame call. What the engine did before any tiling work. |
| `grid2` | 4 | A uniform 2×2 split with the standard overlap. |
| `grid4` | 16 | A uniform 4×4 split with the standard overlap. |

**On Proxemix's adaptive tile planner.** The planner (`tiling.refine_by_yield`) exists to
spend calls where people actually are. Run on frame 94040 — the busiest sampled frame, 273
annotated people — it split every region at both depths and returned the complete 4×4
grid. On a uniformly crowded concourse the adaptive planner and the uniform grid are the
same thing, so this report uses the uniform grids and says so. The planner earns its keep
on a scene whose crowding is uneven, which a rush-hour concourse is not.

## 6. How the uncertainty is computed

Recall is a proportion over person-frames, but the person-frames inside one frame are
**not independent draws**: 76 people in one frame share that frame's lighting, its
crowding and their distance from the camera. Resampling people would produce a confidence
interval several times narrower than the truth.

So every interval here comes from a **bootstrap over frames** — frames are resampled with
replacement, and recall is recomputed over each resampled set.

The comparison between arms is **paired on the frame**, for the same reason: the two arms
ran on identical frames, and the variation between frames is far larger than the
difference being measured. An unpaired comparison would hide a real gain inside the noise
of which frames happened to be busy.

## 7. Reproducing it

```
py -m proxemix.gc_eval                                    # self-test, no key, no network
py -m proxemix.gc_eval plan    --frames 90                # what it would cost
py -m proxemix.gc_eval detect  --frames 90 --arm grid4    # the paid pass
py -m proxemix.gc_eval compare --frames 90 --arms baseline,grid2,grid4
py -m proxemix.gc_eval visualize --arms baseline,grid4    # the overlay figure
```

Detection and scoring are deliberately separate commands. `detect` spends money and
writes every box to a cache keyed by the arm's full configuration; `score` reads that
cache and costs nothing. So the matching rule, the strata and the interval can all be
re-cut for free, and re-running the whole measurement after an engine change means
re-detecting only.

**Two safeguards in the runner.** A frame whose tiles partly failed is **not** cached —
caching it would quietly lower that arm's recall with no sign in the output — so the next
run simply retries it. And every run carries a hard spend cap that refuses a call before
sending it.

---

## 8. Results

90 frames spread evenly across the 120,000-frame recording, **7,062 annotated
pedestrians**, all three arms on identical frames. $4.76 spent.

| arm | calls/frame | recall | 95% CI | cost for 90 frames |
|---|---|---|---|---|
| `baseline` | 1 | 67.16% | 61.96 – 72.22 | $0.23 |
| `grid2` | 4 | **84.25%** | 82.61 – 85.91 | $0.90 |
| `grid4` | 16 | 84.24% | 82.94 – 85.51 | $3.60 |

* **`grid2` minus `baseline`: +17.09 points** (95% CI +13.02 to +21.28, paired
  on 90 shared frames).
* **`grid4` minus `grid2`: nothing.** Four times the calls, 0.01 points.

### The curve saturates at four calls a frame

This is the result that pays for the harness. The plaza calibration, which
counted its own boxes, saw detections rise from 65 to 167 as the frame was cut
finer and concluded that finer was better. Proxemix's adaptive planner agrees:
run on the busiest sampled frame it split every region at both depths and
returned the full 4×4 grid, because it judges a split by how many more *boxes*
come back.

Scored against human annotation, the extra twelve calls a frame find no extra
people. **The planner's stopping rule is measuring the wrong thing** — box
count is not person count — and that is a concrete defect this measurement
found and the self-graded one could not.

### Recall collapses with crowding, and tiling removes the collapse

This matters more than the average.

| people in frame | `baseline` | `grid2` | `grid4` |
|---|---|---|---|
| 1 – 69 | 82.0% | 87.6% | 86.7% |
| 70 – 87 | 77.8% | 87.0% | 85.1% |
| 93 – 108 | 72.0% | 82.4% | 82.4% |
| 109 – 134 | 65.7% | 84.0% | 83.1% |
| 135 – 258 | **42.6%** | 80.8% | **83.8%** |

One call a frame loses more than half the concourse exactly when the concourse
is busy, which is when anybody would be asking. Tiling holds recall flat across
the whole density range. The same pattern holds across the frame: by image row,
`baseline` runs 49.3% at the far end to 87.0% near the camera, while `grid4`
runs 76.3% to 90.1%.

### Why tiling works — and it is not resolution

The obvious explanation is that tiling gives the detector more pixels per
person. That explanation is wrong, and it was cheap to test: feed the same
frame upscaled 2× in a single call, so each person is four times the pixels and
the number of people per call is unchanged.

Over 10 frames spanning 1 to 258 annotated people, and 859 annotated people in
total:

| | people found |
|---|---|
| native 1920×1080, 1 call | 470 (54.7%) |
| upscaled 3840×2160, 1 call | 466 (54.2%) |
| 2×2 native tiles, 4 calls | far higher, see above |

**Upscaling buys nothing.** What tiling changes is how many instances the
detector will return per call. Measured on the 90 baseline frames, a single
call comes back with between 43 and 121 boxes almost regardless of how many
people are present — and in the five busiest frames the count *falls* back to a
median of 78. Single-call recall is therefore bounded by that per-call budget
divided by the crowd size, which is exactly the shape of the table above.

The overlay figure shows it plainly: in the baseline the detections are almost
all in the lower half of the frame, on the large near figures, and the whole
upper concourse is unexamined.

### How far off the boxes are

Among matched pairs the annotated head sits a median **0.058** of the way down
the detection box, against the 0.07 chosen from anthropometry before anything
was measured. The agreement is not tuned; it is two independent sources
describing the same people.

The strict and dilated rules differ more for the tiled arms (84.24% versus
94.28% for `grid4`) than for the baseline (67.16% versus 72.97%), and the cause
is specific rather than mysterious. Of the 728 `grid4` annotations rescued by
10% dilation, **663 sit just above the box top, at a median of 2 pixels
outside**. SAM's box top lands a couple of pixels below the crown of the head.
On a 69-pixel person that is 3% of height, and under the strict rule it counts
as a complete miss.

Both readings are given because both are defensible. The gain is robust to the
choice: +17.1 points under the strict rule, +21.3 under the dilated one.

## 9. Three more ways to raise recall, all tested, two of them dead

Having a harness makes it cheap to ask whether an idea works before building
it. Three were asked, for $0.21 between them, and the answers settle the
engine's operating rules.

**Does the concept word matter?** No. Twelve frames, 837 annotated people, one
full-frame call each:

| concept sent to SAM | people found |
|---|---|
| `pedestrian` | 63.4% |
| `person` | 63.1% |
| `people walking` | 57.8% |
| `human figure` | 51.5% |
| `commuter` | **0.0%** |

`person` and `pedestrian` tie, and everything vaguer is worse. `commuter`
returns no boxes at all, which is worth knowing in itself: SAM's open
vocabulary handles physical categories and not roles. The word already in use
is the right one.

**Would two concepts find different people?** Barely. Running `person` and
`pedestrian` on the same frames and merging gives 64.4% against 63.2% — **+0.8
points for twice the calls**, where 2×2 tiling gives +17 points for four. The
two words find the same people, which is the instance-budget mechanism showing
up again: a second full-frame call hits the same ceiling as the first. **Spend
calls on subdividing space, never on vocabulary.**

**Should tiling be adaptive — one call first, tile only if the frame looks
busy?** No, and this one was worth testing properly because it sounds obviously
right. Simulated offline on the cached boxes at no cost, with the trigger
threshold chosen on the odd-numbered frames and reported on the even:

| strategy | recall (held-out frames) | calls per frame |
|---|---|---|
| one call always | 67.03% | 1.00 |
| **2×2 always** | **83.96%** | **4.00** |
| probe, then tile if busy | 83.96% | 5.00 |

Every frame in this sample benefits from tiling, so the probe call is pure
overhead and the adaptive rule costs 25% more for identical recall. Loosening
the trigger to save calls costs recall faster than it saves money: at a
threshold of 100 boxes it runs 2.69 calls a frame for 74.5%.

**The operating rule, then, is the simple one: always tile at 2×2.** The
caveat is honest — Grand Central is busy throughout, and a scene that is empty
most of the time could still justify a probe. On this footage it does not.

## 10. What this does not show

* **Precision.** The annotation is walking pedestrians only, so the 7,253
  `grid4` detections with nothing under them are a mixture of people standing
  still and genuine errors, and this dataset cannot separate them. Precision is
  measured on SALSA, where the annotation is exhaustive.
* **Tracking or grouping.** This scores detection on single frames. Nothing
  here says anything about whether the same person keeps one identity across
  frames, which is a separate measurement on a separate dataset.
* **Other scenes.** One camera, one station, one 80-minute recording, from a
  high corner. The crowd-density finding should generalise because its
  mechanism is a property of the API rather than of the station, but that is an
  argument, not a measurement.
* **A published comparison.** Checked 2026-12-21: nobody publishes detection or
  tracking scores on Grand Central — it was built for trajectory and behaviour
  analysis. What it offers is independent scale and human ground truth, not a
  leaderboard.
