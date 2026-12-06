# fvbench: face verification benchmark

**English** | [Русский](README.ru.md)

[![CI](https://github.com/marrxse/face-verification-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/marrxse/face-verification-benchmark/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A reproducible toolkit for measuring **how well a face recognition system actually works**:
error rates across thresholds, the uncertainty of those numbers, how false alarms grow
with the size of the watchlist, and how image defects (compression, glare, noise, pose)
erode accuracy.

The goal is an engine-agnostic benchmark: open models (ArcFace, FaceNet) and vendor REST APIs
behind one interface, evaluated on public datasets so that every published number can be reproduced.

> **Status:** active development. Metrics, plots, the ArcFace engine, the LFW protocol,
> the gallery-size and robustness experiments, a second engine compared on all of them,
> and a threshold-choice report for three deployments are done and fully tested; more engines, datasets and experiments follow (see the [roadmap](#roadmap)).

**First result:** ArcFace (`buffalo_l`) reaches **99.82 % ± 0.19** 10-fold accuracy on LFW
(5983 of 6000 pairs; 17 excluded because no face was detected), consistent with the
**99.83 %** published for this model on pre-aligned crops.
Details in [Results](#results-arcface-on-lfw).

## Why this exists

The project grew out of hands-on work evaluating a commercial face recognition system
during a biometrics internship. Three lessons from that work shaped the design:

1. **Silent failures are the most dangerous bug.** A parsing error once turned every
   impostor score into `0.0` without raising anything, and the system looked perfect.
   Here every input is validated at the boundary and invalid scores fail loudly
   (automatic warnings for suspicious score distributions are on the roadmap).
2. **A point estimate without uncertainty is not a result.** With 100 subjects, an EER of 2 %
   versus 4 % may be noise. Every metric can be reported with a bootstrap confidence interval.
3. **1:1 verification and 1:N search are different problems.** False alarms in a watchlist search
   grow with gallery size, and the threshold has to be chosen for the deployment scenario,
   not in general.

## Results: ArcFace on LFW

Experiment 1 runs the InsightFace `buffalo_l` pack (SCRFD detection and alignment,
ArcFace ResNet-50 trained on WebFace600K) on the standard LFW View 2 protocol:
6000 pairs in 10 folds, half genuine and half impostor. Similarity is the cosine of the
two embeddings. Intervals are 95 % percentile bootstrap intervals over 1000 resamples.

| Metric | Value | 95 % CI |
|--------|-------|---------|
| LFW 10-fold accuracy | 99.82 % ± 0.19 (std over folds) | |
| EER | 0.30 % at cosine 0.182 | 0.13 % to 0.47 % |
| FRR at FAR = 1 % | 0.23 % | 0.10 % to 0.40 % |
| FRR at FAR = 0.1 % | 0.30 % | 0.13 % to 0.50 % |
| AUC | 0.9994 | 0.9988 to 0.9999 |
| Pairs excluded (no face detected) | 17 of 6000 (0.28 %) | |

![ArcFace on LFW: error rates, score distributions, DET and ROC](docs/img/lfw_insightface-buffalo_l.png)

What the numbers say:

- **The pipeline behaves as expected.** The 10-fold accuracy agrees with the published figure
  for the model to well within the fold-to-fold spread. The protocols differ slightly
  (published numbers use pre-aligned crops; here 17 pairs are excluded), so this is a sanity
  check of detection, alignment, embedding and scoring, not an exact replication.
- **LFW is saturated.** About a dozen errors out of 6000 pairs is too few to tell strong
  models apart: the EER interval spans a factor of 3.5. Harder protocols (profile faces,
  large galleries, degraded images) are needed to see real differences, which is what
  the next experiments do.
- **The error floor comes from a handful of genuine pairs.** The DET curve flattens at
  an FRR of about 0.3 % because a few genuine pairs score near 0, in the middle of the
  impostor distribution.
  They are listed in [`summary.json`](results/lfw_insightface-buffalo_l/summary.json)
  and are candidates for manual review: a wrong face picked in a crowded photo,
  extreme pose, or a labelling error.
- **Failures to acquire are reported, not hidden.** The detector found no face in 11 of 7701
  images (listed in `summary.json`), which removes 17 pairs. Published LFW numbers use
  pre-aligned crops, where detection cannot fail, so they skip this step.
- **FAR targets have a resolution limit.** With 2994 impostor pairs the smallest non-zero FAR
  is 0.033 %, so "FRR at FAR = 0.1 %" allows at most 2 impostor pairs above the threshold.

Reproduce on a laptop CPU, no GPU needed (the first run downloads about 180 MB of LFW images
and the model weights; embeddings are cached, so re-runs only recompute metrics):

```bash
pip install -e ".[dev,insightface]"
python experiments/lfw_verification.py
```

Per-pair scores are in [`scores.csv`](results/lfw_insightface-buffalo_l/scores.csv).

## Results: false alarms vs gallery size

Experiment 2 moves from 1:1 verification to a **1:N watchlist search**: a probe photo is
compared with everyone enrolled, and an alarm is raised if the best score reaches the
threshold. The question is how fast false alarms grow with the gallery, and whether the
textbook model `FPIR = 1 - (1 - FMR)^N` predicts it.

The experiment uses every LFW photo (13 233 photos of 5 749 people; 18 photos without a
detected face). In each of 100 random draws, 1000 people are kept out of the gallery and
search it with one photo each; any alarm they raise is a false positive (FPIR). The rest
form galleries of 1 to 3000 people, one enrolment photo each, and enrolled people with a
second photo search for themselves (FNIR, missed matches). FMR is measured on the same
300 million non-mated comparisons, so the only thing the model can get wrong is its
independence assumption. The same 5 747 people appear in many draws, so every interval
below resamples *people*, not searches: a person who looks like someone enrolled raises
alarms in every draw, and counting those as independent would make the intervals too narrow.

![FPIR against gallery size, the threshold needed for FPIR 1 % and its cost](docs/img/lfw_gallery_size_insightface-buffalo_l.png)

FPIR (false alarms per search by a person who is not enrolled), measured, and in brackets
the model; 95 % intervals over people are in `table.csv`:

| Threshold | 1:1 FMR | N = 100 | N = 1000 | N = 3000 |
|-----------|---------|---------|----------|----------|
| 0.182 (1:1 EER) | 2.1e-3 | 19.1 % (model 19.2 %) | **84.7 %** (model 88.1 %) | **99.1 %** (model 99.8 %) |
| 0.25 | 1.2e-4 | 1.18 % (1.20 %) | 11.1 % (11.4 %) | 29.1 % (30.4 %) |
| 0.30 | 1.6e-5 | 0.18 % (0.16 %) | 1.53 % (1.54 %) | 4.53 % (4.56 %) |
| 0.35 | 3.6e-6 | 0.035 % (0.036 %) | 0.36 % (0.36 %) | 1.06 % (1.07 %) |

The threshold that keeps FPIR at 1 %, and what it costs in missed matches:

| Gallery size N | 1 | 10 | 100 | 1000 | 3000 |
|----------------|---|----|-----|------|------|
| Threshold | 0.143 | 0.200 | 0.254 | 0.310 | 0.356 |
| FNIR, 95 % CI over people | | | 0.56 % (0.17 to 1.10) | 0.78 % (0.46 to 1.20) | 1.06 % (0.68 to 1.51) |

All cells are in [`table.csv`](results/lfw_gallery_size_insightface-buffalo_l/table.csv)
and [`summary.json`](results/lfw_gallery_size_insightface-buffalo_l/summary.json).

What the numbers say:

- **A good 1:1 threshold is useless for search.** At the EER threshold from Experiment 1
  (0.182, FMR 0.2 %), 85 % of searches by people who are not enrolled raise a false alarm
  in a gallery of 1000, and 99 % in a gallery of 3000.
- **The threshold must grow with the gallery.** To hold FPIR at 1 % it rises from 0.143 for
  a single enrolled person to 0.310 for 1000 people, which is the same as cutting the 1:1
  FMR budget to about 1 % / N. The price is modest for this model: about 1 % of enrolled
  people are missed at N = 3000 (0.7 to 1.5 %).
- **The independence model works, and errs on the safe side.** Of the 30 cells where false
  alarms were observed, the model lies inside the measured interval in 25. All 5 misses are
  overestimates at the two lenient thresholds, mostly where alarms are frequent (e.g. 88.1 %
  predicted vs 84.7 % measured at N = 1000 and the EER threshold). This is expected when
  some people resemble many others: averaging the FMR over probes and then applying the
  formula overstates FPIR (Jensen's inequality). In this data the model never significantly
  underestimated FPIR, so it can serve as an upper bound for planning; heavier label noise
  or groups of similar-looking people could break that.
- **At strict thresholds, most false alarms are label errors in LFW.** Sanity check: 44 pairs
  of *different* identities in LFW match with a score of 0.5 or more, far above the impostor
  tail. A hash check finds 2 byte-identical files under two names, and a manual review
  finds 17 cases of one person filed under two spellings of a name (Joseph and Sepp Blatter,
  Hasan Wirayuda and Hassan Wirajuda) and 4 pairs of twins or sisters; the other 21 are not
  reviewed. Each pair and its category is listed in `summary.json`. At threshold 0.35 and
  N = 3000, scores of 0.5 or more account for 62 % of all false alarms (15 % at 0.30, 2 % at
  0.25), and in single draws they push the threshold needed for FPIR 1 % up to 0.59.
  Results at very low error rates therefore measure the dataset as much as the model.

Limits: one model and one public celebrity dataset; one enrolment photo per person;
galleries up to 3000 people (larger ones can be estimated with the model, which here
overestimated rather than underestimated); intervals resample people, but all draws come
from the same 5 747 people, so they describe this population rather than people in general;
FNIR is left out for galleries under 30 people, where fewer than 300 mated searches exist;
LFW labels are kept as published, and their errors are quantified rather than fixed.

Reproduce (embedding all 13 233 photos takes about an hour on a laptop CPU, or 25 minutes
if Experiment 1 has been run, since its embeddings are reused; the analysis takes 30 s):

```bash
python experiments/lfw_verification.py   # optional: reuses its embeddings
python experiments/lfw_gallery_size.py
```

## Results: robustness to image defects

Experiment 3 asks which camera defects actually hurt recognition. The second photo of every
LFW pair is degraded while the first stays clean, like a live capture compared with an
enrolment photo. Genuine and impostor pairs are degraded alike, so the experiment measures
changes in *discrimination*, not just lower similarity. Sixteen defect conditions are tested
(examples below on a public-domain NASA portrait), each on all 6000 pairs.

The key statistical tool is a **paired bootstrap**: every condition is compared with the
clean baseline on the *same* pairs, which gives an interval for the *change* in EER. A
change counts as real only if that interval excludes zero.

![EER change per defect and error rates at a fixed threshold](docs/img/lfw_robustness_insightface-buffalo_l.png)

| Condition | EER | EER change, 95 % CI | Probe images without a face | FRR at clean threshold, incl. lost pairs |
|-----------|-----|---------------------|-----------------------------|------------------------------------------|
| Clean baseline | 0.30 % | | 8 of 4576 | 0.67 % |
| Motion blur 15 px | 1.14 % | **+0.84 pp** (+0.54 to +1.11) | 12 | 2.97 % |
| Noise sigma 25 | 0.49 % | **+0.18 pp** (+0.03 to +0.39) | **211** | **5.13 %** |
| Overexposure x2 | 0.44 % | **+0.13 pp** (+0.03 to +0.30) | 27 | 1.27 % |
| JPEG quality 10 | 0.34 % | +0.03 pp (-0.03 to +0.13) | 14 | 0.83 % |
| Resolution 25 % | 0.27 % | -0.03 pp (-0.10 to +0.10) | 8 | 0.73 % |
| Rotation 30 deg | 0.30 % | 0.00 pp (-0.03 to +0.03) | 14 | 0.87 % |

All 17 conditions are in [`table.csv`](results/lfw_robustness_insightface-buffalo_l/table.csv)
and [`summary.json`](results/lfw_robustness_insightface-buffalo_l/summary.json).

What the numbers say:

- **Only 3 of 16 defects make a measurable difference.** Strong motion blur, strong noise and
  double overexposure raise the EER; for the other thirteen the interval includes zero, so
  any change is within sampling noise on 6000 pairs.
- **Strong noise hurts mostly through the detector.** At sigma 25 the face is lost in 211
  probe images instead of 8, so 305 pairs fail (288 more than on clean images). On the
  remaining pairs EER rises by only 0.18 pp, but a deployed system rejects those people: at
  the clean threshold the FRR including lost pairs grows from 0.67 % to 5.13 %, almost eight
  times. Reporting EER alone would hide the main failure.
- **Lower similarity is not worse recognition.** JPEG at quality 10 lowers the mean genuine
  similarity from 0.673 to 0.574, and 25 % resolution to 0.600, yet neither changes the EER
  measurably: impostor similarity stays near zero (0.004 to 0.005), so the gap between the
  classes stays wide.
- **Defects make the system reject, not accept.** At the clean-data threshold the FAR never
  exceeds 0.37 %, while FRR rises (2.45 % on scored pairs for 15 px blur). For access control
  this means more inconvenience rather than more intruders; a watchlist would miss more targets.
- **In-plane rotation up to 30 deg is harmless**, most likely because faces are aligned by
  landmarks before embedding, apart from a few more detection failures (14 images instead of
  8). Turning the head away from the camera is a different defect; it is tested on
  Cross-Pose LFW [below](#results-head-pose-cross-pose-lfw).

Limits: one model and one dataset; synthetic defects applied to a single side of each pair;
with about 3000 pairs per class the EER moves in steps of 0.033 pp; detection failures are
excluded from EER and reported separately.

![The 16 defect conditions on a public-domain NASA portrait](docs/img/degradation_examples.png)

Reproduce (about 4 hours on a laptop CPU; progress is checkpointed every 500 images, so the
run can be stopped and resumed):

```bash
python experiments/lfw_verification.py   # clean embeddings, needed first
python experiments/lfw_robustness.py
```

## Results: head pose (Cross-Pose LFW)

Image defects can be synthesised from one photo; turning the head away from the camera
cannot. Head pose is therefore tested on **Cross-Pose LFW** (CPLFW, Zheng and Deng, 2018):
the same people and the same 10-fold protocol of 3000 genuine and 3000 impostor pairs as
LFW, but the genuine pairs are chosen with a large difference in pose, often frontal
against profile. Experiment 1 runs on it unchanged with `--dataset cplfw`, for both engines.

One caveat matters for reading the numbers: CPLFW also makes the impostor pairs harder (the
two people always share gender and ethnicity), so the drop from LFW to CPLFW combines pose
with harder impostors and is not a pure pose effect.

| | ArcFace, LFW | ArcFace, CPLFW | SFace, LFW | SFace, CPLFW |
|---|---|---|---|---|
| 10-fold accuracy | 99.82 % ± 0.19 | **96.31 % ± 0.96** | 99.35 % ± 0.37 | **85.10 % ± 1.70** |
| EER, 95 % CI | 0.30 % (0.13 to 0.47) | **4.59 %** (3.87 to 5.18) | 0.80 % (0.47 to 1.03) | **16.96 %** (15.69 to 17.92) |
| FRR at FAR 0.1 %, 95 % CI | 0.30 % (0.1 to 0.5) | 15.50 % (8.9 to 24.5) | 1.50 % (0.8 to 2.7) | 53.28 % (49.0 to 61.0) |
| the same, counting genuine pairs lost to the detector | 0.67 % | **17.83 %** | 1.50 % | **53.73 %** |
| Photos without a detected face | 11 of 7701 | 94 of 5984 | 0 of 7701 | 33 of 5984 |

Per-pair scores and failures are in `results/cplfw_<engine>/`, the paired comparison in
[`engine_comparison/summary.json`](results/engine_comparison/summary.json).

What the numbers say:

- **Pose (with harder impostors) is the hardest condition in this benchmark.** ArcFace's EER
  grows fifteen times,
  from 0.30 % to 4.59 %, far beyond any of the sixteen synthetic defects (the worst, a
  15 px motion blur, reached 1.14 %). SFace's grows more than twenty times, to 16.96 %.
- **At a strict operating point the effect is dramatic.** With FAR held at 0.1 %, ArcFace
  rejects about one genuine cross-pose pair in six (17.8 % counting pairs its detector
  lost), and SFace more than half (53.7 %). The interval is wide (8.9 % to 24.5 % for
  ArcFace) because at FAR 0.1 % only about three impostor pairs set the threshold. A system enrolled with frontal photos and fed
  by cameras that see faces at an angle should expect this.
- **The newer ArcFace model scores higher than the one in the original paper.** The CPLFW
  report lists 92.08 % for ArcFace in 2018; `buffalo_l` reaches 96.31 % here. The two are
  not like for like: this is a newer model with other training data and another detector,
  and 96.31 % is measured on the 5833 pairs the detector could score. Counting the 83 lost
  genuine pairs as errors would lower it by about 1.4 points.
- **On profiles the detectors swap places.** On LFW ArcFace's detector missed 11 photos and
  YuNet none; on CPLFW ArcFace's misses 94 (1.6 %) and YuNet 33. Counting those lost pairs
  as rejections changes ArcFace's FRR noticeably (15.5 % to 17.8 %), which is why both
  numbers are reported.
- **The gap between the engines widens with pose.** On the 5803 CPLFW pairs both engines
  scored, SFace's EER is higher by 11.8 percentage points (11.0 to 12.9), against 0.5 on
  LFW.

Limits: CPLFW changes impostors as well as pose; no pose angle per pair is available, so
error cannot be plotted against yaw; one run per engine; photos are the authors' 250 x 250
crops, padded with black where the original image ended.

Reproduce: download `cplfw.zip` by hand from the
[CPLFW page](http://www.whdeng.cn/CPLFW/index.html) into `data/cplfw/` (it is shared via
Google Drive and Baidu Pan); the code verifies its SHA-256 and extracts only the photos and
the pair list. Then:

```bash
python experiments/lfw_verification.py --dataset cplfw
python experiments/lfw_verification.py --dataset cplfw --engine opencv-sface
python experiments/compare_engines.py
```

## Results: two engines compared

All three experiments also run on a second, independent engine: **SFace** with the
**YuNet** detector from the OpenCV model zoo. It is a lightweight MobileFaceNet-sized
model (128-D embeddings) that needs nothing but OpenCV; its weights are under permissive
licences (MIT and Apache 2.0). Any experiment takes `--engine opencv-sface`, and a comparison script puts
the two engines side by side; 1:1 differences are measured on the 5983 pairs both engines
could score, with a paired bootstrap.

![ArcFace and SFace: DET curves on LFW and CPLFW, missed matches in 1:N search, robustness to defects](docs/img/engine_comparison.png)

| | ArcFace (`buffalo_l`) | SFace (OpenCV) | SFace minus ArcFace, 95 % paired CI |
|---|---|---|---|
| LFW 10-fold accuracy | 99.82 % ± 0.19 | 99.35 % ± 0.37 ([model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) lists 99.40 %) | |
| EER, common pairs | 0.30 % | 0.80 % | **+0.50 pp** (+0.27 to +0.74) |
| FRR at FAR 0.1 %, common pairs | 0.30 % | 1.51 % | **+1.20 pp** (+0.57 to +2.28) |
| CPLFW (head pose) 10-fold accuracy | 96.31 % ± 0.96 | 85.10 % ± 1.70 | |
| CPLFW EER, common pairs | 4.58 % | 16.40 % | **+11.8 pp** (+11.0 to +12.9) |
| Photos without a detected face (of 7701) | 11 | **0** | |
| Missed matches at FPIR 1 %, N = 100 | 0.56 % | 2.40 % | |
| Missed matches at FPIR 1 %, N = 1000 | 0.78 % | **5.11 %** | |
| Missed matches at FPIR 1 %, N = 3000 | 1.06 % | **8.03 %** | |
| Defects that significantly raise EER | 3 of 16 | **9 of 16** | |
| Worst defect | blur 15 px: EER 1.14 % | rotation 30 deg: EER 8.27 % | |
| Embedding speed on this laptop's CPU, rough, from run logs | about 4 photos/s | about 80 photos/s | |

All numbers are in [`engine_comparison/summary.json`](results/engine_comparison/summary.json)
and in each engine's own result folders.

What the comparison says:

- **A small gap in 1:1 becomes a large gap in 1:N.** On LFW the two engines differ by
  half a percentage point of EER. In a 1000-person watchlist with false alarms held at 1 %,
  SFace misses 5.1 % of enrolled people against 0.8 % for ArcFace, more than six times as
  many, and the gap widens with the gallery (four times at N = 100, nearly eight at N = 3000). A 1:1 benchmark alone would badly understate the
  difference for a search product.
- **The lighter model is far less robust.** Nine of the sixteen defects significantly
  raise SFace's EER, against three for ArcFace. A 30-degree in-plane tilt, harmless for
  ArcFace, raises SFace's EER from 0.80 % to 8.27 %, and at the clean threshold it
  rejects 18.8 % of genuine pairs.
- **The tilt problem is the detector's landmarks, not the recogniser.** A diagnostic on
  300 LFW photos embeds each tilted photo twice: aligned by YuNet's own landmarks, and by
  the clean photo's landmarks rotated exactly. With exact landmarks the embedding stays at
  cosine 0.997 to 0.998 of the clean one at every angle, so SFace itself copes with tilt.
  YuNet's landmarks drift by 4, 7 and 11 px on average at 10, 20 and 30 degrees, and the
  cosine with its own landmarks falls to 0.92, 0.79 and 0.59. The fix would be a better
  landmark detector, not a different recogniser
  ([`sface_rotation_diagnostic.json`](results/engine_comparison/sface_rotation_diagnostic.json)).
- **Finding the face is not the same as describing it well.** YuNet finds a face in every
  clean LFW photo, and under strong noise (sigma 25) it loses far fewer probes than
  ArcFace's detector (47 against 211), yet the SFace pipeline still ends up worse under
  that defect (EER 4.57 % against 0.49 %). Under double overexposure YuNet loses slightly
  more (34 against 27).
- **The trade-off is speed.** SFace embeds photos about 20 times faster on the same CPU.
  For a phone or a door camera with a small gallery and controlled capture it may be
  enough; for a large watchlist or uncontrolled cameras the numbers above favour ArcFace.

Limits: one run per engine on one dataset; per-defect EERs exclude pairs lost to the
detector, so the two engines are scored on slightly different pairs there (the FRR
counting lost pairs is in each `summary.json`); rotated photos get black corners, which may
affect the two detectors differently; speeds are rough figures from the experiment logs on
one laptop CPU (both engines use several threads), not a controlled benchmark;
the fixed thresholds in Experiment 2's tables were chosen for ArcFace, so the engines are
compared at the threshold each needs for FPIR 1 % instead.

Reproduce (after Experiments 1 to 3 for ArcFace; SFace runs take about 25 minutes in total):

```bash
python experiments/lfw_verification.py --engine opencv-sface
python experiments/lfw_gallery_size.py --engine opencv-sface
python experiments/lfw_robustness.py --engine opencv-sface
python experiments/compare_engines.py
python experiments/sface_rotation_diagnostic.py
```

## Results: choosing a threshold for the deployment

The experiments above report error rates; a deployment needs one number, the threshold.
The right one depends on which error the deployment cannot afford, so this report
fixes that error and reads off what the other one costs, for three typical uses:

| Deployment | Search | Error that is fixed | Cost that follows |
|---|---|---|---|
| **Access control**: a turnstile checks a pass against its owner's photo | 1:1 | strangers let in: FMR at most 0.01 % (1 in 10 000) | owners rejected (FNMR) |
| **Watchlist screening**: every passer-by is searched against 1000 wanted people | 1:N | false alarms a guard must check: FPIR 1 % or 0.1 % | wanted people missed (FNIR) |
| **Targeted search**: an investigator searches one photo against everyone and reviews a candidate list | 1:N | suspect not on the list: at most 1 % of searches | length of the list to review |

It uses every LFW photo (cached by Experiment 2) and both engines. Each person gets one
random enrolment photo and, if they have two or more photos, one random probe photo.
The 80 people in Experiment 2's 40 suspicious pairs of names (19 confirmed as one person
under two names, 21 not reviewed; twins and siblings are kept) are left out, and the
watchlist is also run with the labels as published, on the same photos, to show why.
For ArcFace that leaves 5667 people and 1651 probes (SFace, which finds a face for two
more people: 5669 and 1655), which gives 16 million impostor comparisons for access
control, 20 random watchlists of 1000 people searched by the other 4667 people each
(93 340 searches by passers-by), and a search of every probe against everyone. Every
interval resamples people and re-derives the threshold in each resample, so it includes
the uncertainty of the threshold itself. To turn FPIR into a workload, a station with
50 000 passers-by a day is assumed.

Which photo of a person is enrolled also matters, so the whole analysis was repeated for
five random choices of photos. The table shows the first choice with its 95 % interval
over people, and then the range over all five.

![Threshold choice: access control, watchlist screening and targeted search for both engines](docs/img/threshold_scenarios.png)

| Deployment and rule | ArcFace threshold | ArcFace cost (95 % CI) | over 5 photo choices | SFace threshold | SFace cost (95 % CI) | over 5 photo choices |
|---|---|---|---|---|---|---|
| Access control, FMR 0.01 % | 0.253 | FNMR **0.18 %** (0.00 to 0.43) | 0.18 to 0.36 % | 0.413 | FNMR **1.81 %** (1.20 to 2.51) | 1.81 to 2.24 % |
| Watchlist of 1000, FPIR 1 % (500 alarms a day) | 0.305 | FNIR **0.31 %** (0.09 to 0.58) | 0.31 to 0.52 % | 0.458 | FNIR **3.68 %** (2.68 to 4.74) | 3.68 to 4.86 % |
| Watchlist of 1000, FPIR 0.1 % (50 alarms a day) | 0.358 | FNIR **0.31 %** (0.09 to 0.60) | 0.31 to 0.77 % | 0.507 | FNIR **7.58 %** (5.82 to 9.61) | 7.58 to 9.18 % |
| same, labels as published | 0.693 | FNIR 53 % (25 to 67) | 52 to 59 % | 0.705 | FNIR 63 % (31 to 85) | 54 to 70 % |
| Targeted search, miss at most 1 %: candidates per search, median | 0.409 | **1** (1 to 1) | 1 | 0.370 | **4** (2 to 13) | 3 to 7 |
| same, 95th percentile of the list | | 1 (1 to 1) | 1 | | 11 (5 to 32) | 9 to 18 |

The search also gives the classic rank statistics: the true identity is first in
99.5 to 99.8 % of ArcFace searches and 97.6 to 97.9 % of SFace searches, and within the
top ten in 99.7 to 99.9 % and 99.1 to 99.3 % (ranges over the five photo choices). The
first choice is in [`table.csv`](results/threshold_scenarios/table.csv) and
[`summary.json`](results/threshold_scenarios/summary.json), all five in
[`photo_choices.csv`](results/threshold_scenarios/photo_choices.csv).

What the numbers say:

- **A threshold belongs to a deployment and an engine, not to a model card.** For ArcFace
  the three rules give thresholds from 0.25 to 0.41. The same rule gives very different
  thresholds for the two engines: FMR 0.01 % needs 0.253 for ArcFace and 0.413 for SFace,
  because SFace gives pairs of different people higher cosine scores. Copying a threshold
  from one engine, or from one deployment, to another silently changes both error rates.
- **Screening is stricter than access control.** A list of only 1000 people, at a
  modest 50 alarms a day, needs a higher ArcFace threshold (0.36 to 0.38 over the photo
  choices) than a turnstile that accepts one stranger in 10 000 (0.25), because every
  passer-by is compared with all 1000 wanted people at once. ArcFace still misses under
  1 % of wanted people there; SFace misses 8 to 9 %.
- **At low alarm rates the reference data, not the model, sets the threshold.** With
  LFW's labels as published, about 40 pairs of names that are, or are suspected to be,
  one person raise an alarm whenever one name is on the list and the other passes by.
  Below about 0.3 % FPIR they use up the whole alarm budget, the threshold jumps to
  about 0.7, and both engines miss more than half of the wanted people. In a real system
  this is the cost of duplicates in the watchlist or the enrolment database:
  deduplication is part of choosing the threshold.
- **In a search, a weaker engine costs reviewer time rather than misses.** Both engines
  can keep misses at 1 %, but an investigator using SFace reviews a median of 3 to 7
  candidates per search instead of 1, and up to 9 to 18 in the worst 5 % of searches.
- **For ArcFace, a 1 % miss rate in search is lenient.** Only 1 % of its genuine scores
  fall below about 0.41, so that rule allows a threshold stricter than the access-control
  one and lists of a single candidate. A real investigation would set a stricter miss
  target, which this data (1651 searches) cannot measure well below about 0.5 %.

Limits: LFW is a public dataset of celebrities photographed by the press, not passers-by
under a station camera, so the absolute rates are optimistic and the relative ones are
the lesson; one enrolment photo per person and no repeated attempts at the turnstile;
the choice of photos moves several results by about as much as their intervals, so the
ranges over five choices are the safer reading; the 50 000 passers-by a day are an
illustration, and the rate per search is the result; the 21 unreviewed pairs left out
may include genuine look-alikes, which would make the cleaned rates slightly
optimistic; the watchlist numbers with labels as published agree with Experiment 2
(FNIR at FPIR 1 %, N = 1000: 0.42 to 0.82 % here and 0.78 % there for ArcFace, 4.80 to
5.83 % and 5.11 % for SFace).

Reproduce (after Experiment 2 for both engines; a few minutes per photo choice):

```bash
python experiments/threshold_scenarios.py
python experiments/threshold_scenarios.py --seed 1 --out-dir results/threshold_scenarios/seed1  # other photo choices
```

## Installation

```bash
git clone https://github.com/marrxse/face-verification-benchmark.git
cd face-verification-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                # metrics, plots, tests
pip install -e ".[dev,insightface]"    # plus the ArcFace and SFace engines for experiments
```

## Quick start

### Evaluate any system from the command line

Run any system, open or commercial, on pairs of photos and save one row per
comparison: `genuine` (1 for the same person, 0 for different people) and `score`
(higher means more similar; leave it empty when the system found no face). Here it runs on
the published ArcFace scores from Experiment 1:

```bash
fvbench evaluate results/lfw_insightface-buffalo_l/scores.csv --far 0.001 --out report
```

```text
scores
  comparisons: 2989 genuine, 2994 impostor (not scored: 11 genuine, 6 impostor)
  EER  0.301%  95 % CI 0.134% to 0.468%  threshold 0.1822
  AUC  0.99939  95 % CI 0.99875 to 0.99985
  FRR at FAR 0.100%: 0.301%  95 % CI 0.134% to 0.502%  threshold 0.2286  (unreliable: the FAR budget allows only about 3 impostor scores)
results written to report
```

Several files are compared side by side on one DET plot; `--out` also writes a
`summary.json` per file, including FRR with the unscored genuine pairs counted as
rejections. The warning appears when the FAR target leaves fewer than ten impostor
scores beyond the threshold, as here: 3000 impostor pairs cannot measure FAR 0.1 %
reliably. The same works without installing Python, in Docker:

```bash
docker build -t fvbench .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" fvbench evaluate scores.csv --out report
```

### From Python

![Standard plots on synthetic scores](docs/img/synthetic_demo.png)

*The four standard plots on synthetic scores (not a real model), drawn by
[`examples/synthetic_demo.py`](examples/synthetic_demo.py).*

```python
import numpy as np
from fvbench import ScoreSet, bootstrap_ci, eer, frr_at_far, operating_point, roc_auc

rng = np.random.default_rng(0)
scores = ScoreSet(
    genuine=rng.normal(0.85, 0.08, size=1000),  # same-person comparisons
    impostor=rng.normal(0.35, 0.12, size=1000),  # different-person comparisons
)

point = eer(scores)
print(f"EER = {point.far:.2%} at threshold {point.threshold:.3f}")
# EER = 0.70% at threshold 0.640

strict = frr_at_far(scores, target_far=0.001)
print(f"FRR at FAR <= 0.1 %: {strict.frr:.2%} (threshold {strict.threshold:.3f})")
# FRR at FAR <= 0.1 %: 2.10% (threshold 0.695)

ci = bootstrap_ci(scores, roc_auc, n_resamples=1000, seed=0)
print(f"AUC = {ci.estimate:.4f}, 95 % CI [{ci.low:.4f}, {ci.high:.4f}]")
# AUC = 0.9998, 95 % CI [0.9995, 0.9999]
```

Plots draw on any matplotlib axes and return them:

```python
import matplotlib.pyplot as plt
from fvbench.plotting import plot_det, plot_error_rates

fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
plot_error_rates(scores, ax=left)
plot_det({"My system": scores}, ax=right)
fig.savefig("evaluation.png", dpi=150)
```

## Conventions

| Term | Meaning |
|------|---------|
| Genuine comparison | Two images of the same person |
| Impostor comparison | Two images of different people |
| Decision rule | Higher score means more similar; accept when `score >= threshold` |
| FAR | Share of impostor comparisons accepted (FMR in ISO/IEC 19795-1) |
| FRR | Share of genuine comparisons rejected (FNMR in ISO/IEC 19795-1) |
| EER | Error rate at the threshold where FAR equals FRR, interpolated between operating points |
| FPIR | 1:N search: share of searches by non-enrolled people that raise a false alarm |
| FNIR | 1:N search: share of searches by enrolled people not returned first at or above the threshold |

## What is implemented

| Function | Purpose |
|----------|---------|
| `ScoreSet` | Validated, immutable container for genuine and impostor scores |
| `error_rates`, `det_curve` | FAR and FRR at chosen thresholds or at every operating point |
| `eer` | Equal error rate with interpolation |
| `roc_auc` | Exact AUC (Mann-Whitney statistic, ties count as one half) |
| `frr_at_far`, `operating_point` | Accuracy at a fixed FAR budget or a fixed threshold |
| `bootstrap_ci` | Percentile bootstrap confidence interval for any metric |
| `expected_identification_far` | Theoretical 1:N false-alarm rate, `1 - (1 - FAR_1)^N` |
| `plotting.plot_error_rates` | FAR and FRR against the threshold, EER marked |
| `plotting.plot_det` | DET curves on probit axes for comparing systems |
| `plotting.plot_roc` | ROC curves on a log FAR axis, AUC in the legend |
| `plotting.plot_score_distributions` | Genuine and impostor score histograms with an optional threshold |
| `engines.FaceEngine` | Interface for any engine: image in, embedding (or `None` if no face) out |
| `engines.insightface_engine.ArcFaceEngine` | InsightFace detection, alignment and ArcFace embedding |
| `engines.opencv_engine.SFaceEngine` | OpenCV YuNet detection, landmark alignment and SFace embedding |
| `engines.registry.create_engine` | Any engine by name, so every experiment runs with `--engine` |
| `datasets.lfw` | Checksum-verified LFW download and the View 2 pair protocol |
| `datasets.cplfw` | Cross-Pose LFW: checksum check, safe extraction and the 10-fold pair protocol |
| `experiments.verification` | Embed images once, score pairs, report failures to acquire |
| `protocols.kfold_accuracy` | LFW-style 10-fold accuracy with thresholds tuned on held-out folds |
| `degradations` | Rotation, resolution, overexposure, noise, JPEG and motion blur at set strengths |
| `paired_bootstrap_difference` | Interval for the change in any metric between two conditions on the same pairs |
| `cluster_bootstrap_proportion` | Interval for a rate such as FPIR when the same people are searched many times |
| `cli` (`fvbench evaluate`) | EER, AUC and FRR at FAR with intervals for CSV score files of any system, a DET plot, warnings for unreliable FAR targets |
| `identification` | Open-set 1:N search: FPIR, FNIR, best score for every gallery size, mate rank and CMC, thresholds for a target false-alarm or miss rate (optionally weighted, for bootstrap resamples) |

## Roadmap

- [x] Metrics core: FAR/FRR, DET, EER, AUC, FRR@FAR, bootstrap CI, FAR(N) model
- [x] Tooling: tests with property-based checks, strict typing, linting, CI, secret scanning
- [ ] Sanity checks: warn on degenerate or suspicious score distributions
- [x] Plots: FAR/FRR vs threshold, DET on probit axes, ROC, score distributions
- [x] Engine interface and InsightFace ArcFace adapter
- [x] Second engine: OpenCV YuNet + SFace, compared with ArcFace on every experiment
- [ ] More engines: FaceNet, generic REST API adapter
- [x] LFW download and View 2 protocol
- [ ] CFP-FP protocol (frontal vs profile)
- [x] Experiment 1: verification accuracy on LFW with confidence intervals
- [x] Experiment 2: false alarms vs gallery size, empirical vs theoretical
- [x] Experiment 3: robustness to 16 image defects with paired confidence intervals
- [x] Head pose via Cross-Pose LFW, both engines
- [x] Command-line interface: evaluate any system's scores from a CSV file
- [ ] YAML experiment configs
- [x] Results report: threshold choice for access control, watchlist screening and targeted search
- [x] Docker image for the command line, built and run in CI

## Data and privacy

Face images are personal data. This repository contains **no images, no credentials
and no access tokens**: datasets are downloaded by the user from their official sources (CPLFW by hand,
then verified by checksum),
API keys are read from environment variables, and `.gitignore` plus a secret scanner
in CI and pre-commit keep them out of version control.

**Model licence.** The InsightFace code is MIT licensed, but its pretrained model packs,
including `buffalo_l`, are released for non-commercial research only. They are downloaded
to `~/.insightface` on first use and are not redistributed here. The OpenCV zoo weights
(YuNet: MIT, SFace: Apache 2.0) are downloaded on first use to `~/.cache/fvbench/models`,
verified by SHA-256, and not redistributed either.

## Development

```bash
pre-commit install   # format, lint, type-check and scan for secrets on every commit
pytest               # tests with coverage (fails below 90 %)
ruff check . && mypy # lint and strict type check
```

## License

[MIT](LICENSE)
