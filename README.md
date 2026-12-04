# fvbench: face verification benchmark

[![CI](https://github.com/marrxse/face-verification-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/marrxse/face-verification-benchmark/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A reproducible toolkit for measuring **how well a face recognition system actually works**:
error rates across thresholds, the uncertainty of those numbers, how false alarms grow
with the size of the watchlist, and how image defects (compression, glare, noise, pose)
erode accuracy.

The goal is an engine-agnostic benchmark: open models (ArcFace, FaceNet) and vendor REST APIs
behind one interface, evaluated on public datasets so that every published number can be reproduced.

> **Status:** active development. Metrics, plots, the ArcFace engine and the LFW protocol
> are done and fully tested; more engines, datasets and experiments follow
> (see the [roadmap](#roadmap)).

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
  images (listed in `summary.json`), which removes 17 pairs. Published LFW numbers use pre-
  aligned crops, where detection cannot fail, so they skip this step.
- **FAR targets have a resolution limit.** With 2994 impostor pairs the smallest non-zero FAR
  is 0.033 %, so "FRR at FAR = 0.1 %" allows at most 2 impostor pairs above the threshold.

Reproduce on a laptop CPU, no GPU needed (the first run downloads about 180 MB of LFW images
and the model weights; embeddings are cached, so re-runs only recompute metrics):

```bash
pip install -e ".[dev,insightface]"
python experiments/lfw_verification.py
```

Per-pair scores are in [`scores.csv`](results/lfw_insightface-buffalo_l/scores.csv).

## Installation

```bash
git clone https://github.com/marrxse/face-verification-benchmark.git
cd face-verification-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                # metrics, plots, tests
pip install -e ".[dev,insightface]"    # plus the ArcFace engine for experiments
```

## Quick start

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
| `datasets.lfw` | Checksum-verified LFW download and the View 2 pair protocol |
| `experiments.verification` | Embed images once, score pairs, report failures to acquire |
| `protocols.kfold_accuracy` | LFW-style 10-fold accuracy with thresholds tuned on held-out folds |

## Roadmap

- [x] Metrics core: FAR/FRR, DET, EER, AUC, FRR@FAR, bootstrap CI, FAR(N) model
- [x] Tooling: tests with property-based checks, strict typing, linting, CI, secret scanning
- [ ] Sanity checks: warn on degenerate or suspicious score distributions
- [x] Plots: FAR/FRR vs threshold, DET on probit axes, ROC, score distributions
- [x] Engine interface and InsightFace ArcFace adapter
- [ ] More engines: FaceNet, generic REST API adapter
- [x] LFW download and View 2 protocol
- [ ] CFP-FP protocol (frontal vs profile)
- [x] Experiment 1: verification accuracy on LFW with confidence intervals
- [ ] Experiment 2: false alarms vs gallery size, empirical vs theoretical
- [ ] Experiment 3: robustness to defects (rotation, resolution, glare, noise, JPEG, blur, head pose)
- [ ] Command-line interface and YAML experiment configs
- [ ] Results report: threshold choice for access control, watchlist screening and targeted search
- [ ] Docker image for one-command reproduction

## Data and privacy

Face images are personal data. This repository contains **no images, no credentials
and no access tokens**: datasets are downloaded by the user from their official sources,
API keys are read from environment variables, and `.gitignore` plus a secret scanner
in CI and pre-commit keep them out of version control.

**Model licence.** The InsightFace code is MIT licensed, but its pretrained model packs,
including `buffalo_l`, are released for non-commercial research only. They are downloaded
to `~/.insightface` on first use and are not redistributed here.

## Development

```bash
pre-commit install   # format, lint, type-check and scan for secrets on every commit
pytest               # tests with coverage (fails below 90 %)
ruff check . && mypy # lint and strict type check
```

## License

[MIT](LICENSE)
