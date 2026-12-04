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

> **Status:** early development. Metrics and plots are done and fully tested;
> engines, datasets and experiments are in progress (see the [roadmap](#roadmap)).

![Standard plots on synthetic scores](docs/img/synthetic_demo.png)

*The four standard plots, drawn on synthetic scores (not a real model) by
[`examples/synthetic_demo.py`](examples/synthetic_demo.py).*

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

## Installation

```bash
git clone https://github.com/marrxse/face-verification-benchmark.git
cd face-verification-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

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

## Roadmap

- [x] Metrics core: FAR/FRR, DET, EER, AUC, FRR@FAR, bootstrap CI, FAR(N) model
- [x] Tooling: tests with property-based checks, strict typing, linting, CI, secret scanning
- [ ] Sanity checks: warn on degenerate or suspicious score distributions
- [x] Plots: FAR/FRR vs threshold, DET on probit axes, ROC, score distributions
- [ ] Engine interface and adapters: InsightFace ArcFace (ONNX), FaceNet, generic REST API
- [ ] Dataset loaders and protocols: LFW, CFP-FP (frontal vs profile)
- [ ] Experiment 1: verification accuracy with confidence intervals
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

## Development

```bash
pre-commit install   # format, lint, type-check and scan for secrets on every commit
pytest               # tests with coverage (fails below 90 %)
ruff check . && mypy # lint and strict type check
```

## License

[MIT](LICENSE)
