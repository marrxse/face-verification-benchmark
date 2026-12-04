"""Render the four standard plots for two synthetic systems.

The scores are drawn from normal distributions, not produced by a real face
recognition model: the point is to show what the plots look like and how two
systems compare. Run from the repository root:

    python examples/synthetic_demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from fvbench import ScoreSet, eer
from fvbench.plotting import plot_det, plot_error_rates, plot_roc, plot_score_distributions

SAMPLES_PER_CLASS = 5000
SEED = 42


def make_systems(rng: np.random.Generator) -> dict[str, ScoreSet]:
    """Two systems that differ in how well they separate genuine from impostor scores."""

    def draw(mean: float, std: float) -> np.ndarray:
        return np.clip(rng.normal(mean, std, SAMPLES_PER_CLASS), 0.0, 1.0)

    return {
        "Strong system": ScoreSet(
            genuine=draw(0.85, 0.07),
            impostor=draw(0.35, 0.11),
        ),
        "Weaker system": ScoreSet(
            genuine=draw(0.75, 0.10),
            impostor=draw(0.40, 0.12),
        ),
    }


def main() -> None:
    """Draw the figure and save it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("docs/img/synthetic_demo.png"))
    args = parser.parse_args()

    systems = make_systems(np.random.default_rng(SEED))
    strong = systems["Strong system"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plot_error_rates(strong, ax=axes[0, 0])
    plot_score_distributions(strong, threshold=eer(strong).threshold, ax=axes[0, 1])
    plot_det(systems, ax=axes[1, 0])
    plot_roc(systems, ax=axes[1, 1])
    fig.suptitle("fvbench on synthetic scores (not a real model)", fontsize=14)
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
