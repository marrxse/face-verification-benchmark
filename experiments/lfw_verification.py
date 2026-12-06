"""Experiment 1: verification accuracy of a face engine on LFW or Cross-Pose LFW.

Prepares the dataset (checksum-verified), embeds every protocol image with the
chosen engine, scores the 6000 pairs of the 10-fold protocol and writes:

* ``results/<dataset>_<engine>/summary.json``: metrics with 95 % bootstrap intervals
* ``results/<dataset>_<engine>/scores.csv``: one row per pair, for re-analysis
* ``docs/img/<dataset>_<engine>.png``: the four standard plots

``--dataset cplfw`` runs the same protocol on CPLFW, whose genuine pairs differ
in head pose; its archive has to be downloaded by hand first (see
``fvbench.datasets.cplfw``).

Embeddings are cached in ``results/raw/`` (git-ignored), so re-runs only
recompute metrics. Run from the repository root:

    python experiments/lfw_verification.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

from fvbench import ScoreSet, bootstrap_ci, eer, frr_at_far, roc_auc
from fvbench.datasets.cplfw import prepare_cplfw
from fvbench.datasets.lfw import Pair, prepare_lfw
from fvbench.engines import FaceEngine
from fvbench.engines.base import Embedding
from fvbench.engines.registry import DEFAULT_ENGINE, ENGINE_NAMES, create_engine, engine_label
from fvbench.experiments.verification import (
    VerificationResult,
    embed_images,
    load_embeddings,
    save_embeddings,
    score_pairs,
)
from fvbench.plotting import plot_det, plot_error_rates, plot_roc, plot_score_distributions
from fvbench.protocols import kfold_accuracy


@dataclass(frozen=True)
class Dataset:
    """A pair protocol: how to prepare it and where its images live under the data dir."""

    title: str
    description: str
    images: str
    prepare: Callable[[Path], list[Pair]]


DATASETS = {
    "lfw": Dataset("LFW", "LFW View 2 (pairs.txt, 10 folds)", "lfw", prepare_lfw),
    "cplfw": Dataset(
        "CPLFW",
        "Cross-Pose LFW (pairs_CPLFW.txt, 10 folds with LFW's identities)",
        "cplfw/images",
        prepare_cplfw,
    ),
}

FAR_TARGETS = (0.01, 0.001)
PROGRESS_EVERY = 250
HARDEST_SHOWN = 5


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _embeddings(pairs: list[Pair], engine: FaceEngine, cache: Path) -> dict[Path, Embedding | None]:
    if cache.exists():
        embeddings, cached_engine = load_embeddings(cache)
        needed = {path for pair in pairs for path in (pair.image_a, pair.image_b)}
        if cached_engine == engine.name and needed <= embeddings.keys():
            print(f"Using cached embeddings from {cache}")
            return embeddings

    started = time.monotonic()

    def report(done: int, total: int) -> None:
        if done % PROGRESS_EVERY == 0 or done == total:
            rate = done / (time.monotonic() - started)
            print(f"  embedded {done}/{total} images ({rate:.1f}/s)", flush=True)

    images = [path for pair in pairs for path in (pair.image_a, pair.image_b)]
    embeddings = embed_images(images, engine, progress=report)
    save_embeddings(cache, embeddings, engine_name=engine.name)
    return embeddings


def _interval(scores: ScoreSet, statistic: Any, n_resamples: int, seed: int) -> dict[str, float]:
    ci = bootstrap_ci(scores, statistic, n_resamples=n_resamples, seed=seed)
    return {"estimate": ci.estimate, "ci95_low": ci.low, "ci95_high": ci.high}


def summarise(
    result: VerificationResult, image_root: Path, n_resamples: int, seed: int
) -> dict[str, Any]:
    """All headline numbers of the experiment as a JSON-ready dictionary."""
    scores = result.pairs.score_set()
    point = eer(scores)
    kfold = kfold_accuracy(result.pairs)
    return {
        "pairs": {
            "protocol": int(result.pairs.scores.size + len(result.failed_pairs)),
            "scored_genuine": int(scores.genuine.size),
            "scored_impostor": int(scores.impostor.size),
            "failed_to_acquire": [
                [_relative(p.image_a, image_root), _relative(p.image_b, image_root), p.genuine]
                for p in result.failed_pairs
            ],
            "failure_rate": result.failure_rate,
        },
        "eer": {
            **_interval(scores, lambda s: eer(s).far, n_resamples, seed),
            "threshold": point.threshold,
        },
        "auc": _interval(scores, roc_auc, n_resamples, seed),
        "frr_at_far": {
            f"{target:g}": {
                **_interval(scores, lambda s, t=target: frr_at_far(s, t).frr, n_resamples, seed),
                "threshold": frr_at_far(scores, target).threshold,
            }
            for target in FAR_TARGETS
        },
        "lfw_10fold_accuracy": {
            "mean": kfold.mean,
            "std": kfold.std,
            "per_fold": list(kfold.fold_accuracies),
        },
        "far_resolution": 1 / scores.impostor.size,
        "bootstrap": {"resamples": n_resamples, "seed": seed},
    }


def hardest_pairs(
    pairs: list[Pair], result: VerificationResult, image_root: Path
) -> dict[str, list[dict[str, Any]]]:
    """Lowest-scoring genuine and highest-scoring impostor pairs, for error analysis."""
    failed = set(result.failed_pairs)
    scored = [p for p in pairs if p not in failed]
    rows: list[dict[str, Any]] = [
        {
            "a": _relative(p.image_a, image_root),
            "b": _relative(p.image_b, image_root),
            "score": float(s),
        }
        for p, s in zip(scored, result.pairs.scores, strict=True)
    ]
    genuine = [row for row, p in zip(rows, scored, strict=True) if p.genuine]
    impostor = [row for row, p in zip(rows, scored, strict=True) if not p.genuine]
    return {
        "lowest_genuine": sorted(genuine, key=lambda row: row["score"])[:HARDEST_SHOWN],
        "highest_impostor": sorted(impostor, key=lambda row: -row["score"])[:HARDEST_SHOWN],
    }


def write_scores(
    path: Path, pairs: list[Pair], result: VerificationResult, image_root: Path
) -> None:
    """One CSV row per protocol pair; failed pairs have an empty score."""
    failed = set(result.failed_pairs)
    scores = iter(result.pairs.scores)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fold", "genuine", "image_a", "image_b", "score"])
        for pair in pairs:
            score = "" if pair in failed else f"{next(scores):.6f}"
            writer.writerow(
                [
                    pair.fold,
                    int(pair.genuine),
                    _relative(pair.image_a, image_root),
                    _relative(pair.image_b, image_root),
                    score,
                ]
            )


def plot(scores: ScoreSet, title: str, path: Path) -> None:
    """Save the four standard plots in one figure."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    plot_error_rates(scores, ax=axes[0, 0])
    plot_score_distributions(scores, threshold=eer(scores).threshold, ax=axes[0, 1])
    plot_det({title: scores}, ax=axes[1, 0])
    plot_roc({title: scores}, ax=axes[1, 1])
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    """Run the experiment end to end."""
    parser = argparse.ArgumentParser(description="Face engine accuracy on LFW or CPLFW")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="lfw")
    parser.add_argument("--data-dir", type=Path, default=None, help="default: data/<dataset>")
    parser.add_argument("--engine", choices=ENGINE_NAMES, default=DEFAULT_ENGINE)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    engine = create_engine(args.engine)
    dataset = DATASETS[args.dataset]
    data_dir = args.data_dir or Path("data") / args.dataset
    tag = f"{args.dataset}_{engine.name}"
    pairs = dataset.prepare(data_dir)
    image_root = data_dir / dataset.images
    print(f"{len(pairs)} protocol pairs")

    embeddings = _embeddings(pairs, engine, Path("results/raw") / f"{tag}_embeddings.npz")
    result = score_pairs(pairs, embeddings)

    out_dir = Path("results") / tag
    summary = {
        "engine": engine.name,
        "dataset": dataset.description,
        "images": {
            "embedded": len(embeddings),
            "no_face_detected": sorted(
                _relative(path, image_root) for path, vector in embeddings.items() if vector is None
            ),
        },
        **summarise(result, image_root, args.bootstrap, args.seed),
        "hardest_pairs": hardest_pairs(pairs, result, image_root),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_scores(out_dir / "scores.csv", pairs, result, image_root)
    plot(
        result.pairs.score_set(),
        f"{engine_label(engine.name)} on {dataset.title}",
        Path("docs/img") / f"{tag}.png",
    )

    print(
        json.dumps(
            {k: summary[k] for k in ("pairs", "eer", "auc", "lfw_10fold_accuracy")}, indent=2
        )
    )
    print(f"Results written to {out_dir}")


if __name__ == "__main__":
    main()
