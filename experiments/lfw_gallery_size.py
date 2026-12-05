"""Experiment 2: how false alarms grow with gallery size in a 1:N search.

Uses every LFW image (13 233 photos of 5 749 people). In each of ``--repeats``
random draws:

* 1000 people are set aside as **non-mated probes** (one photo each): they are
  never enrolled, so any alarm they raise is a false positive;
* the other people form one shuffled gallery (one enrolment photo each);
  galleries of 1, 3, 10, ... 3000 people are its prefixes;
* enrolled people with a second photo give **mated probes**.

For each gallery size the script measures FPIR (false alarm rate of a search)
at fixed thresholds and compares it with the independence model
``1 - (1 - FMR) ** N``, where FMR is measured on the very same non-mated
comparisons. It also finds the threshold that keeps FPIR at 1 % and the FNIR
(missed mates) that this threshold costs. Writes:

* ``results/lfw_gallery_size_<engine>/summary.json`` and ``table.csv``
* ``docs/img/lfw_gallery_size_<engine>.png``

Embeddings of all LFW images are cached in ``results/raw/`` and reuse the
Experiment 1 cache. Run from the repository root:

    python experiments/lfw_gallery_size.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.lines import Line2D

from fvbench import expected_identification_far
from fvbench.datasets.lfw import prepare_lfw
from fvbench.engines.base import Embedding
from fvbench.engines.insightface_engine import ArcFaceEngine
from fvbench.experiments.verification import embed_images, load_embeddings, save_embeddings
from fvbench.identification import (
    best_other_running_max,
    false_negative_identification_rate,
    rate_at_or_above,
    running_max,
    threshold_for_rate,
)
from fvbench.statistics import wilson_interval

GALLERY_SIZES = (1, 3, 10, 30, 100, 300, 1000, 3000)
NONMATED_PEOPLE = 1000
FPIR_TARGET = 0.01
MIN_MATED_PLOTTED = 300  # fewer mated probes give an FNIR too noisy to plot
STRICTER_THRESHOLDS = (0.25, 0.30, 0.35)
CHECKPOINT_EVERY = 500
BOOTSTRAP = 1000
SUSPICIOUS_SCORE = 0.5  # far above the impostor tail: almost surely the same face
# Sequential blue, light to dark = lenient to strict threshold.
THRESHOLD_COLOURS = ("#84b9f3", "#519ced", "#2370cd", "#0f4a96")
SINGLE_COLOUR = "#257de0"

Matrix = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Person:
    """One identity and the unit-length embeddings of its photos with a detected face."""

    name: str
    vectors: Matrix


@dataclass(frozen=True)
class Draw:
    """One random split into non-mated probes, an ordered gallery and mated probes."""

    nonmated: Matrix
    gallery: Matrix
    mated: Matrix
    mate_column: npt.NDArray[np.int64]


@dataclass(frozen=True)
class Threshold:
    """An operating point, labelled for tables and plots."""

    label: str
    value: float


def all_embeddings(
    image_root: Path, engine: ArcFaceEngine, cache: Path
) -> dict[Path, Embedding | None]:
    """Embeddings of every LFW image, computed once with checkpoints and cached."""
    images = sorted(image_root.glob("*/*.jpg"))
    partial = cache.with_suffix(".partial.npz")
    experiment_1 = cache.parent / f"lfw_{engine.name}_embeddings.npz"
    embeddings: dict[Path, Embedding | None] = {}
    for candidate in (cache, partial, experiment_1):
        if candidate.exists():
            cached, engine_name = load_embeddings(candidate)
            if engine_name == engine.name:
                embeddings.update(cached)
    remaining = [path for path in images if path not in embeddings]
    if remaining:
        print(f"{len(images) - len(remaining)} cached, {len(remaining)} to embed", flush=True)
        started = time.monotonic()
        for start in range(0, len(remaining), CHECKPOINT_EVERY):
            chunk = remaining[start : start + CHECKPOINT_EVERY]
            embeddings.update(embed_images(chunk, engine))
            save_embeddings(partial, embeddings, engine_name=engine.name)
            done = start + len(chunk)
            rate = done / (time.monotonic() - started)
            print(f"  {done}/{len(remaining)} images ({rate:.1f}/s)", flush=True)
    if remaining or not cache.exists():
        save_embeddings(cache, {path: embeddings[path] for path in images}, engine_name=engine.name)
        partial.unlink(missing_ok=True)
    return {path: embeddings[path] for path in images}


def people(embeddings: dict[Path, Embedding | None]) -> list[Person]:
    """Group unit-length embeddings by identity (the folder name), skipping faceless photos."""
    grouped: dict[str, list[Embedding]] = defaultdict(list)
    for path, vector in embeddings.items():
        if vector is not None:
            grouped[path.parent.name].append(vector)
    result = []
    for name in sorted(grouped):
        vectors = np.asarray(grouped[name], dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        result.append(Person(name, vectors))
    return result


def suspicious_pairs(population: list[Person]) -> list[dict[str, Any]]:
    """Pairs of *different* identities whose best photo match reaches ``SUSPICIOUS_SCORE``.

    At this level impostor scores are vanishingly rare, so such pairs are
    worth inspecting as possible label errors: one person filed under two
    names, the same file twice, twins.
    """
    vectors = np.concatenate([person.vectors for person in population])
    owner = np.repeat(np.arange(len(population)), [len(p.vectors) for p in population])
    best: dict[tuple[int, int], float] = {}
    for start in range(0, len(vectors), CHECKPOINT_EVERY):
        block = vectors[start : start + CHECKPOINT_EVERY] @ vectors.T
        for row, column in zip(*np.nonzero(block >= SUSPICIOUS_SCORE), strict=True):
            a, b = int(owner[start + row]), int(owner[column])
            if a < b:
                best[(a, b)] = max(best.get((a, b), -1.0), float(block[row, column]))
    return [
        {"identity_a": population[a].name, "identity_b": population[b].name, "best_score": score}
        for (a, b), score in sorted(best.items(), key=lambda item: -item[1])
    ]


def draw(population: list[Person], rng: np.random.Generator, gallery_size: int) -> Draw:
    """Random non-mated probes, a shuffled gallery and its mated probes; identities disjoint."""
    order = rng.permutation(len(population))
    outsiders = [population[i] for i in order[:NONMATED_PEOPLE]]
    enrolled = [population[i] for i in order[NONMATED_PEOPLE : NONMATED_PEOPLE + gallery_size]]
    if len(enrolled) < gallery_size:
        raise ValueError(f"only {len(enrolled)} people left for a gallery of {gallery_size}")
    nonmated = np.stack([p.vectors[rng.integers(len(p.vectors))] for p in outsiders])
    gallery, mated, mate_column = [], [], []
    for column, person in enumerate(enrolled):
        if len(person.vectors) == 1:
            gallery.append(person.vectors[0])
            continue
        enrol, probe = rng.choice(len(person.vectors), size=2, replace=False)
        gallery.append(person.vectors[enrol])
        mated.append(person.vectors[probe])
        mate_column.append(column)
    return Draw(nonmated, np.stack(gallery), np.stack(mated), np.array(mate_column))


@dataclass
class Accumulator:
    """Per-repeat results, pooled over all repeats."""

    nonmated_best: list[npt.NDArray[np.float64]]  # (probes, sizes) per repeat
    mate_scores: list[npt.NDArray[np.float64]]
    best_other: list[npt.NDArray[np.float64]]  # (mated probes, sizes)
    mate_columns: list[npt.NDArray[np.int64]]
    comparisons_at_or_above: npt.NDArray[np.int64]
    comparisons: int = 0


def run_repeat(sample: Draw, thresholds: list[Threshold], acc: Accumulator) -> None:
    """Score one draw and add it to the accumulator."""
    columns = np.array(GALLERY_SIZES) - 1
    nonmated = sample.nonmated @ sample.gallery.T
    acc.nonmated_best.append(running_max(nonmated)[:, columns])
    acc.comparisons += nonmated.size
    cut = np.array([t.value for t in thresholds])
    acc.comparisons_at_or_above += np.round(rate_at_or_above(nonmated, cut) * nonmated.size).astype(
        np.int64
    )

    mated = (sample.mated @ sample.gallery.T).astype(np.float64)
    rows = np.arange(len(sample.mate_column))
    acc.mate_scores.append(mated[rows, sample.mate_column])
    acc.best_other.append(best_other_running_max(mated, sample.mate_column)[:, columns])
    acc.mate_columns.append(sample.mate_column)


def _mated_at(acc: Accumulator, size_index: int) -> tuple[npt.NDArray[np.float64], ...]:
    """Mate and best-other scores of the mated probes enrolled in a gallery of that size."""
    size = GALLERY_SIZES[size_index]
    mate, other = [], []
    for scores, best, columns in zip(
        acc.mate_scores, acc.best_other, acc.mate_columns, strict=True
    ):
        inside = columns < size
        mate.append(scores[inside])
        other.append(best[inside, size_index])
    return np.concatenate(mate), np.concatenate(other)


def _mean_ci(values: list[float], rng: np.random.Generator) -> dict[str, float]:
    """Mean over draws with a 95 % bootstrap interval (draws resampled with replacement)."""
    array = np.asarray(values)
    means = array[rng.integers(0, array.size, size=(BOOTSTRAP, array.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(array.mean()), "ci95_low": float(low), "ci95_high": float(high)}


def analyse(acc: Accumulator, thresholds: list[Threshold], seed: int) -> dict[str, Any]:
    """FPIR vs the independence model, FNIR, and the threshold needed for FPIR = 1 %."""
    rng = np.random.default_rng(seed)
    fmr = acc.comparisons_at_or_above / acc.comparisons
    grid = []
    for k, size in enumerate(GALLERY_SIZES):
        mate, other = _mated_at(acc, k)
        fnir = false_negative_identification_rate(mate, other, [t.value for t in thresholds])
        for t, threshold in enumerate(thresholds):
            per_repeat = [
                float(np.mean(best[:, k] >= threshold.value)) for best in acc.nonmated_best
            ]
            predicted = float(expected_identification_far(float(fmr[t]), size))
            fpir = _mean_ci(per_repeat, rng)
            suspicious = np.mean([np.mean(b[:, k] >= SUSPICIOUS_SCORE) for b in acc.nonmated_best])
            grid.append(
                {
                    "gallery_size": size,
                    "threshold_label": threshold.label,
                    "threshold": threshold.value,
                    "fmr_1to1": float(fmr[t]),
                    "fpir": fpir,
                    "fpir_predicted": predicted,
                    "fpir_ratio_to_predicted": fpir["mean"] / predicted if predicted else None,
                    "fnir": float(fnir[t]),
                    "mated_probes": int(mate.size),
                    "fpir_from_scores_above_suspicious": float(suspicious),
                }
            )

    return {
        "grid": grid,
        "fpir_target": FPIR_TARGET,
        "required_threshold": _required_thresholds(acc),
    }


def _required_thresholds(acc: Accumulator) -> list[dict[str, Any]]:
    """Per gallery size: the threshold holding FPIR at the target, and the FNIR it costs."""
    required = []
    for k, size in enumerate(GALLERY_SIZES):
        pooled = np.concatenate([best[:, k] for best in acc.nonmated_best])
        value = threshold_for_rate(pooled, FPIR_TARGET)
        per_repeat = [threshold_for_rate(best[:, k], FPIR_TARGET) for best in acc.nonmated_best]
        mate, other = _mated_at(acc, k)
        missed = float(false_negative_identification_rate(mate, other, [value])[0])
        missed_ci = wilson_interval(round(missed * mate.size), mate.size)
        required.append(
            {
                "gallery_size": size,
                "threshold": value,
                "threshold_range95": [float(v) for v in np.percentile(per_repeat, [2.5, 97.5])],
                "fnir": missed,
                "fnir_ci95": [missed_ci.low, missed_ci.high],
                "mated_probes": int(mate.size),
            }
        )
    return required


def plot(summary: dict[str, Any], thresholds: list[Threshold], path: Path) -> None:
    """FPIR against gallery size, and the price of holding FPIR at 1 %."""
    sizes = np.array(GALLERY_SIZES)
    fig, (fpir_ax, thr_ax, fnir_ax) = plt.subplots(1, 3, figsize=(16, 6))

    for threshold, colour in zip(thresholds, THRESHOLD_COLOURS, strict=True):
        rows = [r for r in summary["grid"] if r["threshold_label"] == threshold.label]
        mean = np.array([r["fpir"]["mean"] for r in rows]) * 100
        low = np.array([r["fpir"]["ci95_low"] for r in rows]) * 100
        high = np.array([r["fpir"]["ci95_high"] for r in rows]) * 100
        predicted = np.array([r["fpir_predicted"] for r in rows]) * 100
        shown = mean > 0  # a log axis cannot show zero
        banded = low > 0
        fpir_ax.fill_between(
            sizes[banded], low[banded], high[banded], color=colour, alpha=0.2, lw=0
        )
        fpir_ax.plot(sizes[shown], mean[shown], "o-", color=colour, lw=2, ms=6)
        modelled = predicted > 0
        fpir_ax.plot(sizes[modelled], predicted[modelled], "--", color=colour, lw=1.5)
        if not shown.any():
            continue
        fpir_ax.annotate(
            threshold.label,
            (sizes[shown][-1], mean[shown][-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    fpir_ax.set(
        xscale="log",
        yscale="log",
        xlabel="Gallery size N (people enrolled)",
        ylabel="FPIR: false alarms per search, %",
        title="False alarm rate grows with the gallery",
    )
    fpir_ax.set_xlim(right=sizes[-1] * 4)
    handles = [
        Line2D([], [], color=c, lw=2, label=t.label)
        for t, c in zip(thresholds, THRESHOLD_COLOURS, strict=True)
    ]
    handles += [
        Line2D([], [], color="0.3", marker="o", lw=2, label="measured, 95 % CI"),
        Line2D([], [], color="0.3", ls="--", lw=1.5, label="model 1 - (1 - FMR)^N"),
    ]
    fpir_ax.legend(
        handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2
    )
    fpir_ax.grid(alpha=0.3, lw=0.5)

    required = summary["required_threshold"]
    value = np.array([r["threshold"] for r in required])
    band = np.array([r["threshold_range95"] for r in required])
    thr_ax.fill_between(sizes, band[:, 0], band[:, 1], color=SINGLE_COLOUR, alpha=0.2, lw=0)
    thr_ax.plot(sizes, value, "o-", color=SINGLE_COLOUR, lw=2, ms=6)
    thr_ax.axhline(thresholds[0].value, color="0.5", ls=":", lw=1)
    thr_ax.annotate(
        thresholds[0].label,
        (sizes[0], thresholds[0].value),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=8,
        color="0.35",
    )
    thr_ax.annotate(
        "wide: duplicate identities\nin LFW (sanity check)",
        (sizes[-1], band[-1, 1]),
        xytext=(-12, -4),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8,
        color="0.35",
    )
    thr_ax.set(
        xscale="log",
        xlabel="Gallery size N",
        ylabel="Cosine similarity threshold",
        title=f"Threshold that keeps FPIR at {FPIR_TARGET:.0%}",
    )
    thr_ax.grid(alpha=0.3, lw=0.5)

    plotted = [r for r in required if r["mated_probes"] >= MIN_MATED_PLOTTED]
    fnir = np.array([r["fnir"] for r in plotted]) * 100
    fnir_ci = np.array([r["fnir_ci95"] for r in plotted]) * 100
    fnir_ax.errorbar(
        [r["gallery_size"] for r in plotted],
        fnir,
        yerr=[fnir - fnir_ci[:, 0], fnir_ci[:, 1] - fnir],
        fmt="o-",
        color=SINGLE_COLOUR,
        lw=2,
        ms=6,
        capsize=3,
    )
    fnir_ax.set(
        xscale="log",
        xlabel="Gallery size N",
        ylabel="FNIR: enrolled people missed, %",
        title=f"Its price: missed matches at FPIR {FPIR_TARGET:.0%}\n(95 % Wilson interval)",
    )
    fnir_ax.set_ylim(bottom=0)
    fnir_ax.grid(alpha=0.3, lw=0.5)

    fig.suptitle("ArcFace (buffalo_l) on LFW: open-set 1:N search", fontsize=14)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_table(summary: dict[str, Any], path: Path) -> None:
    """One row per gallery size and threshold."""
    fields = [
        "gallery_size",
        "threshold_label",
        "threshold",
        "fmr_1to1",
        "fpir",
        "fpir_ci95_low",
        "fpir_ci95_high",
        "fpir_predicted",
        "fnir",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in summary["grid"]:
            writer.writerow(
                {
                    "gallery_size": row["gallery_size"],
                    "threshold_label": row["threshold_label"],
                    "threshold": f"{row['threshold']:.4f}",
                    "fmr_1to1": f"{row['fmr_1to1']:.3e}",
                    "fpir": f"{row['fpir']['mean']:.5f}",
                    "fpir_ci95_low": f"{row['fpir']['ci95_low']:.5f}",
                    "fpir_ci95_high": f"{row['fpir']['ci95_high']:.5f}",
                    "fpir_predicted": f"{row['fpir_predicted']:.5f}",
                    "fnir": f"{row['fnir']:.5f}",
                }
            )


def main() -> None:
    """Embed every LFW image, run the repeated draws, analyse and plot."""
    parser = argparse.ArgumentParser(description="ArcFace false alarms vs gallery size on LFW")
    parser.add_argument("--data-dir", type=Path, default=Path("data/lfw"))
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    engine = ArcFaceEngine()
    prepare_lfw(args.data_dir)
    cache = Path("results/raw") / f"lfw_all_{engine.name}_embeddings.npz"
    embeddings = all_embeddings(args.data_dir / "lfw", engine, cache)
    population = people(embeddings)

    experiment_1 = Path("results") / f"lfw_{engine.name}" / "summary.json"
    if not experiment_1.exists():
        raise SystemExit(f"{experiment_1} not found: run experiments/lfw_verification.py first")
    eer_threshold = json.loads(experiment_1.read_text(encoding="utf-8"))["eer"]["threshold"]
    thresholds = [Threshold(f"1:1 EER threshold {eer_threshold:.3f}", eer_threshold)]
    thresholds += [Threshold(f"threshold {t:.2f}", t) for t in STRICTER_THRESHOLDS]

    rng = np.random.default_rng(args.seed)
    acc = Accumulator([], [], [], [], np.zeros(len(thresholds), dtype=np.int64))
    for repeat in range(args.repeats):
        run_repeat(draw(population, rng, max(GALLERY_SIZES)), thresholds, acc)
        if (repeat + 1) % 10 == 0:
            print(f"  {repeat + 1}/{args.repeats} draws", flush=True)

    summary = {
        "engine": engine.name,
        "dataset": "LFW, all images; identities split into non-mated probes and gallery",
        "images": {
            "total": len(embeddings),
            "no_face_detected": sum(v is None for v in embeddings.values()),
            "people": len(population),
            "people_with_two_or_more_photos": sum(len(p.vectors) >= 2 for p in population),
        },
        "protocol": {
            "repeats": args.repeats,
            "seed": args.seed,
            "nonmated_probes_per_draw": NONMATED_PEOPLE,
            "gallery_sizes": list(GALLERY_SIZES),
            "nonmated_comparisons": acc.comparisons,
        },
        **analyse(acc, thresholds, args.seed),
        "sanity_check": {
            "suspicious_score": SUSPICIOUS_SCORE,
            "different_identity_pairs_at_or_above": suspicious_pairs(population),
        },
    }
    out_dir = args.out_dir or Path("results") / f"lfw_gallery_size_{engine.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_table(summary, out_dir / "table.csv")
    figures = out_dir if args.out_dir else Path("docs/img")
    plot(summary, thresholds, figures / f"lfw_gallery_size_{engine.name}.png")
    print(f"Results written to {out_dir}")


if __name__ == "__main__":
    main()
