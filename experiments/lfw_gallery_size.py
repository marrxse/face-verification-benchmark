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
(missed mates) that this threshold costs. Intervals resample *people*, because
the same person is searched in many draws. A sanity check lists pairs of
different identities that match suspiciously well (label errors in LFW).
Writes:

* ``results/lfw_gallery_size_<engine>/summary.json`` and ``table.csv``
* ``docs/img/lfw_gallery_size_<engine>.png``

Embeddings of all LFW images are cached in ``results/raw/`` and reuse the
Experiment 1 cache. Run from the repository root:

    python experiments/lfw_gallery_size.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from fvbench import expected_identification_far
from fvbench.datasets.lfw import prepare_lfw
from fvbench.engines import FaceEngine
from fvbench.engines.base import Embedding
from fvbench.engines.registry import DEFAULT_ENGINE, ENGINE_NAMES, create_engine, engine_label
from fvbench.experiments.verification import embed_images, load_embeddings, save_embeddings
from fvbench.identification import (
    best_other_running_max,
    false_negative_identification_rate,
    rate_at_or_above,
    running_max,
    threshold_for_rate,
)
from fvbench.statistics import cluster_bootstrap_proportion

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

# Manual review of the suspicious pairs (public knowledge about these people).
# Pairs not listed here are reported as "not reviewed".
SAME_PERSON_TWO_NAMES = frozenset(
    frozenset(pair)
    for pair in (
        ("Bill_Pryor", "William_Pryor_Jr"),
        ("Choi_Sung-hong", "Sung_Hong_Choi"),
        ("Chyung_Dai-chul", "Dai_Chul_Chyung"),
        ("Cristina_Fernandez", "Cristina_Kirchner"),
        ("Doc_Rivers", "Glenn_Rivers"),
        ("Felipe_De_Borbon", "Prince_Felipe"),
        ("Hasan_Wirayuda", "Hassan_Wirajuda"),
        ("John_Gruden", "Jon_Gruden"),
        ("Joseph_Blatter", "Sepp_Blatter"),
        ("Mireya_Elisa_Moscoso_Rodriguez", "Mireya_Moscoso"),
        ("Nan_Wang", "Wang_Nan"),
        ("Noer_Moeis", "Noer_Muis"),
        ("Odai_Hussein", "Uday_Hussein"),
        ("Ruano_Pascual", "Virgina_Ruano_Pascal"),
        ("Stephan_Eberharter", "Stephen_Ebberharter"),
        ("Talisa_Bratt", "Talisa_Soto"),
        ("Wang_Yingfan", "Yingfan_Wang"),
    )
)
TWINS_OR_SIBLINGS = frozenset(
    frozenset(pair)
    for pair in (
        ("Ashley_Olsen", "Mary-Kate_Olsen"),
        ("James_Phelps", "Oliver_Phelps"),
        ("Serena_Williams", "Venus_Williams"),
        ("Tamara_Mowry", "Tia_Mowry"),
    )
)

Matrix = npt.NDArray[np.float32]
Indices = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Person:
    """One identity: its photos with a detected face and their unit-length embeddings."""

    name: str
    paths: tuple[Path, ...]
    vectors: Matrix


@dataclass(frozen=True)
class Draw:
    """One random split into non-mated probes, an ordered gallery and mated probes.

    ``*_person`` arrays give each probe's index in the population, so that
    intervals can resample people.
    """

    nonmated: Matrix
    nonmated_person: Indices
    gallery: Matrix
    mated: Matrix
    mated_person: Indices
    mate_column: Indices


@dataclass(frozen=True)
class Threshold:
    """An operating point, labelled for tables and plots."""

    label: str
    value: float


def all_embeddings(
    image_root: Path, engine: FaceEngine, cache: Path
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
    grouped: dict[str, list[tuple[Path, Embedding]]] = defaultdict(list)
    for path, vector in embeddings.items():
        if vector is not None:
            grouped[path.parent.name].append((path, vector))
    result = []
    for name in sorted(grouped):
        paths = tuple(path for path, _ in grouped[name])
        raw = np.asarray([vector for _, vector in grouped[name]], dtype=np.float32)
        unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        result.append(Person(name, paths, unit.astype(np.float32)))
    return result


def _same_file(first: Path, second: Path) -> bool:
    return (
        hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    )


def _category(a: Person, b: Person, files: tuple[Path, Path]) -> str:
    pair = frozenset((a.name, b.name))
    if _same_file(*files):
        return "same file under two names"
    if pair in SAME_PERSON_TWO_NAMES:
        return "same person under two names"
    if pair in TWINS_OR_SIBLINGS:
        return "twins or siblings"
    return "not reviewed"


def suspicious_pairs(population: list[Person]) -> list[dict[str, Any]]:
    """Pairs of *different* identities whose best photo match reaches ``SUSPICIOUS_SCORE``.

    At this level impostor scores are vanishingly rare, so such pairs are
    likely label errors. Each pair gets a category: byte-identical files are
    detected automatically, the rest comes from the manual review above.
    """
    vectors = np.concatenate([person.vectors for person in population])
    owner = np.repeat(np.arange(len(population)), [len(p.vectors) for p in population])
    photo = np.concatenate([np.arange(len(p.vectors)) for p in population])
    best: dict[tuple[int, int], tuple[float, int, int]] = {}
    for start in range(0, len(vectors), CHECKPOINT_EVERY):
        block = vectors[start : start + CHECKPOINT_EVERY] @ vectors.T
        for row, column in zip(*np.nonzero(block >= SUSPICIOUS_SCORE), strict=True):
            a, b = int(owner[start + row]), int(owner[column])
            score = float(block[row, column])
            if a < b and score > best.get((a, b), (-1.0, 0, 0))[0]:
                best[(a, b)] = (score, int(photo[start + row]), int(photo[column]))
    report = []
    for (a, b), (score, photo_a, photo_b) in sorted(best.items(), key=lambda item: -item[1][0]):
        first, second = population[a], population[b]
        files = (first.paths[photo_a], second.paths[photo_b])
        report.append(
            {
                "image_a": files[0].name,
                "image_b": files[1].name,
                "best_score": score,
                "category": _category(first, second, files),
            }
        )
    return report


def draw(population: list[Person], rng: np.random.Generator, gallery_size: int) -> Draw:
    """Random non-mated probes, a shuffled gallery and its mated probes; identities disjoint."""
    order = rng.permutation(len(population))
    outsiders = order[:NONMATED_PEOPLE]
    enrolled = order[NONMATED_PEOPLE : NONMATED_PEOPLE + gallery_size]
    if len(enrolled) < gallery_size:
        raise ValueError(f"only {len(enrolled)} people left for a gallery of {gallery_size}")
    nonmated = np.stack(
        [population[i].vectors[rng.integers(len(population[i].vectors))] for i in outsiders]
    )
    gallery, mated, mated_person, mate_column = [], [], [], []
    for column, index in enumerate(enrolled):
        vectors = population[index].vectors
        if len(vectors) == 1:
            gallery.append(vectors[0])
            continue
        enrol, probe = rng.choice(len(vectors), size=2, replace=False)
        gallery.append(vectors[enrol])
        mated.append(vectors[probe])
        mated_person.append(index)
        mate_column.append(column)
    return Draw(
        nonmated=nonmated,
        nonmated_person=outsiders.astype(np.int64),
        gallery=np.stack(gallery),
        mated=np.stack(mated),
        mated_person=np.array(mated_person, dtype=np.int64),
        mate_column=np.array(mate_column, dtype=np.int64),
    )


@dataclass
class Accumulator:
    """Per-draw results, pooled over all draws."""

    nonmated_best: list[npt.NDArray[np.float64]]  # (probes, sizes) per draw
    nonmated_person: list[Indices]
    mate_scores: list[npt.NDArray[np.float64]]
    best_other: list[npt.NDArray[np.float64]]  # (mated probes, sizes)
    mated_person: list[Indices]
    mate_columns: list[Indices]
    comparisons_at_or_above: npt.NDArray[np.int64]
    comparisons: int = 0


def run_repeat(sample: Draw, thresholds: list[Threshold], acc: Accumulator) -> None:
    """Score one draw and add it to the accumulator."""
    columns = np.array(GALLERY_SIZES) - 1
    nonmated = sample.nonmated @ sample.gallery.T
    acc.nonmated_best.append(running_max(nonmated)[:, columns])
    acc.nonmated_person.append(sample.nonmated_person)
    acc.comparisons += nonmated.size
    cut = np.array([t.value for t in thresholds])
    acc.comparisons_at_or_above += np.round(rate_at_or_above(nonmated, cut) * nonmated.size).astype(
        np.int64
    )

    mated = (sample.mated @ sample.gallery.T).astype(np.float64)
    rows = np.arange(len(sample.mate_column))
    acc.mate_scores.append(mated[rows, sample.mate_column])
    acc.best_other.append(best_other_running_max(mated, sample.mate_column)[:, columns])
    acc.mated_person.append(sample.mated_person)
    acc.mate_columns.append(sample.mate_column)


@dataclass(frozen=True)
class MatedSearches:
    """Pooled searches by enrolled people, for one gallery size."""

    mate: npt.NDArray[np.float64]
    best_other: npt.NDArray[np.float64]
    person: Indices


def _mated_at(acc: Accumulator, size_index: int) -> MatedSearches:
    """Searches by the mated probes enrolled in a gallery of that size, over all draws."""
    size = GALLERY_SIZES[size_index]
    mate, other, person = [], [], []
    for scores, best, who, columns in zip(
        acc.mate_scores, acc.best_other, acc.mated_person, acc.mate_columns, strict=True
    ):
        inside = columns < size
        mate.append(scores[inside])
        other.append(best[inside, size_index])
        person.append(who[inside])
    return MatedSearches(np.concatenate(mate), np.concatenate(other), np.concatenate(person))


def _by_person(hit: npt.NDArray[np.bool_], person: Indices, seed: int) -> dict[str, float]:
    """Pooled rate with a 95 % interval that resamples people, not searches."""
    events = np.bincount(person, weights=hit.astype(np.float64)).astype(np.int64)
    trials = np.bincount(person)
    searched = trials > 0
    ci = cluster_bootstrap_proportion(
        events[searched], trials[searched], n_resamples=BOOTSTRAP, seed=seed
    )
    return {"mean": ci.estimate, "ci95_low": ci.low, "ci95_high": ci.high}


def analyse(acc: Accumulator, thresholds: list[Threshold], seed: int) -> dict[str, Any]:
    """FPIR vs the independence model, FNIR, and the threshold needed for FPIR = 1 %."""
    fmr = acc.comparisons_at_or_above / acc.comparisons
    best = np.concatenate(acc.nonmated_best)  # (all non-mated searches, sizes)
    person = np.concatenate(acc.nonmated_person)
    grid = []
    for k, size in enumerate(GALLERY_SIZES):
        mated = _mated_at(acc, k)
        fnir = false_negative_identification_rate(
            mated.mate, mated.best_other, [t.value for t in thresholds]
        )
        suspicious = float(np.mean(best[:, k] >= SUSPICIOUS_SCORE))
        for t, threshold in enumerate(thresholds):
            fpir = _by_person(best[:, k] >= threshold.value, person, seed)
            predicted = float(expected_identification_far(float(fmr[t]), size))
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
                    "mated_probes": int(mated.mate.size),
                    "fpir_from_scores_above_suspicious": suspicious,
                }
            )
    return {
        "grid": grid,
        "fpir_target": FPIR_TARGET,
        "required_threshold": _required_thresholds(acc, seed),
    }


def _required_thresholds(acc: Accumulator, seed: int) -> list[dict[str, Any]]:
    """Per gallery size: the threshold holding FPIR at the target, and the FNIR it costs."""
    required = []
    for k, size in enumerate(GALLERY_SIZES):
        pooled = np.concatenate([best[:, k] for best in acc.nonmated_best])
        value = threshold_for_rate(pooled, FPIR_TARGET)
        per_draw = [threshold_for_rate(best[:, k], FPIR_TARGET) for best in acc.nonmated_best]
        mated = _mated_at(acc, k)
        found = (mated.mate >= value) & (mated.mate > mated.best_other)
        fnir = _by_person(~found, mated.person, seed)
        required.append(
            {
                "gallery_size": size,
                "threshold": value,
                "threshold_range_over_draws95": [
                    float(v) for v in np.percentile(per_draw, [2.5, 97.5])
                ],
                "fnir": fnir["mean"],
                "fnir_ci95": [fnir["ci95_low"], fnir["ci95_high"]],
                "mated_probes": int(mated.mate.size),
                "mated_people": int(np.unique(mated.person).size),
            }
        )
    return required


def _plot_fpir(ax: Axes, grid: list[dict[str, Any]], thresholds: list[Threshold]) -> None:
    sizes = np.array(GALLERY_SIZES)
    for threshold, colour in zip(thresholds, THRESHOLD_COLOURS, strict=True):
        rows = [r for r in grid if r["threshold_label"] == threshold.label]
        mean = np.array([r["fpir"]["mean"] for r in rows]) * 100
        low = np.array([r["fpir"]["ci95_low"] for r in rows]) * 100
        high = np.array([r["fpir"]["ci95_high"] for r in rows]) * 100
        predicted = np.array([r["fpir_predicted"] for r in rows]) * 100
        shown, banded, modelled = mean > 0, low > 0, predicted > 0  # log axes cannot show 0
        ax.fill_between(sizes[banded], low[banded], high[banded], color=colour, alpha=0.2, lw=0)
        ax.plot(sizes[shown], mean[shown], "o-", color=colour, lw=2, ms=6)
        ax.plot(sizes[modelled], predicted[modelled], "--", color=colour, lw=1.5)
        if shown.any():
            ax.annotate(
                threshold.label,
                (sizes[shown][-1], mean[shown][-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Gallery size N (people enrolled)",
        ylabel="FPIR: false alarms per search, %",
        title="False alarm rate grows with the gallery",
    )
    ax.set_xlim(right=sizes[-1] * 4)
    handles = [
        Line2D([], [], color=c, lw=2, label=t.label)
        for t, c in zip(thresholds, THRESHOLD_COLOURS, strict=True)
    ]
    handles += [
        Line2D([], [], color="0.3", marker="o", lw=2, label="measured, 95 % CI over people"),
        Line2D([], [], color="0.3", ls="--", lw=1.5, label="model 1 - (1 - FMR)^N"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(alpha=0.3, lw=0.5)


def _plot_required_threshold(
    ax: Axes, required: list[dict[str, Any]], reference: Threshold
) -> None:
    sizes = np.array(GALLERY_SIZES)
    value = np.array([r["threshold"] for r in required])
    band = np.array([r["threshold_range_over_draws95"] for r in required])
    ax.fill_between(sizes, band[:, 0], band[:, 1], color=SINGLE_COLOUR, alpha=0.2, lw=0)
    ax.plot(sizes, value, "o-", color=SINGLE_COLOUR, lw=2, ms=6)
    ax.axhline(reference.value, color="0.5", ls=":", lw=1)
    notes = (
        (reference.label, (sizes[0], reference.value), (0, 4), "left", "bottom"),
        (
            "wide: label errors\nin LFW (sanity check)",
            (sizes[-1], band[-1, 1]),
            (-12, -4),
            "right",
            "top",
        ),
    )
    for text, xy, offset, ha, va in notes:
        ax.annotate(
            text,
            xy,
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8,
            color="0.35",
        )
    ax.set(
        xscale="log",
        xlabel="Gallery size N",
        ylabel="Cosine similarity threshold",
        title=f"Threshold that keeps FPIR at {FPIR_TARGET:.0%}\n(band: 95 % of single draws)",
    )
    ax.grid(alpha=0.3, lw=0.5)


def _plot_fnir(ax: Axes, required: list[dict[str, Any]]) -> None:
    plotted = [r for r in required if r["mated_probes"] >= MIN_MATED_PLOTTED]
    fnir = np.array([r["fnir"] for r in plotted]) * 100
    bounds = np.array([r["fnir_ci95"] for r in plotted]) * 100
    ax.errorbar(
        [r["gallery_size"] for r in plotted],
        fnir,
        yerr=[fnir - bounds[:, 0], bounds[:, 1] - fnir],
        fmt="o-",
        color=SINGLE_COLOUR,
        lw=2,
        ms=6,
        capsize=3,
    )
    ax.set(
        xscale="log",
        xlabel="Gallery size N",
        ylabel="FNIR: enrolled people missed, %",
        title=f"Its price: missed matches at FPIR {FPIR_TARGET:.0%}\n(95 % CI over people)",
    )
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3, lw=0.5)


def plot(summary: dict[str, Any], thresholds: list[Threshold], path: Path) -> None:
    """FPIR against gallery size, and the price of holding FPIR at 1 %."""
    fig, (fpir_ax, threshold_ax, fnir_ax) = plt.subplots(1, 3, figsize=(16, 6))
    _plot_fpir(fpir_ax, summary["grid"], thresholds)
    _plot_required_threshold(threshold_ax, summary["required_threshold"], thresholds[0])
    _plot_fnir(fnir_ax, summary["required_threshold"])
    fig.suptitle(f"{engine_label(summary['engine'])} on LFW: open-set 1:N search", fontsize=14)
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
    parser = argparse.ArgumentParser(description="False alarms vs gallery size on LFW")
    parser.add_argument("--data-dir", type=Path, default=Path("data/lfw"))
    parser.add_argument("--engine", choices=ENGINE_NAMES, default=DEFAULT_ENGINE)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    engine = create_engine(args.engine)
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
    acc = Accumulator([], [], [], [], [], [], np.zeros(len(thresholds), dtype=np.int64))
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
            "intervals": "95 % bootstrap over people (clusters), 1000 resamples",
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
