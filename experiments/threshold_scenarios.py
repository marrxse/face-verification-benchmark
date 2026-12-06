"""Threshold choice for three deployments: access control, watchlist screening, targeted search.

One similarity threshold cannot serve every use of face recognition, because each
use pays for a different error:

* **Access control** (1:1, a turnstile that checks a pass against its owner's
  photo): a stranger let in is the costly error, so the false match rate (FMR)
  is fixed at 0.01 % and the cost is the share of owners rejected (FNMR).
* **Watchlist screening** (1:N, every passer-by searched against 1000 wanted
  people): almost nobody is on the list, so the alarm load is fixed through the
  false positive identification rate (FPIR) and the cost is wanted people
  passing unnoticed (FNIR).
* **Targeted search** (1:N, an investigator searches one photo against
  everyone, about 5700 people, and reviews a candidate list): a missed suspect is the costly
  error, so the miss rate is fixed at 1 % and the cost is the length of the
  list a person has to review.

All three use the embeddings of every LFW photo cached by Experiment 2, for
both engines. Each person gets one random "enrolment" photo and, if they have
more, one random "probe" photo. People in the confirmed or suspected label
errors found by Experiment 2 (one person filed under two names) are left out,
because at low alarm rates they, not the model, would set the threshold; the
watchlist is also run with the labels as published, to show that effect.
Every interval resamples people, and the thresholds are re-derived in every
resample, so the intervals include the uncertainty of the threshold itself.
Writes
``results/threshold_scenarios/summary.json``, ``table.csv`` and
``docs/img/threshold_scenarios.png``. Run from the repository root after
``lfw_gallery_size.py`` for both engines:

    python experiments/threshold_scenarios.py
"""

from __future__ import annotations

import argparse
import csv
import json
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
from matplotlib.ticker import FuncFormatter

from fvbench.engines.registry import ENGINE_NAMES, engine_label
from fvbench.experiments.verification import load_embeddings
from fvbench.identification import (
    best_other_running_max,
    cumulative_match_characteristic,
    mate_rank,
    threshold_for_miss_rate,
    threshold_for_rate,
)

FMR_TARGET = 1e-4  # access control: one stranger accepted per 10 000 attempts
WATCHLIST_SIZE = 1000
FPIR_TARGETS = (1e-2, 1e-3)
DAILY_PASSERS = 50_000  # an illustrative station, to turn FPIR into alarms per day
MISS_TARGET = 0.01  # targeted search: the suspect is missing from 1 search in 100
DRAWS = 20  # watchlist draws: which 1000 people are wanted
TAIL = 400_000  # highest impostor scores kept for access control (of 16.5 million)
MAX_RANK = 100
BOOTSTRAP = 1000
# Experiment 2 listed pairs of identities that ArcFace matches at 0.5 or more, far above its
# impostor tail; all but the twins and siblings are confirmed or suspected label errors.
LABEL_CHECK = Path("results/lfw_gallery_size_insightface-buffalo_l/summary.json")
GENUINELY_DIFFERENT = "twins or siblings"
COLOURS = {"insightface-buffalo_l": "#257de0", "opencv-sface": "#f47230"}
RAW = Path("results/raw")

Matrix = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Indices = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Population:
    """One enrolment photo per person and, for people with two or more, one probe photo."""

    names: tuple[str, ...]
    enrol: Matrix  # (people, dim)
    probe: Matrix  # (people with a probe, dim)
    probe_person: Indices  # index into ``enrol`` of each probe's owner

    def without(self, excluded: frozenset[str]) -> Population:
        """The same people and photos, minus ``excluded``: a clean ablation."""
        kept = np.array([name not in excluded for name in self.names])
        new_index = np.cumsum(kept) - 1
        probe_kept = kept[self.probe_person]
        return Population(
            names=tuple(name for name, keep in zip(self.names, kept, strict=True) if keep),
            enrol=self.enrol[kept],
            probe=self.probe[probe_kept],
            probe_person=new_index[self.probe_person[probe_kept]].astype(np.int64),
        )


def _identity(file_name: str) -> str:
    return file_name.rsplit("_", 1)[0]  # Aaron_Eckhart_0001.jpg -> Aaron_Eckhart


def suspected_label_errors() -> frozenset[str]:
    """People in a pair from Experiment 2's sanity check that is not twins or siblings."""
    if not LABEL_CHECK.exists():
        raise SystemExit(f"{LABEL_CHECK} not found: run lfw_gallery_size.py first")
    pairs = json.loads(LABEL_CHECK.read_text(encoding="utf-8"))["sanity_check"][
        "different_identity_pairs_at_or_above"
    ]
    return frozenset(
        _identity(pair[side])
        for pair in pairs
        if pair["category"] != GENUINELY_DIFFERENT
        for side in ("image_a", "image_b")
    )


def load_population(engine: str, rng: np.random.Generator) -> Population:
    """Group the cached LFW embeddings by person and pick the enrolment and probe photos."""
    cache = RAW / f"lfw_all_{engine}_embeddings.npz"
    if not cache.exists():
        raise SystemExit(f"{cache} not found: run lfw_gallery_size.py --engine {engine} first")
    embeddings, _ = load_embeddings(cache)
    grouped: dict[str, list[npt.NDArray[np.float64]]] = defaultdict(list)
    for path, vector in sorted(embeddings.items()):
        if vector is not None:
            grouped[path.parent.name].append(vector / np.linalg.norm(vector))
    names = tuple(sorted(grouped))
    enrol, probe, owner = [], [], []
    for person, name in enumerate(names):
        photos = grouped[name]
        picked = rng.permutation(len(photos))
        enrol.append(photos[picked[0]])
        if len(photos) > 1:
            probe.append(photos[picked[1]])
            owner.append(person)
    return Population(
        names=names,
        enrol=np.asarray(enrol, dtype=np.float32),
        probe=np.asarray(probe, dtype=np.float32),
        probe_person=np.asarray(owner, dtype=np.int64),
    )


def _interval(values: Floats) -> list[float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return [float(low), float(high)]


def _resample_weights(people: int, rng: np.random.Generator) -> Floats:
    """How often each person is drawn in each bootstrap resample, ``(BOOTSTRAP, people)``."""
    weights: Floats = rng.multinomial(people, np.full(people, 1 / people), size=BOOTSTRAP).astype(
        np.float64
    )
    return weights


# ------------------------------------------------------------------ access control (1:1)


@dataclass(frozen=True)
class ImpostorTail:
    """The highest scores between enrolment photos of different people, with their owners."""

    scores: Floats
    first: Indices
    second: Indices
    comparisons: int


def impostor_tail(enrol: Matrix) -> ImpostorTail:
    """Top :data:`TAIL` of all comparisons between different people (each pair once)."""
    similarities = enrol @ enrol.T
    similarities[np.tril_indices(len(enrol))] = -np.inf  # each pair once, no self-match
    flat = similarities.ravel()
    top = np.argpartition(flat, -TAIL)[-TAIL:]
    first, second = np.unravel_index(top, similarities.shape)
    return ImpostorTail(
        scores=flat[top].astype(np.float64),
        first=first.astype(np.int64),
        second=second.astype(np.int64),
        comparisons=len(enrol) * (len(enrol) - 1) // 2,
    )


def _fnmr_curve(tail: ImpostorTail, genuine: Floats, fmr_grid: Floats) -> list[float]:
    return [
        float(np.mean(genuine < threshold_for_rate(tail.scores, f, total_weight=tail.comparisons)))
        for f in fmr_grid
    ]


def access_control(population: Population, rng: np.random.Generator) -> dict[str, Any]:
    """Threshold for FMR 0.01 % and the share of genuine owners it rejects."""
    tail = impostor_tail(population.enrol)
    owners = population.probe_person
    genuine = np.sum(population.probe * population.enrol[owners], axis=1, dtype=np.float64)
    threshold = threshold_for_rate(tail.scores, FMR_TARGET, total_weight=tail.comparisons)
    if threshold <= float(np.min(tail.scores)):
        raise RuntimeError("the kept impostor tail is too short for the FMR target")

    thresholds, fnmrs = [], []
    for weights in _resample_weights(len(population.enrol), rng):
        pair_weight = weights[tail.first] * weights[tail.second]
        total = (weights.sum() ** 2 - np.sum(weights**2)) / 2
        cut = threshold_for_rate(tail.scores, FMR_TARGET, weights=pair_weight, total_weight=total)
        if cut <= float(np.min(tail.scores)):
            raise RuntimeError("the kept impostor tail is too short for a resample")
        owner_weight = weights[owners]
        thresholds.append(cut)
        fnmrs.append(float(owner_weight @ (genuine < cut) / owner_weight.sum()))

    fmr_grid = np.logspace(-5.5, -2.5, 13)
    return {
        "rule": f"FMR at most {FMR_TARGET:.2%}",
        "impostor_comparisons": tail.comparisons,
        "genuine_comparisons": int(genuine.size),
        "threshold": threshold,
        "threshold_ci95": _interval(np.array(thresholds)),
        "fnmr": float(np.mean(genuine < threshold)),
        "fnmr_ci95": _interval(np.array(fnmrs)),
        "curve": {"fmr": fmr_grid.tolist(), "fnmr": _fnmr_curve(tail, genuine, fmr_grid)},
    }


# ------------------------------------------------------------------ watchlist screening (1:N)


@dataclass(frozen=True)
class Searches:
    """Pooled watchlist searches over all draws, each tagged with the person who searched."""

    passer_best: Floats
    passer: Indices
    mate: Floats
    best_other: Floats
    wanted: Indices


def watchlist_searches(population: Population, rng: np.random.Generator) -> Searches:
    """Draws of 1000 wanted people; everyone else passes by once per draw."""
    people = len(population.enrol)
    has_probe = np.full(people, -1, dtype=np.int64)
    has_probe[population.probe_person] = np.arange(len(population.probe_person))
    passer_best, passer, mate, other, wanted = [], [], [], [], []
    for _ in range(DRAWS):
        order = rng.permutation(people)
        listed, passing = order[:WATCHLIST_SIZE], order[WATCHLIST_SIZE:]
        gallery = population.enrol[listed]
        passer_best.append(np.max(population.enrol[passing] @ gallery.T, axis=1))
        passer.append(passing)
        rows = has_probe[listed]
        columns = np.flatnonzero(rows >= 0)
        scores = (population.probe[rows[columns]] @ gallery.T).astype(np.float64)
        mate.append(scores[np.arange(len(columns)), columns])
        other.append(best_other_running_max(scores, columns)[:, -1])
        wanted.append(listed[columns])
    return Searches(
        passer_best=np.concatenate(passer_best).astype(np.float64),
        passer=np.concatenate(passer).astype(np.int64),
        mate=np.concatenate(mate),
        best_other=np.concatenate(other),
        wanted=np.concatenate(wanted).astype(np.int64),
    )


def _missed(searches: Searches, threshold: float) -> npt.NDArray[np.bool_]:
    found: npt.NDArray[np.bool_] = (searches.mate >= threshold) & (
        searches.mate > searches.best_other
    )
    return ~found


def watchlist(population: Population, rng: np.random.Generator) -> dict[str, Any]:
    """Thresholds for FPIR 1 % and 0.1 % on a list of 1000, and the wanted people they miss."""
    searches = watchlist_searches(population, rng)
    resamples = _resample_weights(len(population.enrol), rng)
    points = []
    for target in FPIR_TARGETS:
        threshold = threshold_for_rate(searches.passer_best, target)
        thresholds, fnirs = [], []
        for weights in resamples:
            cut = threshold_for_rate(searches.passer_best, target, weights=weights[searches.passer])
            wanted_weight = weights[searches.wanted]
            thresholds.append(cut)
            fnirs.append(float(wanted_weight @ _missed(searches, cut) / wanted_weight.sum()))
        points.append(
            {
                "fpir": target,
                "alarms_per_day": target * DAILY_PASSERS,
                "threshold": threshold,
                "threshold_ci95": _interval(np.array(thresholds)),
                "fnir": float(np.mean(_missed(searches, threshold))),
                "fnir_ci95": _interval(np.array(fnirs)),
            }
        )
    fpir_grid = np.logspace(-3.5, -1, 11)
    return {
        "rule": "FPIR fixed by the alarm budget",
        "watchlist_size": WATCHLIST_SIZE,
        "draws": DRAWS,
        "passer_searches": int(searches.passer_best.size),
        "wanted_searches": int(searches.mate.size),
        "daily_passers_assumed": DAILY_PASSERS,
        "points": points,
        "curve": {
            "fpir": fpir_grid.tolist(),
            "fnir": [
                float(np.mean(_missed(searches, threshold_for_rate(searches.passer_best, f))))
                for f in fpir_grid
            ],
        },
    }


# ------------------------------------------------------------------ targeted search (1:N)


def targeted_search(population: Population, rng: np.random.Generator) -> dict[str, Any]:
    """Candidate lists from a search of everyone: hit rate by rank, list length at 1 % miss."""
    similarities = population.probe @ population.enrol.T
    owners = population.probe_person
    mate = similarities[np.arange(len(owners)), owners].astype(np.float64)
    ranks = mate_rank(similarities, owners)
    threshold = threshold_for_miss_rate(mate, MISS_TARGET)
    listed = (similarities >= threshold).sum(axis=1)

    resamples = _resample_weights(len(owners), rng)
    hits = np.array([[w @ (ranks <= k) / w.sum() for k in (1, 10)] for w in resamples])
    cuts = np.array([threshold_for_miss_rate(mate, MISS_TARGET, weights=w) for w in resamples])
    # Only scores above the lowest threshold ever used can be listed: keep just those.
    row, column = np.nonzero(similarities >= min(cuts.min(), threshold))
    candidate = similarities[row, column]
    lengths = []
    for weights, cut in zip(resamples, cuts, strict=True):
        per_search = np.bincount(row[candidate >= cut], minlength=len(owners))
        drawn = np.repeat(per_search, weights.astype(np.int64))  # the resampled searches
        lengths.append([np.median(drawn), np.quantile(drawn, 0.95)])
    spread: Floats = np.array(lengths, dtype=np.float64)
    return {
        "rule": f"at most {MISS_TARGET:.0%} of searches miss the true identity",
        "gallery_size": int(len(population.enrol)),
        "searches": int(len(owners)),
        "rank_1": float(np.mean(ranks == 1)),
        "rank_1_ci95": _interval(hits[:, 0]),
        "rank_10": float(np.mean(ranks <= 10)),
        "rank_10_ci95": _interval(hits[:, 1]),
        "threshold": threshold,
        "threshold_ci95": _interval(cuts),
        "list_length_mean": float(listed.mean()),
        "list_length_median": float(np.median(listed)),
        "list_length_median_ci95": _interval(spread[:, 0]),
        "list_length_p95": float(np.quantile(listed, 0.95)),
        "list_length_p95_ci95": _interval(spread[:, 1]),
        "cmc": cumulative_match_characteristic(ranks, MAX_RANK).tolist(),
    }


# ------------------------------------------------------------------ report


def _plot_access(ax: Axes, results: dict[str, dict[str, Any]]) -> None:
    for engine, result in results.items():
        curve = result["access_control"]["curve"]
        ax.plot(curve["fmr"], curve["fnmr"], color=COLOURS[engine], label=engine_label(engine))
        point = result["access_control"]
        ax.plot(FMR_TARGET, point["fnmr"], "o", color=COLOURS[engine])
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="strangers accepted (FMR)",
        ylabel="owners rejected (FNMR)",
        title="Access control, 1:1",
    )
    ax.axvline(FMR_TARGET, color="0.6", linewidth=0.8, linestyle=":")


def _plot_watchlist(ax: Axes, results: dict[str, dict[str, Any]]) -> None:
    for engine, result in results.items():
        curve = result["watchlist"]["curve"]
        ax.plot(curve["fpir"], curve["fnir"], color=COLOURS[engine], label=engine_label(engine))
        for point in result["watchlist"]["points"]:
            ax.plot(point["fpir"], point["fnir"], "o", color=COLOURS[engine])
        published = result["watchlist_labels_as_published"]["curve"]
        ax.plot(published["fpir"], published["fnir"], color=COLOURS[engine], linestyle="--")
    ax.plot([], [], color="0.4", linestyle="--", label="labels as published")
    ax.legend(frameon=False)
    for target in FPIR_TARGETS:
        ax.axvline(target, color="0.6", linewidth=0.8, linestyle=":")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel=f"false alarms per passer-by (FPIR); x {DAILY_PASSERS:,} = alarms per day",
        ylabel="wanted people missed (FNIR)",
        title=f"Watchlist screening, list of {WATCHLIST_SIZE}",
    )


def _plot_search(ax: Axes, results: dict[str, dict[str, Any]]) -> None:
    ranks = np.arange(1, MAX_RANK + 1)
    for engine, result in results.items():
        cmc = 100 * np.array(result["targeted_search"]["cmc"])
        ax.plot(ranks, cmc, color=COLOURS[engine], label=engine_label(engine))
    gallery = min(result["targeted_search"]["gallery_size"] for result in results.values())
    ax.set(
        xscale="log",
        xlabel="candidates reviewed (rank)",
        ylabel="searches with the true identity listed, %",
        title=f"Targeted search, about {round(gallery, -2):,} people",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


def _percent(value: float, _: object) -> str:
    return f"{100 * value:g} %"


def _percent_axes(ax: Axes) -> None:
    ax.xaxis.set_major_formatter(FuncFormatter(_percent))
    ax.yaxis.set_major_formatter(FuncFormatter(_percent))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))


def plot(results: dict[str, dict[str, Any]], path: Path) -> None:
    """Three panels, one per deployment, both engines on each."""
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    _plot_access(axes[0], results)
    _plot_watchlist(axes[1], results)
    _plot_search(axes[2], results)
    _percent_axes(axes[0])
    axes[0].set_yticks([0.003, 0.005, 0.01, 0.02, 0.05])
    _percent_axes(axes[1])
    for ax in axes:
        ax.grid(True, which="major", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _row(engine: str, scenario: str, rule: str, threshold: float, cost: str) -> dict[str, str]:
    return {
        "engine": engine,
        "scenario": scenario,
        "rule": rule,
        "threshold": f"{threshold:.3f}",
        "cost": cost,
    }


def table_rows(results: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    """One row per engine and operating point, for ``table.csv`` and the README."""
    rows = []
    for engine, result in results.items():
        access = result["access_control"]
        low, high = access["fnmr_ci95"]
        rows.append(
            _row(
                engine,
                "access control",
                access["rule"],
                access["threshold"],
                f"FNMR {access['fnmr']:.2%} ({low:.2%} to {high:.2%})",
            )
        )
        for key, suffix in (
            ("watchlist", ""),
            ("watchlist_labels_as_published", ", labels as published"),
        ):
            for point in result[key]["points"]:
                low, high = point["fnir_ci95"]
                rows.append(
                    _row(
                        engine,
                        f"watchlist of {WATCHLIST_SIZE}{suffix}",
                        f"FPIR {point['fpir']:.1%} ({point['alarms_per_day']:.0f} alarms a day)",
                        point["threshold"],
                        f"FNIR {point['fnir']:.2%} ({low:.2%} to {high:.2%})",
                    )
                )
        search = result["targeted_search"]
        rows.append(
            _row(
                engine,
                f"targeted search of {search['gallery_size']}",
                search["rule"],
                search["threshold"],
                "candidates per search: median {:.0f} ({:.0f} to {:.0f}), "
                "95th percentile {:.0f} ({:.0f} to {:.0f})".format(
                    search["list_length_median"],
                    *search["list_length_median_ci95"],
                    search["list_length_p95"],
                    *search["list_length_p95_ci95"],
                ),
            )
        )
    return rows


def main() -> None:
    """Run the three scenarios for every engine and write the report."""
    parser = argparse.ArgumentParser(description="Threshold choice for three deployments")
    parser.add_argument("--engines", nargs="+", choices=ENGINE_NAMES, default=list(ENGINE_NAMES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    excluded = suspected_label_errors()
    results = {}
    for engine in args.engines:
        rng = np.random.default_rng(args.seed)  # the same seed for every engine
        published = load_population(engine, rng)
        population = published.without(excluded)
        print(f"{engine}: {len(population.enrol)} people, {len(population.probe)} probes")
        results[engine] = {
            "people": len(population.enrol),
            "people_with_a_probe": len(population.probe),
            "access_control": access_control(population, rng),
            "watchlist": watchlist(population, rng),
            "targeted_search": targeted_search(population, rng),
            "watchlist_labels_as_published": watchlist(published, rng),
        }

    summary = {
        "dataset": "LFW, all images; one random enrolment and probe photo per person",
        "people_left_out_as_suspected_label_errors": sorted(excluded),
        "seed": args.seed,
        "intervals": f"95 % bootstrap over people, {BOOTSTRAP} resamples, threshold re-derived",
        "engines": results,
    }
    out_dir = args.out_dir or Path("results/threshold_scenarios")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    rows = table_rows(results)
    with (out_dir / "table.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figures = out_dir if args.out_dir else Path("docs/img")
    plot(results, figures / "threshold_scenarios.png")
    for row in rows:
        print(" | ".join(row.values()))


if __name__ == "__main__":
    main()
