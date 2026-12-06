"""Compare face engines across Experiments 1 to 3.

Run the three experiments for every engine first, for example:

    python experiments/lfw_verification.py --engine opencv-sface
    python experiments/lfw_gallery_size.py --engine opencv-sface
    python experiments/lfw_robustness.py --engine opencv-sface
    python experiments/lfw_verification.py --dataset cplfw --engine opencv-sface
    python experiments/compare_engines.py

Verification (on LFW and on Cross-Pose LFW) is compared on the pairs that *both*
engines could score, with a paired bootstrap for the difference in EER and in FRR
at FAR 0.1 %. Writes
``results/engine_comparison/summary.json`` and ``docs/img/engine_comparison.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes

from fvbench import ScoreSet, eer, frr_at_far
from fvbench.engines.registry import engine_label
from fvbench.plotting import plot_det
from fvbench.statistics import paired_bootstrap_difference

REFERENCE, CHALLENGER = "insightface-buffalo_l", "opencv-sface"
ENGINES = (REFERENCE, CHALLENGER)
# Categorical slots 1 and 2 of the validated chart palette.
COLOURS = {REFERENCE: "#257de0", CHALLENGER: "#f47230"}
FAR_TARGET = 0.001
DATASETS = ("lfw", "cplfw")
RESULTS = Path("results")

PairKey = tuple[str, str]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"{path} not found: run the experiment for that engine first")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def read_scores(engine: str, dataset: str = "lfw") -> dict[PairKey, tuple[bool, float]]:
    """Per-pair ground truth and score from Experiment 1's ``scores.csv``.

    Pairs the engine could not score (no face found) have an empty score and are skipped.
    """
    path = RESULTS / f"{dataset}_{engine}" / "scores.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} not found: run lfw_verification.py --dataset {dataset} --engine {engine}"
        )
    with path.open(encoding="utf-8") as file:
        return {
            (row["image_a"], row["image_b"]): (row["genuine"] == "1", float(row["score"]))
            for row in csv.DictReader(file)
            if row["score"]
        }


def _frr_at_target(scores: ScoreSet) -> float:
    return frr_at_far(scores, FAR_TARGET).frr


def _eer(scores: ScoreSet) -> float:
    return eer(scores).far


def _frr_counting_lost(summary: dict[str, Any]) -> float:
    """FRR at FAR 0.1 % on the engine's own scored pairs, plus genuine pairs it could not score.

    A genuine pair lost because no face was found is a rejected person in practice. This
    is an approximation: the threshold still comes from the scored pairs only, and lost
    impostor pairs (correct rejections in practice) are left out of the FAR.
    """
    scored = summary["pairs"]["scored_genuine"]
    lost = sum(1 for _, _, genuine in summary["pairs"]["failed_to_acquire"] if genuine)
    rejected = summary["frr_at_far"][str(FAR_TARGET)]["estimate"] * scored
    return float((rejected + lost) / (scored + lost))


Scores = tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64], npt.NDArray[np.float64]]


def verification(dataset: str, seed: int, n_resamples: int) -> tuple[dict[str, Any], Scores]:
    """Both engines on the pairs of ``dataset`` both could score, with paired differences.

    Returns:
        The summary, and the aligned ground truth and scores of both engines.

    Raises:
        SystemExit: If the engines disagree on whether a pair is genuine.
    """
    reference, challenger = read_scores(REFERENCE, dataset), read_scores(CHALLENGER, dataset)
    common = [key for key in reference if key in challenger]
    if any(reference[key][0] != challenger[key][0] for key in common):
        raise SystemExit("the engines' score files disagree on ground truth")
    genuine = np.array([reference[key][0] for key in common])
    first = np.array([reference[key][1] for key in common])
    second = np.array([challenger[key][1] for key in common])
    per_engine = {}
    for engine, scores in ((REFERENCE, first), (CHALLENGER, second)):
        summary = _read_json(RESULTS / f"{dataset}_{engine}" / "summary.json")
        score_set = ScoreSet(genuine=scores[genuine], impostor=scores[~genuine])
        per_engine[engine] = {
            "tenfold_accuracy": summary["lfw_10fold_accuracy"]["mean"],
            "pairs_failed_to_acquire": len(summary["pairs"]["failed_to_acquire"]),
            "images_without_face": len(summary["images"]["no_face_detected"]),
            "eer_on_common_pairs": _eer(score_set),
            "frr_at_far_0.1%_on_common_pairs": _frr_at_target(score_set),
            "frr_at_far_0.1%_counting_lost_genuine_pairs": _frr_counting_lost(summary),
        }
    differences = {}
    for name, statistic in (("eer", _eer), ("frr_at_far_0.1%", _frr_at_target)):
        ci = paired_bootstrap_difference(
            genuine, first, second, statistic, n_resamples=n_resamples, seed=seed
        )
        differences[name] = {
            "estimate": ci.estimate,
            "ci95": [ci.low, ci.high],
            "significant": not ci.low <= 0 <= ci.high,
        }
    summary = {
        "common_pairs": len(common),
        "engines": per_engine,
        f"{CHALLENGER}_minus_{REFERENCE}": differences,
    }
    return summary, (genuine, first, second)


def identification() -> dict[str, list[dict[str, Any]]]:
    """Threshold and missed matches at FPIR 1 % for each gallery size, per engine."""
    result = {}
    for engine in ENGINES:
        summary = _read_json(RESULTS / f"lfw_gallery_size_{engine}" / "summary.json")
        result[engine] = [
            {key: row[key] for key in ("gallery_size", "threshold", "fnir", "fnir_ci95")}
            for row in summary["required_threshold"]
        ]
    return result


def robustness() -> dict[str, list[dict[str, Any]]]:
    """EER change and detection losses per image defect, per engine."""
    result = {}
    for engine in ENGINES:
        summary = _read_json(RESULTS / f"lfw_robustness_{engine}" / "summary.json")
        result[engine] = [
            {
                "condition": row["condition"],
                "eer": row["eer"],
                "eer_change": row["eer_change_vs_baseline"],
                "eer_change_ci95": row["eer_change_ci95"],
                "significant": row["eer_change_significant"],
                "probe_images_without_face": row["probe_images_without_face"],
                "frr_counting_lost_pairs": row["at_baseline_threshold"][
                    "frr_counting_failures_as_rejections"
                ],
            }
            for row in summary["conditions"]
        ]
    return result


def _plot_identification(ax: Axes, rows: dict[str, list[dict[str, Any]]]) -> None:
    for engine, entries in rows.items():
        shown = [r for r in entries if r["gallery_size"] >= 30]  # enough mated searches
        fnir = np.array([r["fnir"] for r in shown]) * 100
        bounds = np.array([r["fnir_ci95"] for r in shown]) * 100
        ax.errorbar(
            [r["gallery_size"] for r in shown],
            fnir,
            yerr=[fnir - bounds[:, 0], bounds[:, 1] - fnir],
            fmt="o-",
            color=COLOURS[engine],
            lw=2,
            ms=6,
            capsize=3,
            label=engine_label(engine),
        )
    ax.set(
        xscale="log",
        xlabel="Gallery size N",
        ylabel="FNIR at FPIR 1 %, %",
        title="1:N search: enrolled people missed\nwhen false alarms are held at 1 %",
    )
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)


def _plot_robustness(ax: Axes, rows: dict[str, list[dict[str, Any]]]) -> None:
    labels = [r["condition"] for r in rows[REFERENCE]][1:]  # skip the baseline
    positions = np.arange(len(labels))[::-1]
    for offset, engine in ((0.18, REFERENCE), (-0.18, CHALLENGER)):
        entries = {r["condition"]: r for r in rows[engine]}
        change = np.array([entries[c]["eer_change"] for c in labels]) * 100
        bounds = np.array([entries[c]["eer_change_ci95"] for c in labels]) * 100
        filled = [entries[c]["significant"] for c in labels]
        for y, x, (low, high), solid in zip(
            positions + offset, change, bounds, filled, strict=True
        ):
            ax.errorbar(
                x,
                y,
                xerr=[[x - low], [high - x]],
                fmt="o",
                color=COLOURS[engine],
                mfc=COLOURS[engine] if solid else "white",
                ms=5,
                capsize=2,
            )
        ax.plot([], [], "o", color=COLOURS[engine], label=engine_label(engine))
    ax.axvline(0, color="0.2", lw=1)
    ax.set_yticks(positions, labels, fontsize=8)
    ax.set(
        xlabel="Change in EER vs clean images, percentage points",
        title="Robustness: EER change per defect\n(filled = 95 % paired interval excludes 0)",
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.3, lw=0.5)


def _plot_det(ax: Axes, scores: Scores, title: str, common_pairs: int) -> None:
    genuine, first, second = scores
    systems = {
        engine_label(engine): ScoreSet(genuine=values[genuine], impostor=values[~genuine])
        for engine, values in ((REFERENCE, first), (CHALLENGER, second))
    }
    plot_det(systems, ax=ax)
    for line, engine in zip(ax.get_lines(), ENGINES, strict=True):
        line.set_color(COLOURS[engine])
        line.set_linewidth(2)
    ax.legend(fontsize=9)
    ax.set_title(f"1:1 verification on {title}\n({common_pairs} pairs scored by both)")


def plot(scores: dict[str, Scores], summary: dict[str, Any], path: Path) -> None:
    """DET per dataset on common pairs, FNIR at FPIR 1 %, and EER change per defect."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 13))
    (lfw_ax, cplfw_ax), (id_ax, rob_ax) = axes
    for ax, dataset, title in ((lfw_ax, "lfw", "LFW"), (cplfw_ax, "cplfw", "CPLFW (head pose)")):
        _plot_det(ax, scores[dataset], title, summary["verification"][dataset]["common_pairs"])
    _plot_identification(id_ax, summary["identification"])
    _plot_robustness(rob_ax, summary["robustness"])
    fig.suptitle("Two face engines on the same benchmark", fontsize=14)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    """Collect every experiment's results for both engines and compare them."""
    parser = argparse.ArgumentParser(description="Compare face engines across experiments")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    verified, scores = {}, {}
    for dataset in DATASETS:
        verified[dataset], scores[dataset] = verification(dataset, args.seed, args.bootstrap)
    summary = {
        "reference": REFERENCE,
        "challenger": CHALLENGER,
        "verification": verified,
        "identification": identification(),
        "robustness": robustness(),
    }
    out_dir = RESULTS / "engine_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot(scores, summary, Path("docs/img/engine_comparison.png"))
    print(json.dumps(summary["verification"], indent=2))
    print(f"Results written to {out_dir}")


if __name__ == "__main__":
    main()
