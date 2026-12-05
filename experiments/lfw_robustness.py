"""Experiment 3: how image defects change face verification on LFW.

For each of 16 defect conditions the second photo of every LFW View 2 pair is
degraded, while the first stays clean (a clean enrolment photo against a
degraded live capture). Both genuine and impostor pairs are degraded, so the
experiment measures the change in *discrimination*, not just a drop in
similarity. For every condition it reports:

* failures to acquire: images in which no face is detected any more;
* EER with a 95 % bootstrap interval;
* the change in EER against the clean baseline with a *paired* bootstrap
  interval over the same pairs, and whether that interval excludes zero;
* FAR and FRR at the baseline EER threshold, i.e. what happens to a deployed
  system whose threshold was tuned on clean images;
* mean genuine and impostor similarity.

Clean embeddings come from Experiment 1 (run ``lfw_verification.py`` first).
Degraded embeddings are cached per condition in ``results/raw/robustness``,
so an interrupted run resumes where it stopped. Run from the repository root:

    python experiments/lfw_robustness.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import zlib
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from fvbench import ScoreSet, bootstrap_ci, eer, operating_point
from fvbench.datasets.images import load_rgb
from fvbench.datasets.lfw import Pair, prepare_lfw
from fvbench.degradations import Degradation, standard_conditions
from fvbench.engines import FaceEngine
from fvbench.engines.base import Embedding, RgbImage
from fvbench.engines.registry import DEFAULT_ENGINE, ENGINE_NAMES, create_engine, engine_label
from fvbench.experiments.verification import (
    VerificationResult,
    embed_images,
    load_embeddings,
    save_embeddings,
    score_pairs,
)
from fvbench.statistics import paired_bootstrap_difference

Embeddings = dict[Path, Embedding | None]

CHECKPOINT_EVERY = 500
FAMILY_COLOURS = {
    "baseline": "0.4",
    "rotation": "tab:blue",
    "resolution": "tab:orange",
    "overexposure": "tab:olive",
    "noise": "tab:purple",
    "jpeg": "tab:red",
    "motion blur": "tab:cyan",
}


def eer_rate(scores: ScoreSet) -> float:
    """EER as a single number, for bootstrapping."""
    return eer(scores).far


def slug(label: str) -> str:
    """File-system friendly version of a condition label."""
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def image_seed(path: Path, root: Path) -> int:
    """Stable per-image seed, so random defects are reproducible across runs."""
    return zlib.crc32(path.relative_to(root).as_posix().encode())


def degraded_embeddings(
    probes: list[Path],
    engine: FaceEngine,
    condition: Degradation,
    image_root: Path,
    cache_dir: Path,
) -> Embeddings:
    """Embeddings of the degraded probe images, computed once and cached.

    Progress is checkpointed every ``CHECKPOINT_EVERY`` images to a ``.partial``
    file, so stopping the run loses at most one chunk of work.
    """
    cache = cache_dir / f"{slug(condition.label)}.npz"
    partial = cache_dir / f"{slug(condition.label)}.partial.npz"
    embeddings: Embeddings = {}
    for candidate in (cache, partial):
        if candidate.exists():
            cached, engine_name = load_embeddings(candidate)
            if engine_name == engine.name:
                embeddings = cached
                break
    if set(probes) <= embeddings.keys():
        return embeddings

    def load(path: Path) -> RgbImage:
        return condition.apply(load_rgb(path), seed=image_seed(path, image_root))

    remaining = [path for path in probes if path not in embeddings]
    print(f"    {len(probes) - len(remaining)} cached, {len(remaining)} to embed", flush=True)
    started = time.monotonic()
    for start in range(0, len(remaining), CHECKPOINT_EVERY):
        chunk = remaining[start : start + CHECKPOINT_EVERY]
        embeddings.update(embed_images(chunk, engine, load=load))
        save_embeddings(partial, embeddings, engine_name=engine.name)
        done = start + len(chunk)
        rate = done / (time.monotonic() - started)
        print(f"    {done}/{len(remaining)} images ({rate:.1f}/s)", flush=True)

    save_embeddings(cache, embeddings, engine_name=engine.name)
    partial.unlink(missing_ok=True)
    return embeddings


def analyse(
    condition: Degradation,
    result: VerificationResult,
    baseline: VerificationResult,
    probe_embeddings: Embeddings,
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """All reported numbers for one condition."""
    scores = result.pairs.score_set()
    baseline_threshold = eer(baseline.pairs.score_set()).threshold
    fixed = operating_point(scores, baseline_threshold)
    # A probe with no detectable face is rejected by a deployed system: an error for
    # a genuine pair, a correct outcome for an impostor pair.
    failed_genuine = sum(pair.genuine for pair in result.failed_pairs)
    failed_impostor = len(result.failed_pairs) - failed_genuine
    all_genuine = scores.genuine.size + failed_genuine
    all_impostor = scores.impostor.size + failed_impostor
    eer_ci = bootstrap_ci(scores, eer_rate, n_resamples=n_resamples, seed=seed)

    shared = sorted(set(result.scored_index) & set(baseline.scored_index))
    in_result = {index: row for row, index in enumerate(result.scored_index)}
    in_baseline = {index: row for row, index in enumerate(baseline.scored_index)}
    rows_result = [in_result[index] for index in shared]
    rows_baseline = [in_baseline[index] for index in shared]
    delta = paired_bootstrap_difference(
        baseline.pairs.genuine[rows_baseline],
        baseline.pairs.scores[rows_baseline],
        result.pairs.scores[rows_result],
        eer_rate,
        n_resamples=n_resamples,
        seed=seed,
    )
    return {
        "condition": condition.label,
        "family": condition.family,
        "level": condition.level,
        "probe_images_without_face": sum(vector is None for vector in probe_embeddings.values()),
        "pairs_scored": int(result.pairs.scores.size),
        "pairs_failed": len(result.failed_pairs),
        "eer": eer_ci.estimate,
        "eer_ci95": [eer_ci.low, eer_ci.high],
        "eer_change_vs_baseline": delta.estimate,
        "eer_change_ci95": [delta.low, delta.high],
        "eer_change_significant": bool(delta.low > 0 or delta.high < 0),
        "pairs_in_paired_comparison": len(shared),
        "at_baseline_threshold": {
            "threshold": baseline_threshold,
            "far": fixed.far,
            "frr": fixed.frr,
            "far_counting_failures_as_rejections": fixed.far * scores.impostor.size / all_impostor,
            "frr_counting_failures_as_rejections": (
                fixed.frr * scores.genuine.size + failed_genuine
            )
            / all_genuine,
        },
        "failed_genuine_pairs": failed_genuine,
        "failed_impostor_pairs": failed_impostor,
        "mean_genuine_similarity": float(np.mean(scores.genuine)),
        "mean_impostor_similarity": float(np.mean(scores.impostor)),
    }


def plot_results(rows: list[dict[str, Any]], label: str, path: Path) -> None:
    """EER change with paired intervals, and fixed-threshold error rates, per condition."""
    labels = [row["condition"] for row in rows]
    positions = np.arange(len(rows))[::-1]
    colours = [FAMILY_COLOURS[row["family"]] for row in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 7), sharey=True)

    changes = np.array([row["eer_change_vs_baseline"] for row in rows]) * 100
    bounds = np.array([row["eer_change_ci95"] for row in rows]) * 100
    errors = np.vstack([changes - bounds[:, 0], bounds[:, 1] - changes])
    for y, x, low, high, colour, row in zip(
        positions, changes, errors[0], errors[1], colours, rows, strict=True
    ):
        filled = row["eer_change_significant"]
        left.errorbar(
            x,
            y,
            xerr=[[low], [high]],
            fmt="o",
            color=colour,
            mfc=colour if filled else "white",
            capsize=3,
        )
    left.axvline(0, color="black", linewidth=1)
    left.set_yticks(positions, labels)
    left.set_xlabel("Change in EER vs clean images, percentage points")
    left.set_title("EER change, 95 % paired bootstrap interval\n(filled = interval excludes zero)")
    left.grid(axis="x", alpha=0.3)

    far = np.array([row["at_baseline_threshold"]["far"] for row in rows]) * 100
    frr = np.array([row["at_baseline_threshold"]["frr"] for row in rows]) * 100
    frr_total = (
        np.array(
            [row["at_baseline_threshold"]["frr_counting_failures_as_rejections"] for row in rows]
        )
        * 100
    )
    height = 0.38
    right.barh(positions + height / 2, frr, height, color="tab:blue", label="FRR, scored pairs")
    right.barh(
        positions + height / 2,
        frr_total - frr,
        height,
        left=frr,
        color="tab:blue",
        alpha=0.35,
        hatch="//",
        label="+ genuine pairs lost to detection",
    )
    right.barh(positions - height / 2, far, height, color="tab:red", label="FAR")
    right.set_xlabel("Error rate at the clean-data EER threshold, %")
    right.set_title("A deployed threshold under each defect\n(clean-data EER threshold)")
    right.legend(loc="upper right")
    right.grid(axis="x", alpha=0.3)

    fig.suptitle(f"{label} on LFW: robustness to image defects", fontsize=14)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_examples(conditions: tuple[Degradation, ...], path: Path) -> None:
    """All conditions applied to one public-domain portrait (NASA astronaut Eileen Collins)."""
    from skimage import data  # ships with scikit-image, pulled in by the insightface extra

    # Untyped where scikit-image is installed, missing (Any) where it is not, e.g. in CI.
    astronaut = data.astronaut()  # type: ignore[no-untyped-call,unused-ignore]
    portrait = np.asarray(astronaut[0:300, 100:350], dtype=np.uint8)
    columns = 4
    rows = -(-len(conditions) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.6, rows * 3.0))
    for axis in axes.ravel():
        axis.axis("off")
    for axis, condition in zip(axes.ravel(), conditions, strict=False):
        axis.imshow(condition.apply(portrait, seed=0))
        axis.set_title(condition.label, fontsize=9)
    fig.suptitle("Defect conditions (public-domain NASA portrait)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def write_table(rows: list[dict[str, Any]], path: Path) -> None:
    """Flat CSV of the per-condition results."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "condition",
                "pairs_failed",
                "eer_pct",
                "eer_ci_low_pct",
                "eer_ci_high_pct",
                "eer_change_pp",
                "change_ci_low_pp",
                "change_ci_high_pp",
                "significant",
                "far_at_baseline_threshold_pct",
                "frr_at_baseline_threshold_pct",
                "frr_incl_failures_pct",
                "mean_genuine",
                "mean_impostor",
            ]
        )
        for row in rows:
            fixed = row["at_baseline_threshold"]
            writer.writerow(
                [
                    row["condition"],
                    row["pairs_failed"],
                    f"{row['eer'] * 100:.3f}",
                    f"{row['eer_ci95'][0] * 100:.3f}",
                    f"{row['eer_ci95'][1] * 100:.3f}",
                    f"{row['eer_change_vs_baseline'] * 100:.3f}",
                    f"{row['eer_change_ci95'][0] * 100:.3f}",
                    f"{row['eer_change_ci95'][1] * 100:.3f}",
                    int(row["eer_change_significant"]),
                    f"{row['at_baseline_threshold']['far'] * 100:.3f}",
                    f"{row['at_baseline_threshold']['frr'] * 100:.3f}",
                    f"{fixed['frr_counting_failures_as_rejections'] * 100:.3f}",
                    f"{row['mean_genuine_similarity']:.4f}",
                    f"{row['mean_impostor_similarity']:.4f}",
                ]
            )


def main() -> None:
    """Run every condition, then analyse and plot."""
    parser = argparse.ArgumentParser(description="Face engine robustness to image defects on LFW")
    parser.add_argument("--data-dir", type=Path, default=Path("data/lfw"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-pairs", type=int, default=None, help="use N pairs, half of each class (smoke test)"
    )
    parser.add_argument("--engine", choices=ENGINE_NAMES, default=DEFAULT_ENGINE)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    engine = create_engine(args.engine)
    cache_dir = args.cache_dir or Path("results/raw/robustness") / engine.name
    pairs: list[Pair] = prepare_lfw(args.data_dir)
    if args.max_pairs:  # smoke test: the first pairs of each class
        half = args.max_pairs // 2
        pairs = [p for p in pairs if p.genuine][:half] + [p for p in pairs if not p.genuine][:half]
    image_root = args.data_dir / "lfw"
    clean_cache = Path("results/raw") / f"lfw_{engine.name}_embeddings.npz"
    if not clean_cache.exists():
        raise SystemExit(f"{clean_cache} not found: run experiments/lfw_verification.py first")
    clean, _ = load_embeddings(clean_cache)

    conditions = standard_conditions()
    probes = list(dict.fromkeys(pair.image_b for pair in pairs))
    baseline = score_pairs(pairs, clean)
    rows = []
    for number, condition in enumerate(conditions, start=1):
        print(f"[{number}/{len(conditions)}] {condition.label}", flush=True)
        if condition.family == "baseline":
            probe_embeddings: Embeddings = {path: clean[path] for path in probes}
        else:
            probe_embeddings = degraded_embeddings(probes, engine, condition, image_root, cache_dir)
        result = score_pairs(pairs, clean, probe_embeddings=probe_embeddings)
        rows.append(
            analyse(
                condition,
                result,
                baseline,
                probe_embeddings,
                n_resamples=args.bootstrap,
                seed=args.seed,
            )
        )

    out_dir = args.out_dir or Path("results") / f"lfw_robustness_{engine.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "engine": engine.name,
        "dataset": "LFW View 2; image_b of every pair degraded, image_a clean",
        "bootstrap": {"resamples": args.bootstrap, "seed": args.seed},
        "conditions": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_table(rows, out_dir / "table.csv")
    figures = out_dir if args.max_pairs else Path("docs/img")
    plot_results(rows, engine_label(engine.name), figures / f"lfw_robustness_{engine.name}.png")
    plot_examples(conditions, figures / "degradation_examples.png")
    print(f"Results written to {out_dir}")


if __name__ == "__main__":
    main()
