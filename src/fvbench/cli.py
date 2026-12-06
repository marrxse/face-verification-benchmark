"""Command-line interface: evaluate the scores of any face recognition system.

Any system, open or commercial, can be evaluated without writing Python: run it
on pairs of photos, save one row per comparison to a CSV file and call

    fvbench evaluate scores.csv

The file needs a ``genuine`` column (1 for same person, 0 for different
people) and a ``score`` column (higher means more similar). An empty score
marks a comparison the system could not make, for example because no face was
found; such rows are counted, reported, and left out of the error rates, and
FRR is also given with them counted as rejections. Several files can be
evaluated at once to compare systems. ``--out`` writes a ``summary.json`` per
file and, when matplotlib is installed, a DET plot of all files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fvbench.metrics import ScoreSet, eer, frr_at_far, roc_auc
from fvbench.statistics import bootstrap_ci

__all__ = ["ScoreFile", "evaluate", "main", "read_scores"]

DEFAULT_FARS = (1e-2, 1e-3)
FEW_IMPOSTORS = 10  # fewer impostor scores beyond the threshold make FRR@FAR unreliable
_TRUE, _FALSE = frozenset({"1", "true", "yes"}), frozenset({"0", "false", "no"})


@dataclass(frozen=True)
class ScoreFile:
    """Scores read from one CSV file, and the comparisons the system could not make."""

    scores: ScoreSet
    missing_genuine: int
    missing_impostor: int


def _label(value: str, line: int) -> bool:
    text = value.strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"line {line}: genuine must be 1 or 0, got {value!r}")


def _score(value: str, line: int) -> float | None:
    if not value.strip():
        return None
    try:
        score = float(value)
    except ValueError:
        raise ValueError(f"line {line}: score must be a number, got {value!r}") from None
    if not math.isfinite(score):
        raise ValueError(f"line {line}: score must be finite, got {value!r}")
    return score


def read_scores(
    path: Path, *, label_column: str = "genuine", score_column: str = "score"
) -> ScoreFile:
    """Read a CSV file of comparisons.

    Raises:
        ValueError: If a column is missing, a value is malformed, or either
            class has no scored comparison.
    """
    genuine: list[float] = []
    impostor: list[float] = []
    missing = {True: 0, False: 0}
    # utf-8-sig also reads files saved by Excel, which start with a byte-order mark
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        absent = {label_column, score_column} - set(reader.fieldnames or ())
        if absent:
            raise ValueError(f"{path}: missing column(s) {', '.join(sorted(absent))}")
        for line, row in enumerate(reader, start=2):
            is_genuine = _label(row[label_column] or "", line)
            score = _score(row[score_column] or "", line)
            if score is None:
                missing[is_genuine] += 1
            else:
                (genuine if is_genuine else impostor).append(score)
    if not genuine or not impostor:
        raise ValueError(f"{path}: need scored genuine and impostor comparisons")
    return ScoreFile(ScoreSet(genuine, impostor), missing[True], missing[False])


def _interval(estimate: float, low: float, high: float) -> dict[str, float]:
    return {"estimate": estimate, "ci95_low": low, "ci95_high": high}


def _frr_at(far: float) -> Callable[[ScoreSet], float]:
    return lambda scores: frr_at_far(scores, far).frr


def evaluate(
    data: ScoreFile, *, fars: Sequence[float] = DEFAULT_FARS, n_resamples: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """EER, AUC and FRR at each FAR target, with bootstrap intervals.

    Raises:
        ValueError: If a FAR target is outside (0, 1) or ``n_resamples`` < 1.
    """
    if any(not 0.0 < far < 1.0 for far in fars):
        raise ValueError("FAR targets must be strictly between 0 and 1")
    scores = data.scores
    lost_genuine = data.missing_genuine
    point = eer(scores)
    eer_ci = bootstrap_ci(scores, lambda s: eer(s).far, n_resamples=n_resamples, seed=seed)
    auc_ci = bootstrap_ci(scores, roc_auc, n_resamples=n_resamples, seed=seed)
    at_far = []
    for far in fars:
        operating = frr_at_far(scores, far)
        frr_ci = bootstrap_ci(scores, _frr_at(far), n_resamples=n_resamples, seed=seed)
        rejected = operating.frr * scores.genuine.size + lost_genuine
        at_far.append(
            {
                "far_target": far,
                "threshold": operating.threshold,
                "far": operating.far,
                "frr": _interval(frr_ci.estimate, frr_ci.low, frr_ci.high),
                "frr_counting_missing": rejected / (scores.genuine.size + lost_genuine),
                "impostors_beyond_threshold": far * scores.impostor.size,
                "reliable": far * scores.impostor.size >= FEW_IMPOSTORS,
            }
        )
    return {
        "comparisons": {
            "genuine": int(scores.genuine.size),
            "impostor": int(scores.impostor.size),
            "missing_genuine": data.missing_genuine,
            "missing_impostor": data.missing_impostor,
        },
        "eer": {
            **_interval(eer_ci.estimate, eer_ci.low, eer_ci.high),
            "threshold": point.threshold,
        },
        "auc": _interval(auc_ci.estimate, auc_ci.low, auc_ci.high),
        "frr_at_far": at_far,
        "bootstrap": {"resamples": n_resamples, "seed": seed, "unit": "comparison"},
    }


def _report(name: str, result: dict[str, Any]) -> str:
    counts = result["comparisons"]
    lines = [
        f"{name}",
        f"  comparisons: {counts['genuine']} genuine, {counts['impostor']} impostor"
        f" (not scored: {counts['missing_genuine']} genuine,"
        f" {counts['missing_impostor']} impostor)",
        "  EER  {estimate:.3%}  95 % CI {ci95_low:.3%} to {ci95_high:.3%}"
        "  threshold {threshold:.4f}".format(**result["eer"]),
        "  AUC  {estimate:.5f}  95 % CI {ci95_low:.5f} to {ci95_high:.5f}".format(**result["auc"]),
    ]
    for item in result["frr_at_far"]:
        frr = item["frr"]
        line = (
            f"  FRR at FAR {item['far_target']:.3%}: {frr['estimate']:.3%}"
            f"  95 % CI {frr['ci95_low']:.3%} to {frr['ci95_high']:.3%}"
            f"  threshold {item['threshold']:.4f}"
        )
        if not item["reliable"]:
            line += (
                "  (unreliable: the FAR budget allows only about"
                f" {item['impostors_beyond_threshold']:.2g} impostor scores)"
            )
        lines.append(line)
    return "\n".join(lines)


def _names(paths: Sequence[Path]) -> list[str]:
    """Short unique labels: file names, else folder names, else full paths."""
    for candidates in (
        [path.stem for path in paths],
        [path.parent.name for path in paths],
        [str(path) for path in paths],
    ):
        if len(set(candidates)) == len(candidates):
            return candidates
    raise ValueError("the same file is given twice")


def _plot(systems: dict[str, ScoreSet], path: Path) -> bool:
    try:
        import matplotlib as mpl
    except ImportError:
        return False
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from fvbench.plotting import plot_det

    figure, ax = plt.subplots(figsize=(6, 5.5))
    plot_det(systems, ax=ax)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return True


def _far_target(text: str) -> float:
    try:
        far = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0.0 < far < 1.0:
        raise argparse.ArgumentTypeError(f"must be strictly between 0 and 1, got {far}")
    return far


def _write(out: Path, systems: dict[str, ScoreSet], results: dict[str, dict[str, Any]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for index, (name, result) in enumerate(results.items(), start=1):
        safe = name if "/" not in name else f"{index}_{Path(name).stem}"
        (out / f"{safe}.summary.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    plotted = _plot(systems, out / "det.png")
    note = "" if plotted else " (no DET plot: install fvbench[plot])"
    print(f"results written to {out}{note}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fvbench", description="Reproducible evaluation of face recognition systems."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "evaluate", help="EER, AUC and FRR at FAR, with intervals, for CSV files of scores"
    )
    run.add_argument("files", nargs="+", type=Path, help="CSV files with genuine and score columns")
    run.add_argument(
        "--far",
        type=_far_target,
        action="append",
        help="FAR target for FRR at FAR; repeat for several (default 0.01 and 0.001)",
    )
    run.add_argument("--label-column", default="genuine")
    run.add_argument("--score-column", default="score")
    run.add_argument("--bootstrap", type=int, default=1000, help="resamples for the intervals")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", type=Path, help="directory for summary.json files and a DET plot")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the process exit code."""
    args = _parser().parse_args(argv)
    fars = tuple(args.far) if args.far else DEFAULT_FARS
    try:
        names = _names(args.files)
        systems, results = {}, {}
        for name, path in zip(names, args.files, strict=True):
            data = read_scores(path, label_column=args.label_column, score_column=args.score_column)
            systems[name] = data.scores
            results[name] = evaluate(data, fars=fars, n_resamples=args.bootstrap, seed=args.seed)
            print(_report(name, results[name]))
        if args.out:
            _write(args.out, systems, results)
    except (OSError, ValueError) as error:
        print(f"fvbench: error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
