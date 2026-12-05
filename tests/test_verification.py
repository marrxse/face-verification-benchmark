from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fvbench.datasets.lfw import Pair
from fvbench.engines.base import Embedding, RgbImage
from fvbench.experiments.verification import (
    PairScores,
    embed_images,
    load_embeddings,
    save_embeddings,
    score_pairs,
)
from fvbench.protocols import best_accuracy_threshold, kfold_accuracy

A, B, C, BLANK = Path("a.jpg"), Path("b.jpg"), Path("c.jpg"), Path("blank.jpg")
VECTORS = {
    A: np.array([1.0, 0.0]),
    B: np.array([0.8, 0.6]),  # cos(A, B) = 0.8
    C: np.array([0.0, 1.0]),  # cos(A, C) = 0.0
}


class DictEngine:
    """Engine whose 'images' are the paths themselves; BLANK has no face."""

    name = "dict-engine"

    def __init__(self) -> None:
        self.calls: list[Path] = []

    def embed(self, image: RgbImage) -> Embedding | None:
        path = Path(bytes(image.ravel()).decode())
        self.calls.append(path)
        return VECTORS.get(path)


def path_as_image(path: Path) -> RgbImage:
    return np.frombuffer(str(path).encode(), dtype=np.uint8).reshape(1, -1, 1)


# ------------------------------------------------------------- embedding


class TestEmbedImages:
    def test_embeds_each_distinct_image_once(self) -> None:
        engine = DictEngine()

        embeddings = embed_images([A, B, A, BLANK], engine, load=path_as_image)

        assert engine.calls == [A, B, BLANK]
        assert embeddings[BLANK] is None
        assert embeddings[A] is not None

    def test_reports_progress(self) -> None:
        seen: list[tuple[int, int]] = []

        embed_images(
            [A, B], DictEngine(), load=path_as_image, progress=lambda i, n: seen.append((i, n))
        )

        assert seen == [(1, 2), (2, 2)]


class TestEmbeddingFiles:
    def test_round_trip_keeps_vectors_and_failures(self, tmp_path: Path) -> None:
        embeddings = {A: VECTORS[A], BLANK: None}
        file = tmp_path / "embeddings.npz"

        save_embeddings(file, embeddings, engine_name="dict-engine")
        loaded, engine_name = load_embeddings(file)

        assert engine_name == "dict-engine"
        assert loaded[BLANK] is None
        loaded_a = loaded[A]
        assert loaded_a is not None
        assert loaded_a.tolist() == [1.0, 0.0]


# ---------------------------------------------------------------- scoring


class TestScorePairs:
    def test_scores_pairs_and_keeps_labels_and_folds(self) -> None:
        pairs = [Pair(A, B, genuine=True, fold=0), Pair(A, C, genuine=False, fold=1)]

        result = score_pairs(pairs, {A: VECTORS[A], B: VECTORS[B], C: VECTORS[C]})

        assert result.pairs.scores.tolist() == pytest.approx([0.8, 0.0])
        assert result.pairs.genuine.tolist() == [True, False]
        assert result.pairs.folds.tolist() == [0, 1]
        assert result.failed_pairs == ()

    def test_excludes_and_reports_pairs_without_a_face(self) -> None:
        pairs = [
            Pair(A, B, genuine=True, fold=0),
            Pair(A, BLANK, genuine=True, fold=0),
            Pair(A, C, genuine=False, fold=0),
        ]

        result = score_pairs(pairs, {A: VECTORS[A], B: VECTORS[B], C: VECTORS[C], BLANK: None})

        assert result.failed_pairs == (pairs[1],)
        assert result.failure_rate == pytest.approx(1 / 3)
        assert result.scored_index == (0, 2)
        assert result.pairs.scores.size == 2

    def test_uses_probe_embeddings_for_second_image_when_given(self) -> None:
        pairs = [Pair(A, B, genuine=True, fold=0), Pair(B, A, genuine=False, fold=0)]
        clean = {A: VECTORS[A], B: VECTORS[B]}
        degraded = {A: VECTORS[C], B: VECTORS[A]}  # what each file looks like after a defect

        result = score_pairs(pairs, clean, probe_embeddings=degraded)

        # pair 1: clean A vs degraded B (= A) -> 1.0; pair 2: clean B vs degraded A (= C) -> 0.6
        assert result.pairs.scores.tolist() == pytest.approx([1.0, 0.6])

    def test_rejects_pairs_whose_images_were_never_embedded(self) -> None:
        with pytest.raises(KeyError, match="c.jpg"):
            score_pairs([Pair(A, C, genuine=False, fold=0)], {A: VECTORS[A]})

    def test_rejects_when_one_class_has_no_scores_left(self) -> None:
        with pytest.raises(ValueError, match="impostor"):
            score_pairs([Pair(A, B, genuine=True, fold=0)], {A: VECTORS[A], B: VECTORS[B]})


class TestPairScores:
    def test_splits_into_score_set(self) -> None:
        pairs = PairScores(scores=[0.9, 0.1, 0.8], genuine=[True, False, True], folds=[0, 0, 1])

        score_set = pairs.score_set()

        assert score_set.genuine.tolist() == [0.9, 0.8]
        assert score_set.impostor.tolist() == [0.1]

    def test_rejects_misaligned_arrays(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            PairScores(scores=[0.9, 0.1], genuine=[True], folds=[0, 0])


# -------------------------------------------------------- 10-fold protocol


class TestBestAccuracyThreshold:
    def test_separates_perfectly_separable_scores(self) -> None:
        scores = np.array([0.9, 0.8, 0.3, 0.2])
        genuine = np.array([True, True, False, False])

        threshold = best_accuracy_threshold(scores, genuine)

        assert 0.3 < threshold <= 0.8

    def test_maximises_accuracy_when_classes_overlap(self) -> None:
        # Accepting from 0.5 up misclassifies only the impostor at 0.6.
        scores = np.array([0.9, 0.7, 0.5, 0.6, 0.2, 0.1])
        genuine = np.array([True, True, True, False, False, False])

        threshold = best_accuracy_threshold(scores, genuine)

        accepted = scores >= threshold
        assert np.mean(accepted == genuine) == pytest.approx(5 / 6)


class TestKFoldAccuracy:
    def test_perfect_scores_give_full_accuracy(self) -> None:
        pairs = PairScores(
            scores=[0.9, 0.1, 0.8, 0.2, 0.95, 0.3],
            genuine=[True, False, True, False, True, False],
            folds=[0, 0, 1, 1, 2, 2],
        )

        result = kfold_accuracy(pairs)

        assert result.mean == 1.0
        assert result.std == 0.0
        assert len(result.fold_accuracies) == 3

    def test_threshold_is_chosen_on_the_other_folds(self) -> None:
        # Fold 1 alone would be separable at 0.5, but folds 0 and 2 put the
        # boundary at 0.65, so the 0.6 genuine pair in fold 1 is rejected.
        pairs = PairScores(
            scores=[0.7, 0.6, 0.6, 0.4, 0.7, 0.6],
            genuine=[True, False, True, False, True, False],
            folds=[0, 0, 1, 1, 2, 2],
        )

        result = kfold_accuracy(pairs)

        assert result.fold_accuracies[1] == pytest.approx(0.5)

    def test_needs_at_least_two_folds(self) -> None:
        pairs = PairScores(scores=[0.9, 0.1], genuine=[True, False], folds=[0, 0])

        with pytest.raises(ValueError, match="two folds"):
            kfold_accuracy(pairs)
