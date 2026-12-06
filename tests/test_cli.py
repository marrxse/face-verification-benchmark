from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fvbench import ScoreSet, eer
from fvbench.cli import ScoreFile, evaluate, main, read_scores

REPO = Path(__file__).resolve().parents[1]


def _write(path: Path, rows: list[tuple[str, str]], header: str = "genuine,score") -> Path:
    path.write_text(header + "\n" + "".join(f"{a},{b}\n" for a, b in rows), encoding="utf-8")
    return path


def _synthetic(path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    rows = [("1", f"{v:.4f}") for v in rng.normal(0.8, 0.1, 300)]
    rows += [("0", f"{v:.4f}") for v in rng.normal(0.3, 0.1, 300)]
    rows += [("1", ""), ("0", "")]
    return _write(path, rows)


class TestReadScores:
    def test_splits_classes_and_counts_unscored_rows(self, tmp_path: Path) -> None:
        file = _write(tmp_path / "s.csv", [("1", "0.9"), ("true", "0.8"), ("0", "0.1"), ("1", "")])

        data = read_scores(file)

        assert data.scores.genuine.tolist() == [0.9, 0.8]
        assert data.scores.impostor.tolist() == [0.1]
        assert (data.missing_genuine, data.missing_impostor) == (1, 0)

    def test_uses_the_named_columns(self, tmp_path: Path) -> None:
        file = _write(tmp_path / "s.csv", [("yes", "0.9"), ("no", "0.2")], header="same,sim")

        data = read_scores(file, label_column="same", score_column="sim")

        assert data.scores.genuine.tolist() == [0.9]

    @pytest.mark.parametrize(
        ("rows", "header", "message"),
        [
            ([("1", "0.9")], "label,score", "missing column"),
            ([("maybe", "0.9")], "genuine,score", "line 2: genuine"),
            ([("1", "high")], "genuine,score", "line 2: score"),
            ([("1", "nan")], "genuine,score", "line 2: score must be finite"),
            ([("1", "0.9"), ("1", "0.8")], "genuine,score", "genuine and impostor"),
        ],
    )
    def test_rejects_malformed_files(
        self, tmp_path: Path, rows: list[tuple[str, str]], header: str, message: str
    ) -> None:
        file = _write(tmp_path / "s.csv", rows, header=header)

        with pytest.raises(ValueError, match=message):
            read_scores(file)

    def test_reads_files_saved_with_a_byte_order_mark(self, tmp_path: Path) -> None:
        file = tmp_path / "s.csv"
        file.write_bytes("\ufeffgenuine,score\n1,0.9\n0,0.1\n".encode())

        assert read_scores(file).scores.genuine.tolist() == [0.9]

    def test_treats_a_short_row_as_unscored(self, tmp_path: Path) -> None:
        file = tmp_path / "s.csv"
        file.write_text("genuine,score\n1,0.9\n0,0.1\n1\n", encoding="utf-8")

        assert read_scores(file).missing_genuine == 1


class TestEvaluate:
    def test_matches_the_library_metrics(self, tmp_path: Path) -> None:
        data = read_scores(_synthetic(tmp_path / "s.csv"))

        result = evaluate(data, fars=[0.01], n_resamples=50)

        assert result["eer"]["estimate"] == eer(data.scores).far
        assert result["eer"]["ci95_low"] <= result["eer"]["estimate"] <= result["eer"]["ci95_high"]
        assert result["comparisons"] == {
            "genuine": 300,
            "impostor": 300,
            "missing_genuine": 1,
            "missing_impostor": 1,
        }

    def test_counts_unscored_genuine_rows_as_rejections(self) -> None:
        data = ScoreFile(ScoreSet([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]), 1, 0)

        item = evaluate(data, fars=[0.5], n_resamples=10)["frr_at_far"][0]

        assert item["frr"]["estimate"] == 0.0
        assert item["frr_counting_missing"] == pytest.approx(0.25)

    def test_flags_far_targets_the_data_cannot_support(self) -> None:
        data = ScoreFile(ScoreSet(np.linspace(0.5, 1, 50), np.linspace(0, 0.5, 50)), 0, 0)

        items = evaluate(data, fars=[0.5, 0.01], n_resamples=10)["frr_at_far"]

        assert [item["reliable"] for item in items] == [True, False]

    @pytest.mark.parametrize("far", [0.0, 1.0, -0.1])
    def test_rejects_far_targets_outside_the_open_unit_interval(self, far: float) -> None:
        data = ScoreFile(ScoreSet([0.9], [0.1]), 0, 0)

        with pytest.raises(ValueError, match="FAR targets"):
            evaluate(data, fars=[far])

    def test_reproduces_experiment_1_on_the_published_scores(self) -> None:
        folder = REPO / "results" / "lfw_insightface-buffalo_l"
        expected = json.loads((folder / "summary.json").read_text(encoding="utf-8"))

        result = evaluate(read_scores(folder / "scores.csv"), fars=[0.001], n_resamples=10)

        assert result["eer"]["estimate"] == pytest.approx(expected["eer"]["estimate"])
        # scores.csv keeps six decimals, so the threshold agrees to about 1e-6
        assert result["eer"]["threshold"] == pytest.approx(expected["eer"]["threshold"], abs=1e-5)
        assert result["frr_at_far"][0]["frr"]["estimate"] == pytest.approx(
            expected["frr_at_far"]["0.001"]["estimate"]
        )


class TestMain:
    def test_prints_a_report_and_writes_results(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        first = tmp_path / "a" / "scores.csv"
        second = tmp_path / "b" / "scores.csv"
        for index, file in enumerate((first, second)):
            file.parent.mkdir()
            _synthetic(file, seed=index)
        out = tmp_path / "out"

        code = main(
            [
                "evaluate",
                str(first),
                str(second),
                "--far",
                "0.1",
                "--far",
                "0.001",
                "--bootstrap",
                "20",
                "--out",
                str(out),
            ]
        )

        assert code == 0
        report = capsys.readouterr().out
        assert "EER" in report
        assert "unreliable" in report  # 300 impostors cannot support FAR 0.1 %
        assert sorted(p.name for p in out.iterdir()) == [
            "a.summary.json",
            "b.summary.json",
            "det.png",
        ]

    def test_prints_only_without_an_output_folder(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        file = _synthetic(tmp_path / "s.csv")

        assert main(["evaluate", str(file), "--bootstrap", "5"]) == 0
        assert "written" not in capsys.readouterr().out
        assert sorted(p.name for p in tmp_path.iterdir()) == ["s.csv"]

    def test_reports_a_missing_plotting_library(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(__import__("sys").modules, "matplotlib", None)
        file = _synthetic(tmp_path / "s.csv")

        code = main(["evaluate", str(file), "--bootstrap", "5", "--out", str(tmp_path / "out")])

        assert code == 0
        assert "no DET plot" in capsys.readouterr().out

    def test_uses_full_paths_when_folders_clash(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for folder in ("x", "y/x"):
            (tmp_path / folder).mkdir(parents=True)
        first = _synthetic(tmp_path / "x" / "s.csv")
        second = _synthetic(tmp_path / "y" / "x" / "s.csv")

        out = tmp_path / "out"

        assert (
            main(["evaluate", str(first), str(second), "--bootstrap", "5", "--out", str(out)]) == 0
        )
        assert str(second) in capsys.readouterr().out
        assert sorted(p.name for p in out.glob("*.json")) == [
            "1_s.summary.json",
            "2_s.summary.json",
        ]

    def test_rejects_a_bad_far_target_before_reading_any_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for bad in ("1.5", "often"):
            with pytest.raises(SystemExit):
                main(["evaluate", str(tmp_path / "nope.csv"), "--far", bad])
        assert "--far" in capsys.readouterr().err

    def test_reports_an_output_folder_it_cannot_write(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        file = _synthetic(tmp_path / "s.csv")
        blocked = tmp_path / "blocked"
        blocked.write_text("a file, not a folder", encoding="utf-8")

        assert main(["evaluate", str(file), "--bootstrap", "5", "--out", str(blocked)]) == 2
        assert "fvbench: error" in capsys.readouterr().err

    @pytest.mark.parametrize("problem", ["missing", "twice"])
    def test_returns_an_error_code_for_bad_input(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], problem: str
    ) -> None:
        file = _synthetic(tmp_path / "s.csv")
        files = [str(tmp_path / "nope.csv")] if problem == "missing" else [str(file)] * 2

        assert main(["evaluate", *files]) == 2
        assert "fvbench: error" in capsys.readouterr().err
