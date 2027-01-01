"""The gold scripts one after the other, on 100 synthetic rows from 20 papers."""

import json
import sys

import pytest
from conftest import make_row
from openpyxl import load_workbook

from citecheck.labelling import MEMBERS
from scripts import agreement, error_analysis, freeze_gold, make_labelling_sheets, score_gold

S, P, U, X = "SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CANNOT_JUDGE"


def fill(path, answers, column="label", comments=None):
    """Write answers (row id -> value) into a sheet, like a member does in Excel."""
    book = load_workbook(path)
    sheet = book.active
    header = [cell.value for cell in sheet[1]]
    for row in sheet.iter_rows(min_row=2):
        row_id = row[0].value
        if row_id in answers:
            row[header.index(column)].value = answers[row_id]
        if row_id in (comments or {}):
            row[header.index("comment")].value = comments[row_id]
    book.save(path)


@pytest.fixture
def project(tmp_path, monkeypatch, write_dataset):
    """Blank sheets in a temporary folder, and a function that runs a script there."""
    data = write_dataset([make_row(f"p{i // 5}", [S, P, U][i % 3], f"T{i}") for i in range(100)])
    splits, labels, results = (tmp_path / name for name in ("splits", "labels", "results"))
    splits.mkdir()
    results.mkdir()
    gold = {"citing_papers": [f"p{k}" for k in range(20)]}
    (splits / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    folders = {"--data": data, "--splits": splits, "--labels": labels, "--results": results}

    def run(script, *extra, only=tuple(folders)):
        options = [str(part) for name in only for part in (name, folders[name])]
        monkeypatch.setattr(sys, "argv", ["script", *options, *extra])
        script.main()

    for member in MEMBERS:
        run(make_labelling_sheets, member, "--out", str(labels), only=("--data", "--splits"))
    run.folder = tmp_path
    run.rows = json.loads((splits / "gold_assignment.json").read_text(encoding="utf-8"))
    return run


def freeze(run):
    run(freeze_gold, only=("--splits", "--labels", "--results"))


def read(run, name):
    return json.loads((run.folder / name).read_text(encoding="utf-8"))


def fill_first_answers(run):
    """Same answer on all shared rows except the first three."""
    shared, own = run.rows["shared"], run.rows["own"]
    for name in MEMBERS:
        answers = {i: [S, P, U][k % 3] for k, i in enumerate(shared)} | {i: S for i in own[name]}
        if name == "salah":
            answers |= {shared[0]: U, shared[1]: S, shared[2]: X}  # the other member: S, P, U
        fill(run.folder / f"labels/sheet_{name}.xlsx", answers)


def test_agreement_locks_nothing_until_every_row_is_filled(project):
    fill_first_answers(project)
    fill(project.folder / "labels/sheet_salah.xlsx", {project.rows["own"]["salah"][0]: None})
    with pytest.raises(ValueError, match="empty") as error:
        project(agreement)
    assert "SUPPORTED" not in str(error.value)
    assert not (project.folder / "labels/first_answers.json").exists()


def test_agreement_prints_no_label_and_runs_only_once(project, capsys):
    fill_first_answers(project)
    project(agreement)
    printed = capsys.readouterr().out
    assert "SUPPORTED" not in printed
    assert "CANNOT_JUDGE" not in printed
    report = read(project, "results/agreement.json")
    assert (report["rows_used"], report["rows_with_cannot_judge"]) == (39, 1)
    assert report["disagreements"] == 3
    assert report["three_labels"]["same_answer"] == round(37 / 39, 4)
    assert report["main_result"] == "three_labels"
    assert {len(a) for a in read(project, "labels/first_answers.json").values()} == {70}
    with pytest.raises(SystemExit):
        project(agreement)


def prepare_freeze(run, tie_label=U):
    fill_first_answers(run)
    run(agreement)
    a, b, c = run.rows["shared"][:3]
    path = run.folder / "labels/disagreements.xlsx"
    fill(path, {a: tie_label, b: P, c: X}, comments={a: "Tie rule", c: "tie rule"})


def test_freeze_counts_how_the_labels_were_reached(project):
    prepare_freeze(project)
    own = project.rows["own"]["salah"]
    fill(project.folder / "labels/sheet_salah.xlsx", {own[0]: P, own[1]: U})  # rule clarified
    freeze(project)
    assert read(project, "results/gold_labelling.json") == {
        "rows": 100,
        "shared_rows_same_first_answer": 37,
        "shared_rows_settled_by_discussion": 1,
        "shared_rows_settled_by_tie_rule": 2,
        "own_rows_changed_after_first_answer": {"abderrahmen": 0, "salah": 2},
        "cannot_judge": 1,
    }
    final = read(project, "labels/gold_labels.json")
    a, b, c = project.rows["shared"][:3]
    assert [final[str(i)] for i in (a, b, c, own[0])] == [U, P, X, P]
    with pytest.raises(SystemExit):
        freeze(project)


def test_freeze_refuses_a_changed_shared_row_and_a_wrong_tie_label(project):
    prepare_freeze(project, tie_label=S)
    with pytest.raises(ValueError, match="tie rule"):
        freeze(project)
    fill(project.folder / "labels/sheet_salah.xlsx", {project.rows["shared"][5]: X})
    with pytest.raises(ValueError, match="changed shared rows"):
        freeze(project)
    assert not (project.folder / "labels/gold_labels.json").exists()


def test_gold_is_scored_once_then_its_errors_are_counted(project, monkeypatch):
    prepare_freeze(project)
    freeze(project)
    final = read(project, "labels/gold_labels.json")
    judged = [i for i, label in final.items() if label != X]
    wrong = judged[0]
    predicted = [final[i] for i in judged]
    predicted[0] = next(label for label in (S, P) if label != final[wrong])

    def fake_models(training, pairs, folder):
        assert len(pairs) == 99
        return {"final_model": predicted, "tfidf": [U] * 99}

    monkeypatch.setattr(score_gold, "predict_new_data", fake_models)
    monkeypatch.setattr(score_gold, "load_training_data", lambda *_: ([], None, 0))
    (project.folder / "final.json").write_text('{"kind": "tfidf"}', encoding="utf-8")
    extra = ["--model", str(project.folder)]
    extra += ["--labels", str(project.folder / "labels/gold_labels.json")]
    folders = ("--data", "--splits", "--results")
    project(score_gold, *extra, only=folders)
    report = read(project, "results/gold.json")
    assert (report["n_pairs"], report["cannot_judge"]) == (99, 1)
    for kind in ("three_labels", "two_labels"):
        scores = report["models_against_human"][kind]
        assert scores["final_model"]["macro_f1"] > scores["tfidf"]["macro_f1"]
    with pytest.raises(SystemExit):
        project(score_gold, *extra, only=folders)

    monkeypatch.setattr(error_analysis, "over_limit", lambda pairs: [False] * len(pairs))
    monkeypatch.setattr(error_analysis, "load_training_data", lambda *_: ([], None, 0))
    (project.folder / "results/finetuned_predictions.json").write_text("[]", encoding="utf-8")
    project(error_analysis)
    rates = read(project, "results/errors.json")["gold_against_human"]
    assert rates["all"] == {"n_pairs": 99, "error_rate": round(1 / 99, 4)}
    with pytest.raises(SystemExit):  # the sheet may be filled by now
        project(error_analysis)
    fill(project.folder / "labels/errors.xlsx", {int(wrong): "other"}, column="cause")
    project(error_analysis, "--causes")
    assert read(project, "results/error_causes.json") == {
        "counts": {"other": 1},
        "cause_of_row": {wrong: "other"},
    }


def test_causes_fit_in_an_excel_dropdown():
    assert not any("," in cause for cause in error_analysis.CAUSES)
    assert len(",".join(error_analysis.CAUSES)) <= 253  # Excel allows 255 with the two quotes
