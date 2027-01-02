"""The evaluation from start to end, on made-up papers and with a fake search."""

import json
import random
import string
import sys
from collections import Counter

import pytest
from conftest import make_row

from citecheck import lookup
from citecheck.data import load
from citecheck.lookup import LookupFailed, Record
from citecheck.matching import Result
from scripts import evaluate_stage1
from scripts.evaluate_stage1 import ERRORS, PER_HALF, choose_references, score, write_entries

FOUND = Result("found", abstract="Text.")
PERFECT = {
    "unchanged": FOUND,
    "year": Result("mismatched", ("year",)),
    "authors": Result("mismatched", ("authors",)),
    "title": Result("mismatched", ("title",)),
    "not found": Result("not found"),
}


@pytest.fixture
def project(tmp_path, monkeypatch, write_dataset):
    """150 papers of which 5 are gold, a search that knows them all, and a way to run the script."""
    rng = random.Random(0)
    titles = [
        " ".join("".join(rng.choices(string.ascii_lowercase, k=9)) for _ in range(6))
        for _ in range(150)
    ]
    rows = [make_row(f"p{i}", "SUPPORTED", title) for i, title in enumerate(titles)]
    for i, row in enumerate(rows):
        surname = "".join(rng.choices(string.ascii_lowercase, k=8)).title()
        metadata = row["input"]["ref_metadata"].replace("B. Lee", f"B. {surname}")
        row["input"]["ref_metadata"] = metadata.replace("example.org/ref", f"example.org/{i}")
    rows[10]["input"]["ref_metadata"] = rows[0]["input"]["ref_metadata"]  # also cited by gold
    data = write_dataset(rows)
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps({"citing_papers": [f"p{i}" for i in range(5)]}), encoding="utf-8")
    papers = [
        Record(e.reference.title, e.reference.authors, e.reference.year, "Text.")
        for e in load(data)
    ]

    def search(kind, title):
        return [p for p in papers if set(p.title.split()) & set(title.split())]

    monkeypatch.setattr("citecheck.matching.search", search)
    monkeypatch.setattr("citecheck.lookup.CACHE_DIR", tmp_path / "cache")
    options = ["--data", data, "--gold", gold, "--results", tmp_path / "results"]

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["script", *map(str, options), *extra])
        evaluate_stage1.main()

    run.data, run.results = data, tmp_path / "results"
    return run


def test_references_exclude_gold_and_share_no_citing_paper(project):
    gold = {f"p{i}" for i in range(5)}
    chosen = choose_references(load(project.data), gold)
    assert chosen == choose_references(load(project.data), gold)
    papers = {e.citing_paper for e in chosen}
    assert len(chosen) == len(papers) == 2 * PER_HALF
    assert not papers & (gold | {"p10"})


def test_both_halves_have_the_same_layouts(project):
    chosen = choose_references(load(project.data), set())
    mixes = []
    for half in (chosen[:PER_HALF], chosen[PER_HALF:]):
        texts = [versions["unchanged"] for versions in write_entries(half)]
        mixes.append(
            Counter(
                (" (2020). " in t, '"' in t, "2020;" in t, t.endswith("(2020).")) for t in texts
            )
        )
    assert mixes[0] == mixes[1]
    assert len(mixes[0]) == 4


def test_perfect_answers():
    report = score([PERFECT] * 3, with_intervals=True)
    for error in ERRORS:
        assert report["errors"][error]["f1"] == {"value": 1.0, "counts": [6, 6], "ci95": [1.0, 1.0]}
    assert report["false_alarm_rate"]["value"] == 0
    assert report["abstract_coverage"]["value"] == 1


def test_scores_of_imperfect_answers():
    bad = PERFECT | {
        "unchanged": Result("mismatched", ("year",)),  # false alarm, and no abstract
        "title": Result("not found"),  # a miss for "title", and a false "not found"
        "authors": Result("unreadable"),  # a miss, flagged in no way
    }
    report = score([PERFECT, bad], with_intervals=False)
    errors = report["errors"]
    assert errors["year"]["precision"] == {"value": 0.6667, "counts": [2, 3]}
    assert errors["year"]["recall"]["value"] == 1
    assert errors["title"]["recall"]["value"] == 0.5
    assert errors["title"]["flagged_in_any_way"]["value"] == 1
    assert errors["not found"]["precision"]["counts"] == [2, 3]
    assert errors["authors"]["flagged_in_any_way"]["value"] == 0.5
    assert report["false_alarm_rate"]["counts"] == [1, 2]
    assert report["false_alarms_by_flag"]["year"] == 1
    assert report["abstract_coverage"]["counts"] == [1, 2]
    assert report["unreadable_all_versions"]["counts"] == [1, 10]


def test_unreadable_real_reference_is_not_a_false_alarm():
    report = score([PERFECT | {"unchanged": Result("unreadable")}], with_intervals=False)
    assert report["false_alarm_rate"]["counts"] == [0, 1]
    assert report["unreadable_unchanged"]["counts"] == [1, 1]


def test_tuning_then_final_once(project, monkeypatch, capsys):
    with pytest.raises(SystemExit):  # no threshold has been chosen yet
        project("--final")
    project()
    tuning = json.loads((project.results / "stage1_tuning.json").read_text(encoding="utf-8"))
    assert tuning["mean_f1"] > 0.9
    assert "ci95" not in json.dumps(tuning)
    assert not (project.results / "stage1_report.json").exists()

    monkeypatch.setattr(evaluate_stage1, "SIMILAR_TITLE", tuning["threshold"] - 0.05)
    with pytest.raises(SystemExit):  # matching.py does not use the chosen threshold
        project("--final")
    monkeypatch.setattr(evaluate_stage1, "SIMILAR_TITLE", tuning["threshold"])
    project("--final")
    report_file = project.results / "stage1_report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert len(report["errors"]["year"]["f1"]["ci95"]) == 2
    assert not set(report["row_ids"]) & set(tuning["row_ids"])

    before = report_file.read_bytes()
    capsys.readouterr()
    for mode in ([], ["--final"]):  # after the final scores, nothing can change
        with pytest.raises(SystemExit):
            project(*mode)
        assert "only once" in capsys.readouterr().err
    assert report_file.read_bytes() == before


@pytest.mark.parametrize("working_searches", [0, 50])
def test_no_scores_after_a_failed_lookup(project, monkeypatch, working_searches):
    def search(kind, title):
        nonlocal working_searches
        working_searches -= 1
        if working_searches < 0:
            raise LookupFailed("offline")
        return []

    monkeypatch.setattr("citecheck.matching.search", search)
    with pytest.raises(SystemExit, match="5 lookups failed in a row"):
        project()
    assert not project.results.exists()


def test_one_failed_lookup_is_enough_to_write_no_scores(project, monkeypatch):
    answers = iter([LookupFailed("offline")])

    def search(kind, title):
        for error in answers:
            raise error
        return []

    monkeypatch.setattr("citecheck.matching.search", search)
    with pytest.raises(SystemExit, match="1 lookups failed"):
        project()
    assert not project.results.exists()


def test_results_contain_no_entry_text(project):
    project()
    title = load(project.data)[20].reference.title
    for path in project.results.iterdir():
        assert title not in path.read_text(encoding="utf-8")
    assert (lookup.CACHE_DIR / "stage1_failures_tuning.json").exists()
