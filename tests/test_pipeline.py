from dataclasses import fields

import pytest
from check_references import BIBLIOGRAPHY, TEXT
from demo import HEADERS, WIDTHS

from citecheck import pipeline
from citecheck.matching import Result
from citecheck.pipeline import CANNOT_VERIFY, SEVERAL_PAPERS, check_text, missing_model, summary
from citecheck.references import find_citations


@pytest.fixture
def stage2(monkeypatch):
    """Replace the model. Returns the list of (sentence, abstract) it was asked about."""
    asked = []

    def fake(sentence, abstract):
        asked.append((sentence, abstract))
        return "PARTIALLY_SUPPORTED", "The closest sentence."

    monkeypatch.setattr(pipeline, "check_support", fake)
    return asked


@pytest.fixture
def stage1(monkeypatch):
    """Replace Stage 1 by one result for every citation."""

    def use(result):
        def fake(text, bibliography):
            return [(citation, result) for citation in find_citations(text)]

        monkeypatch.setattr(pipeline, "check_citations", fake)

    return use


@pytest.mark.parametrize(
    ("result", "note"),
    [
        (Result("found", abstract="We study X."), ""),
        (Result("mismatched", ("title", "year"), "We study X."), "closest paper"),
    ],
)
def test_abstract_is_given_to_stage_2(stage1, stage2, result, note):
    stage1(result)
    [row] = check_text("X causes Y [1].", "")
    assert stage2 == [("X causes Y [1].", "We study X.")]
    assert (row.number, row.existence) == (1, result.verdict)
    assert row.mismatched == ", ".join(result.mismatched)
    assert (row.support, row.closest_passage) == ("partially supported", "The closest sentence.")
    assert note in row.note


@pytest.mark.parametrize(
    ("result", "note"),
    [
        (Result("found"), "no abstract"),
        (Result("mismatched", ("year",)), "no abstract"),
        (Result("not found"), "may still exist"),
        (Result("lookup failed", reason="No connection"), "No connection. This says nothing"),
        (Result("unreadable", reason="no entry [1]"), "no entry [1]. Please check"),
    ],
)
def test_without_abstract_stage_2_is_not_called(stage1, stage2, result, note):
    stage1(result)
    [row] = check_text("X causes Y [1].", "")
    assert stage2 == []
    assert (row.existence, row.support, row.closest_passage) == (result.verdict, CANNOT_VERIFY, "")
    assert note in row.note


def test_sentence_with_only_a_marker_cannot_be_verified(stage1, stage2):
    stage1(Result("found", abstract="We study X."))
    [row] = check_text("[1].", "")
    assert stage2 == []
    assert row.support == CANNOT_VERIFY
    assert "no words" in row.note


def test_sentence_citing_two_papers_gives_two_rows(stage1, stage2):
    stage1(Result("found", abstract="We study X."))
    rows = check_text("X causes Y [1, 2]. Z is rare [3].", "")
    assert [row.number for row in rows] == [1, 2, 3]
    assert [SEVERAL_PAPERS in row.note for row in rows] == [True, True, False]


def test_share_of_cannot_verify(stage1, stage2):
    stage1(Result("not found"))
    assert summary(check_text("X [1]. Y [2].", "")) == "Cannot verify: 2 of 2 citations (100%)"
    assert summary(check_text("X causes Y.", "")).startswith("No citation")


def test_example_of_the_demo_works_without_internet(monkeypatch, stage2):
    def no_network(*args, **kwargs):
        raise OSError("no connection")

    monkeypatch.setattr("citecheck.lookup.urlopen", no_network)
    rows = check_text(TEXT, BIBLIOGRAPHY)
    assert [(row.number, row.existence, row.support == CANNOT_VERIFY) for row in rows] == [
        (1, "found", False),
        (2, "found", False),
        (3, "mismatched", True),
        (4, "not found", True),
        (5, "not found", True),
        (6, "unreadable", True),
        (8, "unreadable", True),
    ]


def test_table_has_one_header_per_field():
    assert len(HEADERS) == len(WIDTHS) == len(fields(pipeline.Row))


def test_missing_model_gives_a_clear_message(tmp_path):
    assert "scripts/train_final.py" in missing_model(tmp_path)
    (tmp_path / "final.json").write_text("{}", encoding="utf-8")
    assert missing_model(tmp_path) is None
