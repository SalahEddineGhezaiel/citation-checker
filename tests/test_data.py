import pytest
from conftest import make_row

from citecheck.data import load


def test_load_parses_reference_and_fields(write_dataset):
    [ex] = load(write_dataset([make_row("p1", "SUPPORTED")]))
    assert ex.reference.title == "A study of X"
    assert ex.reference.authors == ("A. Smith", "B. Lee")
    assert ex.reference.year == 2020
    assert ex.reference.abstract == "We study X and find Y."
    assert ex.fields == ("Medicine",)
    assert len(ex.snippets) == 3
    assert ex.citing_paper == "p1"


def test_multiline_title_is_joined(write_dataset):
    [ex] = load(write_dataset([make_row("p1", "SUPPORTED", title="Neutrino\nbackgrounds")]))
    assert ex.reference.title == "Neutrino backgrounds"


def test_missing_field_gives_empty_tuple(write_dataset):
    [ex] = load(write_dataset([make_row("p1", "SUPPORTED", field=None)]))
    assert ex.fields == ()


def test_bad_row_reports_its_index(write_dataset):
    rows = [make_row("p1", "SUPPORTED"), make_row("p1", "MAYBE")]
    with pytest.raises(ValueError, match="row 1"):
        load(write_dataset(rows))
