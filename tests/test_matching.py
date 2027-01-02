from urllib.error import URLError

import pytest
from conftest import make_work

from citecheck.matching import Result, check_citations, check_entry

AUTHORS = ["Laurens van der Maaten", "Geoffrey E. Hinton"]
TSNE = make_work("Visualizing Data using t-SNE", AUTHORS, 2008, "We present t-SNE.")
OTHER = make_work("Something else entirely", ["Ann Smith"], 2008)
ENTRY = "van der Maaten L, Hinton G. Visualizing data using t-SNE. JMLR. 2008;9:1."


def test_correct_reference(openalex):
    asked = openalex([OTHER, TSNE])
    assert check_entry(ENTRY) == Result("found", abstract="We present t-SNE.")
    assert len(asked) == 1


@pytest.mark.parametrize(
    ("old", "new", "fields"),
    [
        ("2008", "2011", ("year",)),
        ("Hinton G", "Bengio Y", ("authors",)),
        (", Hinton G", "", ("authors",)),  # an author is missing
        ("van der Maaten L, Hinton G", "Hinton G, van der Maaten L", ("authors",)),
        ("Visualizing", "Explaining", ("title",)),
    ],
)
def test_each_error_type(openalex, old, new, fields):
    openalex([OTHER, TSNE])
    result = check_entry(ENTRY.replace(old, new))
    assert result == Result("mismatched", fields, "We present t-SNE.")


def test_et_al_allows_missing_authors(openalex):
    openalex([TSNE])
    assert check_entry(ENTRY.replace(", Hinton G", ", et al")).verdict == "found"


def test_invented_paper_is_searched_twice(openalex):
    asked = openalex([], [OTHER])
    assert check_entry("Doe J. Pigeons forecast rain. Nature. 2021;1:1.") == Result("not found")
    assert "?search.title=" in asked[0].full_url
    assert "?search=" in asked[1].full_url


def test_similar_title_by_someone_else_is_not_found(openalex):
    openalex([TSNE], [TSNE])
    entry = "Doe J. Visualizing data using maps. JMLR. 2008;9:1."
    assert check_entry(entry).verdict == "not found"


def test_general_search_can_find_the_paper(openalex):
    openalex([], [TSNE])
    assert check_entry(ENTRY).verdict == "found"


@pytest.mark.parametrize("answers", [[URLError("offline")], [[], URLError("offline")]])
def test_failed_lookup_is_never_not_found(openalex, answers):
    openalex(*answers)
    result = check_entry(ENTRY)
    assert result.verdict == "lookup failed"
    assert "offline" in result.reason


def test_unreadable_entry_is_not_looked_up(openalex):
    asked = openalex()
    assert check_entry("OpenAI website").verdict == "unreadable"
    assert asked == []


def test_accents_and_hyphens_do_not_matter(openalex):
    openalex([make_work("Pretraining Poincaré‐maps", ["Søren Müller-Lüdenscheidt"], 2020)])
    entry = "Muller-Ludenscheidt S. Pre-training Poincare maps. Nature. 2020;1:1."
    assert check_entry(entry).verdict == "found"


def test_surnames_that_look_like_particles(openalex):
    openalex([make_work("A study of rain", ["Lanying Du", "Suvranu De", "Quoc Le"], 2020)])
    assert check_entry("Du L, De S, Le Q. A study of rain. Nature. 2020;1:1.").verdict == "found"


def test_best_of_several_papers_with_the_same_title(openalex):
    by_goodfellow = make_work("Deep Learning", ["Ian Goodfellow"], 2016)
    by_lecun = make_work("Deep learning", ["Yann LeCun"], 2015)
    openalex([by_goodfellow, by_lecun])
    # one field differs for each paper: the one with the right author is the cited one
    assert check_entry("LeCun Y. Deep learning. Nature. 2016;5:4.").mismatched == ("year",)


def test_altered_title_uses_the_record_with_the_right_year(openalex):
    openalex([make_work("Visualizing data using t-SNE", AUTHORS, 2007), TSNE])
    assert check_entry(ENTRY.replace("Visualizing", "Explaining")).mismatched == ("title",)


def test_abstract_comes_from_another_record_of_the_same_paper(openalex):
    title = "Visualizing data using t-SNE"
    without = make_work(title, AUTHORS, 2008, None)
    namesake = make_work(title, ["Ann Smith"], 2008, "Wrong paper.")
    preprint = make_work(title, ["L. van der Maaten", "G. Hinton"], 2007, "Right paper.")
    openalex([without, namesake, preprint])
    assert check_entry(ENTRY) == Result("found", abstract="Right paper.")


def test_no_abstract_is_taken_from_a_namesake(openalex):
    title = "Visualizing data using t-SNE"
    openalex([make_work(title, AUTHORS, 2008, None), make_work(title, ["Ann Smith"], 2008)])
    assert check_entry(ENTRY) == Result("found", abstract=None)


def test_marker_without_an_entry_is_reported(openalex):
    asked = openalex([TSNE])
    results = check_citations("We use t-SNE [1, 7]. It is old [1].", f"[1] {ENTRY}")
    assert [(c.number, r.verdict) for c, r in results] == [
        (1, "found"),
        (7, "unreadable"),
        (1, "found"),
    ]
    assert "no entry [7]" in results[1][1].reason
    assert len(asked) == 1
