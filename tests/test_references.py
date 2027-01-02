import pytest

from citecheck.references import (
    Citation,
    Entry,
    find_citations,
    name_words,
    normalise,
    parse_entry,
    split_bibliography,
    without_particles,
)

DEEP_LEARNING = Entry("Deep learning", ("LeCun", "Bengio", "Hinton"), 2015, et_al=False)


def test_citations_keep_their_sentence():
    text = "Nets work well [1, 3-5]. Smith et al. [2] disagree.\n\nIt is old. [6] Nobody cites it."
    first, second, third = (
        "Nets work well [1, 3-5].",
        "Smith et al. [2] disagree.",
        "It is old. [6]",
    )
    assert find_citations(text) == [
        *(Citation(first, n) for n in (1, 3, 4, 5)),
        Citation(second, 2),
        Citation(third, 6),
    ]


@pytest.mark.parametrize("title", ["Dr.", "Prof.", "Mr.", "Mrs.", "Ms."])
def test_personal_titles_do_not_end_a_sentence(title):
    text = f"It was shown by {title} Smith [1]."
    assert find_citations(text) == [Citation(text, 1)]


def test_brackets_with_a_zero_are_not_citations():
    text = "Values in [0, 1] or [0-5] are scaled [10]."
    assert find_citations(text) == [Citation(text, 10)]


@pytest.mark.parametrize(
    "text",
    ["References\n[1] First\n  entry.\n[2] Second.", "1. First entry.\n2. Second."],
)
def test_bibliography_is_split_by_number(text):
    assert split_bibliography(text) == {1: "First entry.", 2: "Second."}


def test_repeated_number_is_left_empty():
    assert split_bibliography("[1] First.\n[1] Other.\n[2] Second.") == {1: "", 2: "Second."}


def test_bibliography_without_numbers_is_empty():
    assert split_bibliography("Smith, J. (2020). A title.") == {}


@pytest.mark.parametrize(
    "text",
    [
        "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature, 521, 436–444.",
        'Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," Nature, vol. 521, pp. 436-444, 2015.',
        "Y. LeCun, Y. Bengio and G. Hinton, “Deep learning,” Nature, 2015, pp. 1929–1958.",
        "LeCun Y, Bengio Y, Hinton G. Deep learning. Nature. 2015;521(7553):1929-2001.",
        "LeCun Y, Bengio Y, Hinton G. Deep learning. Nature. 2015 May 28;521:436-44.",
        "LeCun, Y., Bengio, Y. & Hinton, G. Deep learning. Nature 521, 436–444 (2015).",
        "LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. https://doi.org/10.1/2019",
    ],
)
def test_layouts(text):
    assert parse_entry(text) == DEEP_LEARNING


@pytest.mark.parametrize(
    ("text", "title", "authors", "year", "et_al"),
    [
        (
            "van der Maaten L, Hinton G. Visualizing data using t-SNE. J Mach Learn Res. 2008;9:1.",
            "Visualizing data using t-SNE",
            ("van der Maaten", "Hinton"),
            2008,
            False,
        ),
        (
            'L. van der Maaten et al., "Visualizing data using t-SNE," JMLR, 2008.',
            "Visualizing data using t-SNE",
            ("van der Maaten",),
            2008,
            True,
        ),
        (
            "Ribeiro MT, Singh S. “Why should I trust you?”: Explaining a classifier. KDD. 2016.",
            "“Why should I trust you?”: Explaining a classifier",
            ("Ribeiro", "Singh"),
            2016,
            False,
        ),
        (
            'J.-P. Müller, "Growth of E. coli vs. Salmonella," arXiv:2005.14165, 2020.',
            "Growth of E. coli vs. Salmonella",
            ("Müller",),
            2020,
            False,
        ),
    ],
)
def test_harder_entries(text, title, authors, year, et_al):
    assert parse_entry(text) == Entry(title, authors, year, et_al)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "OpenAI website, https://openai.com",
        "Smith J. A title without a year. Nature.",
        "Something written by somebody in 2015.",
    ],
)
def test_unreadable_entries(text):
    assert parse_entry(text) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Poincaré – Møller", "poincare moller"),
        ("Pre-Training & H<sub>2</sub>O", "pre training and h2o"),
        ("p < 0.05 &amp; q > 1", "p 0 05 and q 1"),
    ],
)
def test_normalise(raw, expected):
    assert normalise(raw) == expected


def test_particles_are_ignored_unless_they_are_the_whole_name():
    assert without_particles({"van", "der", "maaten"}) == {"maaten"}
    assert without_particles({"le"}) == {"le"}


def test_apostrophes_in_names_do_not_matter():
    assert name_words("O’Brien") == name_words("OBrien")


def test_long_author_lists_are_fast():
    """A badly written pattern would take hours here, so finishing at all is the test."""
    for separator in (", ", " and ", " "):
        assert parse_entry(separator.join(["Smith J"] * 200)) is None
        assert parse_entry(separator.join(["Smith, J."] * 200) + "!") is None


@pytest.mark.parametrize(
    "text",
    [
        "Gil, R. & Ferrer, Á. Deep learning. Nature 521, 436 (2015).",
        "Gil R, Ferrer Á. Deep learning. Nature. 2015;521:436.",
        'R. Gil and Á. Ferrer, "Deep learning," Nature, 2015.',
        "Gil, R., & Ferrer, Á. (2015). Deep learning. Nature.",
    ],
)
def test_accented_initials(text):
    assert parse_entry(text) == Entry("Deep learning", ("Gil", "Ferrer"), 2015, et_al=False)
