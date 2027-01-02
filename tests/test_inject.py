import random

import pytest

from citecheck.inject import LAYOUTS, Source, make_versions, write_entry
from citecheck.references import Entry, normalise, parse_entry

TSNE = Source("Visualizing data using t-SNE", ("Laurens van der Maaten", "G.-E. Hinton"), 2008)
OTHERS = [
    Source("Attention networks for translation", ("Ann Smith", "Bob Hinton"), 2017),
    Source("Measuring rainfall across mountains", ("Cara Jones",), 2011),
]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_written_entries_can_be_read_back(layout):
    entry = parse_entry(write_entry(TSNE, layout))
    assert entry == Entry(TSNE.title, ("van der Maaten", "Hinton"), 2008, et_al=False)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_long_author_lists_are_shortened(layout):
    source = Source(TSNE.title, TSNE.authors * 4, 2008)
    entry = parse_entry(write_entry(source, layout))
    assert entry == Entry(TSNE.title, ("van der Maaten", "Hinton") * 3, 2008, et_al=True)


@pytest.mark.parametrize("seed", range(20))
def test_each_version_has_exactly_one_error(seed):
    versions = make_versions(TSNE, OTHERS, random.Random(seed))
    assert versions["unchanged"] == TSNE

    year = versions["year"]
    assert 1 <= abs(year.year - 2008) <= 3
    assert (year.title, year.authors) == (TSNE.title, TSNE.authors)

    authors = versions["authors"]
    changed = [new for new, old in zip(authors.authors, TSNE.authors, strict=True) if new != old]
    assert changed in (["Ann Smith"], ["Cara Jones"])  # never Bob Hinton: the surname is the same
    assert (authors.title, authors.year) == (TSNE.title, TSNE.year)

    old_words = normalise(TSNE.title).split()
    new_words = normalise(versions["title"].title).split()
    assert sum(a != b for a, b in zip(old_words, new_words, strict=True)) == 1
    assert versions["title"].authors == TSNE.authors

    invented = versions["not found"]
    assert invented.title in (
        "Attention networks across mountains",
        "Measuring rainfall for translation",
    )
    assert (invented.authors, invented.year) == (TSNE.authors, TSNE.year)


def test_versions_are_the_same_for_the_same_seed():
    first, second = (make_versions(TSNE, OTHERS, random.Random(3)) for _ in range(2))
    assert first == second
