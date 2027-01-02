"""Write a real reference as a bibliography entry, and make wrong versions of it."""

import random
import re
from dataclasses import dataclass, replace

from citecheck.references import PARTICLES, name_words, normalise, without_particles

LAYOUTS = ("APA", "IEEE", "Vancouver", "Nature")
MAX_AUTHORS = 6  # longer lists end with "et al."


@dataclass(frozen=True)
class Source:
    """What an entry is written from. Authors are full names, in order."""

    title: str
    authors: tuple[str, ...]
    year: int


def _split_name(name: str) -> tuple[list[str], str]:
    """("Laurens", "van der Maaten"): the surname is the last word and the particles before it."""
    words = name.split()
    start = len(words) - 1
    while start > 1 and words[start - 1].lower() in PARTICLES:
        start -= 1
    initials = [part[0].upper() for w in words[:start] for part in re.split(r"[.-]", w) if part]
    return initials, " ".join(words[start:])


def _join(names: list[str], last: str, shortened: bool) -> str:
    """Names with commas, and `last` (such as " & ") before the last one."""
    if shortened or len(names) == 1:
        return ", ".join(names) + (" et al." if shortened else "")
    return ", ".join(names[:-1]) + last + names[-1]


def write_entry(source: Source, layout: str) -> str:
    """One bibliography line. The journal, volume and pages are made up: we do not check them."""
    names = [_split_name(name) for name in source.authors[:MAX_AUTHORS]]
    shortened = len(source.authors) > MAX_AUTHORS
    title, year = source.title, source.year
    sentence = title if title[-1] in ".?!" else title + "."
    dotted = [" ".join(f"{i}." for i in initials) for initials, _ in names]
    surname_first = [f"{s}, {d}" if d else s for d, (_, s) in zip(dotted, names, strict=True)]

    if layout == "APA":
        return f"{_join(surname_first, ', & ', shortened)} ({year}). {sentence} Journal, 12, 45-67."
    if layout == "Nature":
        return f"{_join(surname_first, ' & ', shortened)} {sentence} Journal 12, 45-67 ({year})."
    if layout == "IEEE":
        authors = [f"{d} {s}".strip() for d, (_, s) in zip(dotted, names, strict=True)]
        authors = _join(authors, ", and ", shortened)
        return f'{authors}, "{title}," Journal, vol. 12, pp. 45-67, {year}.'
    authors = [f"{s} {''.join(initials)[:2]}".strip() for initials, s in names]
    authors = _join(authors, ", ", shortened).removesuffix(".")
    return f"{authors}. {sentence} Journal. {year};12(3):45-67."


def _long_words(title: str) -> list[re.Match]:
    return list(re.finditer(r"[^\W\d_]{5,}", title)) or list(re.finditer(r"\w+", title))


def wrong_authors(source: Source, others: list[Source], rng: random.Random) -> Source:
    """Replace one of the written authors by an author of another reference."""

    def words(name: str) -> set[str]:
        return without_particles(name_words(name))

    known = set().union(*map(words, source.authors))
    strangers = [a for o in others for a in o.authors if not words(_split_name(a)[1]) & known]
    authors = list(source.authors)
    authors[rng.randrange(min(len(authors), MAX_AUTHORS))] = rng.choice(strangers)
    return replace(source, authors=tuple(authors))


def altered_title(source: Source, others: list[Source], rng: random.Random) -> Source:
    """Replace one long word by a long word of another title."""
    old = rng.choice(_long_words(source.title))
    words = [w[0] for o in others for w in _long_words(o.title)]
    new = rng.choice([w for w in words if normalise(w) != normalise(old[0])])
    return replace(source, title=source.title[: old.start()] + new + source.title[old.end() :])


def invented_title(source: Source, others: list[Source], rng: random.Random) -> Source:
    """Join the first half of a title and the second half of another one."""
    first, second = (o.title.split() for o in rng.sample(others, 2))
    words = first[: (len(first) + 1) // 2] + second[len(second) // 2 :]
    return replace(source, title=" ".join(words))


def make_versions(source: Source, others: list[Source], rng: random.Random) -> dict[str, Source]:
    """The unchanged reference and one version per error type, named after the correct answer."""
    return {
        "unchanged": source,
        "year": replace(source, year=source.year + rng.choice([-3, -2, -1, 1, 2, 3])),
        "authors": wrong_authors(source, others, rng),
        "title": altered_title(source, others, rng),
        "not found": invented_title(source, others, rng),
    }
