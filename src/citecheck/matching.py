"""Decide whether a bibliography entry exists: compare it with what OpenAlex finds."""

from dataclasses import dataclass
from difflib import SequenceMatcher

from citecheck.lookup import LookupFailed, Record, search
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

SIMILAR_TITLE = 0.70  # chosen on the tuning half by scripts/evaluate_stage1.py


@dataclass(frozen=True)
class Result:
    """What Stage 1 returns. The abstract is the input of Stage 2."""

    verdict: str  # "found", "mismatched", "not found", "lookup failed" or "unreadable"
    mismatched: tuple[str, ...] = ()  # among "title", "authors" and "year"
    abstract: str | None = None
    reason: str = ""  # why the entry could not be checked


def _same_title(a: str, b: str) -> bool:
    # Spaces are ignored too, so "pre-training", "pre training" and "pretraining" are equal.
    return normalise(a).replace(" ", "") == normalise(b).replace(" ", "")


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalise(a), normalise(b), autojunk=False).ratio()


def _same_authors(surnames: tuple[str, ...], et_al: bool, names: tuple[str, ...]) -> bool:
    """Each surname must be in the full name at the same place. "et al." allows missing ones."""
    if len(surnames) > len(names) or (len(surnames) < len(names) and not et_al):
        return False
    return all(
        without_particles(name_words(s)) <= name_words(n)
        for s, n in zip(surnames, names, strict=False)
    )


def _differences(entry: Entry, record: Record) -> tuple[str, ...]:
    same = {
        "title": _same_title(entry.title, record.title),
        "authors": _same_authors(entry.authors, entry.et_al, record.authors),
        "year": entry.year == record.year,
    }
    return tuple(field for field, is_same in same.items() if not is_same)


def _abstract(best: Record, records: list[Record]) -> str | None:
    """The abstract of the best record, or of another record of the same paper."""
    if best.abstract:
        return best.abstract
    surnames = tuple(name.split()[-1] if name.split() else "" for name in best.authors)
    for other in records:
        if (
            other.abstract
            and surnames
            and _same_title(best.title, other.title)
            and _same_authors(surnames, False, other.authors)
        ):
            return other.abstract
    return None


def compare(entry: Entry, records: list[Record], similar_title: float) -> Result:
    same = [r for r in records if _same_title(entry.title, r.title)]
    similar = [
        r
        for r in records
        if _same_authors(entry.authors[:1], True, r.authors)
        and _similarity(entry.title, r.title) >= similar_title
    ]
    if same:
        # Several papers can share a title ("Deep learning"): right authors count most.
        best = min(
            same,
            key=lambda r: ("authors" in _differences(entry, r), len(_differences(entry, r))),
        )
    elif similar:
        # One paper can have several records: between equal titles, take the fewest differences.
        best = max(
            similar,
            key=lambda r: (_similarity(entry.title, r.title), -len(_differences(entry, r))),
        )
    else:
        return Result("not found")
    differences = _differences(entry, best)
    verdict = "mismatched" if differences else "found"
    return Result(verdict, differences, _abstract(best, records))


def check_entry(text: str, similar_title: float = SIMILAR_TITLE) -> Result:
    """Check one bibliography entry. "not found" needs two valid answers from OpenAlex."""
    entry = parse_entry(text)
    if entry is None:
        return Result("unreadable", reason="title, authors or year not recognised")
    try:
        result = compare(entry, search("search.title", entry.title), similar_title)
        if result.verdict == "not found":
            result = compare(entry, search("search", entry.title), similar_title)
    except LookupFailed as err:
        return Result("lookup failed", reason=str(err))
    return result


def check_citations(text: str, bibliography: str) -> list[tuple[Citation, Result]]:
    """One result per citation in the text. Each entry is checked once."""
    citations = find_citations(text)
    entries = split_bibliography(bibliography)
    results = {}
    for number in {c.number for c in citations}:
        if number in entries:
            results[number] = check_entry(entries[number])
        else:
            results[number] = Result("unreadable", reason=f"no entry [{number}] in bibliography")
    return [(c, results[c.number]) for c in citations]
