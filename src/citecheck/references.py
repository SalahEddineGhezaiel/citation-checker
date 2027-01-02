"""Read a pasted text: find its [n] citations, and split each bibliography entry into fields.

An entry that matches none of the known layouts is not guessed: parse_entry returns None.
"""

import html
import re
import unicodedata
from dataclasses import dataclass

# Capital letters are written A-ZÀ-ÖØ-Þ, to include accented ones such as Á.
_MARKER = r"\[\d{1,3}(?:\s*[,;–-]\s*\d{1,3})*\]"  # "[1]", "[1, 3-5]"

# A full stop that ends a sentence: not the one in "J. Smith", "et al." or "Dr.".
# shortcut: a sentence ending in one capital ("vitamin C.") is joined to the next one; upgrade to
# a sentence-splitting library if this matters.
_STOP = (
    r"(?<!\b[A-ZÀ-ÖØ-Þ])(?<!\bal)(?<!\bvs)(?<!\bcf)(?<!\be\.g)(?<!\bi\.e)(?<!\bFig)(?<!\bEq)"
    r"(?<!\bDr)(?<!\bProf)(?<!\bMr)(?<!\bMrs)(?<!\bMs)[.?!]"
)
_SENTENCE_END = re.compile(_STOP + rf"(?:\s*{_MARKER})*(?=\s+[\"“(]?[A-ZÀ-ÖØ-Þ])")

# "and" is never part of a name: allowing it makes long lists extremely slow to match.
_NAME = r"[^\W\d_]+(?:[-'’ ](?!and\b)[^\W\d_]+)*"
_VANCOUVER_NAME = _NAME + r" [A-ZÀ-ÖØ-Þ]{1,3}"  # "van der Maaten L"
_NATURE_NAME = _NAME + r", (?:[A-ZÀ-ÖØ-Þ]\.[ -]?)+"  # "van der Maaten, L. J."


def _author_list(name: str) -> str:
    return rf"{name}(?:(?:, ?|,? ?(?:&|and) ){name})*(?:,? ?et al)?"


# Each layout is (authors)(everything after them).
_APA = re.compile(r"([^\d]+?)\s*\(((?:19|20)\d\d)[a-z]?(?:,[^)]*)?\)[.,:]?\s*(\S.*)")
_VANCOUVER = re.compile(rf"({_author_list(_VANCOUVER_NAME)})\.\s*(\S.*)")
_NATURE = re.compile(rf"({_author_list(_NATURE_NAME)})\.?\s*(\S.*)")
_IEEE = re.compile(r"([^\d\"“]+?)[,.]\s*([\"“].*)")

_QUOTED_TITLE = re.compile(r"[\"“](.+?)[,.]?[\"”](?=[\s,.]|$)")
# shortcut: a title with a question inside ("Is it? A survey") is cut at the "?", because the next
# words are usually the journal; try both cuts if step 3 shows false alarms.
_PLAIN_TITLE = re.compile(rf"(.+?){_STOP}(?=\s|$)")

_YEAR = r"((?:19|20)\d\d)"
_YEAR_PLACES = [
    rf"\({_YEAR}\)",  # Nature: "521, 436 (2015)"
    rf"\b{_YEAR}(?: [A-Z][a-z]{{2}}(?: \d+)?)?;",  # Vancouver: "2015;521:436" or "2015 May 28;521"
    rf".*(?<![\d–-]){_YEAR}(?![\d–-]|\.\d)",  # IEEE: the last year that is not a page range
]
_AFTER_THE_YEAR = re.compile(r"https?://.*|\b(?:doi|accessed|available|retrieved)\b.*", re.I)

_ET_AL = re.compile(r",?\s*(?:\bet al\b|…|\. ?\. ?\.).*")
_INITIALS = re.compile(r"(?:[^\W\d_]\.?-?){1,4}")
PARTICLES = {"van", "von", "der", "den", "de", "del", "di", "da", "du", "la", "le", "ter", "ten"}
# Letters that Unicode does not split into a plain letter and an accent.
_SPECIAL_LETTERS = str.maketrans(
    {"ø": "o", "ł": "l", "đ": "d", "ß": "ss", "æ": "ae", "œ": "oe", "ı": "i"}
)


@dataclass(frozen=True)
class Citation:
    sentence: str
    number: int


@dataclass(frozen=True)
class Entry:
    """One bibliography entry, as the user wrote it."""

    title: str
    authors: tuple[str, ...]  # surnames, in order
    year: int
    et_al: bool  # the author list is shortened


def normalise(text: str) -> str:
    """Lowercase words without accents, punctuation or markup: "Pré-<i>Test</i>" -> "pre test"."""
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", html.unescape(text)).replace("&", " and ")
    text = unicodedata.normalize("NFKD", text.lower()).translate(_SPECIAL_LETTERS)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", text))


def name_words(name: str) -> set[str]:
    return set(normalise(re.sub(r"['’]", "", name)).split())


def without_particles(words: set[str]) -> set[str]:
    """{"van", "der", "maaten"} -> {"maaten"}. A name that is only a particle ("Le") is kept."""
    return words - PARTICLES or words


def _marker_numbers(marker: str) -> list[int]:
    numbers = []
    for part in re.split(r"[,;]", marker.strip("[]")):
        ends = [int(n) for n in re.findall(r"\d+", part)]
        numbers += range(ends[0], ends[-1] + 1) if ends[0] <= ends[-1] else ends
    return numbers


def find_citations(text: str) -> list[Citation]:
    """One Citation per number, with the sentence that contains its marker."""
    citations = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        ends = [m.end() for m in _SENTENCE_END.finditer(paragraph)] + [len(paragraph)]
        start = 0
        for end in ends:
            sentence = paragraph[start:end].strip()
            start = end
            for marker in re.findall(_MARKER, sentence):
                numbers = _marker_numbers(marker)
                if 0 not in numbers:  # "[0, 1]" is an interval
                    citations += [Citation(sentence, n) for n in numbers]
    return citations


def split_bibliography(text: str) -> dict[int, str]:
    """Entries by number. Each starts a new line with "[1]" or "1." and may span several lines."""
    bracketed = re.search(r"^\s*\[\d{1,3}\]", text, re.M)
    number = r"\[(\d{1,3})\]" if bracketed else r"(\d{1,3})[.)]\s"
    _, *parts = re.split(rf"^\s*{number}", text, flags=re.M)
    entries = {}
    for n, entry in zip(map(int, parts[::2]), parts[1::2], strict=True):
        # Two entries with the same number: we cannot tell which is cited, so it is unreadable.
        entries[n] = "" if n in entries else " ".join(entry.split())
    return entries


def _surnames(authors: str) -> tuple[str, ...]:
    surnames = []
    for part in re.split(r",|;|&|\band\b", authors):
        words = [
            w
            for w in part.split()
            if not (_INITIALS.fullmatch(w) and w.isupper()) and w not in ("Jr.", "Jr")
        ]
        if words:
            surnames.append(" ".join(words).strip("."))
    return tuple(surnames)


def _find_year(text: str) -> int | None:
    text = _AFTER_THE_YEAR.sub("", text)
    for place in _YEAR_PLACES:
        if match := re.search(place, text):
            return int(match[1])
    return None


def parse_entry(text: str) -> Entry | None:
    """Title, authors and year of an APA, Vancouver, Nature or IEEE entry, or None if unreadable."""
    text = " ".join(text.split())
    year = None
    if match := _APA.fullmatch(text):
        authors, year, rest = match[1], int(match[2]), match[3]
    elif match := _VANCOUVER.fullmatch(text) or _NATURE.fullmatch(text) or _IEEE.fullmatch(text):
        authors, rest = match[1], match[2]
    else:
        return None

    title = _QUOTED_TITLE.match(rest) or _PLAIN_TITLE.match(rest)
    if title is None:
        return None
    year = year or _find_year(rest[title.end() :])
    surnames = _surnames(_ET_AL.sub("", authors))
    if year is None or not surnames or not normalise(title[1]):
        return None
    return Entry(title[1].strip(), surnames, year, bool(_ET_AL.search(authors)))
