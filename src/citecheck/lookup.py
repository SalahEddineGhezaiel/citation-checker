"""Search OpenAlex for a title. Every valid answer is saved on disk, so it is only asked once.

Only the title is sent: no name, email or key.
"""

import hashlib
import http.client
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from citecheck.references import normalise

API = "https://api.openalex.org/works"
CACHE_DIR = Path("data/cache")
FIELDS = "title,publication_year,authorships,abstract_inverted_index"


class LookupFailed(Exception):
    """We got no usable answer. This says nothing about whether the paper exists."""


@dataclass(frozen=True)
class Record:
    """One paper as OpenAlex describes it."""

    title: str
    authors: tuple[str, ...]  # full names, in order
    year: int | None
    abstract: str | None


def rebuild_abstract(index: dict[str, list[int]] | None) -> str | None:
    """OpenAlex stores {word: [positions]}. Put the words back in order."""
    words = {position: word for word, positions in (index or {}).items() for position in positions}
    return " ".join(words[position] for position in sorted(words)) or None


def _records(answer: dict) -> list[Record]:
    return [
        Record(
            title=work["title"] or "",
            authors=tuple(a["author"]["display_name"] or "" for a in work["authorships"]),
            year=work["publication_year"],
            abstract=rebuild_abstract(work["abstract_inverted_index"]),
        )
        for work in answer["results"]
    ]


def search(kind: str, title: str) -> list[Record]:
    """Best matches for a title. kind is "search.title" (titles only) or "search" (all the text)."""
    # Without punctuation and capitals, no word can act as an operator ("?", "*", "NOT").
    query = {kind: normalise(title), "per-page": 10, "select": FIELDS}
    url = f"{API}?{urlencode(query)}"
    path = CACHE_DIR / f"{hashlib.sha256(url.encode()).hexdigest()[:20]}.json"
    if path.exists():
        return _records(json.loads(path.read_text(encoding="utf-8"))["answer"])

    try:
        with urlopen(url, timeout=30) as response:
            answer = json.load(response)
        records = _records(answer)
        incomplete = answer["meta"].get("timed_out")
    # OSError covers no connection, timeouts and HTTP errors such as 429 (daily limit reached).
    except (OSError, http.client.HTTPException) as err:
        raise LookupFailed(f"OpenAlex could not be reached: {err}") from err
    except (ValueError, KeyError, TypeError, AttributeError) as err:
        raise LookupFailed("OpenAlex sent an answer we cannot read") from err
    if incomplete:
        raise LookupFailed("OpenAlex ran out of time and sent incomplete results")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    saved = {"date": date.today().isoformat(), "url": url, "answer": answer}
    unfinished = path.with_suffix(".tmp")  # so that an interrupted write never leaves a broken file
    unfinished.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    unfinished.replace(path)
    return records
