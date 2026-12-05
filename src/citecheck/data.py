"""Load the SemanticCite dataset into typed, validated records.

The raw JSON nests the cited paper's metadata in one text block ("Title: ...\\nAuthors: ...").
We parse it once here so the rest of the code works with plain fields, and we fail loudly
on any row that does not match the expected format instead of silently training on garbage.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

LABELS = ("SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "UNCERTAIN")
DEFAULT_PATH = Path("data/raw/SemanticCite_dataset.json")

# Titles can span several lines (e.g. MathML in the title), hence the non-greedy (?s) groups.
_METADATA = re.compile(
    r"Title:\s*(?P<title>.*?)\nAuthors:\s*(?P<authors>.*?)\nYear:\s*(?P<year>\d{4})\s*\n"
    r"URL:\s*(?P<url>\S+)\s*\n\s*Abstract:\s*(?P<abstract>.*)",
    re.DOTALL,
)


@dataclass(frozen=True)
class Reference:
    """The cited paper."""

    title: str
    authors: tuple[str, ...]
    year: int
    url: str
    abstract: str


@dataclass(frozen=True)
class Example:
    """One (citing sentence, cited paper) pair with its silver label."""

    id: int  # row index in the raw file
    citing_paper: str  # URL of the citing paper: the grouping key for all splits
    citation_text: str  # raw sentence from the citing paper, with markers like "(38)"
    claim: str  # GPT rewrite of citation_text, as provided by the dataset
    reference: Reference
    snippets: tuple[str, ...]  # passages retrieved from the cited paper's full text
    label: str  # one of LABELS, produced by GPT-4.1 (not by humans)
    confidence: float
    citation_type: str  # BACKGROUND, METHOD, RESULT_COMPARISON, ...
    numerical: bool  # the citation involves numbers
    fields: tuple[str, ...]  # research fields of the citing paper, may be empty


def parse_reference(block: str) -> Reference:
    match = _METADATA.match(block.strip())
    if match is None:
        raise ValueError(f"unrecognised metadata block: {block[:80]!r}")
    return Reference(
        title=" ".join(match["title"].split()),
        authors=tuple(a.strip() for a in match["authors"].split(",") if a.strip()),
        year=int(match["year"]),
        url=match["url"],
        abstract=match["abstract"].strip(),
    )


def _parse_row(i: int, row: dict) -> Example:
    inp, out = row["input"], row["output"]
    label = out["classification"]
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}")
    fields = row.get("citation_field")  # stored as a stringified Python list, or null
    return Example(
        id=i,
        citing_paper=row["citation_url"],
        citation_text=row["citation_text"],
        claim=inp["claim"],
        reference=parse_reference(inp["ref_metadata"]),
        snippets=tuple(s["text"] for s in inp["ref_snippets"]),
        label=label,
        confidence=float(out["confidence"]),
        citation_type=row["citation_type"],
        numerical=bool(row["citation_numerical"]),
        fields=tuple(ast.literal_eval(fields)) if fields else (),
    )


def load(path: Path | str = DEFAULT_PATH) -> list[Example]:
    """Load and validate every row; raise with the row number if one is malformed."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    examples = []
    for i, row in enumerate(rows):
        try:
            examples.append(_parse_row(i, row))
        except (KeyError, TypeError, ValueError, SyntaxError) as err:
            raise ValueError(f"row {i} of {path}: {err}") from err
    return examples
