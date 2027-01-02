"""Join the two stages: one row per citation, in words that ask a person to check."""

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from citecheck.clean import clean
from citecheck.matching import check_citations
from citecheck.model import FINAL_MODEL, check_support

CANNOT_VERIFY = "cannot verify"

# One note per Stage 1 verdict. {reason} is the reason given by Stage 1.
NOTES = {
    "found": "",
    "mismatched": "Compared with the closest paper we found. Check that it is the one you meant.",
    "not found": "Not found in OpenAlex. The paper may still exist: please search for it by hand.",
    "lookup failed": "{reason}. This says nothing about the paper.",
    "unreadable": "{reason}. Please check this entry by hand.",
}
NO_ABSTRACT = "OpenAlex has no abstract for this paper."
NO_WORDS = "The sentence has no words besides its markers."
SEVERAL_PAPERS = "This sentence cites several papers: this one may support only a part of it."


@dataclass(frozen=True)
class Row:
    """The result for one citation, as shown on the page."""

    number: int
    sentence: str
    existence: str  # the Stage 1 verdict
    mismatched: str  # "title, year", or empty
    support: str  # "supported", "partially supported", "unsupported" or "cannot verify"
    closest_passage: str  # empty if the support cannot be verified
    note: str


def check_text(text: str, bibliography: str) -> list[Row]:
    """One row per citation. Stage 2 is called only if Stage 1 gives an abstract."""
    results = check_citations(text, bibliography)
    cited = defaultdict(set)  # the papers cited by each sentence
    for citation, _ in results:
        cited[citation.sentence].add(citation.number)

    rows = []
    for citation, result in results:
        notes = [NOTES[result.verdict].format(reason=result.reason)]
        support, passage = CANNOT_VERIFY, ""
        if result.abstract is None:
            if result.verdict in ("found", "mismatched"):
                notes.append(NO_ABSTRACT)
        elif not re.search(r"\w", clean(citation.sentence)):  # check_support refuses these
            notes.append(NO_WORDS)
        else:
            label, passage = check_support(citation.sentence, result.abstract)
            support = label.lower().replace("_", " ")
            if len(cited[citation.sentence]) > 1:
                notes.append(SEVERAL_PAPERS)
        rows.append(
            Row(
                number=citation.number,
                sentence=citation.sentence,
                existence=result.verdict,
                mismatched=", ".join(result.mismatched),
                support=support,
                closest_passage=passage,
                note=" ".join(note for note in notes if note),
            )
        )
    return rows


def summary(rows: list[Row]) -> str:
    """The share of "cannot verify" in this text. It is not a result of our evaluation."""
    if not rows:
        return "No citation such as [1] was found in the text."
    n = sum(row.support == CANNOT_VERIFY for row in rows)
    return f"Cannot verify: {n} of {len(rows)} citations ({n / len(rows):.0%})"


def missing_model(folder: Path = FINAL_MODEL) -> str | None:
    """What to do if the final model is not there, or None if it is."""
    if (folder / "final.json").exists():  # train_final.py writes this file last
        return None
    return (
        f"The final model is missing: there is no {folder.as_posix()}/final.json here.\n"
        "Start the demo from the project folder. If the model was never installed, copy the\n"
        "folder models/final from a computer that has it, or train it (see README.md):\n"
        "  uv run --extra model python scripts/train_final.py"
    )
