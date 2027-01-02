"""Human labelling of the gold set: who labels which row, the Excel sheets, and the final labels.

The sheets never contain the GPT label, confidence, claim rewrite or retrieved snippets.
"""

import random
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

from citecheck.clean import repair_characters
from citecheck.data import Example

CHOICES = ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CANNOT_JUDGE"]
COLUMNS = {"id": 7, "part": 8, "sentence": 60, "title": 30, "abstract": 140, "label": 24}
COLUMNS["comment"] = 30  # column name -> width in characters
MEMBERS = ["abderrahmen", "salah"]
TIE_RULE = "tie rule"  # written in the comment when discussion did not lead to one label


def assign(ids: list[int], members: list[str], n_shared: int = 40, seed: int = 0) -> dict:
    """Shuffle the row ids, give the first `n_shared` to everyone and share out the rest equally."""
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    own = order[n_shared:]
    return {
        "shared": order[:n_shared],
        "own": {name: own[k :: len(members)] for k, name in enumerate(members)},
    }


def write_sheet(path: Path, shared: list[Example], own: list[Example]) -> None:
    rows = [[e.id, "shared", *row_texts(e)] for e in shared]
    rows += [[e.id, "own", *row_texts(e)] for e in own]
    write_table(path, COLUMNS, rows, CHOICES)


def row_texts(e: Example) -> list[str]:
    """Sentence, title and abstract, as one line each and without characters Excel refuses."""
    texts = [repair_characters(e.citation_text), e.reference.title, e.reference.abstract]
    return [" ".join(ILLEGAL_CHARACTERS_RE.sub("", t).split()) for t in texts]


def write_table(path: Path, columns: dict, rows: list[list], choices: list | None = None) -> None:
    """An Excel sheet. With `choices`, the label column is a dropdown of them."""
    book = Workbook()
    sheet = book.active
    sheet.append(list(columns))
    for row in rows:
        sheet.append(row)
        # Excel does not adjust the height of wrapped rows by itself; 409 is its maximum
        lines = max(len(str(v)) / (0.7 * w) for v, w in zip(row, columns.values(), strict=False))
        sheet.row_dimensions[sheet.max_row].height = min(409, 15 * (lines + 3))
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(cell.value, str):
                cell.data_type = "s"  # a sentence starting with "=" is text, not a formula
    for cell, width in zip(sheet[1], columns.values(), strict=True):
        cell.font = Font(bold=True)
        sheet.column_dimensions[cell.column_letter].width = width
    sheet.freeze_panes = "A2"
    if choices:
        dropdown = DataValidation(type="list", formula1=f'"{",".join(choices)}"', allow_blank=True)
        dropdown.showErrorMessage = True  # refuse a misspelt label
        letter = sheet.cell(1, list(columns).index("label") + 1).column_letter
        dropdown.add(f"{letter}2:{letter}{sheet.max_row}")
        sheet.add_data_validation(dropdown)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def read_table(path: Path, ids: list[int], choice: str, choices: list) -> tuple[dict, dict]:
    """The choices and the comments of a filled sheet, by row id. Every row must be filled.

    Errors name row ids only, never a label: both members can read them before the discussion.
    """
    header, *rows = load_workbook(path).active.iter_rows(values_only=True)
    rows = [dict(zip(header, row, strict=True)) for row in rows if any(v is not None for v in row)]
    if sorted(str(row["id"]) for row in rows) != sorted(str(i) for i in ids):
        raise ValueError(f"{path}: the row ids are not the expected ones")
    chosen = {row["id"]: str(row[choice] or "").strip() for row in rows}
    wrong = [i for i, value in chosen.items() if value not in choices]
    if wrong:
        raise ValueError(f"{path}: {choice} is empty or not in the list for rows {wrong}")
    return chosen, {row["id"]: str(row["comment"] or "") for row in rows}


def disagreements(first: dict[str, dict], shared: list[int]) -> list[int]:
    one, other = first.values()
    return [i for i in shared if one[i] != other[i]]


def final_labels(
    rows: dict, first: dict[str, dict], now: dict[str, dict], resolved: dict, comments: dict
) -> tuple[dict, dict]:
    """Final label of every gold row, and how the labels were reached (counts only).

    `first` and `now` hold each member's locked first answers and the answers in the sheet today;
    `resolved` and `comments` come from the sheet of disagreements.
    """
    final = {}
    for name in first:
        edited = [i for i in rows["shared"] if now[name][i] != first[name][i]]
        if edited:
            raise ValueError(f"{name} changed shared rows after the first answers: {edited}")
        final |= {i: now[name][i] for i in rows["own"][name]}
    one, other = first.values()
    final |= {i: one[i] for i in rows["shared"]} | resolved

    ties = [i for i in resolved if TIE_RULE in comments[i].lower()]
    # CHOICES goes from supported to unsupported, then CANNOT_JUDGE, so the later one wins
    wrong = [i for i in ties if resolved[i] != max(one[i], other[i], key=CHOICES.index)]
    if wrong:
        raise ValueError(f"the tie rule gives another label for rows {wrong}")
    counts = {
        "rows": len(final),
        "shared_rows_same_first_answer": len(rows["shared"]) - len(resolved),
        "shared_rows_settled_by_discussion": len(resolved) - len(ties),
        "shared_rows_settled_by_tie_rule": len(ties),
        "own_rows_changed_after_first_answer": {
            name: sum(now[name][i] != first[name][i] for i in rows["own"][name]) for name in first
        },
        "cannot_judge": sum(label == "CANNOT_JUDGE" for label in final.values()),
    }
    return dict(sorted(final.items())), counts
