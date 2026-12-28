"""Human labelling of the gold set: who labels which row, and the Excel sheets to fill in.

The sheets never contain the GPT label, confidence, claim rewrite or retrieved snippets.
"""

import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

from citecheck.clean import repair_characters
from citecheck.data import Example

CHOICES = ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CANNOT_JUDGE"]
COLUMNS = {"id": 7, "part": 8, "sentence": 60, "title": 30, "abstract": 140, "label": 24}
COLUMNS["comment"] = 30  # column name -> width in characters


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
    book = Workbook()
    sheet = book.active
    sheet.append(list(COLUMNS))
    for part, examples in (("shared", shared), ("own", own)):
        for e in examples:
            texts = [repair_characters(e.citation_text), e.reference.title, e.reference.abstract]
            texts = [" ".join(ILLEGAL_CHARACTERS_RE.sub("", t).split()) for t in texts]
            sheet.append([e.id, part, *texts])
            # Excel does not adjust the height of wrapped rows by itself; 409 is its maximum
            lines = max(len(texts[0]) / 45, len(texts[1]) / 20, len(texts[2]) / 105) + 3
            sheet.row_dimensions[sheet.max_row].height = min(409, 15 * lines)
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if isinstance(cell.value, str):
                cell.data_type = "s"  # a sentence starting with "=" is text, not a formula
    for cell, width in zip(sheet[1], COLUMNS.values(), strict=True):
        cell.font = Font(bold=True)
        sheet.column_dimensions[cell.column_letter].width = width
    sheet.freeze_panes = "A2"
    dropdown = DataValidation(type="list", formula1=f'"{",".join(CHOICES)}"', allow_blank=True)
    dropdown.showErrorMessage = True  # refuse a misspelt label
    dropdown.add(f"F2:F{sheet.max_row}")
    sheet.add_data_validation(dropdown)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
