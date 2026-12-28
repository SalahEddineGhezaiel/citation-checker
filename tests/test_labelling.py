from conftest import make_row
from openpyxl import load_workbook

from citecheck.data import load
from citecheck.labelling import CHOICES, COLUMNS, assign, write_sheet


def test_assignment_shares_40_and_covers_every_row_once():
    rows = assign(list(range(100)), ["a", "b"])
    a, b = rows["own"]["a"], rows["own"]["b"]
    assert (len(rows["shared"]), len(a), len(b)) == (40, 30, 30)
    assert sorted(rows["shared"] + a + b) == list(range(100))
    assert rows == assign(list(reversed(range(100))), ["a", "b"])


def test_sheet_hides_everything_gpt_produced(write_dataset, tmp_path):
    row = make_row("p1", "PARTIALLY_SUPPORTED")
    row["citation_text"] = "=X causes Y (12)."
    row["input"]["claim"] = "GPT-CLAIM"
    [example] = load(write_dataset([row]))
    write_sheet(tmp_path / "sheet.xlsx", [example], [])

    sheet = load_workbook(tmp_path / "sheet.xlsx").active
    header, values = sheet.iter_rows(values_only=True)
    assert header == tuple(COLUMNS)
    title, abstract = example.reference.title, example.reference.abstract
    assert values == (0, "shared", "=X causes Y (12).", title, abstract, None, None)
    assert sheet["C2"].data_type == "s"
    [dropdown] = sheet.data_validations.dataValidation
    assert dropdown.formula1 == f'"{",".join(CHOICES)}"'
