"""Merge the labels into the final gold labels. Run it once, after the discussion.

Writes data/labels/gold_labels.json (row ids and labels) and results/gold_labelling.json (counts).
It prints no label. Commit both files before running scripts/score_gold.py.
"""

import argparse
import json
from pathlib import Path

from citecheck.labelling import CHOICES, disagreements, final_labels, read_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    out = args.labels / "gold_labels.json"
    if out.exists():
        parser.error(f"{out} already exists: the gold labels are frozen")

    rows = json.loads((args.splits / "gold_assignment.json").read_text(encoding="utf-8"))
    first = json.loads((args.labels / "first_answers.json").read_text(encoding="utf-8"))
    # JSON turns the row ids into strings
    first = {name: {int(i): label for i, label in a.items()} for name, a in first.items()}
    now = {
        name: read_table(args.labels / f"sheet_{name}.xlsx", list(answers), "label", CHOICES)[0]
        for name, answers in first.items()
    }
    differ = disagreements(first, rows["shared"])
    resolved, comments = {}, {}
    if differ:
        path = args.labels / "disagreements.xlsx"
        resolved, comments = read_table(path, differ, "label", CHOICES)
    labels, counts = final_labels(rows, first, now, resolved, comments)
    (args.results / "gold_labelling.json").write_text(
        json.dumps(counts, indent=2) + "\n", encoding="utf-8"
    )
    out.write_text(json.dumps(labels, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
