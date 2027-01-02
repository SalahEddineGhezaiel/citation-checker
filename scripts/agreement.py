"""Lock both members' first answers and measure their agreement on the 40 shared rows.

Run it once, when both sheets are completely filled and before any discussion. It prints no label.
Writes data/labels/first_answers.json (row ids and labels), results/agreement.json, and
data/labels/disagreements.xlsx, where the final labels of the disagreements are filled in.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from citecheck.data import DEFAULT_PATH, load
from citecheck.evaluate import (
    BOOTSTRAP,
    LABELS,
    TWO_LABELS,
    cohen_kappa,
    confusion_per_paper,
    draw_papers,
    interval,
    two_labels,
)
from citecheck.labelling import CHOICES, MEMBERS, disagreements, read_table, write_sheet

MIN_KAPPA = 0.60  # fixed before labelling ended: below it, "supported vs. not" is the main result


def agreement(papers: list[str], one: list[str], other: list[str], labels: list[str]) -> dict:
    per_paper = confusion_per_paper(papers, one, other, labels)
    resampled = cohen_kappa(np.tensordot(draw_papers(len(per_paper), **BOOTSTRAP), per_paper, 1))
    defined = resampled[~np.isnan(resampled)]
    return {
        "kappa": round(float(cohen_kappa(per_paper.sum(axis=0))), 4),
        "ci95": interval(defined),
        "resamples_without_kappa": len(resampled) - len(defined),
        "same_answer": round(float(np.mean(np.array(one) == np.array(other))), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    locked = args.labels / "first_answers.json"
    if locked.exists():
        parser.error(f"{locked} already exists: first answers are locked only once")

    rows = json.loads((args.splits / "gold_assignment.json").read_text(encoding="utf-8"))
    shared = rows["shared"]
    first = {
        name: read_table(
            args.labels / f"sheet_{name}.xlsx", shared + rows["own"][name], "label", CHOICES
        )[0]
        for name in MEMBERS
    }
    one, other = first.values()
    examples = {e.id: e for e in load(args.data)}
    judged = [i for i in shared if "CANNOT_JUDGE" not in (one[i], other[i])]
    papers = [examples[i].citing_paper for i in judged]
    a, b = [one[i] for i in judged], [other[i] for i in judged]
    three = agreement(papers, a, b, LABELS)
    differ = disagreements(first, shared)
    report = {
        "shared_rows": len(shared),
        "rows_used": len(judged),
        "rows_with_cannot_judge": len(shared) - len(judged),
        "papers": len(set(papers)),
        "three_labels": three,
        "two_labels": agreement(papers, two_labels(a), two_labels(b), TWO_LABELS),
        "min_kappa": MIN_KAPPA,
        "main_result": "three_labels" if three["kappa"] >= MIN_KAPPA else "two_labels",
        "disagreements": len(differ),
        "bootstrap": BOOTSTRAP | {"unit": "citing paper", "interval": "95% percentile"},
    }
    (args.results / "agreement.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if differ:
        write_sheet(args.labels / "disagreements.xlsx", [examples[i] for i in differ], [])
    # Written last: if anything above fails, nothing is locked and the script can run again
    locked.write_text(json.dumps(first, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("rows to discuss:", differ)
    print(f"Commit {locked} before you discuss.")


if __name__ == "__main__":
    main()
