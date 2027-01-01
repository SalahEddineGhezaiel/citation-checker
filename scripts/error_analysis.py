"""Error analysis of the main model. Run it after scripts/score_gold.py, in two steps.

1. Without options: writes the error rate per kind of citation to results/errors.json, and a sheet
   with every gold error to data/labels/errors.xlsx (dataset text, not committed).
2. Fill in the main cause of each error, then run with --causes: writes results/error_causes.json.
Needs the optional install: uv sync --extra model
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from finetune import CONFIGURATIONS, over_limit

from citecheck.clean import clean
from citecheck.data import DEFAULT_PATH, Example, load
from citecheck.labelling import read_table, row_texts, write_table
from citecheck.splits import load_training_data

CAUSES = [  # no commas: Excel splits the dropdown list there
    "same topic but claim absent",
    "detail or number missing",
    "claim stronger than abstract",
    "several papers cited",
    "damaged text",
    "human label debatable",
    "other",
]
COLUMNS = {"id": 7, "sentence": 60, "title": 30, "abstract": 120, "human": 24, "model": 24}
COLUMNS |= {"cause": 30, "comment": 30}


def error_rates(examples: list[Example], wrong: list[float], cut: list[bool]) -> dict:
    """Mean error for each value of each property. `wrong` is the share of seeds that are wrong."""
    groups = defaultdict(list)
    for e, error, is_cut in zip(examples, wrong, cut, strict=True):
        groups["all"].append(error)
        groups[f"citation type: {e.citation_type}"].append(error)
        groups[f"numbers involved: {e.numerical}"].append(error)
        groups[f"abstract cut at the token limit: {bool(is_cut)}"].append(error)
    return {
        name: {"n_pairs": len(errors), "error_rate": round(sum(errors) / len(errors), 4)}
        for name, errors in sorted(groups.items())
    }


def cross_validation_errors(examples: list[Example], runs: list[dict]) -> list[float]:
    """For each training pair, the share of seeds whose prediction differs from the silver label."""
    label = {e.id: e.label for e in examples}
    wrong = defaultdict(list)
    for run in runs:
        if run["key"]["configuration"] == CONFIGURATIONS["fine_tuned"]:
            for i, predicted in zip(run["row_ids"], run["predictions"], strict=True):
                wrong[i].append(predicted != label[i])
    return [sum(wrong[e.id]) / len(wrong[e.id]) for e in examples]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--causes", action="store_true", help="count the causes in the sheet")
    args = parser.parse_args()

    def read(path: Path):
        return json.loads(path.read_text(encoding="utf-8"))

    human = {int(i): label for i, label in read(args.labels / "gold_labels.json").items()}
    saved = read(args.results / "gold_predictions.json")
    model = dict(zip(saved["row_ids"], saved["predictions"]["final_model"], strict=True))
    errors = [i for i in model if model[i] != human[i]]
    sheet = args.labels / "errors.xlsx"

    if args.causes:
        causes, _ = read_table(sheet, errors, "cause", CAUSES)
        report = {"counts": Counter(causes.values()), "cause_of_row": causes}
        name = "error_causes.json"
    else:
        if sheet.exists():
            parser.error(f"{sheet} already exists and may be filled; it was not changed")
        examples = {e.id: e for e in load(args.data)}
        training, _, _ = load_training_data(args.data, args.splits)
        runs = read(args.results / "finetuned_predictions.json")
        gold = [examples[i] for i in model]

        def rates(rows: list[Example], wrong: list[float]) -> dict:
            cut = over_limit([(clean(e.citation_text), e.reference.abstract) for e in rows])
            return error_rates(rows, wrong, cut)

        report = {
            "gold_against_human": rates(gold, [float(e.id in errors) for e in gold]),
            "cross_validation_against_silver": rates(
                training, cross_validation_errors(training, runs)
            ),
        }
        rows = [[i, *row_texts(examples[i]), human[i], model[i]] for i in errors]
        write_table(sheet, COLUMNS, rows, "cause", CAUSES)
        name = "errors.json"
    (args.results / name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
