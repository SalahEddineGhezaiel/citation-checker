"""Score the final model, the baselines and the GPT labels against the human gold labels. Once.

Run scripts/freeze_gold.py first. Writes results/gold.json and results/gold_predictions.json.
Needs the optional install: uv sync --extra model
"""

import argparse
import hashlib
import json
from pathlib import Path

from citecheck.clean import clean
from citecheck.data import DEFAULT_PATH, load
from citecheck.evaluate import BOOTSTRAP, LABELS, TWO_LABELS, score_models, two_labels
from citecheck.model import FINAL_MODEL, predict_new_data
from citecheck.splits import load_training_data


def scores(papers: list[str], truth: list[str], predictions: dict[str, list[str]]) -> dict:
    two = {name: two_labels(predicted) for name, predicted in predictions.items()}
    return {
        "three_labels": score_models(papers, truth, predictions, LABELS),
        "two_labels": score_models(papers, two_labels(truth), two, TWO_LABELS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--labels", type=Path, default=Path("data/labels/gold_labels.json"))
    parser.add_argument("--model", type=Path, default=FINAL_MODEL)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    out = args.results / "gold.json"
    if out.exists():
        parser.error(f"{out} already exists: the gold set is scored only once")

    human = json.loads(args.labels.read_text(encoding="utf-8"))
    agreement = json.loads((args.results / "agreement.json").read_text(encoding="utf-8"))
    examples = {e.id: e for e in load(args.data)}
    judged = [examples[int(i)] for i, label in human.items() if label != "CANNOT_JUDGE"]
    truth = [human[str(e.id)] for e in judged]
    papers = [e.citing_paper for e in judged]

    training, _, _ = load_training_data(args.data, args.splits)
    if {e.citing_paper for e in training} & set(papers):
        raise ValueError("a gold paper is in the training data")
    pairs = [(clean(e.citation_text), e.reference.abstract) for e in judged]
    predictions = predict_new_data(training, pairs, args.model)

    certain = [k for k, e in enumerate(judged) if e.label != "UNCERTAIN"]
    weights = args.model / "model.safetensors"  # the TF-IDF fallback has no such file
    report = {
        "n_pairs": len(judged),
        "n_papers": len(set(papers)),
        "cannot_judge": len(human) - len(judged),
        "main_result": agreement["main_result"],
        "model": json.loads((args.model / "final.json").read_text(encoding="utf-8")),
        "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest()
        if weights.exists()
        else None,
        "bootstrap": BOOTSTRAP | {"unit": "citing paper", "interval": "95% percentile"},
        "models_against_human": scores(papers, truth, predictions),
        "gpt_against_human": {
            "n_pairs": len(certain),
            "gpt_uncertain_left_out": len(judged) - len(certain),
            **scores(
                [papers[k] for k in certain],
                [truth[k] for k in certain],
                {"gpt": [judged[k].label for k in certain]},
            ),
        },
    }
    saved = {"row_ids": [e.id for e in judged], "predictions": predictions}
    (args.results / "gold_predictions.json").write_text(json.dumps(saved) + "\n", encoding="utf-8")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
