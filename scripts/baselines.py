"""Score the baselines with grouped 5-fold cross-validation, written to results/baselines.json.

The prediction for each row id goes to results/baselines_predictions.json.

Needs the optional install: uv sync --extra model
"""

import argparse
import json
from pathlib import Path

import numpy as np

from citecheck import baselines
from citecheck.clean import clean
from citecheck.data import DEFAULT_PATH
from citecheck.evaluate import summarise
from citecheck.splits import load_training_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("results/baselines.json"))
    args = parser.parse_args()

    examples, fold, folds_seed = load_training_data(args.data, args.splits)
    pairs = [(clean(e.citation_text), e.reference.abstract) for e in examples]
    labels = [e.label for e in examples]
    nli = baselines.nli_scores(pairs)  # frozen model, so scoring once for all folds leaks nothing

    results = {"majority": [], "lexical_similarity": [], "nli_not_fine_tuned": [], "tfidf": []}
    saved = {name: [None] * len(examples) for name in results}  # one prediction per pair
    for k in range(fold.max() + 1):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        y_train, y_test = [labels[i] for i in train], [labels[i] for i in test]
        predictions = baselines.predict_all(
            [pairs[i] for i in train], y_train, [pairs[i] for i in test], nli[train], nli[test]
        )
        for name, predicted in predictions.items():
            results[name].append((y_test, predicted))
            for i, label in zip(test, predicted, strict=True):
                saved[name][i] = label

    report = {
        "n_pairs": len(examples),
        "folds_seed": folds_seed,
        "logistic_regression": baselines.LOGISTIC_REGRESSION,
        "scaled_features": ["lexical_similarity", "nli_not_fine_tuned"],
        "nli_model": baselines.NLI_MODEL,
        "nli_revision": baselines.NLI_REVISION,
        "scores": {name: summarise(folds) for name, folds in results.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    predictions = {"row_ids": [e.id for e in examples], "predictions": saved}
    args.out.with_name("baselines_predictions.json").write_text(
        json.dumps(predictions) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
