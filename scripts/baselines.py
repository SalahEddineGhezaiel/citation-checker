"""Score the baselines with grouped 5-fold cross-validation, written to results/baselines.json.

Needs the optional install: uv sync --extra model
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from citecheck import baselines
from citecheck.clean import clean
from citecheck.data import DEFAULT_PATH, load
from citecheck.splits import training_examples

LABELS = ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]


def summarise(folds: list[tuple[list[str], list[str]]]) -> dict:
    """Mean and spread of the scores over folds of (true labels, predicted labels)."""
    macro = [f1_score(y, p, labels=LABELS, average="macro", zero_division=0) for y, p in folds]
    per_class = [f1_score(y, p, labels=LABELS, average=None, zero_division=0) for y, p in folds]
    return {
        "macro_f1_mean": round(float(np.mean(macro)), 4),
        "macro_f1_std": round(float(np.std(macro, ddof=1)), 4),
        "macro_f1_per_fold": [round(float(m), 4) for m in macro],
        "f1_per_class_mean": {
            label: round(float(f), 4)
            for label, f in zip(LABELS, np.mean(per_class, axis=0), strict=True)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("results/baselines.json"))
    args = parser.parse_args()

    gold = json.loads((args.splits / "gold.json").read_text(encoding="utf-8"))["citing_papers"]
    splits = json.loads((args.splits / "folds.json").read_text(encoding="utf-8"))
    fold_of = {paper: k for k, fold in enumerate(splits["folds"]) for paper in fold}

    examples = training_examples(load(args.data), set(gold))
    pairs = [(clean(e.citation_text), e.reference.abstract) for e in examples]
    labels = [e.label for e in examples]
    fold = np.array([fold_of[e.citing_paper] for e in examples])
    nli = baselines.nli_scores(pairs)  # frozen model, so scoring once for all folds leaks nothing

    results = {"majority": [], "lexical_similarity": [], "nli_not_fine_tuned": [], "tfidf": []}
    for k in range(len(splits["folds"])):
        train, test = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        y_train, y_test = [labels[i] for i in train], [labels[i] for i in test]
        (words_train, cos_train), (words_test, cos_test) = baselines.tfidf_features(
            [pairs[i] for i in train], [pairs[i] for i in test]
        )
        predictions = {
            "majority": baselines.majority(y_train, len(test)),
            "lexical_similarity": baselines.predict_dense(cos_train, y_train, cos_test),
            "nli_not_fine_tuned": baselines.predict_dense(nli[train], y_train, nli[test]),
            "tfidf": baselines.predict_sparse(words_train, y_train, words_test),
        }
        for name, predicted in predictions.items():
            results[name].append((y_test, predicted))

    report = {
        "n_pairs": len(examples),
        "folds_seed": splits["seed"],
        "logistic_regression": baselines.LOGISTIC_REGRESSION,
        "scaled_features": ["lexical_similarity", "nli_not_fine_tuned"],
        "nli_model": baselines.NLI_MODEL,
        "nli_revision": baselines.NLI_REVISION,
        "scores": {name: summarise(folds) for name, folds in results.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
