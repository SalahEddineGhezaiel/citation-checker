"""Train the model used by check_support on all training pairs, saved in models/final (not in git).

Rule fixed before the results: the fine-tuned model on cleaned sentences and abstracts if its
pooled macro-F1 is above that of TF-IDF in results/finetuned.json, otherwise TF-IDF.
"""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression

from citecheck.baselines import LOGISTIC_REGRESSION, fit_vectorizer, pair_features
from citecheck.clean import clean
from citecheck.data import DEFAULT_PATH
from citecheck.model import FINAL_MODEL, TRAINING, train
from citecheck.splits import load_training_data

SEED = 0


def save_tfidf(pairs: list[tuple[str, str]], labels: list[str], folder: Path) -> None:
    vectorizer = fit_vectorizer(pairs)
    classifier = LogisticRegression(**LOGISTIC_REGRESSION)
    classifier.fit(pair_features(vectorizer, pairs)[0], labels)
    joblib.dump((vectorizer, classifier), folder / "tfidf.joblib")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--results", type=Path, default=Path("results/finetuned.json"))
    parser.add_argument("--out", type=Path, default=FINAL_MODEL)
    args = parser.parse_args()

    report = json.loads(args.results.read_text(encoding="utf-8"))
    difference = report["pooled_macro_f1_minus_tfidf"]["fine_tuned"]["difference"]
    kind = "fine_tuned" if difference > 0 else "tfidf"
    examples, _, _ = load_training_data(args.data, args.splits)
    pairs = [(clean(e.citation_text), e.reference.abstract) for e in examples]
    labels = [e.label for e in examples]

    args.out.mkdir(parents=True, exist_ok=True)
    if kind == "tfidf":
        save_tfidf(pairs, labels, args.out)
        settings = {"logistic_regression": LOGISTIC_REGRESSION}
    else:
        model, tokenizer, _ = train(pairs, labels, SEED)
        model.save_pretrained(args.out)
        tokenizer.save_pretrained(args.out)
        settings = {"training": TRAINING, "seed": SEED}
    final = {"kind": kind, "n_pairs": len(pairs)} | settings
    (args.out / "final.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
