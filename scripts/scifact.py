"""Test the final model on SciFact (dev set), labelled by experts: supported vs. not.

SciFact is never used for training. Each claim is paired with each abstract it cites. SUPPORT means
supported; CONTRADICT and "no evidence found" mean not supported. Writes results/scifact.json.
Needs the optional install: uv sync --extra model
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from citecheck.clean import clean
from citecheck.data import DEFAULT_PATH
from citecheck.evaluate import BOOTSTRAP, TWO_LABELS, score_models, two_labels
from citecheck.model import FINAL_MODEL, predict_new_data
from citecheck.splits import load_training_data


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_scifact(folder: Path) -> list[dict]:
    """One row per (claim, cited abstract), with the expert label."""
    corpus = {d["doc_id"]: " ".join(d["abstract"]) for d in read_lines(folder / "corpus.jsonl")}
    rows = []
    for claim in read_lines(folder / "claims_dev.jsonl"):
        cited = sorted(set(claim["cited_doc_ids"]))  # one claim lists the same abstract twice
        for doc in cited:
            evidence = claim["evidence"].get(str(doc))  # missing: no evidence in this abstract
            rows.append(
                {
                    "pair": (clean(claim["claim"]), corpus[doc]),
                    "label": evidence[0]["label"] if evidence else "NO_EVIDENCE",
                    # Several claims can come from one source sentence. They cite the same papers
                    # and are not independent, so the bootstrap resamples them together.
                    "source": str(cited),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scifact", type=Path, default=Path("data/raw/scifact"))
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--model", type=Path, default=FINAL_MODEL)
    parser.add_argument("--out", type=Path, default=Path("results/scifact.json"))
    args = parser.parse_args()

    rows = load_scifact(args.scifact)
    training, _, _ = load_training_data(args.data, args.splits)
    predictions = predict_new_data(training, [row["pair"] for row in rows], args.model)

    sources = [row["source"] for row in rows]
    truth = ["SUPPORTED" if row["label"] == "SUPPORT" else "NOT_SUPPORTED" for row in rows]
    two = {name: two_labels(predicted) for name, predicted in predictions.items()}
    report = {
        "n_pairs": len(rows),
        "n_sources": len(set(sources)),
        "expert_labels": Counter(row["label"] for row in rows),
        "bootstrap": BOOTSTRAP | {"unit": "source sentence", "interval": "95% percentile"},
        "two_labels": score_models(sources, truth, two, TWO_LABELS),
        # What the final model answers, for each expert label
        "final_model_answers": {
            label: Counter(
                p
                for p, row in zip(predictions["final_model"], rows, strict=True)
                if row["label"] == label
            )
            for label in ("SUPPORT", "CONTRADICT", "NO_EVIDENCE")
        },
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
