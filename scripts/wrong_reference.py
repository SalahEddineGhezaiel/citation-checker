"""Wrong-reference test: does the model notice that a sentence got the abstract of another paper?

The final model was trained on all these sentences, so we train the 5 fold models again (seed 0)
and test each on its own test fold. We first check them against the saved runs of
scripts/finetune.py. The gold set is not used. Every wrong abstract comes from the same test fold
and is in no training pair of that fold's model:
- easy: from another citing paper, and never cited by this one;
- hard: cited by the same paper, but not by the same sentence.

Writes results/wrong_reference.json, and row ids and predictions to
results/wrong_reference_predictions.json. Needs the optional install: uv sync --extra model
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from finetune import CONFIGURATIONS, find_run, make_pairs, run_key

from citecheck.data import DEFAULT_PATH, Example
from citecheck.evaluate import BOOTSTRAP, LABELS, draw_papers, interval
from citecheck.model import predict, train
from citecheck.splits import load_training_data

NAME, MODEL_SEED, SWAP_SEED = "fine_tuned", 0, 0


def choose_swaps(examples: list[Example], fold: np.ndarray, seed: int) -> dict[str, list]:
    """For each pair, the index of the pair that lends its abstract, or None if there is none."""
    rng = random.Random(seed)
    abstracts = [e.reference.abstract for e in examples]
    by_paper, by_sentence = defaultdict(set), defaultdict(set)
    for e in examples:
        by_paper[e.citing_paper].add(e.reference.abstract)
        by_sentence[e.citing_paper, e.citation_text].add(e.reference.abstract)

    swaps = {"easy": [], "hard": []}
    for k, e in zip(fold, examples, strict=True):
        seen = {a for a, other in zip(abstracts, fold, strict=True) if other != k}
        cited = by_paper[e.citing_paper]
        unseen = {a: i for i, a in enumerate(abstracts) if fold[i] == k and a not in seen}
        candidates = {
            "easy": [i for a, i in unseen.items() if a not in cited],
            "hard": [
                i
                for a, i in unseen.items()
                if a in cited - by_sentence[e.citing_paper, e.citation_text]
            ],
        }
        for kind, rows in candidates.items():
            swaps[kind].append(rng.choice(rows) if rows else None)
    return swaps


def answers(papers: list[str], predicted: list[str | None]) -> dict:
    """How often each label is given, and the share of UNSUPPORTED with its interval."""
    kept = [(p, label) for p, label in zip(papers, predicted, strict=True) if label is not None]
    names = sorted({p for p, _ in kept})
    counts = np.zeros((len(names), len(LABELS)))  # one row per citing paper
    for paper, label in kept:
        counts[names.index(paper), LABELS.index(label)] += 1
    resampled = draw_papers(len(names), **BOOTSTRAP) @ counts
    total, flagged = counts.sum(axis=0), LABELS.index("UNSUPPORTED")
    return {
        "n_pairs": len(kept),
        "answers": dict(zip(LABELS, total.astype(int).tolist(), strict=True)),
        "share_unsupported": round(float(total[flagged] / total.sum()), 4),
        "ci95": interval(resampled[:, flagged] / resampled.sum(axis=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    examples, fold, folds_seed = load_training_data(args.data, args.splits)
    labels = [e.label for e in examples]
    pairs = make_pairs(examples, CONFIGURATIONS[NAME])
    runs = json.loads((args.results / "finetuned_predictions.json").read_text(encoding="utf-8"))
    inputs = [pairs, labels, fold.tolist()]
    folds = range(int(fold.max()) + 1)
    saved = [find_run(runs, run_key(NAME, MODEL_SEED, k, folds_seed, inputs)) for k in folds]
    if None in saved:  # checked before training
        raise ValueError("no saved run with these settings: run scripts/finetune.py first")

    swaps = choose_swaps(examples, fold, SWAP_SEED)
    predictions = {kind: [None] * len(examples) for kind in ("real", *swaps)}
    different = []
    for k in folds:
        train_rows, test_rows = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        model, tokenizer, _ = train(
            [pairs[i] for i in train_rows], [labels[i] for i in train_rows], MODEL_SEED
        )
        real = predict(model, tokenizer, [pairs[i] for i in test_rows])
        different.append(sum(a != b for a, b in zip(real, saved[k]["predictions"], strict=True)))
        print(f"fold {k}: {different[-1]} of {len(real)} differ from the saved run", flush=True)
        for i, label in zip(test_rows, real, strict=True):
            predictions["real"][i] = label
        for kind, chosen in swaps.items():
            rows = [i for i in test_rows if chosen[i] is not None]
            swapped = [(pairs[i][0], pairs[chosen[i]][1]) for i in rows]
            for i, label in zip(rows, predict(model, tokenizer, swapped), strict=True):
                predictions[kind][i] = label
        del model  # frees the GPU memory before the next fold

    papers = [e.citing_paper for e in examples]
    on_hard_rows = [
        real if hard is not None else None
        for real, hard in zip(predictions["real"], predictions["hard"], strict=True)
    ]
    report = {
        "model_seed": MODEL_SEED,
        "folds_seed": folds_seed,
        "swap_seed": SWAP_SEED,
        "bootstrap": BOOTSTRAP | {"unit": "citing paper", "interval": "95% percentile"},
        "check_against_saved_runs": {
            "n_pairs": len(examples),
            "different_predictions": sum(different),
            "different_per_fold": different,
        },
        **{kind: answers(papers, predicted) for kind, predicted in predictions.items()},
        "real_on_the_rows_of_hard": answers(papers, on_hard_rows),
    }
    ids = [e.id for e in examples]
    rows = {
        "row_ids": ids,
        "abstract_from_row": {
            kind: [None if i is None else ids[i] for i in chosen] for kind, chosen in swaps.items()
        },
        "predictions": predictions,
    }
    (args.results / "wrong_reference_predictions.json").write_text(
        json.dumps(rows) + "\n", encoding="utf-8"
    )
    (args.results / "wrong_reference.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
