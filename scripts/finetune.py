"""Fine-tune with grouped 5-fold cross-validation and 3 seeds: main model and two ablations.

Each finished run is saved in results/finetuned_predictions.json, so an interrupted script goes on
where it stopped. The scores go to results/finetuned.json when all runs are done.
Run scripts/baselines.py first. Needs the optional install: uv sync --extra model
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from citecheck.baselines import MAX_TOKENS, NLI_MODEL, NLI_REVISION
from citecheck.clean import clean
from citecheck.data import DEFAULT_PATH, Example
from citecheck.evaluate import draw_papers, interval, pooled_macro_f1, summarise
from citecheck.model import TRAINING, predict, train
from citecheck.splits import load_training_data

SEEDS = [0, 1, 2]
BOOTSTRAP = {"seed": 0, "resamples": 10000}
CONFIGURATIONS = {
    "fine_tuned": {"sentence": "cleaned", "evidence": "abstract"},  # the main model comes first
    "fine_tuned_snippets": {"sentence": "cleaned", "evidence": "snippets"},
    "fine_tuned_raw_sentence": {"sentence": "raw", "evidence": "abstract"},
}


def make_pairs(examples: list[Example], configuration: dict) -> list[tuple[str, str]]:
    cleaned = configuration["sentence"] == "cleaned"
    abstract = configuration["evidence"] == "abstract"
    return [
        (
            clean(e.citation_text) if cleaned else e.citation_text,
            e.reference.abstract if abstract else "\n".join(e.snippets),
        )
        for e in examples
    ]


def run_key(name: str, seed: int, k: int, folds_seed: int, inputs: list) -> dict:
    """Everything that decides a run's result. A saved run is reused only if all of it is equal.

    shortcut: the training code itself is not included; after changing it, delete the saved runs.
    """
    return {
        "name": name,
        "seed": seed,
        "fold": k,
        "configuration": CONFIGURATIONS[name],
        "training": TRAINING,
        "max_tokens": MAX_TOKENS,
        "model": NLI_MODEL,
        "revision": NLI_REVISION,
        "folds_seed": folds_seed,
        "versions": {package: version(package) for package in ("torch", "transformers")},
        # Changes if a sentence, an abstract, a label or a fold changes. It holds no dataset text.
        "inputs_sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
    }


def find_run(runs: list[dict], key: dict) -> dict | None:
    return next((run for run in runs if run["key"] == key), None)


def save_runs(path: Path, runs: list[dict]) -> None:
    """One run per line. Written beside the old file first, so a crash cannot damage it."""
    temporary = path.with_suffix(".tmp")
    lines = ",\n".join(json.dumps(run) for run in runs)
    temporary.write_text(f"[\n{lines}\n]\n", encoding="utf-8")
    temporary.replace(path)


def trial(pairs: list, labels: list[str], fold: np.ndarray) -> None:
    """Short check that training works. It never predicts and saves nothing."""
    some = np.random.default_rng(0).permutation(np.flatnonzero(fold != 0))[:240]
    _, _, losses = train([pairs[i] for i in some], [labels[i] for i in some], seed=0)
    print("mean training loss per epoch:", losses)


def share_over_limit(pairs: list[tuple[str, str]]) -> float:
    """Share of inputs, sentence and evidence together, that are longer than MAX_TOKENS."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL, revision=NLI_REVISION)
    sentences, evidence = zip(*pairs, strict=True)
    lengths = [len(ids) for ids in tokenizer(list(evidence), list(sentences))["input_ids"]]
    return round(float(np.mean(np.array(lengths) > MAX_TOKENS)), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--trial", action="store_true", help="short run, training loss only")
    args = parser.parse_args()

    examples, fold, folds_seed = load_training_data(args.data, args.splits)
    labels = [e.label for e in examples]
    row_ids = [e.id for e in examples]
    pairs = {name: make_pairs(examples, c) for name, c in CONFIGURATIONS.items()}
    if args.trial:
        trial(pairs["fine_tuned"], labels, fold)
        return

    # Checked now, not after hours of training
    baselines_path = args.results / "baselines_predictions.json"
    baselines = json.loads(baselines_path.read_text(encoding="utf-8"))
    if baselines["row_ids"] != row_ids:
        raise ValueError("baseline predictions are for other rows: run scripts/baselines.py again")

    runs_path = args.results / "finetuned_predictions.json"
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else []
    n_folds = int(fold.max()) + 1
    # Per model: one list of predictions per seed, and (true, predicted) labels per fold and seed
    pooled = {name: [predicted] for name, predicted in baselines["predictions"].items()}
    by_fold = {}
    for name in CONFIGURATIONS:
        pooled[name], by_fold[name] = [], []
        for seed in SEEDS:
            predictions = [None] * len(examples)
            for k in range(n_folds):
                train_rows, test_rows = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                inputs = [pairs[name], labels, fold.tolist()]
                key = run_key(name, seed, k, folds_seed, inputs)
                run = find_run(runs, key)
                if run is None:
                    model, tokenizer, losses = train(
                        [pairs[name][i] for i in train_rows], [labels[i] for i in train_rows], seed
                    )
                    predicted = predict(model, tokenizer, [pairs[name][i] for i in test_rows])
                    del model  # frees the GPU memory before the next run
                    run = {
                        "key": key,
                        "training_loss_per_epoch": losses,
                        "row_ids": [row_ids[i] for i in test_rows],
                        "predictions": predicted,
                    }
                    runs.append(run)
                    save_runs(runs_path, runs)
                print(f"{name} seed {seed} fold {k} done", flush=True)
                for i, label in zip(test_rows, run["predictions"], strict=True):
                    predictions[i] = label
                by_fold[name].append(([labels[i] for i in test_rows], run["predictions"]))
            pooled[name].append(predictions)

    papers = [e.citing_paper for e in examples]
    n_papers = len(set(papers))
    draws = draw_papers(n_papers, **BOOTSTRAP)  # the same resamples for every model
    scores = {name: pooled_macro_f1(papers, labels, p, draws) for name, p in pooled.items()}
    estimate = {name: float(per_seed.mean()) for name, (per_seed, _) in scores.items()}

    def difference(name: str, other: str) -> dict:
        return {
            "difference": round(estimate[name] - estimate[other], 4),
            "ci95": interval(scores[name][1] - scores[other][1]),
        }

    report = {
        "n_pairs": len(examples),
        "n_papers": n_papers,
        "seeds": SEEDS,
        "folds_seed": folds_seed,
        "model": NLI_MODEL,
        "revision": NLI_REVISION,
        "training": TRAINING,
        "configurations": CONFIGURATIONS,
        "max_tokens": MAX_TOKENS,
        "share_of_inputs_over_max_tokens": {n: share_over_limit(p) for n, p in pairs.items()},
        "bootstrap": BOOTSTRAP | {"unit": "citing paper", "interval": "95% percentile"},
        "pooled_macro_f1": {
            name: {
                "mean_over_seeds": round(estimate[name], 4),
                "ci95": interval(resampled),
                "per_seed": [round(float(s), 4) for s in per_seed],
            }
            for name, (per_seed, resampled) in scores.items()
        },
        "pooled_macro_f1_minus_tfidf": {name: difference(name, "tfidf") for name in CONFIGURATIONS},
        "ablations": {
            f"fine_tuned_minus_{other}": difference("fine_tuned", other)
            for other in ("fine_tuned_raw_sentence", "fine_tuned_snippets")
        },
        # Same measure as results/baselines.json, over the 15 test folds (seed 0 first)
        "mean_over_folds": {name: summarise(folds) for name, folds in by_fold.items()},
    }
    (args.results / "finetuned.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
