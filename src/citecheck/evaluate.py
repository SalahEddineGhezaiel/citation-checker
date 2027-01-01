"""Scores for Stage 2: macro-F1, its confidence interval, and the difference between two models.

The main score is the pooled macro-F1: put the predictions of all 5 test folds together, compute
one macro-F1 per seed, then average over the seeds. Seeds are never combined by voting.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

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


def macro_f1(confusion: np.ndarray) -> np.ndarray:
    """Macro-F1 from confusion matrices (rows: true, columns: predicted) in the last two axes."""
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)
    total = confusion.sum(axis=-1) + confusion.sum(axis=-2)  # true count + predicted count
    return (2 * correct / np.maximum(total, 1)).mean(axis=-1)


def draw_papers(n_papers: int, resamples: int, seed: int) -> np.ndarray:
    """How often each paper is drawn in each resample: n_papers draws with replacement."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_papers, np.full(n_papers, 1 / n_papers), size=resamples)


def pooled_macro_f1(
    papers: list[str], truth: list[str], runs: list[list[str]], draws: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled macro-F1 of each run (one run per seed), and its mean over runs in each resample.

    Whole papers are resampled, because pairs from one paper are not independent. Adding up the
    papers' confusion matrices gives the same score as pooling their pairs, but much faster.
    """
    papers, truth = np.array(papers), np.array(truth)
    scores, resampled = [], []
    for run in runs:
        run = np.array(run)
        per_paper = np.array(
            [
                confusion_matrix(truth[papers == p], run[papers == p], labels=LABELS)
                for p in np.unique(papers)
            ]
        )
        scores.append(macro_f1(per_paper.sum(axis=0)))
        resampled.append(macro_f1(np.tensordot(draws, per_paper, axes=1)))
    return np.array(scores), np.mean(resampled, axis=0)


def interval(resampled: np.ndarray) -> list[float]:
    """95% interval: the middle 95% of the resampled values."""
    return [round(float(v), 4) for v in np.percentile(resampled, [2.5, 97.5])]
