"""Data splits, always by citing paper: one paper's sentences never land on both sides."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from sklearn.model_selection import StratifiedGroupKFold

from citecheck.data import LABELS, Example


def _label_shares(examples: list[Example]) -> list[float]:
    counts = Counter(e.label for e in examples)
    return [counts[label] / len(examples) for label in LABELS]


def select_gold(
    examples: list[Example], size: int = 100, max_group: int = 8, trials: int = 2000
) -> list[str]:
    """Pick whole citing papers totalling exactly `size` pairs, label mix close to the dataset's.

    - Whole papers only: no paper is split between the gold set and training data.
    - Papers with more than `max_group` pairs are skipped, so the set covers many papers and topics.
    - Among `trials` seeded random draws, keep the one whose label distribution is closest (L1)
      to the full dataset. Deterministic: same input, same output.
    """
    groups: dict[str, list[Example]] = defaultdict(list)
    for e in examples:
        groups[e.citing_paper].append(e)
    eligible = sorted(p for p, g in groups.items() if len(g) <= max_group)
    target = _label_shares(examples)

    best, best_distance = None, float("inf")
    for seed in range(trials):
        order = eligible[:]
        random.Random(seed).shuffle(order)
        chosen, total = [], 0
        for paper in order:
            if total + len(groups[paper]) <= size:
                chosen.append(paper)
                total += len(groups[paper])
        if total != size:
            continue
        picked = [e for p in chosen for e in groups[p]]
        distance = sum(abs(a - b) for a, b in zip(_label_shares(picked), target, strict=True))
        if distance < best_distance:
            best, best_distance = sorted(chosen), distance
    if best is None:
        raise ValueError(f"no combination of papers sums to exactly {size} pairs")
    return best


def training_examples(examples: list[Example], gold_papers: set[str]) -> list[Example]:
    """Rows usable for training: no gold paper, no UNCERTAIN label, no claim + reference repeat."""
    kept = {}
    for e in examples:
        if e.citing_paper not in gold_papers and e.label != "UNCERTAIN":
            kept.setdefault((e.claim, e.reference.url), e)
    return list(kept.values())


def make_folds(examples: list[Example], n_folds: int = 5, seed: int = 0) -> list[list[str]]:
    """Split the citing papers into folds with similar label mixes; each paper is in one fold."""
    papers = [e.citing_paper for e in examples]
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    split = splitter.split(papers, [e.label for e in examples], groups=papers)
    return [sorted({papers[i] for i in test}) for _, test in split]
