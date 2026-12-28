import json
from pathlib import Path

import pytest
from conftest import make_row

from citecheck.data import load
from citecheck.splits import make_folds, select_gold, training_examples

LABELS = ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]


@pytest.fixture
def examples(write_dataset):
    # 10 papers with 1-4 pairs each, plus one 20-pair paper that exceeds max_group
    rows = [make_row(f"p{p}", LABELS[(p + i) % 3]) for p in range(10) for i in range(p % 4 + 1)]
    rows += [make_row("big", "SUPPORTED") for _ in range(20)]
    return load(write_dataset(rows))


def test_gold_takes_whole_papers_and_exact_size(examples):
    papers = select_gold(examples, size=8, max_group=8, trials=200)
    gold = [e for e in examples if e.citing_paper in papers]
    assert len(gold) == 8
    # whole papers: every pair of a chosen paper is in the gold set
    for p in papers:
        assert all(e in gold for e in examples if e.citing_paper == p)
    assert "big" not in papers


def test_gold_is_deterministic(examples):
    assert select_gold(examples, size=8, trials=200) == select_gold(examples, size=8, trials=200)


def test_gold_impossible_size_raises(examples):
    with pytest.raises(ValueError):
        select_gold(examples, size=10_000, trials=10)


def test_training_examples_drop_gold_uncertain_and_repeats(write_dataset):
    rows = [
        make_row("gold", "SUPPORTED"),
        make_row("p1", "UNCERTAIN", title="A"),
        make_row("p1", "SUPPORTED", title="B"),
        make_row("p1", "SUPPORTED", title="B"),
        make_row("p2", "UNSUPPORTED", title="C"),
    ]
    kept = training_examples(load(write_dataset(rows)), {"gold"})
    assert [e.id for e in kept] == [2, 4]


def test_each_paper_is_in_exactly_one_fold(examples):
    folds = make_folds(examples, n_folds=3)
    papers = [p for fold in folds for p in fold]
    assert len(papers) == len(set(papers))
    assert set(papers) == {e.citing_paper for e in examples}


def test_committed_folds_share_no_paper_with_each_other_or_gold():
    splits = Path("data/splits")
    folds = json.loads((splits / "folds.json").read_text(encoding="utf-8"))["folds"]
    gold = json.loads((splits / "gold.json").read_text(encoding="utf-8"))["citing_papers"]
    papers = [p for fold in folds for p in fold]
    assert len(folds) == 5
    assert len(papers) == len(set(papers))
    assert not set(papers) & set(gold)
