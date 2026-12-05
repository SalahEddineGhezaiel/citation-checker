import pytest
from conftest import make_row

from citecheck.data import load
from citecheck.splits import select_gold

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
