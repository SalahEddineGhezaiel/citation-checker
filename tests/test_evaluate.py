import numpy as np
import pytest
from sklearn.metrics import f1_score

from citecheck.evaluate import LABELS, draw_papers, macro_f1, pooled_macro_f1

S, P, U = LABELS
PAPERS = ["a", "a", "b", "c", "c", "c"]
TRUTH = [S, P, U, S, P, U]
RUN_1 = [S, P, U, S, P, S]
RUN_2 = [P, P, P, P, P, P]


def sklearn_macro(truth, predicted):
    return f1_score(truth, predicted, labels=LABELS, average="macro", zero_division=0)


def test_pooled_score_is_computed_per_seed_like_sklearn():
    per_seed, _ = pooled_macro_f1(PAPERS, TRUTH, [RUN_1, RUN_2], np.array([[1, 1, 1]]))
    expected = [sklearn_macro(TRUTH, RUN_1), sklearn_macro(TRUTH, RUN_2)]
    np.testing.assert_allclose(per_seed, expected)


def test_a_resample_repeats_whole_papers_and_averages_the_seeds():
    # Paper a drawn twice, b never, c once
    _, resampled = pooled_macro_f1(PAPERS, TRUTH, [RUN_1, RUN_2], np.array([[2, 0, 1]]))
    rows = [0, 1, 0, 1, 3, 4, 5]
    truth = [TRUTH[i] for i in rows]
    expected = np.mean([sklearn_macro(truth, [r[i] for i in rows]) for r in (RUN_1, RUN_2)])
    assert resampled[0] == pytest.approx(expected)


def test_draws_are_repeatable_and_keep_the_number_of_papers():
    draws = draw_papers(4, resamples=50, seed=0)
    assert (draws.sum(axis=1) == 4).all()
    np.testing.assert_array_equal(draws, draw_papers(4, resamples=50, seed=0))


def test_a_label_that_never_appears_scores_zero():
    assert macro_f1(np.diag([5, 5, 0])) == pytest.approx(2 / 3)
