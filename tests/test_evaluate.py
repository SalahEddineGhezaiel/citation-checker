import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score

from citecheck.evaluate import (
    LABELS,
    TWO_LABELS,
    cohen_kappa,
    confusion_per_paper,
    draw_papers,
    macro_f1,
    pooled_macro_f1,
    score_models,
    two_labels,
)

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


def test_kappa_is_the_same_as_in_sklearn():
    confusion = confusion_per_paper(PAPERS, TRUTH, RUN_1).sum(axis=0)
    assert cohen_kappa(confusion) == pytest.approx(cohen_kappa_score(TRUTH, RUN_1))
    assert np.isnan(cohen_kappa(np.diag([6, 0, 0])))  # one single label: kappa is undefined


def test_scores_with_two_labels_and_the_difference_from_tfidf():
    truth, run = two_labels(TRUTH), two_labels(RUN_1)
    report = score_models(PAPERS, truth, {"model": run, "tfidf": two_labels(RUN_2)}, TWO_LABELS)
    expected = f1_score(truth, run, average="macro")
    assert report["model"]["macro_f1"] == round(expected, 4)
    assert report["model"]["confusion"] == [[2, 0], [1, 3]]
    difference = report["model"]["macro_f1"] - report["tfidf"]["macro_f1"]
    assert report["model"]["minus_tfidf"]["difference"] == pytest.approx(difference)
