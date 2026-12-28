import numpy as np

from citecheck.baselines import majority, predict_dense, tfidf_features


def test_majority_predicts_most_common_training_label():
    assert majority(["A", "B", "B"], 2) == ["B", "B"]


def test_cosine_is_high_for_same_text_and_zero_for_no_shared_word():
    pairs = [("cells grow", "cells grow"), ("cells grow", "stars shine")]
    (_, cosine), _ = tfidf_features(pairs, pairs)
    np.testing.assert_allclose(cosine.ravel(), [1, 0], atol=1e-9)


def test_vocabulary_comes_from_training_pairs_only():
    _, (words, cosine) = tfidf_features([("cells grow", "cells")], [("unseen", "unseen")])
    assert words.nnz == 0
    assert cosine[0, 0] == 0


def test_dense_classifier_separates_an_easy_case():
    x = [[0.0], [0.1], [0.9], [1.0]]
    assert predict_dense(x, ["no", "no", "yes", "yes"], [[0.05], [0.95]]) == ["no", "yes"]
