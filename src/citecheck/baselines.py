"""Baselines for Stage 2, each a function (train, test) -> predicted labels for the test pairs.

All learned parts (vocabulary, scaling, classifier) are fitted on the training pairs only.
"""

import os

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Fixed before any result was seen, the same for all three models, never tuned.
# C=1 is scikit-learn's default. "balanced" gives the three labels equal weight, like macro-F1.
LOGISTIC_REGRESSION = {"C": 1.0, "class_weight": "balanced", "max_iter": 1000}
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
NLI_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
MAX_TOKENS = 512  # sentence and abstract together


def majority(train_labels: list[str], n_test: int) -> list[str]:
    model = DummyClassifier(strategy="most_frequent").fit([[0]] * len(train_labels), train_labels)
    return list(model.predict([[0]] * n_test))


def pair_features(vectorizer: TfidfVectorizer, pairs: list[tuple[str, str]]):
    """Word features of (sentence, abstract) with the cosine between them, and the cosine alone."""
    sentences = vectorizer.transform([sentence for sentence, _ in pairs])
    abstracts = vectorizer.transform([abstract for _, abstract in pairs])
    # TF-IDF rows have length 1, so their dot product is the cosine
    cosine = np.asarray(sentences.multiply(abstracts).sum(axis=1)).reshape(-1, 1)
    return hstack([sentences, abstracts, csr_matrix(cosine)]).tocsr(), cosine


def fit_vectorizer(train: list[tuple[str, str]]) -> TfidfVectorizer:
    return TfidfVectorizer().fit([text for pair in train for text in pair])


def tfidf_features(train: list[tuple[str, str]], test: list[tuple[str, str]]):
    """pair_features for train and test, with the vocabulary of the training pairs only."""
    vectorizer = fit_vectorizer(train)
    return [pair_features(vectorizer, pairs) for pairs in (train, test)]


def predict_dense(train_x, train_labels: list[str], test_x) -> list[str]:
    """Logistic regression on a few numeric features, scaled so C treats them alike."""
    model = make_pipeline(StandardScaler(), LogisticRegression(**LOGISTIC_REGRESSION))
    return list(model.fit(train_x, train_labels).predict(test_x))


def predict_sparse(train_x, train_labels: list[str], test_x) -> list[str]:
    """Logistic regression on TF-IDF features, which are already on a common scale."""
    model = LogisticRegression(**LOGISTIC_REGRESSION)
    return list(model.fit(train_x, train_labels).predict(test_x))


def predict_all(
    train: list[tuple[str, str]],
    train_labels: list[str],
    test: list[tuple[str, str]],
    nli_train,
    nli_test,
) -> dict[str, list[str]]:
    """Predictions of every baseline. `nli_train` and `nli_test` are nli_scores of the pairs."""
    (words_train, cos_train), (words_test, cos_test) = tfidf_features(train, test)
    predictions = {
        "majority": majority(train_labels, len(test)),
        "lexical_similarity": predict_dense(cos_train, train_labels, cos_test),
        "nli_not_fine_tuned": predict_dense(nli_train, train_labels, nli_test),
        "tfidf": predict_sparse(words_train, train_labels, words_test),
    }
    return {name: [str(label) for label in labels] for name, labels in predictions.items()}


def load_pretrained(name: str, revision: str | None = None):
    """Model (on the GPU if there is one, ready for prediction) and tokenizer."""
    # Must be set before the import: stops transformers from downloading and running extra GPU code
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch  # optional install, only the neural models need it
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision)
    return model.float().to("cuda" if torch.cuda.is_available() else "cpu").eval(), tokenizer


def encode(tokenizer, pairs: list[tuple[str, str]]):
    """Model input. The abstract is the premise and the sentence is the hypothesis."""
    sentences, abstracts = zip(*pairs, strict=True)
    return tokenizer(
        list(abstracts),
        list(sentences),
        truncation="only_first",  # a long abstract is cut, the sentence never is
        max_length=MAX_TOKENS,
        padding=True,
        return_tensors="pt",
    )


def model_scores(model, tokenizer, pairs: list[tuple[str, str]], batch_size: int = 16):
    """The model's three scores (logits) for each pair."""
    import torch

    scores = []
    for start in range(0, len(pairs), batch_size):
        batch = encode(tokenizer, pairs[start : start + batch_size]).to(model.device)
        with torch.no_grad():
            scores.append(model(**batch).logits.cpu().numpy())
    return np.concatenate(scores)


def nli_scores(pairs: list[tuple[str, str]]) -> np.ndarray:
    """Contradiction, entailment and neutral scores of the frozen NLI model: nothing is trained."""
    return model_scores(*load_pretrained(NLI_MODEL, NLI_REVISION), pairs)
