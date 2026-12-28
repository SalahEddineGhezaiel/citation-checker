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


def majority(train_labels: list[str], n_test: int) -> list[str]:
    model = DummyClassifier(strategy="most_frequent").fit([[0]] * len(train_labels), train_labels)
    return list(model.predict([[0]] * n_test))


def tfidf_features(train: list[tuple[str, str]], test: list[tuple[str, str]]):
    """For train and test: word features of (sentence, abstract), and the cosine between them."""
    vectorizer = TfidfVectorizer().fit([text for pair in train for text in pair])
    result = []
    for pairs in (train, test):
        sentences = vectorizer.transform([sentence for sentence, _ in pairs])
        abstracts = vectorizer.transform([abstract for _, abstract in pairs])
        # TF-IDF rows have length 1, so their dot product is the cosine
        cosine = np.asarray(sentences.multiply(abstracts).sum(axis=1)).reshape(-1, 1)
        result.append((hstack([sentences, abstracts, csr_matrix(cosine)]).tocsr(), cosine))
    return result


def predict_dense(train_x, train_labels: list[str], test_x) -> list[str]:
    """Logistic regression on a few numeric features, scaled so C treats them alike."""
    model = make_pipeline(StandardScaler(), LogisticRegression(**LOGISTIC_REGRESSION))
    return list(model.fit(train_x, train_labels).predict(test_x))


def predict_sparse(train_x, train_labels: list[str], test_x) -> list[str]:
    """Logistic regression on TF-IDF features, which are already on a common scale."""
    model = LogisticRegression(**LOGISTIC_REGRESSION)
    return list(model.fit(train_x, train_labels).predict(test_x))


def nli_scores(pairs: list[tuple[str, str]], batch_size: int = 16) -> np.ndarray:
    """Contradiction, entailment and neutral scores (logits) of the frozen NLI model.

    The abstract is the premise and the sentence is the hypothesis. Nothing is trained here.
    """
    # Must be set before the import: stops transformers from downloading and running extra GPU code
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch  # optional install, only this baseline needs it
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL, revision=NLI_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, revision=NLI_REVISION)
    model = model.float().to(device).eval()
    scores = []
    for start in range(0, len(pairs), batch_size):
        sentences, abstracts = zip(*pairs[start : start + batch_size], strict=True)
        batch = tokenizer(
            list(abstracts),
            list(sentences),
            truncation="only_first",  # a long abstract is cut, the sentence never is
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            scores.append(model(**batch).logits.cpu().numpy())
    return np.concatenate(scores)
