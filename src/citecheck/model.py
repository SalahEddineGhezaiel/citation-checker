"""The fine-tuned classifier, and check_support, the function Stage 2 offers to the pipeline."""

import json
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_class_weight

from citecheck.baselines import (
    NLI_MODEL,
    NLI_REVISION,
    encode,
    load_pretrained,
    model_scores,
    nli_scores,
    pair_features,
    predict_all,
)
from citecheck.clean import clean
from citecheck.data import Example

# Fixed before any result was seen, never tuned.
TRAINING = {
    "epochs": 3,
    "batch_size": 4,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_share": 0.1,
    "max_grad_norm": 1.0,
    "class_weight": "balanced",
}
FINAL_MODEL = Path("models/final")

# We keep the pretrained output layer and only rename what its three outputs mean.
NLI_TO_SUPPORT = {
    "entailment": "SUPPORTED",
    "neutral": "PARTIALLY_SUPPORTED",
    "contradiction": "UNSUPPORTED",
}


def output_labels(id2label: dict[int, str]) -> list[str]:
    """Our label for each output of the pretrained model, in the model's own order."""
    return [NLI_TO_SUPPORT[id2label[i].lower()] for i in range(len(id2label))]


def class_weights(train_labels: list[str], order: list[str]) -> np.ndarray:
    """Rare labels weigh more, so all three count equally, like in macro-F1."""
    return compute_class_weight(
        TRAINING["class_weight"], classes=np.array(order), y=np.array(train_labels)
    )


def train(pairs: list[tuple[str, str]], labels: list[str], seed: int):
    """Fine-tune on (sentence, evidence) pairs. Returns model, tokenizer, mean loss per epoch.

    The seed changes the order of the pairs and the dropout; the starting weights are always the
    pretrained ones.
    """
    model, tokenizer = load_pretrained(NLI_MODEL, NLI_REVISION)
    import torch
    from transformers import get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    order = output_labels(model.config.id2label)
    model.config.id2label = dict(enumerate(order))
    model.config.label2id = {label: i for i, label in enumerate(order)}
    targets = torch.tensor([order.index(label) for label in labels], device=model.device)
    weights = torch.tensor(class_weights(labels, order), dtype=torch.float, device=model.device)

    size = TRAINING["batch_size"]
    steps = TRAINING["epochs"] * -(-len(pairs) // size)  # batches per epoch, rounded up
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=TRAINING["learning_rate"], weight_decay=TRAINING["weight_decay"]
    )
    schedule = get_linear_schedule_with_warmup(
        optimizer, int(TRAINING["warmup_share"] * steps), steps
    )
    model.train()
    epoch_losses = []
    for _ in range(TRAINING["epochs"]):
        total = 0.0
        for batch in torch.randperm(len(pairs)).split(size):
            inputs = encode(tokenizer, [pairs[i] for i in batch]).to(model.device)
            chosen = targets[batch.to(model.device)]
            # 16-bit numbers in the forward pass, to fit in 4 GB of GPU memory
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
                logits = model(**inputs).logits
            losses = torch.nn.functional.cross_entropy(logits.float(), chosen, reduction="none")
            # Not cross_entropy(weight=...): it divides by the weights of the batch, which cancels
            # them when a small batch holds a single label.
            loss = (losses * weights[chosen]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING["max_grad_norm"])
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            total += loss.item() * len(batch)
        epoch_losses.append(round(total / len(pairs), 4))
    return model.eval(), tokenizer, epoch_losses


def predict(model, tokenizer, pairs: list[tuple[str, str]]) -> list[str]:
    best = model_scores(model, tokenizer, pairs).argmax(axis=1)
    return [model.config.id2label[int(i)] for i in best]


@lru_cache
def load_classifier(folder: Path = FINAL_MODEL):
    """The final model as a function: list of (clean sentence, abstract) -> list of labels.

    scripts/train_final.py decides whether it is the fine-tuned model or the TF-IDF fallback.
    """
    kind = json.loads((folder / "final.json").read_text(encoding="utf-8"))["kind"]
    if kind == "tfidf":
        vectorizer, classifier = joblib.load(folder / "tfidf.joblib")
        return lambda pairs: classifier.predict(pair_features(vectorizer, pairs)[0]).tolist()
    model, tokenizer = load_pretrained(str(folder))
    return lambda pairs: predict(model, tokenizer, pairs)


def predict_new_data(
    training: list[Example], pairs: list[tuple[str, str]], folder: Path = FINAL_MODEL
) -> dict[str, list[str]]:
    """Predictions of the final model and of the baselines, all trained on every training pair."""
    train_pairs = [(clean(e.citation_text), e.reference.abstract) for e in training]
    nli = nli_scores(train_pairs + pairs)
    n = len(train_pairs)
    baselines = predict_all(train_pairs, [e.label for e in training], pairs, nli[:n], nli[n:])
    return {"final_model": load_classifier(folder)(pairs)} | baselines


def evidence_sentence(sentence: str, abstract: str) -> str:
    """The abstract sentence closest to the citing sentence, by TF-IDF cosine.

    It is the closest passage, not the reason for the label. If no word is shared, it is simply
    the first sentence of the abstract.
    """
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", abstract.strip())
    vectors = TfidfVectorizer().fit_transform([sentence, *parts])
    return parts[int((vectors[1:] @ vectors[0].T).toarray().argmax())]


def check_support(sentence: str, abstract: str) -> tuple[str, str]:
    """Label and evidence sentence for a raw citing sentence. No abstract: do not call this."""
    sentence = clean(sentence)
    if not re.search(r"\w", sentence):  # "[12]." is only a full stop after cleaning
        raise ValueError("check_support needs a sentence with words besides its citation markers")
    if not abstract.strip():
        raise ValueError("check_support needs an abstract")
    return load_classifier()([(sentence, abstract)])[0], evidence_sentence(sentence, abstract)
