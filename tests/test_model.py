import json

import numpy as np
import pytest

from citecheck import model
from scripts.finetune import find_run, run_key
from scripts.train_final import save_tfidf

ABSTRACT = "We study mice. Drug X lowers blood pressure in mice. Funding was public."


def test_pretrained_outputs_are_mapped_by_name_not_by_position():
    id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
    assert model.output_labels(id2label) == ["UNSUPPORTED", "SUPPORTED", "PARTIALLY_SUPPORTED"]


def test_class_weights_follow_the_given_labels_and_order():
    np.testing.assert_allclose(model.class_weights(["A", "A", "A", "B"], ["B", "A"]), [2, 2 / 3])


def test_marker_does_not_change_the_model_input(monkeypatch):
    seen = []

    def classifier(pairs):
        seen.extend(pairs)
        return ["SUPPORTED"]

    monkeypatch.setattr(model, "load_classifier", lambda: classifier)
    with_marker = model.check_support("Drug X lowers blood pressure [12].", ABSTRACT)
    without = model.check_support("Drug X lowers blood pressure.", ABSTRACT)
    assert seen == [("Drug X lowers blood pressure.", ABSTRACT)] * 2
    assert with_marker == without == ("SUPPORTED", "Drug X lowers blood pressure in mice.")


def test_tfidf_fallback_gives_a_label_and_an_evidence_sentence(tmp_path, monkeypatch):
    pairs = [("cells grow", "cells grow"), ("cells grow", "stars shine"), ("cells", "cells die")]
    save_tfidf(pairs, ["SUPPORTED", "UNSUPPORTED", "PARTIALLY_SUPPORTED"], tmp_path)
    (tmp_path / "final.json").write_text(json.dumps({"kind": "tfidf"}), encoding="utf-8")
    classifier = model.load_classifier(tmp_path)
    monkeypatch.setattr(model, "load_classifier", lambda: classifier)
    label, evidence = model.check_support("Cells grow [3].", "Stars shine. Cells grow fast.")
    assert label in model.NLI_TO_SUPPORT.values()
    assert type(label) is str
    assert evidence == "Cells grow fast."


def test_missing_abstract_is_refused():
    with pytest.raises(ValueError, match="abstract"):
        model.check_support("Cells grow.", " ")


@pytest.mark.parametrize("sentence", ["", "[12]", " [12]. ", "(Smith et al., 2019)"])
def test_sentence_without_words_after_cleaning_is_refused(sentence):
    with pytest.raises(ValueError, match="sentence"):
        model.check_support(sentence, ABSTRACT)


def test_saved_run_is_reused_only_with_the_same_settings_and_inputs(monkeypatch):
    monkeypatch.setattr("scripts.finetune.version", lambda package: "1.0")
    key = run_key("fine_tuned", 0, 0, 0, ["text"])
    runs = json.loads(json.dumps([{"key": key}]))  # as read back from disk
    assert find_run(runs, key) == runs[0]
    assert find_run(runs, run_key("fine_tuned", 0, 0, 0, ["other text"])) is None
    monkeypatch.setitem(model.TRAINING, "epochs", 4)
    assert find_run(runs, run_key("fine_tuned", 0, 0, 0, ["text"])) is None
