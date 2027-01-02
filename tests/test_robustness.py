import json
from types import SimpleNamespace

import numpy as np

from scripts.scifact import load_scifact
from scripts.wrong_reference import answers, choose_swaps


def pair(paper, sentence, abstract):
    reference = SimpleNamespace(abstract=abstract)
    return SimpleNamespace(citing_paper=paper, citation_text=sentence, reference=reference)


EXAMPLES = [
    pair("p", "s1", "A"),
    pair("p", "s1", "B"),  # same sentence as the first pair
    pair("p", "s2", "C"),
    pair("q", "s3", "A"),  # also cited by p
    pair("q", "s3", "D"),
    pair("q", "s3", "E"),  # also in training
    pair("r", "s4", "E"),
    pair("r", "s4", "F"),
]
FOLD = np.array([0, 0, 0, 0, 0, 0, 1, 1])


def test_swaps_follow_the_rules_for_every_seed():
    for seed in range(20):
        swaps = choose_swaps(EXAMPLES, FOLD, seed)
        # p cites A, B, C; E was seen in training; so only D is left
        assert swaps["easy"][:3] == [4, 4, 4]
        # B shares its sentence with A, so only C is left; s2 may get A or B
        assert swaps["hard"][:2] == [2, 2]
        assert EXAMPLES[swaps["hard"][2]].reference.abstract in {"A", "B"}
        assert swaps["hard"][3] is None  # q has a single sentence
        assert swaps["easy"][6:] == [None, None]  # r is the only paper of its fold
    assert swaps == choose_swaps(EXAMPLES, FOLD, seed)


def test_answers_count_the_labels_and_skip_missing_swaps():
    result = answers(["p", "p", "q", "q"], ["UNSUPPORTED", "SUPPORTED", "UNSUPPORTED", None])
    assert result["n_pairs"] == 3
    assert result["answers"] == {"SUPPORTED": 1, "PARTIALLY_SUPPORTED": 0, "UNSUPPORTED": 2}
    assert result["share_unsupported"] == round(2 / 3, 4)
    assert result["ci95"] == [0.5, 1.0]


def test_scifact_pairs_each_claim_with_each_cited_abstract_once(tmp_path):
    corpus = [{"doc_id": i, "abstract": [f"First {i}.", "Second."]} for i in (1, 2, 3)]
    evidence = {"1": [{"label": "SUPPORT"}], "2": [{"label": "CONTRADICT"}]}
    claims = [{"id": 7, "claim": "X.", "evidence": evidence, "cited_doc_ids": [2, 1, 3, 1]}]
    for name, lines in (("corpus", corpus), ("claims_dev", claims)):
        text = "\n".join(json.dumps(line) for line in lines)
        (tmp_path / f"{name}.jsonl").write_text(text, encoding="utf-8")
    rows = load_scifact(tmp_path)
    assert [row["label"] for row in rows] == ["SUPPORT", "CONTRADICT", "NO_EVIDENCE"]
    assert rows[0]["pair"] == ("X.", "First 1. Second.")
    assert len({row["source"] for row in rows}) == 1
