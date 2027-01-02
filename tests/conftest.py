"""Synthetic SemanticCite rows and OpenAlex answers, so the tests need no dataset and no network."""

import io
import json

import pytest


def make_row(
    paper: str, label: str, title: str = "A study of X", field: str | None = "['Medicine']"
):
    return {
        "input": {
            "claim": f"Claim citing {title}.",
            "ref_snippets": [
                {"text": f"snippet {i}", "relevance_score": 0.9, "location": {"chunk_id": i}}
                for i in range(3)
            ],
            "ref_metadata": (
                f"Title: {title}\nAuthors: A. Smith, B. Lee\nYear: 2020\n"
                "URL: https://example.org/ref\n\nAbstract:\nWe study X and find Y."
            ),
        },
        "output": {"classification": label, "reasoning": "...", "confidence": 0.9},
        "citation_text": f"X causes Y (12) in {title}.",
        "citation_type": "BACKGROUND",
        "citation_numerical": False,
        "citation_title": "Citing paper",
        "citation_year": 2021,
        "citation_field": field,
        "citation_url": paper,
    }


@pytest.fixture
def write_dataset(tmp_path):
    def _write(rows):
        path = tmp_path / "data.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        return path

    return _write


def make_work(title: str, authors: list[str], year: int, abstract: str | None = "We study X."):
    """One paper in the format of an OpenAlex answer."""
    index = {word: [i] for i, word in enumerate(abstract.split())} if abstract else None
    return {
        "title": title,
        "publication_year": year,
        "authorships": [{"author": {"display_name": name}} for name in authors],
        "abstract_inverted_index": index,
    }


@pytest.fixture
def openalex(monkeypatch, tmp_path):
    """Replace the network with made-up answers, given in order. Returns the list of requests."""
    monkeypatch.setattr("citecheck.lookup.CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr("citecheck.lookup.KEY_FILE", tmp_path / "key")  # never the real key

    def _answer_with(*answers):
        waiting, asked = list(answers), []

        def fake_urlopen(request, timeout):
            asked.append(request)
            answer = waiting.pop(0)  # fails the test if there are more requests than expected
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, list):
                answer = {"meta": {}, "results": answer}
            return io.BytesIO(json.dumps(answer).encode())

        monkeypatch.setattr("citecheck.lookup.urlopen", fake_urlopen)
        return asked

    return _answer_with
