"""Synthetic rows in the exact SemanticCite format (the real dataset is not in the repo)."""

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
