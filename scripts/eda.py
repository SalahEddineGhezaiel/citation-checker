"""Exploratory statistics of the dataset, written to results/eda.json for the report."""

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from citecheck.data import DEFAULT_PATH, load


def describe(values: list[int]) -> dict:
    q = statistics.quantiles(values, n=20)  # 5% steps
    return {"min": min(values), "p5": q[0], "median": q[9], "p95": q[18], "max": max(values)}


def words(text: str) -> int:
    return len(text.split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/eda.json"))
    args = parser.parse_args()

    ex = load(args.data)
    group_sizes = list(Counter(e.citing_paper for e in ex).values())
    cited_by = Counter(e.reference.url for e in ex)

    stats = {
        "n_pairs": len(ex),
        "labels": Counter(e.label for e in ex),
        "citation_types": Counter(e.citation_type for e in ex),
        "label_by_type": {
            t: Counter(e.label for e in ex if e.citation_type == t)
            for t in sorted({e.citation_type for e in ex})
        },
        "numerical": Counter(e.numerical for e in ex),
        "label_if_numerical": Counter(e.label for e in ex if e.numerical),
        "confidence": Counter(e.confidence for e in ex),
        "top_fields": Counter(f for e in ex for f in e.fields).most_common(10),
        "no_field": sum(not e.fields for e in ex),
        "citing_papers": len(group_sizes),
        "pairs_per_citing_paper": describe(group_sizes),
        "distinct_cited_papers": len(cited_by),
        "reference_years": describe([e.reference.year for e in ex]),
        "words": {
            "citation_text": describe([words(e.citation_text) for e in ex]),
            "claim": describe([words(e.claim) for e in ex]),
            "abstract": describe([words(e.reference.abstract) for e in ex]),
            "snippet": describe([words(s) for e in ex for s in e.snippets]),
        },
        "quality": {
            "duplicate_claims": len(ex) - len({e.claim for e in ex}),
            "abstract_under_20_words": sum(words(e.reference.abstract) < 20 for e in ex),
            "replacement_char": sum("\ufffd" in e.citation_text + e.claim for e in ex),
            "markup_in_title": sum("<" in e.reference.title for e in ex),
            "boilerplate_in_snippets": sum(
                any(
                    re.search(r"Downloaded|rights-and-permissions|All rights reserved", s)
                    for s in e.snippets
                )
                for e in ex
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
