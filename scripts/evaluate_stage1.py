"""Measure Stage 1 on real references and on versions with one injected error.

Default: choose the title threshold on the tuning half -> results/stage1_tuning.json
--final: score the report half with that threshold, once -> results/stage1_report.json

Every valid answer of OpenAlex is cached, so after an interruption, run the same command again.
No scores are written until every lookup has worked.
"""

import argparse
import json
import random
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np

from citecheck import lookup
from citecheck.data import DEFAULT_PATH, Example, load
from citecheck.evaluate import BOOTSTRAP, draw_papers, interval
from citecheck.inject import LAYOUTS, Source, make_versions, write_entry
from citecheck.matching import SIMILAR_TITLE, Result, check_entry
from citecheck.references import normalise

SEED = 0
PER_HALF = 65  # 2 halves x 65 references x 3 titles x 2 searches = at most 780 searches
THRESHOLDS = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]
ERRORS = ("year", "authors", "title", "not found")
PAUSE = 3.1  # seconds between searches: a new OpenAlex account can make 100 in 5 minutes
MAX_FAILURES = 5  # in a row


def choose_references(examples: list[Example], gold_papers: set[str]) -> list[Example]:
    """One cited paper per citing paper. Nothing that the gold set cites is used."""
    gold = [e.reference for e in examples if e.citing_paper in gold_papers]
    used = {r.url for r in gold} | {normalise(r.title) for r in gold}
    by_paper = {}
    for e in examples:
        if e.citing_paper not in gold_papers:
            by_paper.setdefault(e.citing_paper, []).append(e)

    rng = random.Random(SEED)
    chosen = []
    for paper in rng.sample(sorted(by_paper), len(by_paper)):
        free = [
            e for e in by_paper[paper] if not {e.reference.url, normalise(e.reference.title)} & used
        ]
        if free:
            e = rng.choice(free)
            used |= {e.reference.url, normalise(e.reference.title)}
            chosen.append(e)
    if len(chosen) < 2 * PER_HALF:
        raise ValueError(f"only {len(chosen)} references available")
    return chosen[: 2 * PER_HALF]


def write_entries(half: list[Example]) -> list[dict[str, str]]:
    """The five versions of each reference, in the same layout. Layouts are used in turn."""
    sources = [Source(e.reference.title, e.reference.authors, e.reference.year) for e in half]
    entries = []
    for i, (e, source) in enumerate(zip(half, sources, strict=True)):
        others = sources[:i] + sources[i + 1 :]
        versions = make_versions(source, others, random.Random(f"{SEED}-{e.id}"))
        layout = LAYOUTS[i % len(LAYOUTS)]
        entries.append({name: write_entry(v, layout) for name, v in versions.items()})
    return entries


def check_all(entries: list[dict[str, str]], threshold: float) -> list[dict[str, Result]]:
    """Check every version. Stops the program if a lookup failed, so it is never scored."""
    results, failed, in_a_row = [], 0, 0
    for versions in entries:
        checked = {}
        for name, text in versions.items():
            result = checked[name] = check_entry(text, threshold)
            in_a_row = in_a_row + 1 if result.verdict == "lookup failed" else 0
            failed += result.verdict == "lookup failed"
            if in_a_row == MAX_FAILURES:
                sys.exit(f"{MAX_FAILURES} lookups failed in a row, no scores: {result.reason}")
        results.append(checked)
    if failed:
        sys.exit(f"{failed} lookups failed, no scores. Run the same command again.")
    return results


def flags(result: Result) -> set[str]:
    return {"not found"} if result.verdict == "not found" else set(result.mismatched)


def count(versions: dict[str, Result]) -> Counter:
    """Everything we count for one reference, over its five versions."""
    counts = Counter()
    for name, result in versions.items():
        raised = flags(result)
        counts["versions"] += 1
        counts["unreadable"] += result.verdict == "unreadable"
        counts.update(f"raised {flag}" for flag in raised)
        if name in raised:
            counts[f"correct {name}"] += 1
        if raised:
            counts[f"any flag on {name}"] += 1
    for flag in flags(versions["unchanged"]):
        counts[f"false {flag}"] += 1
    counts["abstract"] = versions["unchanged"].abstract is not None
    counts["unchanged unreadable"] = versions["unchanged"].verdict == "unreadable"
    return counts


def score(results: list[dict[str, Result]], with_intervals: bool) -> dict:
    """Each reference is one group: its five versions are resampled together."""
    counts = [count(versions) for versions in results]
    draws = draw_papers(len(counts), **BOOTSTRAP)

    def column(name: str) -> np.ndarray:
        return np.array([c[name] for c in counts])

    def share(part: np.ndarray, whole: np.ndarray) -> dict:
        report = {
            "value": round(float(part.sum() / max(whole.sum(), 1)), 4),
            "counts": [int(part.sum()), int(whole.sum())],
        }
        if with_intervals:
            report["ci95"] = interval(draws @ part / np.maximum(draws @ whole, 1))
        return report

    one = np.ones(len(counts), dtype=int)  # each reference has one version of each kind
    report = {"errors": {}}
    for error in ERRORS:
        correct, raised = column(f"correct {error}"), column(f"raised {error}")
        report["errors"][error] = {
            "precision": share(correct, raised),
            "recall": share(correct, one),
            "f1": share(2 * correct, raised + one),
            "flagged_in_any_way": share(column(f"any flag on {error}"), one),
        }
    report["false_alarm_rate"] = share(column("any flag on unchanged"), one)
    report["false_alarms_by_flag"] = {e: int(column(f"false {e}").sum()) for e in ERRORS}
    report["abstract_coverage"] = share(column("abstract"), one)
    report["unreadable_unchanged"] = share(column("unchanged unreadable"), one)
    report["unreadable_all_versions"] = share(column("unreadable"), column("versions"))
    return report


def mean_f1(report: dict) -> float:
    return round(sum(report["errors"][e]["f1"]["value"] for e in ERRORS) / len(ERRORS), 4)


def find_failures(half, entries, results) -> list[dict]:
    """Every version whose answer is not exactly the injected error."""
    return [
        {
            "row": e.id,
            "layout": LAYOUTS[i % len(LAYOUTS)],
            "version": name,
            "verdict": result.verdict,
            "mismatched": list(result.mismatched),
            "entry": entries[i][name],
        }
        for i, e in enumerate(half)
        for name, result in results[i].items()
        if result.verdict == "unreadable"
        or flags(result) != (set() if name == "unchanged" else {name})
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--gold", type=Path, default=Path("data/splits/gold.json"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--final", action="store_true", help="score the report half, only once")
    args = parser.parse_args()

    tuning_file = args.results / "stage1_tuning.json"
    report_file = args.results / "stage1_report.json"
    if report_file.exists():
        parser.error(f"{report_file} already exists: the report half is scored only once")
    if args.final:
        if not tuning_file.exists():
            parser.error("run the tuning mode first")
        threshold = json.loads(tuning_file.read_text(encoding="utf-8"))["threshold"]
        if threshold != SIMILAR_TITLE:
            parser.error(f"set SIMILAR_TITLE in matching.py to the chosen threshold, {threshold}")

    gold_papers = set(json.loads(args.gold.read_text(encoding="utf-8"))["citing_papers"])
    references = choose_references(load(args.data), gold_papers)
    half = references[PER_HALF:] if args.final else references[:PER_HALF]
    entries = write_entries(half)

    real_urlopen = lookup.urlopen

    def slow_urlopen(*args, **kwargs):
        time.sleep(PAUSE)
        return real_urlopen(*args, **kwargs)

    with patch("citecheck.lookup.urlopen", side_effect=slow_urlopen) as network:
        if args.final:
            results = check_all(entries, threshold)
        else:
            # The highest threshold comes first: it needs every search the others need.
            tried = {t: check_all(entries, t) for t in THRESHOLDS}
            f1 = {t: mean_f1(score(r, with_intervals=False)) for t, r in tried.items()}
            # Rule fixed in advance: best mean F1, and for a tie the value nearest to 0.70.
            threshold = max(THRESHOLDS, key=lambda t: (f1[t], -abs(t - 0.7)))
            results = tried[threshold]

    failures = find_failures(half, entries, results)
    report = {
        "half": "report" if args.final else "tuning",
        "date": date.today().isoformat(),
        "seed": SEED,
        "n_references": len(half),
        "threshold": threshold,
        "mean_f1": mean_f1(score(results, with_intervals=False)),
        **score(results, with_intervals=args.final),
        "row_ids": [e.id for e in half],
        "failures": [{k: v for k, v in f.items() if k != "entry"} for f in failures],
    }
    if args.final:
        report["bootstrap"] = BOOTSTRAP | {"unit": "reference", "interval": "95% percentile"}
    else:
        report["mean_f1_per_threshold"] = f1

    # The entries contain dataset text, so they go to the git-ignored cache folder.
    lookup.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sheet = lookup.CACHE_DIR / f"stage1_failures_{report['half']}.json"
    sheet.write_text(json.dumps(failures, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.results.mkdir(parents=True, exist_ok=True)
    out = report_file if args.final else tuning_file
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shown = {k: v for k, v in report.items() if k not in ("row_ids", "failures")}
    print(json.dumps(shown, indent=2))
    print(f"{len(failures)} failures -> {sheet}. Searches made: {network.call_count}")


if __name__ == "__main__":
    main()
