"""Select the 100-pair human gold set and write it to data/splits/gold.json.

Run once, commit the output, never re-run with different parameters after labelling has started.
The file stores only citing-paper URLs, so it contains no dataset content.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from citecheck.data import DEFAULT_PATH, LABELS, load
from citecheck.splits import select_gold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=Path("data/splits/gold.json"))
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--max-group", type=int, default=8)
    args = parser.parse_args()

    examples = load(args.data)
    papers = select_gold(examples, size=args.size, max_group=args.max_group)
    gold = [e for e in examples if e.citing_paper in set(papers)]

    report = {
        "params": {"size": args.size, "max_group": args.max_group},
        "n_pairs": len(gold),
        "n_papers": len(papers),
        "labels_gold": {lbl: Counter(e.label for e in gold)[lbl] for lbl in LABELS},
        "labels_all": {lbl: Counter(e.label for e in examples)[lbl] for lbl in LABELS},
        "citing_papers": papers,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "citing_papers"}, indent=2))


if __name__ == "__main__":
    main()
