"""Write the 5 cross-validation folds to data/splits/folds.json (citing-paper URLs only)."""

import argparse
import json
from collections import Counter
from pathlib import Path

from citecheck.data import DEFAULT_PATH, load
from citecheck.splits import make_folds, training_examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--gold", type=Path, default=Path("data/splits/gold.json"))
    parser.add_argument("--out", type=Path, default=Path("data/splits/folds.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    gold = set(json.loads(args.gold.read_text(encoding="utf-8"))["citing_papers"])
    examples = training_examples(load(args.data), gold)
    folds = make_folds(examples, seed=args.seed)
    report = {
        "seed": args.seed,
        "n_pairs": len(examples),
        "labels_per_fold": [
            Counter(e.label for e in examples if e.citing_paper in set(fold)) for fold in folds
        ],
        "folds": folds,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "folds"}, indent=2))


if __name__ == "__main__":
    main()
