"""Create one member's gold labelling sheet in data/labels/. The rules are in LABELLING.md.

Also writes data/splits/gold_assignment.json (row ids only). Never prints or stores a GPT label.
"""

import argparse
import json
from pathlib import Path

from citecheck.data import DEFAULT_PATH, load
from citecheck.labelling import assign, write_sheet

MEMBERS = ["abderrahmen", "salah"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("member", choices=MEMBERS)
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("data/labels"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    path = args.out / f"sheet_{args.member}.xlsx"
    if path.exists():
        parser.error(f"{path} already exists and may contain labels; it was not changed")

    papers = json.loads((args.splits / "gold.json").read_text(encoding="utf-8"))["citing_papers"]
    gold = {e.id: e for e in load(args.data) if e.citing_paper in set(papers)}
    rows = assign(list(gold), MEMBERS, seed=args.seed)
    (args.splits / "gold_assignment.json").write_text(
        json.dumps({"seed": args.seed, **rows}, indent=2) + "\n", encoding="utf-8"
    )
    shared, own = rows["shared"], rows["own"][args.member]
    write_sheet(path, [gold[i] for i in shared], [gold[i] for i in own])
    print(f"{path}: {len(shared)} shared rows and {len(own)} own rows")


if __name__ == "__main__":
    main()
