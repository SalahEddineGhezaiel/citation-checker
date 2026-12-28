# CLAUDE.md

Citation checker: does a cited paper exist (Stage 1), and does it support the sentence (Stage 2)?
Requirements, architecture and plan are in DESIGN.md. Current state is in PROGRESS.md.

## Commands

```bash
uv sync                                  # install
uv run pytest                            # tests
uv run ruff check . && uv run ruff format --check .   # lint, same as CI
uv run python scripts/eda.py             # dataset statistics -> results/eda.json
```

## Workflow

- At the start of a session, read DESIGN.md and PROGRESS.md.
- Work on one step at a time. Plan it and wait for approval before coding.
- After coding, run the tests and show the command and its output.
- Don't commit until told to.
- When a step is approved, update PROGRESS.md, commit and push. Change DESIGN.md only if a
  decision changed.
- Don't add features that aren't in DESIGN.md without asking.

## Git

- Stage 1 work goes on branch `stage1`, Stage 2 work on `stage2`. Never commit stage work to `main`.
- A finished stage reaches `main` through a pull request that the other member reviews.
- In PROGRESS.md, edit only your own stage's section. This avoids merge conflicts.

## Rules

- The gold set (`data/splits/gold.json`) is never used for training, tuning or threshold choices.
- Don't re-run `scripts/select_gold.py` with other parameters once labelling has started.
- Always split by `citing_paper`. Fit every transformation on training folds only.
- Never commit dataset text (CC BY-NC). `results/` and label files hold numbers and row ids only.
- Every number in the report comes from a script that writes it to `results/`, with its seed.
- Call the labels "silver": GPT-4.1 produced them, not humans.
- Both members are new to NLP and must defend all the code. Keep it small and readable.

## Gotchas

- The dataset is not in the repo or in CI, so tests use synthetic rows from `tests/conftest.py`.
- On Windows, printing dataset text can crash on Unicode. Use `uv run python -X utf8 ...`.
- If `uv.lock` conflicts in a merge, fix `pyproject.toml` first, then run `uv lock`.
- Always pass `encoding="utf-8"` when reading or writing files.
- `claim` is a GPT rewrite. `citation_text` is the real sentence, with markers such as `(38)`.
- Repeated claims are mostly one sentence citing several papers. Only claim + reference repeats
  are true duplicates.
