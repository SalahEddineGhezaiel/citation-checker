# Progress

Deadline: 2027-01-04, submission and defence on the same day. Day-by-day targets are in DESIGN.md.

## Done

- Setup: data loader, gold-set selection (100 pairs, 27 papers), dataset statistics, 7 tests, CI.
- Workflow files, dataset link, MIT licence, committed `results/`.

## Stage 1 (Abderrahmen, branch `stage1`)

- Next: step 1, parsing and lookup.

## Stage 2 (Salah, branch `stage2`)

- Next: step 4, cleaning, folds and baselines.

## Both

- Next: write the labelling rules, then label the gold set (step 6). Not started.

## Known issues

- The lookup service is not chosen yet.
- Training on the 4 GB GPU is untested.
- Every dataset row has an abstract, so "cannot verify" can only be measured on real lookups.
- Setup from a fresh clone was checked by CI on Linux, not on a second Windows machine.
