# Progress

Deadline: 2027-01-04, submission and defence on the same day. Day-by-day targets are in DESIGN.md.

## Done

- Setup: data loader, gold-set selection (100 pairs, 27 papers), dataset statistics, 7 tests, CI.
- Workflow files, dataset link, MIT licence, committed `results/`.

## Stage 1 (Abderrahmen, branch `stage1`)

- Next: step 1, parsing and lookup.

## Stage 2 (Salah, branch `stage2`)

- Done: step 4. Cleaning, 5 grouped folds (977 pairs) and baselines in `results/baselines.json`.
  Best macro-F1 to beat: 0.487 (TF-IDF + linear); pretrained NLI without fine-tuning: 0.433.
- GPU: `nli-deberta-v3-small` trains on the 4 GB card at batch size 4 (512 tokens), not at 8.
- Cleaning limits: short words keep their number ("data19"), and most broken words that could be a
  compound stay split ("spec- troscopy"). Abstracts are not cleaned.
- Done: gold labelling rules (`LABELLING.md`) and the script that makes one sheet per member.
- Next: both members label the 40 shared rows on their own, then agreement is computed.
- In parallel: step 5, the fine-tuned classifier.

## Both

- Next: write the labelling rules, then label the gold set (step 6). Not started.

## Known issues

- The lookup service is not chosen yet.
- Training on the 4 GB GPU is untested.
- Every dataset row has an abstract, so "cannot verify" can only be measured on real lookups.
- Setup from a fresh clone was checked by CI on Linux, not on a second Windows machine.
