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
- Done: step 5. Fine-tuned model, 5 folds x 3 seeds, in `results/finetuned.json`. Pooled macro-F1
  0.592 (95% interval 0.559-0.623), TF-IDF 0.489, difference 0.103 (0.064-0.142).
- Ablations: abstracts beat snippets by 0.049 (0.013-0.083). Cleaning gives no clear gain: 0.008
  (-0.007 to 0.023).
- `check_support(sentence, abstract)` in `model.py` is the function from the contract. It reads the
  final model from `models/final/`, which is not in git. It raises `ValueError` without an abstract,
  or if the sentence has no words besides its markers.
- After changing the training code, delete `results/finetuned_predictions.json`: saved runs do not
  notice code changes.
- The final model has not been run on the gold set. That happens once, in step 6.

## Both

- Next: write the labelling rules, then label the gold set (step 6). Not started.

## Known issues

- The lookup service is not chosen yet.
- Training on the 4 GB GPU is untested.
- Every dataset row has an abstract, so "cannot verify" can only be measured on real lookups.
- Setup from a fresh clone was checked by CI on Linux, not on a second Windows machine.
