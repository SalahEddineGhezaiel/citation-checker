# Progress

Deadline: 2027-01-04, submission and defence on the same day. Day-by-day targets are in DESIGN.md.

## Done

- Setup: data loader, gold-set selection (100 pairs, 27 papers), dataset statistics, 7 tests, CI.
- Workflow files, dataset link, MIT licence, committed `results/`.

## Stage 1 (Abderrahmen, branch `stage1`)

- Done: steps 1 and 2. `check_citations(text, bibliography)` in
  `matching.py` gives one result per citation. Sample: `uv run python scripts/check_references.py`.
- Parsing reads APA, IEEE, Vancouver and Nature entries. Others, such as full first names followed by
  a full stop (ACL style), are reported as unreadable.
- Known limits: a title with a question in the middle ("Is it? A survey") is cut at the "?", and an
  interval without a zero, such as [1, 5], is read as a citation.
- OpenAlex allows about 100 searches a day without a key, and 1,000 with a free key in
  `.openalex_key` (never committed or printed).
- Done: step 3. The report half was scored once (`results/stage1_report.json`): do not change Stage 1,
  its threshold (0.70) or its settings any more. 65 references, 5 versions each, 95% intervals:

  | Score | Tuning half | Report half |
  |---|---|---|
  | Year F1 | 0.834 | 0.790 (0.702-0.884) |
  | Authors F1 | 0.897 | 0.841 (0.763-0.924) |
  | Altered title F1 | 0.889 | 0.871 (0.797-0.934) |
  | Invented title F1 | 0.909 | 0.853 (0.776-0.929) |
  | Mean F1 | 0.882 | 0.839 |
  | False alarms on real references | 18.5% | 29.2% (18.5-40.0) |
  | Abstract coverage | 92.3% | 87.7% (80.0-95.4) |

- Abstract coverage is probably too optimistic: every paper in our dataset has an abstract, which is
  not true of papers in general.
- Nearly every error is flagged in some way: 63 of 65 wrong years, and all wrong authors, altered
  titles and invented titles. The two missed years became the year that OpenAlex gives.
- Causes of the 19 false alarms: 7 where OpenAlex gives a later year, 5 where we cut the title at the
  wrong place ("?", a full stop or quotation marks inside it), 3 where the dataset repeats an author,
  3 where OpenAlex has other author names, 1 text published in several versions.
- The 3 real papers called "not found" were all searched with a cut title. At least 2 of them are in
  OpenAlex, so "not found" can be our mistake.
- Limits: 65 references give wide intervals. Precision depends on the mix, and here 4 in 5 entries are
  wrong. The entries are written by our script in four layouts, so real ones will be less regular.
- Joining the words of the second search with OR was chosen on the tuning half, where it raised the
  mean F1 from 0.689 to 0.882.
- Step 7: `pipeline.py` and the demo page (`scripts/demo.py`) are written on branch `step7`. The example
  works without internet, from OpenAlex answers saved in `data/cache/`.
- In the example, the real paper "Adam" with one wrong title word is "not found": a known kind of mistake.
- Next: a pull request from `step7` to `main` that Salah reviews, then the report and the slides.

## Stage 2 (Salah, branch `stage2`)

- Done: step 4. Cleaning, 5 grouped folds (977 pairs) and baselines in `results/baselines.json`.
  Best macro-F1 to beat: 0.487 (TF-IDF + linear); pretrained NLI without fine-tuning: 0.433.
- GPU: `nli-deberta-v3-small` trains on the 4 GB card at batch size 4 (512 tokens), not at 8.
- Cleaning limits: short words keep their number ("data19"), and most broken words that could be a
  compound stay split ("spec- troscopy"). Abstracts are not cleaned.
- Done: gold labelling rules (`LABELLING.md`) and the script that makes one sheet per member.
- Done: step 5. Fine-tuned model, 5 folds x 3 seeds, in `results/finetuned.json`. Pooled macro-F1
  0.592 (95% interval 0.559-0.623), TF-IDF 0.489, difference 0.103 (0.064-0.142).
- Ablations: abstracts beat snippets by 0.049 (0.013-0.083). Cleaning gives no clear gain: 0.008
  (-0.007 to 0.023).
- `check_support(sentence, abstract)` in `model.py` is the function from the contract. It reads the
  final model from `models/final/`, which is not in git. It raises `ValueError` without an abstract,
  or if the sentence has no words besides its markers.
- After changing the training code, delete `results/finetuned_predictions.json`: saved runs do not
  notice code changes.
- Done: step 6, except the examples of errors, which go in the report. The gold set was scored once
  (`results/gold.json`): do not change the model, the labels or the settings any more.
- Agreement on the 40 shared rows (first answers): Cohen's kappa 0.370 (95% interval 0.152-0.564) for 3
  classes, 0.415 (0.102-0.670) for supported vs. not. 3 classes are below 0.60, so supported vs. not is
  the main result. All 17 disagreements were settled by discussion.
- Gold set, 99 pairs, macro-F1 for supported vs. not: final model 0.696 (0.566-0.802), TF-IDF 0.585,
  difference 0.112 (-0.022 to 0.234), so the gain is not clear. GPT labels: 0.813 on 96 pairs.
- Gold set, 3 classes: final model 0.473 (0.366-0.573), below lexical similarity (0.490).
- Wrong references labelled unsupported: 61.9% (unrelated paper), 42.5% (same citing paper), against
  21.9% for real ones. The retrained models differ from the saved runs on 4 of 977 predictions.
- SciFact, 339 pairs: final model 0.749 (0.701-0.796), TF-IDF 0.648, NLI without fine-tuning 0.736.
  The model calls 30 of the 71 contradicted claims supported.
- Errors: 53 of 99 gold pairs (3 classes). Rates per group are in `results/errors.json`; gold and
  cross-validation disagree on which groups are harder, so they show no clear pattern.

## Known issues

- Every dataset row has an abstract, so "cannot verify" can only be measured on real lookups.
- Setup from a fresh clone was checked by CI on Linux, not on a second Windows machine.
