# Design

## Requirements

Input: English plain text with `[n]` citations, plus its numbered bibliography.

Output for each citation:

1. **Existence**: found / fields mismatched (and which ones) / not found.
2. **Support**: supported / partially supported / unsupported, with the evidence passage, or
   "cannot verify" when no abstract is available.

The tool flags citations for human review. It never accuses anyone.

Promised in the approved proposal:

- Stage 1: precision, recall and F1 per error type, and the false-alarm rate on real references.
- Stage 2: a fine-tuned model against three baselines (majority, lexical similarity, pretrained
  without fine-tuning), with grouped 5-fold cross-validation, several seeds and macro-F1.
- Ablations: abstract vs. retrieved snippets, and with vs. without cleaning.
- 100 human-labelled pairs with inter-annotator agreement.
- The rate of "cannot verify", an error analysis, and a small web demo.

The course also requires a report (8-15 pages), slides, a live demo, a contribution statement and an
AI-use disclosure (Claude Code is used). Each member must be able to explain all the code.

Grading: implementation 25, experiments 20, defence 15 (individual), and 10 each for problem, data,
error analysis and report. Rigour counts more than complexity.

**Out of scope:** PDF input, other citation styles, non-English text, full text of papers, judging
whether a published paper is trustworthy.

## Architecture

Exists today:

| File | Role |
|---|---|
| `src/citecheck/data.py` | Loads the dataset JSON into validated `Example` records |
| `src/citecheck/splits.py` | Selects the gold set by whole citing paper |
| `scripts/select_gold.py`, `scripts/eda.py` | Write `data/splits/gold.json` and `results/eda.json` |

Planned flow:

```
text + bibliography
   -> Stage 1: parse entries -> look up title -> compare title, authors, year
        -> verdict + mismatched fields + abstract (or none)
   -> Stage 2: (sentence, abstract) -> label + evidence sentence
        no abstract -> "cannot verify", Stage 2 is not called
   -> one result per citation
```

**Contract between the stages.** Stage 1 returns a verdict, the mismatched fields and
`abstract: str | None`. Stage 2 is a function that takes `(sentence: str, abstract: str)` and returns
a label and an evidence sentence. Agree with the other member before changing this.

## Decisions

| Decision | Why |
|---|---|
| Keep SemanticCite as the main dataset | Real citing sentences and a "partially" class, as approved |
| Human gold set of 100 pairs from 27 papers | Silver labels alone only show that we imitate GPT-4.1 |
| Gold set chosen first, by whole paper, matching the label mix | No leakage, and fair coverage |
| Split by citing paper | Sentences from one paper are alike and would leak |
| Drop UNCERTAIN rows for training (980 rows remain outside the gold set) | Not a real class |
| Remove only claim + reference duplicates (3 rows) | Other repeats cite different papers |
| Train on `citation_text` without its markers | It is what users will paste |
| Abstract is the main evidence | The demo only gets abstracts, never full text |
| Stage 1 is rule-based | Field comparison needs no training and is easy to explain |
| Stage 1 truth comes from the errors we inject | Lookup services do not share the dataset's IDs |
| Lookups are cached on disk | Evaluation runs offline and is repeatable |
| `results/` is committed, numbers only | Every reported number can be traced |
| One branch per stage, merged by pull request | Parallel work, and visible contributions |
| Stage owners swapped from the proposal: Abderrahmen on Stage 1, Salah on Stage 2 | Salah has the GPU and more time for training |
| SciFact as an extra test set, never for training | Checks the model on expert labels from another source |
| Each member labels all 70 rows before any discussion; first answers are locked | Agreement is measured on independent answers, and later changes can be counted |
| Shared rows we disagree on are discussed; if that fails, the less supported label wins | Same rule as for one hesitating member |
| Errors are grouped by citation type, numbers and abstract length, not by a hand-labelled cause | No time to label 53 causes; the groups come from a script, and the report adds a few examples |
| "Supported vs. not": partially supported counts as not | The tool flags everything that is not fully supported |
| MIT licence for the code | Lets others reuse it; does not cover the dataset |

Still open:

- **Lookup service**: OpenAlex, Crossref or Semantic Scholar. Decided in step 1 from a small test of
  title matches, abstract coverage, rate limits and terms of use.
- **Training hardware**: RTX 3050 (4 GB) first, Colab as the backup.

## Plan

Steps 1-3 and 4-5 run in parallel. Submission and defence are both on 2027-01-04.

| Target | Work |
|---|---|
| 30 Dec | Steps 1-2 and 4 |
| 31 Dec | Step 3, and all gold labels finished |
| 1 Jan | Step 5 |
| 2 Jan | Step 6, pipeline and demo |
| 3 Jan | Report, slides, rehearsal; no new code |

If time runs out, drop SciFact first, then use fewer seeds. Never drop the baselines, the gold set
or the error analysis.

### 1. Parsing and lookup (Stage 1, Abderrahmen)
- Goal: turn a pasted text and bibliography into looked-up references.
- Build: `[n]` marker and entry parser; lookup client with a disk cache that
  records the date; choice of service.
- Done when: a sample text gives title, authors and year for each entry, a second run makes no
  network calls, an unreadable entry or a failed lookup is reported instead of crashing or being called
  "not found", and the tests pass offline.

### 2. Matching (Stage 1, Abderrahmen)
- Goal: decide found / mismatched / not found.
- Build: comparison of title, authors and year, following the contract above.
- Done when: tests cover a correct reference, each error type and an invented paper.

### 3. Stage 1 evaluation (Abderrahmen)
- Goal: measure how well Stage 1 works.
- Build: about 200 real references with injected errors (year, authors, altered title, invented
  title). Choose thresholds on one half and report on the other, keeping all
  versions of a reference in the same half. Review the failures by hand.
- Done when: one script writes the per-error metrics, false-alarm rate and abstract coverage to
  `results/`.

### 4. Cleaning, folds and baselines (Stage 2, Salah)
- Goal: get the scores that the main model has to beat.
- Build: cleaning; grouped 5-fold splits without the gold set; the three baselines, plus TF-IDF with
  a linear classifier as the fallback model.
- Done when: a test proves that no paper is in two folds, and all scores are in `results/`.

### 5. Fine-tuned classifier (Stage 2, Salah)
- Goal: train the main model and compare it fairly.
- Build: fine-tuning of a small pretrained model over several seeds, the ablations, and the function
  from the contract.
- Done when: macro-F1 with confidence intervals is in `results/` beside the baselines.

### 6. Gold set and joint evaluation (both)
- Goal: check the dataset's labels and our model against human judgement.
- Build: written rules; a labelling sheet that hides the GPT labels; 40 pairs labelled by both, then
  30 more each; agreement (Cohen's kappa); the wrong-reference test; the SciFact test
  (supported vs. not); the error analysis.
- The final model is scored on the gold set once, after all choices are made.
- Rule fixed in advance: if Cohen's kappa for 3 classes is below 0.60, the main result is supported
  vs. not. The 3-class scores are still reported.
- Error analysis: error rates by citation type, by whether numbers are involved, and by whether the
  abstract is too long for the model (cut at 512 tokens), with a few paraphrased examples in the report.
- Done when: agreement, gold-set scores and error rates per group are in `results/`.
- Labelling does not depend on steps 1-5, so it should start early.

### 7. Pipeline, demo and report (both; demo by Abderrahmen)
- Goal: deliver the project.
- Build: `pipeline.py` joining the stages, a small Gradio page, the report and the slides. Prepare a
  cached example so the live demo survives a bad connection.
- Done when: pasting a text gives one result per citation, the README works on a fresh clone, and
  both members have rehearsed explaining all the code.
