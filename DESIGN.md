# Design

## Requirements

Input: English plain text with `[n]` citations, plus its numbered bibliography.

Output for each citation:

1. **Existence**: found / fields mismatched (and which ones) / not found, or lookup failed /
   unreadable when we could not check.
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
| `src/citecheck/references.py` | Finds `[n]` citations and splits bibliography entries into fields |
| `src/citecheck/lookup.py` | Searches OpenAlex and caches its answers in `data/cache/` |
| `src/citecheck/matching.py` | Compares an entry with the search results and gives the verdict |
| `scripts/check_references.py` | Shows Stage 1 on a small sample |
| `src/citecheck/inject.py` | Writes a reference as a bibliography entry, and makes wrong versions of it |
| `scripts/evaluate_stage1.py` | Chooses the title threshold, then scores Stage 1 once on the other half |
| `scripts/select_gold.py`, `scripts/eda.py` | Write `data/splits/gold.json` and `results/eda.json` |
| `src/citecheck/clean.py` | Cleans a citing sentence: characters, citation markers, broken words |
| `src/citecheck/baselines.py` | The three baselines, and TF-IDF with a linear classifier |
| `src/citecheck/model.py` | The fine-tuned model, and `check_support`, the function from the contract |
| `src/citecheck/evaluate.py` | Scores and confidence intervals of Stage 2 |
| `src/citecheck/labelling.py` | Labelling sheets, locked answers, agreement and final gold labels |
| `scripts/make_folds.py`, `scripts/baselines.py`, `scripts/finetune.py` | Folds, baseline scores, fine-tuned scores and ablations |
| `scripts/train_final.py` | Trains the final model, saved in `models/final/` (not in git) |
| `scripts/make_labelling_sheets.py`, `scripts/agreement.py`, `scripts/freeze_gold.py` | Gold labelling, from the sheets to the final labels |
| `scripts/score_gold.py`, `scripts/error_analysis.py` | Gold-set scores and error rates |
| `scripts/wrong_reference.py`, `scripts/scifact.py` | The wrong-reference test and the SciFact test |
| `src/citecheck/pipeline.py` | Joins the stages: one row per citation, with the notes for the reader |
| `scripts/demo.py` | The Gradio page, on this computer only |

Flow:

```
text + bibliography
   -> Stage 1: parse entries -> look up title -> compare title, authors, year
        -> verdict + mismatched fields + abstract (or none)
   -> Stage 2: (sentence, abstract) -> label + evidence sentence
        no abstract -> "cannot verify", Stage 2 is not called
   -> one result per citation
```

**Contract between the stages.** Stage 1 returns a verdict, the mismatched fields,
`abstract: str | None` and a reason when it could not check. Stage 2 is a function that takes
`(sentence: str, abstract: str)` and returns a label and an evidence sentence. Agree with the other
member before changing this.

| Verdict | Meaning | Abstract |
|---|---|---|
| found | Title, authors and year all agree | The paper's, or `None` if OpenAlex has none |
| mismatched | The paper was identified, but at least one field differs | Same |
| not found | Both searches gave a valid answer, and neither contains the paper | `None` |
| lookup failed | No usable answer: no connection, daily limit reached, broken or incomplete answer | `None` |
| unreadable | The entry is missing from the bibliography, or its title, authors or year cannot be read | `None` |

The last two say nothing about whether the paper exists.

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
| Lookup service: OpenAlex | In a small test on 30 cited papers it had the most abstracts, which Stage 2 needs. Its data is free to reuse (CC0), and only the title is sent |
| "Not found" needs two valid answers: a title search, then a general search | The title search needs every word, so it misses a paper when one title word is wrong or stored differently. Calling a real paper "not found" is our worst mistake |
| The general search joins the title words with OR | OpenAlex needs every word by default, so one wrong word hid the paper in both searches: 53 of 65 altered titles were "not found". With OR, the papers sharing the most words come first. Chosen on the tuning half, before any search on the report half |
| The year must be equal, without tolerance | Allowing one year of difference would hide real one-year errors |
| An entry is "mismatched" if the title is equal, or if it is similar (at least 0.70, chosen on the tuning half) and the first author is the same | One changed word can reverse a title and still look 98% similar, so "nearly equal" is never "found" |
| Stage 1 is evaluated on 130 references, one per citing paper: 65 to tune, 65 to report | Free searches are limited, and one per citing paper keeps the halves independent. At most 865 searches: 342 for the first tuning and a small test of OR, 133 to tune again with OR, and at most 390 for the report half |
| The OpenAlex key is in `.openalex_key`, ignored by git, and sent in a header | It can never reach the cache, an error message or `results/` |
| No Stage 1 scores are written if a lookup failed; unreadable entries stay in every total | A bad connection must not change the scores, and hiding unreadable entries would improve them |
| Failed lookups are not cached | The next run asks again |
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
- Build: 130 real references with injected errors (year, authors, altered title, invented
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
