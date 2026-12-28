# Gold labelling rules

Question for every row: **does the abstract support what the sentence says about the cited paper?**

## Before you start

- Work alone. Do not discuss rows, or look at the other member's sheet, until both have finished the
  40 shared rows.
- Never look up a row in the dataset file: it contains the GPT labels.
- Do not ask an AI tool for a label. The gold set measures human judgement.
- Do not change these rules alone. If one is unclear, write it in the comment column and go on.

## What to read

1. Read the sentence. Find the part that the cited paper is used for.
2. Read the title and abstract, then choose a label.

Use **only the title and abstract**. Do not open the paper and do not use what you know about the
topic: our tool sees the same text. Common scientific knowledge is allowed only to understand words
(for example, that "myocardial infarction" is a heart attack).

- The sentence cites several papers: judge only the part that this title is about. If you cannot tell
  the parts apart, judge the whole sentence.
- The sentence also describes the authors' own work: ignore that part.
- Ignore broken characters, citation numbers and small language errors.

## Labels

| Label | Choose it when |
|---|---|
| `SUPPORTED` | The abstract states the whole point, or it follows directly. Different words are fine. |
| `PARTIALLY_SUPPORTED` | The abstract states a real part of the point, but another part is missing, weaker or different. |
| `UNSUPPORTED` | The main point is missing from the abstract, or the abstract contradicts it. |
| `CANNOT_JUDGE` | The sentence or abstract is unreadable or makes no claim. Use it rarely and say why in a comment. |

`CANNOT_JUDGE` rows are left out of the scores, and we report how many there were.

Ask in this order:

1. Can I say what the sentence claims? No: `CANNOT_JUDGE`.
2. Does the abstract state the main point, or a real part of it? No: `UNSUPPORTED`.
3. Is anything important missing, weaker or different? Yes: `PARTIALLY_SUPPORTED`. No: `SUPPORTED`.

## Difficult cases

| Case | Label |
|---|---|
| Same topic, but the claim itself is not in the abstract | `UNSUPPORTED` |
| The finding is there, but the number in the sentence is not | `PARTIALLY_SUPPORTED` |
| The finding is there, but with a different number | `PARTIALLY_SUPPORTED` |
| The opposite finding | `UNSUPPORTED` |
| "X causes Y", but the abstract only says X is linked to Y | `PARTIALLY_SUPPORTED` |
| "In humans", but the abstract only studied mice | `PARTIALLY_SUPPORTED` |
| The sentence only uses or names a method, tool or dataset, and the abstract presents it | `SUPPORTED` |
| The claim is probably true or in the full paper, but not in the abstract | `UNSUPPORTED` |
| You hesitate between two labels | Take the less supported one and write a comment |

## Invented examples

Abstract: *"We followed 500 adults for two years. Those who slept under six hours had more colds than
those who slept longer."*

| Sentence | Label | Why |
|---|---|---|
| Short sleep is associated with more frequent colds [4]. | `SUPPORTED` | Same finding |
| Short sleep doubles the number of colds [4]. | `PARTIALLY_SUPPORTED` | "Doubles" is not stated |
| Short sleep raises the risk of colds and of diabetes [4]. | `PARTIALLY_SUPPORTED` | Diabetes is missing |
| Short sleep weakens memory [4]. | `UNSUPPORTED` | Same topic, claim absent |
| Sleep length has no effect on colds [4]. | `UNSUPPORTED` | Contradicted |

## Steps

1. Create your sheet, on the `stage2` branch and with the dataset in `data/raw/`:
   `uv run python scripts/make_labelling_sheets.py salah` (or `abderrahmen`).
2. Label the rows with part `shared` (the first 40). Save the file in `data/labels/`.
3. Stop until both have finished. We compute the agreement (Cohen's kappa) on these first answers, so
   do not change them afterwards.
4. Discuss the disagreements and clarify the rules if needed.
5. Label your 30 rows with part `own`.

The sheets contain dataset text, so they stay out of git. Only row ids and labels are committed.
