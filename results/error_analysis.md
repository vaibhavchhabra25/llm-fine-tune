# Error Analysis — Where the Fine-tuned Model Still Struggles

## 1. Format compliance: fine-tuning fixed a failure mode the baseline didn't even know it had

The baseline's (`llama-3.1-8b-instant`, zero-shot) per-class report contains
several "categories" that aren't part of CUAD's real 41-label taxonomy at
all — they're literally malformed model outputs that `classification_report`
picked up because they appeared in the prediction list:

- `"Please provide the clause to classify. I'll respond with the category name."` —
  the model refused to answer and asked for the clause again instead.
- `"License Grant."` — near-miss of the real category `License Grant`, just
  with a trailing period.
- `"Agreement Date/Effective Date"`, `"Non-Assignment/Non-Contest"` — merged
  two valid category names into one invented label.
- `"Competitive Restriction"`, `"Limitations"`, `"Service Level Requirements"`,
  `"Warranty"`, `"Indemnification"` — plausible-sounding but not actual CUAD
  categories (or not present in this particular test sample).

**None of these appear anywhere in the fine-tuned model's report.** Every
single prediction from the fine-tuned model was a valid category name. This
is a separate win from the accuracy/F1 numbers: fine-tuning didn't just
improve correctness, it eliminated the baseline's tendency to occasionally
break the output contract entirely — which matters a lot if this were wired
into an automated pipeline rather than read by a human.

## 2. Categories still stuck at 0% F1 after fine-tuning

Seven categories scored 0 precision/recall/F1 in **both** the baseline and
the fine-tuned model:

| Category | Test support | Train examples available |
|---|---|---|
| Affiliate License-Licensee | 2 | 91 |
| Affiliate License-Licensor | 1 | 41 |
| Competitive Restriction Exception | 3 | 99 |
| No-Solicit Of Customers | 1 | 40 |
| Notice Period To Terminate Renewal | 3 | 103 |
| Third Party Beneficiary | 1 | 36 |
| Unlimited/All-You-Can-Eat-License | 1 | 24 |

For comparison, the median category has **187** training examples, and the
best-performing categories (Parties, Governing Law, Audit Rights, Insurance)
have 400–2,245.

**This rules out "the model never saw this category"** — each had dozens of
real training examples. What's more likely going on:

- **Long-tail imbalance**: 24–103 examples is enough to exist in training,
  but not enough to compete against far more frequent categories during
  loss minimization across 41 classes.
- **Conceptual confusability with sibling categories** — several of these
  have a near-twin in the taxonomy that's much more frequent and likely
  absorbs the model's predictions:
  - `Affiliate License-Licensee` / `-Licensor` — two sides of the same
    clause type, easily confused with each other and with the generic
    `License Grant`.
  - `No-Solicit Of Customers` vs. the much more common `No-Solicit Of
    Employees`.
  - `Notice Period To Terminate Renewal` vs. `Renewal Term` / `Expiration
    Date` / `Termination For Convenience`.
  - `Third Party Beneficiary` is semantically narrow and may get absorbed
    into `Parties`, by far the most frequent category (2,245 train examples).
  - `Unlimited/All-You-Can-Eat-License` vs. `License Grant` / `Irrevocable
    Or Perpetual License`.

This is a hypothesis based on test-set support counts and category
semantics, not a confirmed confusion matrix — `eval_finetuned.py` doesn't
currently save raw per-row predictions, only the aggregate report. Confirming
exactly what these get misclassified *as* would need a small change to save
predictions alongside labels.

## 3. What moved the most (fine-tuning's clearest wins)

| Category | Baseline F1 | Fine-tuned F1 |
|---|---|---|
| Covenant Not To Sue | 0.00 | 0.73 |
| Source Code Escrow | 0.00 | 1.00 |
| Document Name | 0.31 | 0.92 |
| Effective Date | 0.00 | 0.67 |
| Termination For Convenience | 0.67 | 1.00 |
| Parties | 0.67 | 1.00 |
| Minimum Commitment | 0.57 | 0.95 |

These are exactly the kind of gains the project's headline macro-F1 jump
(+27.4 pts) is made of — categories the baseline was guessing on that
fine-tuning learned cleanly.

## Recommended next step

To act on the 7 stuck-at-zero categories, the highest-leverage next move is
oversampling them in training (duplicate or up-weight their examples so
they're not drowned out by `Parties` and other high-frequency categories) —
cheap to try since the data already exists, just underrepresented in the
loss. Confirming the actual confusion pairs first (via a saved confusion
matrix) would make that targeted rather than a guess.
