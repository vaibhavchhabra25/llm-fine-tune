# Contract Clause Classifier — Fine-tuning Writeup

## Summary

We fine-tuned an open 7B model to classify legal contract clauses into 41
categories, end-to-end on free infrastructure (M1 Mac + Kaggle's free GPU +
Groq's free API), and it **beat a prompted baseline by 22 points of accuracy
and 27 points of macro-F1** — with faster inference and zero per-call cost.

| Metric | Prompted baseline | Fine-tuned | Result |
|---|---|---|---|
| Accuracy | 58.7% | **80.5%** | +21.8 pts |
| Macro-F1 | 37.2% | **64.6%** | +27.4 pts |
| Latency/clause | 1.34s | 0.69s | ~2x faster |
| Cost | $0 | $0 | both free-tier |

The macro-F1 gain outpacing the accuracy gain is the headline finding: the
prompted baseline was effectively guessing on rare clause types, and
fine-tuning closed most of that gap specifically — not just nudging overall
accuracy on the easy/common categories.

## The use case

Legal and procurement teams manually review contracts to flag clauses that
matter for negotiation and risk (indemnification caps, termination rights,
non-competes, IP assignment, etc.) — a repetitive, high-volume classification
task across the same ~41 clause types, contract after contract. It's a strong
fit for fine-tuning rather than prompting because:

- **Volume**: the same classification gets done thousands of times, so
  per-call cost and latency compound.
- **Narrow, fixed taxonomy**: 41 categories, not open-ended generation —
  exactly what a small specialized model learns well from a few thousand
  examples.
- **Data sensitivity**: a self-hosted fine-tuned model means contract text
  never has to leave the organization's infrastructure, unlike calling a
  third-party API per clause.

## The data

[CUAD](https://www.atticusprojectai.org/cuad/) (Contract Understanding
Atticus Dataset) — 13,155 real commercial-contract clauses, hand-labeled by
practicing attorneys into 41 categories. We used the pre-cleaned
classification version
([`dvgodoy/CUAD_v1_Contract_Understanding_clause_classification`](https://huggingface.co/datasets/dvgodoy/CUAD_v1_Contract_Understanding_clause_classification))
rather than the original span-extraction format, since our target task is
"given a clause, name its category," not extraction.

Stratified split by label: **11,536 train / 1,316 val / 303 test**. Test size
was deliberately capped at ~300 rows so the baseline could run entirely
within Groq's free-tier daily token cap in one sitting. The test set was
never touched until the final evaluation step.

## How the fine-tuning works

**Base model**: [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct),
loaded as a 4-bit quantized checkpoint
(`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`).

**Method: QLoRA** — instead of updating all 7B parameters (which needs
dozens of GB of VRAM and doesn't fit on a free GPU), we:

1. Load the base model in **4-bit precision** (quantization), shrinking its
   memory footprint roughly 4x with minimal quality loss.
2. Freeze all of the base model's weights.
3. Inject small trainable **LoRA adapter** matrices into the attention and
   MLP projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
   `up_proj`, `down_proj`), rank 16. These adapters are a tiny fraction of
   the base model's parameter count.
4. Train *only* those adapter weights via standard supervised fine-tuning
   (next-token prediction) on `(prompt, completion)` pairs — each prompt is
   the clause + the full list of 41 categories with instructions to name
   one; each completion is the correct label.
5. The result is a small adapter file (a few hundred MB) that, layered on
   top of the frozen base model at inference time, reproduces the
   fine-tuned behavior — without ever needing to store or move the full 7B
   weights.

We used [Unsloth](https://github.com/unslothai/unsloth) to do this, which
patches the underlying training loop to use substantially less memory and
run faster than vanilla `peft`/`transformers` — the reason a 7B QLoRA
fine-tune fits in a free Kaggle T4 GPU at all.

**Training config**: 3 epochs, batch size 8 (x2 gradient accumulation),
learning rate 2e-4, `adamw_8bit` optimizer, fp16 (T4 doesn't support bf16
natively).

## The full pipeline

```
1. prepare_data.py     (local)         CUAD clause-classification dataset
   ──────────────────                  → stratified train/val/test split
                                        → formatted as instruction prompts
                                        → pushed to a private HF Hub dataset repo

2. run_baseline.py     (local)         Pull test split from HF Hub
   ──────────────────                  → prompt Groq's llama-3.1-8b-instant,
                                          same instruction as fine-tuning
                                        → accuracy / macro-F1 / latency / cost
                                        → this is the baseline to beat

3. train_qlora.py      (Kaggle GPU)    Pull train/val splits from HF Hub
   ──────────────────                  → QLoRA fine-tune Qwen2.5-7B-Instruct
                                          via Unsloth
                                        → push LoRA adapter to HF Hub

4. eval_finetuned.py   (Kaggle GPU)    Load adapter from HF Hub
   ──────────────────                  → run over the SAME held-out test split
                                        → accuracy / macro-F1 / latency / cost

5. comparison.md       (local)         Baseline vs. fine-tuned, side by side
   ──────────────────

6. serve_demo.py       (Kaggle GPU)    Load adapter, serve a /classify FastAPI
   ──────────────────                  endpoint, expose it via a Cloudflare
                                        quick tunnel for the session

7. classify_clause.py  (local)         Call the live tunnel URL with a clause,
   ──────────────────                  print back the predicted category
```

The local machine (M1 Mac, 8GB RAM, ~3GB free disk) never installs
`torch`/`transformers` or downloads model weights — every GPU-heavy step
runs on Kaggle's free T4 GPU, with Hugging Face Hub as the handoff point for
data and the adapter between local and cloud steps.

## Resources used (all free)

| Resource | Purpose | Cost |
|---|---|---|
| Hugging Face Hub | dataset repo + LoRA adapter storage | $0 (public/private repos free) |
| Kaggle (T4 x2 GPU) | QLoRA training + fine-tuned model eval | $0 (free GPU quota) |
| Groq API | prompted baseline (llama-3.1-8b-instant) | $0 (free tier) |
| Local M1 Mac | scripting, data formatting, orchestration | $0 |

## Caveats

- Baseline used a small 8B model under Groq's free tier, not a frontier model
  — the win is "fine-tuning beats this prompted baseline," not yet "beats
  GPT-4/Claude prompted." See [results/comparison.md](results/comparison.md)
  for the full caveat list.
- n=303 test set is solid for the headline numbers but noisy for the rarest
  of the 41 individual categories.
- 7 of the 41 categories still score 0% F1 after fine-tuning — they have real
  but thin training data (24-103 examples vs. a 187 median) and are likely
  confused with more frequent sibling categories. Full breakdown in
  [results/error_analysis.md](results/error_analysis.md).

## Achievements

- Took an "interesting but not commonly fine-tuned" business workflow
  (contract clause classification) from no dataset to a working,
  benchmarked fine-tuned model.
- Built a fully reproducible pipeline across three separate free-tier
  platforms (local, Kaggle, Groq) stitched together via Hugging Face Hub,
  without ever needing a paid GPU or paid API.
- Demonstrated a clear, honestly-caveated win for fine-tuning over prompting
  on this task: **+21.8pts accuracy, +27.4pts macro-F1, ~2x lower latency,
  $0 marginal cost** — with the macro-F1 gain specifically showing
  fine-tuning fixed the baseline's weak spot on rare clause types rather
  than just improving the easy cases.
- Found that fine-tuning also fixed a failure mode the headline metrics don't
  capture: the zero-shot baseline sometimes broke the output format entirely
  (hallucinated invalid category names, or refused to answer at all). The
  fine-tuned model never did this across the full test set.
- Shipped a working (session-lived) deployment demo — a real callable API
  serving the fine-tuned model, not just an offline eval script.

## Next steps / TODO

- [ ] **Retrain with oversampled rare categories**: 7 categories still score
      0% F1 (see [results/error_analysis.md](results/error_analysis.md)).
      They have real but thin training data — duplicate/upweight their
      examples in the train split (not val/test) in `prepare_data.py`,
      re-push to HF Hub, and re-run `train_qlora.py` + `eval_finetuned.py`
      to see if it closes the gap without regressing the categories that
      already do well.
- [ ] Stronger baseline: re-run the same 303-row test set against a genuine
      frontier model (free options: Anthropic Console's one-time $5 trial
      credit, or Google Gemini's free tier) for a tighter "beats prompting"
      claim than the current 8B Groq baseline.
- [ ] Risk-tier business layer: map clause types to a risk severity tier —
      the layer that would make this useful for an actual legal/procurement
      workflow rather than just a classifier benchmark.
