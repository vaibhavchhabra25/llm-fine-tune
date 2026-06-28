# model-fine-tuner — Contract Clause Risk Classifier

Fine-tune a small open model to classify legal contract clauses into 41 categories
(CUAD taxonomy), and prove it beats prompting a frontier model on this narrow task —
on accuracy-per-dollar and latency, with the option to run fully on-prem (a real
selling point for legal/procurement teams who can't send contracts to a third-party API).

## Why this beats prompting

- High volume, narrow, repetitive: every contract review needs the same 41-way
  classification done dozens of times per document.
- A fine-tuned 7B model can match a frontier model's accuracy on this *specific*
  distribution after seeing a few hundred real examples, at a fraction of the
  cost/latency, and without sending contract text to an external API.

## Constraints driving the setup

- Local machine: M1 Mac, 8GB RAM, ~2.9GB free disk. **No `torch`/`transformers`/model
  weights ever get installed or downloaded locally.** Local is for code, light data
  wrangling, and API calls only.
- All GPU work (fine-tuning, fine-tuned-model inference) runs on Kaggle (preferred —
  30 free GPU-hrs/week, T4x2) or Colab free tier (single T4, less reliable quota).

## Workflow

1. **`scripts/prepare_data.py`** (run locally — light: `datasets`, `pandas`)
   Downloads the CUAD clause-classification dataset, does a stratified
   train/val/test split, reformats into instruction-tuning JSONL, pushes the
   three splits to a private Hugging Face Hub dataset repo. Nothing large is kept
   on local disk.

2. **`scripts/run_baseline.py`** (run locally — light: `anthropic` SDK)
   Pulls the test split from HF Hub, prompts Claude with the same instruction
   used for fine-tuning (zero/few-shot), records predictions, accuracy, per-class
   F1, $ cost, and latency. This is the number we have to beat.

3. **`notebooks/train_qlora.py`** (run in Kaggle or Colab — GPU, heavy deps)
   Loads train/val splits from HF Hub, QLoRA fine-tunes Qwen2.5-7B-Instruct (or
   Llama-3.1-8B-Instruct) via Unsloth, evaluates on val during training, pushes
   the resulting LoRA adapter to HF Hub when done. Cell-marked (`# %%`) so it
   pastes cleanly into Colab/Kaggle notebook cells.

4. **`notebooks/eval_finetuned.py`** (run in Kaggle or Colab — GPU)
   Loads the fine-tuned adapter from HF Hub, runs it over the *same* held-out
   test split, computes the same metrics as the baseline, and writes a
   side-by-side comparison report.

5. **Compare.** accuracy/F1 (fine-tuned vs. baseline), cost per 1k clauses,
   latency per clause. Held-out test set is never touched until this step.
   See [results/comparison.md](results/comparison.md) and [WRITEUP.md](WRITEUP.md).

6. **`notebooks/serve_demo.py`** (run in Kaggle or Colab — GPU)
   Loads the fine-tuned adapter, wraps it in a tiny FastAPI `/classify`
   endpoint, and exposes it via a Cloudflare quick tunnel for the life of
   the notebook session. Prints a public `https://*.trycloudflare.com` URL.

7. **`scripts/classify_clause.py`** (run locally — light: `requests`)
   `python scripts/classify_clause.py --url <tunnel URL> --clause "..."` —
   calls the live demo and prints the predicted category. Only works while
   the Kaggle session from step 6 is still running; this is a session-lived
   demo, not a persistent deployment.

## Setup

Local (`pip install -r requirements-local.txt`):
- `datasets`, `pandas`, `scikit-learn`, `huggingface_hub`, `openai`, `python-dotenv`, `requests`

Kaggle/Colab (`pip install -r requirements-colab.txt`, run inside the notebook):
- `unsloth`, `torch`, `transformers`, `trl`, `peft`, `bitsandbytes`, `accelerate`, `datasets`

Env vars (`.env` locally, Colab/Kaggle secrets in the cloud — never commit):
- `GROQ_API_KEY` — for the baseline (console.groq.com, not xAI's Grok)
- `HF_TOKEN` — for pushing/pulling dataset splits and the LoRA adapter

## Directory layout

```
model-fine-tuner/
  scripts/
    prepare_data.py        # local
    run_baseline.py        # local
    classify_clause.py     # local — calls the live demo
  notebooks/
    train_qlora.py         # paste into Kaggle/Colab
    eval_finetuned.py      # paste into Kaggle/Colab
    serve_demo.py           # paste into Kaggle/Colab
  data/                   # gitignored — tiny JSONL only ever lives here transiently
  results/                # baseline_report.json, finetuned_report.json, comparison.md
```
