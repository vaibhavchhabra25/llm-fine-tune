# Baseline vs. Fine-tuned — Contract Clause Classification (41 classes, n=303 held-out test)

| Metric | Baseline (Groq, llama-3.1-8b-instant, zero-shot) | Fine-tuned (Qwen2.5-7B-Instruct + QLoRA) | Delta |
|---|---|---|---|
| Accuracy | 58.7% | **80.5%** | +21.8 pts |
| Macro-F1 | 37.2% | **64.6%** | +27.4 pts |
| Avg latency/clause | 1.34s | 0.69s | ~2x faster |
| Cost (test run) | $0 (free tier) | $0 (free tier GPU) | — |

## Takeaway

Fine-tuning won decisively on the metric that matters most here: macro-F1 jumped
27 points, meaning the model got much better at the *rare* clause categories, not
just the common ones — exactly the gap zero-shot prompting struggled with (the
baseline's macro-F1 was 21.5 points below its accuracy, the classic symptom of a
model that's good on frequent classes and guessing on rare ones).

It's also ~2x faster per call. In a real deployment, the fine-tuned model would
also avoid sending contract text to a third-party API at all — a meaningful
selling point for legal/procurement use cases.

## Caveats to flag honestly

- n=303 test set (sized to fit Groq's free-tier daily token cap) — solid signal,
  but per-class F1 on the rarest of the 41 categories is noisy at this sample size.
- The baseline model (8B, zero-shot) is not the strongest possible prompted
  baseline — a frontier model (GPT-4/Claude/Gemini) prompted zero-shot would likely
  score higher than 58.7%/37.2%, though probably still below the fine-tuned 80.5%/64.6%
  given how repetitive and narrow this 41-way classification task is.
- Latency comparison isn't apples-to-apples infra (Groq's LPU hardware vs. a
  Kaggle T4) — treat it as directional, not a hard cost/latency claim.
