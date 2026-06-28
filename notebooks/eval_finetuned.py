"""
Run in a Kaggle or Colab GPU notebook — NOT locally.

Loads the LoRA adapter pushed by train_qlora.py, runs it over the same
held-out test split used by scripts/run_baseline.py, and computes the same
metrics so the two reports are directly comparable.
"""

# %%
# !pip install -q unsloth datasets scikit-learn

# %%
import json
import os
import time

HF_REPO_DATA = "vaibhavchhabra/cuad-clause-clf"
HF_REPO_ADAPTER = "vaibhavchhabra/qwen2.5-7b-cuad-lora"
MAX_SEQ_LEN = 1024

assert os.environ.get("HF_TOKEN"), "Set HF_TOKEN before running"

# %%
from unsloth import FastLanguageModel
from datasets import load_dataset

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=HF_REPO_ADAPTER,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=True,
    token=os.environ["HF_TOKEN"],
)
FastLanguageModel.for_inference(model)

# %%
test_ds = load_dataset(HF_REPO_DATA, split="test", token=os.environ["HF_TOKEN"])

preds, latencies = [], []
for i, example in enumerate(test_ds):
    chat = [{"role": "user", "content": example["prompt"]}]
    inputs = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")

    start = time.time()
    out = model.generate(input_ids=inputs, max_new_tokens=30, use_cache=True)
    latencies.append(time.time() - start)

    text = tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True).strip()
    preds.append(text)
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{len(test_ds)}")

# %%
from sklearn.metrics import classification_report

labels = test_ds["label"]
report = classification_report(labels, preds, output_dict=True, zero_division=0)

summary = {
    "model": HF_REPO_ADAPTER,
    "n_test": len(test_ds),
    "accuracy": report["accuracy"],
    "macro_f1": report["macro avg"]["f1-score"],
    "avg_latency_sec": sum(latencies) / len(latencies),
    "total_cost_usd": 0.0,  # self-hosted on rented/free GPU time, not per-call billed
    "classification_report": report,
}

print(json.dumps({k: v for k, v in summary.items() if k != "classification_report"}, indent=2))

with open("finetuned_report.json", "w") as f:
    json.dump(summary, f, indent=2)
print("Download finetuned_report.json from the notebook's file browser and drop it into results/ locally.")
