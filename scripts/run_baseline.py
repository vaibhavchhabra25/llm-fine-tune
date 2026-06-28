"""
Run locally (light deps — openai, datasets, pandas).

Prompts Groq (console.groq.com — fast LPU inference of open-source models,
NOT xAI's Grok) with the exact same instruction used for fine-tuning, over
the held-out test split. This is the number the fine-tuned model has to beat
— on accuracy, cost, and latency.

Groq's free tier (default org tier) is capped at roughly 30 requests/min,
6,000 tokens/min, and 1,000 requests/day for most models — see
https://console.groq.com/docs/rate-limits. prepare_data.py's default
--test-size (0.023, ~300 rows) is sized to fit comfortably inside that daily
cap. This script still paces requests and retries on 429s; use --limit for
a cheap dry run first.

Usage:
    export GROQ_API_KEY=...
    export HF_TOKEN=...
    python scripts/run_baseline.py --hf-repo <your-username>/cuad-clause-clf --limit 50
"""
import argparse
import json
import os
import time
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI, RateLimitError
from sklearn.metrics import classification_report

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# llama-3.3-70b-versatile is stronger but capped at 100K tokens/day on the free
# tier — our prompt repeats the full 41-category list on every call, which blew
# through that cap at ~200/303 rows. llama-3.1-8b-instant gets 500K TPD / 14,400
# RPD, comfortable headroom for the full test set in one run.
MODEL = "llama-3.1-8b-instant"
REQUEST_DELAY_SEC = 2.1  # the previous run's RPM pacing worked fine, only TPD was the problem
MAX_RETRIES = 5


def classify(client: OpenAI, prompt: str) -> tuple[str, int, int, float]:
    start = time.time()
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                max_tokens=30,
                messages=[{"role": "user", "content": prompt}],
            )
            break
        except RateLimitError:
            wait = 2 ** attempt * 5
            print(f"rate limited, backing off {wait}s ...")
            time.sleep(wait)
    else:
        raise RuntimeError("exceeded retries against xAI rate limits")
    latency = time.time() - start
    text = resp.choices[0].message.content.strip()
    return text, resp.usage.prompt_tokens, resp.usage.completion_tokens, latency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", required=True)
    parser.add_argument("--out", default="results/baseline_report.json")
    parser.add_argument("--limit", type=int, default=None, help="cap test rows for a cheap dry run")
    args = parser.parse_args()

    ds = load_dataset(args.hf_repo, split="test", token=os.environ.get("HF_TOKEN"))
    df = ds.to_pandas()
    if args.limit:
        df = df.sample(n=args.limit, random_state=42)

    client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=GROQ_BASE_URL)
    preds, total_in, total_out, total_latency = [], 0, 0, 0.0

    for i, row in df.iterrows():
        pred, in_tok, out_tok, latency = classify(client, row["prompt"])
        preds.append(pred)
        total_in += in_tok
        total_out += out_tok
        total_latency += latency
        if len(preds) % 10 == 0:
            print(f"{len(preds)}/{len(df)}")
        time.sleep(REQUEST_DELAY_SEC)

    df["prediction"] = preds
    report = classification_report(df["label"], df["prediction"], output_dict=True, zero_division=0)

    summary = {
        "model": MODEL,
        "n_test": len(df),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "avg_latency_sec": total_latency / len(df),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": 0.0,  # free tier — track tokens above to watch your daily cap instead
        "classification_report": report,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "classification_report"}, indent=2))
    print(f"Full report written to {out_path}")


if __name__ == "__main__":
    main()
