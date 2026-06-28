"""
Run in a Kaggle (or Colab) GPU notebook — NOT locally.

Loads the fine-tuned LoRA adapter, wraps it in a tiny FastAPI server with a
single /classify endpoint, and exposes it publicly for the duration of the
notebook session via a Cloudflare quick tunnel (no signup needed, unlike
ngrok). This is a session-lived demo, not a production deployment — the
public URL dies the moment the Kaggle session ends or is closed.

Once the tunnel URL is printed, call it from your local machine with
scripts/classify_clause.py.
"""

# %%
# !pip install -q unsloth fastapi uvicorn pyngrok nest_asyncio
# !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
# !chmod +x cloudflared

# %%
import os

HF_REPO_DATA = "vaibhavchhabra/cuad-clause-clf"
HF_REPO_ADAPTER = "vaibhavchhabra/qwen2.5-7b-cuad-lora"
MAX_SEQ_LEN = 1024

from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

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

# Must match prepare_data.py's INSTRUCTION_TEMPLATE exactly — the model was
# trained on this exact prompt shape, a different template will hurt accuracy.
INSTRUCTION_TEMPLATE = (
    "Classify the following contract clause into exactly one of these "
    "categories:\n{labels}\n\nRespond with only the category name, nothing else.\n\n"
    "Clause:\n{clause}"
)
train_ds = load_dataset(HF_REPO_DATA, split="train", token=os.environ["HF_TOKEN"])
LABELS = sorted(set(train_ds["label"]))
print(f"Loaded {len(LABELS)} categories")


def classify(clause: str) -> str:
    prompt = INSTRUCTION_TEMPLATE.format(labels="\n".join(f"- {l}" for l in LABELS), clause=clause)
    chat = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=inputs, max_new_tokens=30, use_cache=True)
    return tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True).strip()


print(classify("Either party may terminate this Agreement upon 30 days written notice."))

# %%
import time
import nest_asyncio
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import threading

nest_asyncio.apply()
app = FastAPI()


class ClauseRequest(BaseModel):
    clause: str


@app.post("/classify")
def classify_endpoint(req: ClauseRequest):
    start = time.time()
    label = classify(req.clause)
    return {"label": label, "latency_sec": time.time() - start}


@app.get("/health")
def health():
    return {"status": "ok", "model": HF_REPO_ADAPTER, "n_categories": len(LABELS)}


def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")


threading.Thread(target=run_server, daemon=True).start()
time.sleep(3)
print("Local server up on port 8000")

# %%
# Cloudflare quick tunnel — prints a https://<random>.trycloudflare.com URL.
# That's the URL to pass to scripts/classify_clause.py --url.
import subprocess

tunnel = subprocess.Popen(
    ["./cloudflared", "tunnel", "--url", "http://localhost:8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
for _ in range(40):
    line = tunnel.stdout.readline()
    print(line, end="")
    # "Requesting new quick Tunnel on trycloudflare.com..." also contains the
    # substring "trycloudflare.com" — require "https://" too so we don't stop
    # before the actual assigned URL line comes through.
    if "https://" in line and "trycloudflare.com" in line:
        break

# Keep this cell running (don't interrupt the kernel) for as long as you want
# the demo reachable. Closing the notebook or stopping this cell kills the tunnel.
