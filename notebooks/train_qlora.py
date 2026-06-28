"""
Run in a Kaggle or Colab GPU notebook — NOT locally.

Cell-marked with `# %%` so it pastes cleanly into notebook cells. Loads the
train/val splits pushed by scripts/prepare_data.py, QLoRA fine-tunes
Qwen2.5-7B-Instruct via Unsloth, and pushes the resulting LoRA adapter to HF Hub.

Kaggle setup: Settings -> Accelerator -> GPU T4 x2. Add HF_TOKEN as a Kaggle
secret (Add-ons -> Secrets) rather than pasting it in plaintext.
Colab setup: Runtime -> Change runtime type -> T4 GPU.
"""

# %%
# !pip install -q unsloth trl peft accelerate bitsandbytes datasets

# %%
import os

HF_REPO_DATA = "vaibhavchhabra/cuad-clause-clf"      # from prepare_data.py
HF_REPO_ADAPTER = "vaibhavchhabra/qwen2.5-7b-cuad-lora"  # where the adapter gets pushed
BASE_MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
MAX_SEQ_LEN = 1024
NUM_EPOCHS = 3

# In Kaggle: from kaggle_secrets import UserSecretsClient; os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
assert os.environ.get("HF_TOKEN"), "Set HF_TOKEN before running"

# %%
from unsloth import FastLanguageModel, is_bfloat16_supported
from datasets import load_dataset

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

# %%
train_ds = load_dataset(HF_REPO_DATA, split="train", token=os.environ["HF_TOKEN"])
val_ds = load_dataset(HF_REPO_DATA, split="val", token=os.environ["HF_TOKEN"])


def format_example(example):
    chat = [
        {"role": "user", "content": example["prompt"]},
        {"role": "assistant", "content": example["completion"]},
    ]
    return {"text": tokenizer.apply_chat_template(chat, tokenize=False)}


train_ds = train_ds.map(format_example)
val_ds = val_ds.map(format_example)

# %%
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    args=SFTConfig(
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=2e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        output_dir="outputs",
        optim="adamw_8bit",
        seed=42,
        report_to="none",
    ),
)

trainer_stats = trainer.train()
print(trainer_stats)

# %%
# Push the LoRA adapter (a few hundred MB) to HF Hub — do not try to keep this
# on a local disk; pull it straight from the Hub in eval_finetuned.py later.
model.push_to_hub(HF_REPO_ADAPTER, token=os.environ["HF_TOKEN"])
tokenizer.push_to_hub(HF_REPO_ADAPTER, token=os.environ["HF_TOKEN"])
print(f"Adapter pushed to https://huggingface.co/{HF_REPO_ADAPTER}")
