"""
Run locally (light deps only — datasets, pandas, huggingface_hub).

Downloads the CUAD clause-classification dataset, does a stratified
train/val/test split, formats it as instruction-tuning examples, and pushes
the three splits to a private HF Hub dataset repo. Nothing large stays on
local disk — the dataset is ~13k short text rows (a few MB total).

Usage:
    export HF_TOKEN=...
    python scripts/prepare_data.py --hf-repo <your-username>/cuad-clause-clf
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

SOURCE_DATASET = "dvgodoy/CUAD_v1_Contract_Understanding_clause_classification"

INSTRUCTION_TEMPLATE = (
    "Classify the following contract clause into exactly one of these "
    "categories:\n{labels}\n\nRespond with only the category name, nothing else.\n\n"
    "Clause:\n{clause}"
)


def build_prompt(clause: str, labels: list[str]) -> str:
    return INSTRUCTION_TEMPLATE.format(labels="\n".join(f"- {l}" for l in labels), clause=clause)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", required=True, help="e.g. yourname/cuad-clause-clf")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.023,
        help="~300 rows on the full CUAD set — sized to fit Groq's free-tier 1,000 req/day cap for the baseline",
    )
    parser.add_argument("--val-size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-out", default="data")
    args = parser.parse_args()

    print(f"Loading {SOURCE_DATASET} ...")
    raw = load_dataset(SOURCE_DATASET, split="train")
    df = raw.to_pandas()[["clause", "label"]].dropna()
    df = df[df["clause"].str.strip() != ""]

    labels = sorted(df["label"].unique().tolist())
    print(f"{len(df)} clauses across {len(labels)} categories")

    # stratified split: train -> (val, test) carved out of train
    train_df, rest_df = train_test_split(
        df, test_size=args.test_size + args.val_size, stratify=df["label"], random_state=args.seed
    )
    rel_test = args.test_size / (args.test_size + args.val_size)
    val_df, test_df = train_test_split(
        rest_df, test_size=rel_test, stratify=rest_df["label"], random_state=args.seed
    )
    print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    def to_records(split_df: pd.DataFrame) -> list[dict]:
        records = []
        for _, row in split_df.iterrows():
            records.append(
                {
                    "prompt": build_prompt(row["clause"], labels),
                    "completion": row["label"],
                    "clause": row["clause"],
                    "label": row["label"],
                }
            )
        return records

    out_dir = Path(args.local_out)
    out_dir.mkdir(exist_ok=True)
    splits = {"train": train_df, "val": val_df, "test": test_df}
    dataset_dict = {}
    for name, split_df in splits.items():
        records = to_records(split_df)
        path = out_dir / f"{name}.jsonl"
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {path} ({len(records)} rows)")
        dataset_dict[name] = Dataset.from_list(records)

    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2))

    if os.environ.get("HF_TOKEN"):
        print(f"Pushing to HF Hub: {args.hf_repo}")
        DatasetDict(dataset_dict).push_to_hub(args.hf_repo, private=True, token=os.environ["HF_TOKEN"])
        print("Done. Delete the local data/ directory once you've confirmed the push succeeded.")
    else:
        print("HF_TOKEN not set — skipping push. Splits are only on local disk in data/.")


if __name__ == "__main__":
    main()
