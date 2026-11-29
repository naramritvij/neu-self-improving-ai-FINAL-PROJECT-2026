"""Part 2 dataset: WebInstruct-verified (TIGER-Lab, 2025; General-Reasoner, arXiv 2505.14652).

Keeps a fixed random sample of the official splits, skipping rows without an answer:
    data/webinstruct_train.jsonl  (2,000 of the train split)  -> Flow-GRPO training
    data/webinstruct_eval.jsonl   (200 of the test split)     -> evaluation
Usage: python scripts/prepare_webinstruct.py
"""
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATA = Path(__file__).parent.parent / "data"
for split, n in [("train", 2000), ("test", 200)]:
    path = hf_hub_download("TIGER-Lab/WebInstruct-verified", f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    table = pq.read_table(path, columns=["question", "answer", "category"]).to_pandas()
    table = table[table["answer"].notna() & (table["answer"].str.strip() != "")]
    sample = table.sample(n=n, random_state=0)  # fixed seed so the sample is reproducible
    out = DATA / f"webinstruct_{'eval' if split == 'test' else 'train'}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for row in sample.itertuples():
            f.write(json.dumps({"question": row.question, "answers": [row.answer], "source": row.category}) + "\n")
    print(f"wrote {len(sample)} {split} questions to {out}")
