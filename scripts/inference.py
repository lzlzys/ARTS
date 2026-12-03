"""Online synchronous inference script for ARTS: Top-K recommendation + explanation generation.

Example:
  python scripts/inference.py \
      --checkpoint checkpoints/demo/arts_best.pt \
      --data_dir data/demo \
      --num_examples 5 \
      --top_k 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arts.config import ARTSConfig
from arts.data.dataset import left_pad_sequence, load_dataset_bundle
from arts.models.arts_framework import ARTSModel
from arts.utils.seed import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run online recommendation & explanation with ARTS.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to arts_best.pt checkpoint.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to processed dataset directory.")
    parser.add_argument("--num_examples", type=int, default=5, help="Number of test samples to display.")
    parser.add_argument("--top_k", type=int, default=5, help="Number of recommended items to return.")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    config = ARTSConfig(**ckpt["config"])

    tokenizer = AutoTokenizer.from_pretrained(config.lm_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = ARTSModel(config=config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    bundle = load_dataset_bundle(args.data_dir)
    samples = bundle.test_records[: args.num_examples]

    short_seqs = torch.tensor(
        [left_pad_sequence(list(rec["history"]), config.short_seq_len) for rec in samples],
        dtype=torch.long,
        device=device,
    )
    user_ids = torch.tensor([int(rec["user_id"]) for rec in samples], dtype=torch.long, device=device)

    topk_items, explanations = model.recommend_and_explain(
        short_seq_ids=short_seqs,
        user_ids=user_ids,
        tokenizer=tokenizer,
        top_k=args.top_k,
        max_new_tokens=config.max_exp_len,
    )

    for idx, (rec, items, exp) in enumerate(zip(samples, topk_items.cpu().tolist(), explanations), start=1):
        print(f"--- Example {idx} ---")
        print(f"User ID:             {rec['user_id']}")
        print(f"Recent History:      {rec['history'][-config.short_seq_len:]}")
        print(f"Ground-Truth Item:   {rec['item_id']}")
        print(f"Top-{args.top_k} Recommended:   {items}")
        print(f"GT Explanation:      {rec['review']}")
        print(f"ARTS Explanation:    {exp}\n")


if __name__ == "__main__":
    main()
