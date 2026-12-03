"""Generate a lightweight synthetic dataset in standardized ARTS format for quick start."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arts.data.preprocess import save_processed_dataset

TEMPLATES = [
    ("service", "Great restaurant with friendly staff and quick service every visit."),
    ("food", "The Mexican food is fresh, tasty, and reasonably priced for dinner."),
    ("atmosphere", "Cozy atmosphere and attentive staff make this place ideal for lunch."),
    ("dessert", "Amazing chocolate dessert and rich coffee after a relaxing meal."),
    ("price", "Excellent selection and fair prices, though parking near the location is tight."),
    ("quality", "Durable build quality that my son loves playing with every birthday."),
    ("battery", "Long battery life and smooth controls make this toy super fun."),
    ("design", "Compact design with vibrant colors and sturdy materials for kids."),
    ("comfort", "Lightweight shoes with comfortable cushioning for daily running and sports."),
    ("delivery", "Fast delivery and sturdy packaging with zero damage on arrival."),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic demo dataset for ARTS.")
    parser.add_argument("--output_dir", type=str, default="data/demo")
    parser.add_argument("--num_users", type=int, default=80)
    parser.add_argument("--num_items", type=int, default=60)
    parser.add_argument("--min_seq_len", type=int, default=14)
    parser.add_argument("--max_seq_len", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    interactions = []

    # Assign each item a latent category/topic so sequential transitions have learnable structure
    item_topics = {i: i % len(TEMPLATES) for i in range(1, args.num_items + 1)}

    for u in range(1, args.num_users + 1):
        preferred_topic = u % len(TEMPLATES)
        seq_len = rng.randint(args.min_seq_len, args.max_seq_len)
        ts = 1_700_000_000 + u * 10_000
        visited = set()

        for step in range(seq_len):
            # 70% draw from user's preferred topic cluster, 30% explore other items
            if rng.random() < 0.7:
                cands = [i for i, t in item_topics.items() if t == preferred_topic and i not in visited]
            else:
                cands = [i for i in range(1, args.num_items + 1) if i not in visited]
            if not cands:
                cands = [i for i in range(1, args.num_items + 1) if i not in visited]
            item = rng.choice(cands)
            visited.add(item)
            feat, text = TEMPLATES[item_topics[item]]
            interactions.append(
                {
                    "raw_user": f"user_{u:04d}",
                    "raw_item": f"item_{item:04d}",
                    "timestamp": float(ts + step * 3600),
                    "review": text,
                    "feature": feat,
                }
            )

    meta = save_processed_dataset(
        interactions=interactions,
        output_dir=args.output_dir,
        k_core=1,
        max_words=20,
        train_ratio=0.8,
        min_keyword_freq=1,
    )
    print(
        f"Generated demo dataset at '{args.output_dir}': "
        f"#Users={meta['num_users']}, #Items={meta['num_items']}, "
        f"#Inter={meta['num_interactions']}, #Keywords={meta['num_keywords']}."
    )


if __name__ == "__main__":
    main()
