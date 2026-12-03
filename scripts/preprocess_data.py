"""Preprocess raw Amazon (Toys / Sports) or Yelp (Tampa / New Orleans) datasets for ARTS.

Examples:
  python scripts/preprocess_data.py \
      --platform amazon \
      --review_path raw_data/Toys_and_Games_5.json.gz \
      --output_dir data/amazon_toys \
      --k_core 10

  python scripts/preprocess_data.py \
      --platform yelp \
      --review_path raw_data/yelp_academic_dataset_review.json \
      --business_path raw_data/yelp_academic_dataset_business.json \
      --city "Tampa" \
      --output_dir data/yelp_tampa \
      --k_core 10
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arts.data.preprocess import preprocess_amazon, preprocess_yelp


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Amazon or Yelp review datasets for ARTS.")
    parser.add_argument("--platform", type=str, required=True, choices=("amazon", "yelp"))
    parser.add_argument("--review_path", type=str, required=True, help="Path to raw reviews JSON/JSON.gz.")
    parser.add_argument("--business_path", type=str, default=None, help="Path to Yelp business JSON (Yelp only).")
    parser.add_argument("--city", type=str, default=None, help="Target Yelp city (e.g., 'Tampa' or 'New Orleans').")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for processed output.")
    parser.add_argument("--k_core", type=int, default=10, help="Minimum interactions per user/item (paper uses 10).")
    parser.add_argument("--max_words", type=int, default=20, help="Maximum words per refined review (paper uses 20).")
    args = parser.parse_args()

    if args.platform == "amazon":
        meta = preprocess_amazon(
            raw_review_path=args.review_path,
            output_dir=args.output_dir,
            k_core=args.k_core,
            max_words=args.max_words,
        )
    else:
        if not args.business_path or not args.city:
            raise ValueError("--business_path and --city are required when --platform yelp.")
        meta = preprocess_yelp(
            raw_review_path=args.review_path,
            raw_business_path=args.business_path,
            city=args.city,
            output_dir=args.output_dir,
            k_core=args.k_core,
            max_words=args.max_words,
        )

    print(
        f"Processed {args.platform} dataset -> {args.output_dir}\n"
        f"  #Users={meta['num_users']}, #Items={meta['num_items']}, "
        f"#Inter={meta['num_interactions']}, #Keywords={meta['num_keywords']}\n"
        f"  Train={meta['num_train_samples']}, Val={meta['num_val_samples']}, Test={meta['num_test_samples']}"
    )


if __name__ == "__main__":
    main()
