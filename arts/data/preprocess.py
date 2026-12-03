"""Dataset preprocessing pipeline for ARTS (Section 4.2):

  - Supports Amazon (Toys, Sports) and Yelp (Tampa, New Orleans) raw review datasets.
  - Performs iterative 10-core filtering (users & items with >= 10 interactions).
  - Refines reviews to concise <= 20-word summaries (optional LLM summarizer or rule-based cleaning).
  - Extracts domain keyword features for explainability metrics (FMR, FCR, DIV).
  - Partitions each user's chronological interaction sequence into train / val / test (8:2 split).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "is", "was", "are", "were", "be", "been", "being", "it", "its", "this", "that",
    "these", "those", "i", "my", "me", "we", "our", "you", "your", "they", "their",
    "he", "she", "his", "her", "as", "by", "from", "not", "no", "so", "if", "out",
    "up", "about", "into", "over", "after", "very", "just", "have", "has", "had",
    "do", "does", "did", "will", "would", "can", "could", "all", "one", "get", "got",
    "really", "also", "more", "than", "when", "what", "which", "who", "there", "here",
    "them", "some", "only", "much", "well", "too", "like", "good", "great", "nice",
}


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return path.open("r", encoding="utf-8", errors="ignore")


def clean_and_truncate_review(
    text: str,
    max_words: int = 20,
    summarizer: Optional[Callable[[str], str]] = None,
) -> str:
    """Clean review text and limit length to at most `max_words` words (Section 4.2)."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return "Great product and experience."
    if summarizer is not None:
        text = re.sub(r"\s+", " ", summarizer(text).strip())
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    return text


def filter_k_core(
    interactions: List[Dict[str, Any]],
    k: int = 10,
) -> List[Dict[str, Any]]:
    """Iteratively remove users and items with fewer than k interactions (10-core filtering)."""
    data = interactions
    while True:
        user_counts = Counter(row["raw_user"] for row in data)
        item_counts = Counter(row["raw_item"] for row in data)
        filtered = [
            row
            for row in data
            if user_counts[row["raw_user"]] >= k and item_counts[row["raw_item"]] >= k
        ]
        if len(filtered) == len(data):
            return filtered
        data = filtered


def extract_keywords_from_reviews(
    reviews: Iterable[str],
    min_freq: int = 5,
    max_keywords: int = 5000,
) -> List[str]:
    """Extract informative domain keyword features from refined reviews for FMR/FCR/DIV."""
    counter: Counter = Counter()
    for text in reviews:
        tokens = set(re.findall(r"[a-z]{3,}", text.lower()))
        for tok in tokens:
            if tok not in STOPWORDS:
                counter[tok] += 1
    keywords = [w for w, c in counter.most_common(max_keywords) if c >= min_freq]
    if not keywords:
        keywords = [w for w, _ in counter.most_common(max_keywords)]
    return keywords


def pick_review_feature(review: str, keyword_set: set) -> str:
    """Select the primary ground-truth keyword feature occurring in a review."""
    for tok in re.findall(r"[a-z]{3,}", review.lower()):
        if tok in keyword_set:
            return tok
    tokens = re.findall(r"[a-z]{3,}", review.lower())
    return tokens[0] if tokens else "quality"


def save_processed_dataset(
    interactions: List[Dict[str, Any]],
    output_dir: str | Path,
    k_core: int = 10,
    max_words: int = 20,
    train_ratio: float = 0.8,
    min_keyword_freq: int = 5,
    summarizer: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """Filter, index, chronologically split (8:2), and write standardized ARTS dataset files."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if k_core > 1:
        interactions = filter_k_core(interactions, k=k_core)
    if not interactions:
        raise ValueError(
            f"No interactions remain after {k_core}-core filtering. Check raw data or lower k_core."
        )

    # Remap user/item IDs to 1..|U| and 1..|V| (0 reserved for padding)
    unique_users = sorted({row["raw_user"] for row in interactions})
    unique_items = sorted({row["raw_item"] for row in interactions})
    user2id = {u: idx + 1 for idx, u in enumerate(unique_users)}
    item2id = {i: idx + 1 for idx, i in enumerate(unique_items)}

    by_user: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    all_cleaned_reviews: List[str] = []

    for row in interactions:
        review_clean = clean_and_truncate_review(
            row.get("review", ""), max_words=max_words, summarizer=summarizer
        )
        all_cleaned_reviews.append(review_clean)
        by_user[user2id[row["raw_user"]]].append(
            {
                "user_id": user2id[row["raw_user"]],
                "item_id": item2id[row["raw_item"]],
                "timestamp": float(row.get("timestamp", 0.0)),
                "review": review_clean,
                "feature": row.get("feature", ""),
            }
        )

    # Build keyword feature vocabulary
    explicit_features = sorted({row["feature"].lower() for u in by_user.values() for row in u if row["feature"]})
    if explicit_features:
        feature_vocab = explicit_features
    else:
        feature_vocab = extract_keywords_from_reviews(all_cleaned_reviews, min_freq=min_keyword_freq)
    keyword_set = set(feature_vocab)

    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []
    user_train_sequences: Dict[str, List[int]] = {}

    for uid, rows in sorted(by_user.items()):
        rows.sort(key=lambda r: r["timestamp"])
        for r in rows:
            if not r["feature"]:
                r["feature"] = pick_review_feature(r["review"], keyword_set)

        n = len(rows)
        # Chronological 8:2 train/test partition per user; last training step forms validation
        split_idx = max(3, min(n - 1, int(round(n * train_ratio))))
        val_idx = split_idx - 1  # held-out validation step for early stopping (Section 4.5)

        train_rows = rows[:val_idx]
        val_row = rows[val_idx]
        test_rows = rows[split_idx:]

        user_train_sequences[str(uid)] = [r["item_id"] for r in train_rows]

        # Build step-by-step training records (with preceding history for short-seq prompt-tuning)
        history: List[int] = []
        for idx, r in enumerate(train_rows):
            if idx > 0:
                train_records.append(
                    {
                        "user_id": uid,
                        "item_id": r["item_id"],
                        "history": list(history),
                        "review": r["review"],
                        "feature": r["feature"],
                    }
                )
            history.append(r["item_id"])

        # Validation record (predicts val_row given train history)
        val_records.append(
            {
                "user_id": uid,
                "item_id": val_row["item_id"],
                "history": list(history),
                "review": val_row["review"],
                "feature": val_row["feature"],
            }
        )
        history.append(val_row["item_id"])

        # Test records (chronological evaluation over held-out 20%)
        for r in test_rows:
            test_records.append(
                {
                    "user_id": uid,
                    "item_id": r["item_id"],
                    "history": list(history),
                    "review": r["review"],
                    "feature": r["feature"],
                }
            )
            history.append(r["item_id"])

    def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _write_jsonl(out_path / "train.jsonl", train_records)
    _write_jsonl(out_path / "val.jsonl", val_records)
    _write_jsonl(out_path / "test.jsonl", test_records)

    with (out_path / "user_sequences.json").open("w", encoding="utf-8") as f:
        json.dump(user_train_sequences, f)

    meta = {
        "num_users": len(user2id),
        "num_items": len(item2id),
        "num_interactions": len(interactions),
        "num_train_samples": len(train_records),
        "num_val_samples": len(val_records),
        "num_test_samples": len(test_records),
        "num_keywords": len(feature_vocab),
        "feature_vocab": feature_vocab,
    }
    with (out_path / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    with (out_path / "id_maps.json").open("w", encoding="utf-8") as f:
        json.dump({"user2id": user2id, "item2id": item2id}, f)

    return meta


def preprocess_amazon(
    raw_review_path: str | Path,
    output_dir: str | Path,
    k_core: int = 10,
    max_words: int = 20,
    summarizer: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """Preprocess an Amazon JSON/JSON.gz review file (e.g., Toys_and_Games / Sports_and_Outdoors)."""
    path = Path(raw_review_path)
    interactions: List[Dict[str, Any]] = []
    with _open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            user = obj.get("reviewerID")
            item = obj.get("asin")
            review = obj.get("reviewText") or obj.get("summary") or ""
            ts = obj.get("unixReviewTime", 0)
            if user and item:
                interactions.append(
                    {
                        "raw_user": str(user),
                        "raw_item": str(item),
                        "timestamp": float(ts),
                        "review": str(review),
                    }
                )
    return save_processed_dataset(
        interactions=interactions,
        output_dir=output_dir,
        k_core=k_core,
        max_words=max_words,
        summarizer=summarizer,
    )


def preprocess_yelp(
    raw_review_path: str | Path,
    raw_business_path: str | Path,
    city: str,
    output_dir: str | Path,
    k_core: int = 10,
    max_words: int = 20,
    summarizer: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """Preprocess Yelp academic dataset filtered to a specific city (e.g., 'Tampa', 'New Orleans')."""
    target_city = city.strip().lower()
    valid_businesses = set()
    with _open_text(Path(raw_business_path)) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if str(obj.get("city", "")).strip().lower() == target_city:
                bid = obj.get("business_id")
                if bid:
                    valid_businesses.add(str(bid))

    interactions: List[Dict[str, Any]] = []
    with _open_text(Path(raw_review_path)) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            bid = str(obj.get("business_id", ""))
            uid = str(obj.get("user_id", ""))
            if bid not in valid_businesses or not uid:
                continue
            date_str = str(obj.get("date", "1970-01-01 00:00:00"))
            # Convert YYYY-MM-DD HH:MM:SS into sortable numeric key without heavy parsing overhead
            ts = float(re.sub(r"[^0-9]", "", date_str) or 0)
            interactions.append(
                {
                    "raw_user": uid,
                    "raw_item": bid,
                    "timestamp": ts,
                    "review": str(obj.get("text", "")),
                }
            )

    return save_processed_dataset(
        interactions=interactions,
        output_dir=output_dir,
        k_core=k_core,
        max_words=max_words,
        summarizer=summarizer,
    )
