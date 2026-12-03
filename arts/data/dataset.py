"""PyTorch Datasets for ARTS Stage-1 Pre-training, Stage-2 Prompt-Tuning, and Evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


def left_pad_sequence(seq: List[int], max_len: int, pad_id: int = 0) -> List[int]:
    """Keep the most recent `max_len` items and left-pad with `pad_id` (Section 3.1)."""
    truncated = seq[-max_len:]
    pad_len = max_len - len(truncated)
    return [pad_id] * pad_len + truncated


def sample_negative_item(num_items: int, forbidden: Set[int]) -> int:
    """Uniformly sample an item in [1, num_items] not present in `forbidden`."""
    if len(forbidden) >= num_items:
        return random.randint(1, num_items)
    while True:
        cand = random.randint(1, num_items)
        if cand not in forbidden:
            return cand


class PretrainSequenceDataset(Dataset):
    """Full-sequence dataset (length l_s = 100) for Stage-1 pre-training of SR and PG."""

    def __init__(
        self,
        user_sequences: Dict[int, List[int]],
        num_items: int,
        max_seq_len: int = 100,
        num_negatives: int = 1,
    ) -> None:
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.num_negatives = num_negatives
        self.samples: List[Tuple[int, List[int], Set[int]]] = []

        for uid, seq in user_sequences.items():
            if len(seq) >= 2:
                self.samples.append((uid, seq, set(seq)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        uid, seq, seen_set = self.samples[idx]
        inp = left_pad_sequence(seq[:-1], self.max_seq_len, pad_id=0)
        pos = left_pad_sequence(seq[1:], self.max_seq_len, pad_id=0)

        if self.num_negatives == 1:
            neg = [
                sample_negative_item(self.num_items, seen_set) if p != 0 else 0
                for p in pos
            ]
        else:
            neg = [
                [sample_negative_item(self.num_items, seen_set) for _ in range(self.num_negatives)]
                if p != 0
                else [0] * self.num_negatives
                for p in pos
            ]

        return {
            "user_id": torch.tensor(uid, dtype=torch.long),
            "input_ids": torch.tensor(inp, dtype=torch.long),
            "pos_ids": torch.tensor(pos, dtype=torch.long),
            "neg_ids": torch.tensor(neg, dtype=torch.long),
        }


class PromptTuningDataset(Dataset):
    """Short-sequence multi-task dataset (length l_t = 10) for Stage-2 alternating prompt-tuning."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        user_seen_items: Dict[int, Set[int]],
        num_items: int,
        tokenizer: PreTrainedTokenizerBase,
        short_seq_len: int = 10,
        max_exp_len: int = 20,
        num_negatives: int = 1,
    ) -> None:
        self.records = records
        self.user_seen_items = user_seen_items
        self.num_items = num_items
        self.tokenizer = tokenizer
        self.short_seq_len = short_seq_len
        self.max_exp_len = max_exp_len
        self.num_negatives = num_negatives

        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 50256
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos_id

    def __len__(self) -> int:
        return len(self.records)

    def _encode_explanation(self, text: str) -> Tuple[List[int], List[int]]:
        """BPE-encode review explanation to <= max_exp_len tokens with trailing <eos>."""
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        token_ids = token_ids[: self.max_exp_len - 1] + [self.eos_id]
        attn_mask = [1] * len(token_ids)
        pad_len = self.max_exp_len - len(token_ids)
        if pad_len > 0:
            token_ids = token_ids + [self.pad_id] * pad_len
            attn_mask = attn_mask + [0] * pad_len
        return token_ids, attn_mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        uid = int(rec["user_id"])
        target_item = int(rec["item_id"])
        history = list(rec["history"])

        # Short recent input sequence S^u_{short} of length l_t (Section 3.4)
        short_seq = left_pad_sequence(history, self.short_seq_len, pad_id=0)
        # Autoregressive step-wise next-item targets ending at target_item
        shifted_targets = history[1:] + [target_item]
        pos_seq = left_pad_sequence(shifted_targets, self.short_seq_len, pad_id=0)

        seen_set = self.user_seen_items.get(uid, set())
        if self.num_negatives == 1:
            neg_seq = [
                sample_negative_item(self.num_items, seen_set) if p != 0 else 0
                for p in pos_seq
            ]
        else:
            neg_seq = [
                [sample_negative_item(self.num_items, seen_set) for _ in range(self.num_negatives)]
                if p != 0
                else [0] * self.num_negatives
                for p in pos_seq
            ]

        exp_ids, exp_mask = self._encode_explanation(rec.get("review", ""))

        return {
            "user_id": torch.tensor(uid, dtype=torch.long),
            "short_seq_ids": torch.tensor(short_seq, dtype=torch.long),
            "pos_ids": torch.tensor(pos_seq, dtype=torch.long),
            "neg_ids": torch.tensor(neg_seq, dtype=torch.long),
            "target_item_id": torch.tensor(target_item, dtype=torch.long),
            "exp_input_ids": torch.tensor(exp_ids, dtype=torch.long),
            "exp_attention_mask": torch.tensor(exp_mask, dtype=torch.long),
        }


class EvalDataset(Dataset):
    """Evaluation dataset for all-ranking sequential recommendation and explanation generation."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        seq_len: int = 10,
    ) -> None:
        self.records = records
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        seq = left_pad_sequence(list(rec["history"]), self.seq_len, pad_id=0)
        return {
            "user_id": torch.tensor(int(rec["user_id"]), dtype=torch.long),
            "seq_ids": torch.tensor(seq, dtype=torch.long),
            "target_item_id": torch.tensor(int(rec["item_id"]), dtype=torch.long),
            "review": str(rec.get("review", "")),
            "feature": str(rec.get("feature", "")),
        }


@dataclass
class ARTSDatasetBundle:
    """Container for all loaded metadata, sequences, and split records."""

    num_users: int
    num_items: int
    feature_vocab: List[str]
    user_sequences: Dict[int, List[int]]
    user_seen_items: Dict[int, Set[int]]
    train_records: List[Dict[str, Any]]
    val_records: List[Dict[str, Any]]
    test_records: List[Dict[str, Any]]


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_dataset_bundle(data_dir: str | Path) -> ARTSDatasetBundle:
    """Load preprocessed ARTS dataset files from `data_dir`."""
    root = Path(data_dir)
    if not (root / "meta.json").exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found at '{root}'. "
            "Run scripts/preprocess_data.py or scripts/generate_demo_data.py first."
        )

    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    raw_seqs = json.loads((root / "user_sequences.json").read_text(encoding="utf-8"))
    user_sequences = {int(uid): [int(i) for i in seq] for uid, seq in raw_seqs.items()}
    user_seen_items = {uid: set(seq) for uid, seq in user_sequences.items()}

    train_records = _read_jsonl(root / "train.jsonl")
    val_records = _read_jsonl(root / "val.jsonl")
    test_records = _read_jsonl(root / "test.jsonl")

    return ARTSDatasetBundle(
        num_users=int(meta["num_users"]),
        num_items=int(meta["num_items"]),
        feature_vocab=list(meta.get("feature_vocab", [])),
        user_sequences=user_sequences,
        user_seen_items=user_seen_items,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
    )
