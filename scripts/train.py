"""Unified training and evaluation entry point for ARTS.

Runs the full two-stage pipeline:
  Stage 1 (Pre-training):   Pre-train SR Module & Self-Prompt Generator on full sequences (l_s=100).
  Stage 2 (Prompt-tuning):  Alternating multi-task prompt-tuning on short sequences (l_t=10).
  Evaluation:               All-ranking HR@K / NDCG@K + BLEU / ROUGE / FMR / FCR / DIV on test set.

Examples:
  # Full pipeline on Amazon-Toys with ARTSS(GPT-3)
  python scripts/train.py --config configs/amazon_toys.yaml

  # Switch to ARTSI(GPT-2) on Yelp-Tampa
  python scripts/train.py --config configs/yelp_tampa.yaml --sr_backbone iclrec --lm_name gpt2

  # Run only Stage 2 from existing Stage-1 checkpoints
  python scripts/train.py --config configs/amazon_toys.yaml --stage prompt_tune
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arts.config import add_common_cli_args, load_config
from arts.data.dataset import (
    EvalDataset,
    PretrainSequenceDataset,
    PromptTuningDataset,
    load_dataset_bundle,
)
from arts.models.arts_framework import ARTSModel
from arts.models.prompt_generator import SelfPromptGenerator
from arts.models.sr_module import build_sr_module
from arts.trainers.pretrainer import ARTSPretrainer
from arts.trainers.prompt_tuner import ARTSPromptTuner
from arts.utils.logger import get_logger
from arts.utils.seed import resolve_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate ARTS.")
    add_common_cli_args(parser)
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("all", "pretrain", "prompt_tune", "eval"),
        help="Execution stage: 'all' (Stage 1 + Stage 2 + Test), 'pretrain', 'prompt_tune', or 'eval'.",
    )
    parser.add_argument(
        "--sr_ckpt",
        type=str,
        default=None,
        help="Optional path to pre-trained SR checkpoint (defaults to <output_dir>/sr_pretrained.pt).",
    )
    parser.add_argument(
        "--pg_ckpt",
        type=str,
        default=None,
        help="Optional path to pre-trained Self-Prompt Generator checkpoint.",
    )
    parser.add_argument(
        "--arts_ckpt",
        type=str,
        default=None,
        help="Optional path to prompt-tuned ARTS checkpoint for --stage eval.",
    )
    return parser.parse_args()


def load_tokenizer(lm_name: str):
    tokenizer = AutoTokenizer.from_pretrained(lm_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def main() -> None:
    args = parse_args()
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k not in ("config", "stage", "sr_ckpt", "pg_ckpt", "arts_ckpt")
    }
    config = load_config(args.config, overrides=overrides)

    set_seed(config.seed)
    device = resolve_device(config.device)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("arts", log_file=out_dir / "train.log")

    bundle = load_dataset_bundle(config.data_dir)
    config.num_users = bundle.num_users
    config.num_items = bundle.num_items
    config.save(out_dir / "config_resolved.json")

    logger.info(
        "Loaded dataset '%s': #Users=%d, #Items=%d, Train=%d, Val=%d, Test=%d, #Keywords=%d | Device=%s",
        config.dataset_name,
        bundle.num_users,
        bundle.num_items,
        len(bundle.train_records),
        len(bundle.val_records),
        len(bundle.test_records),
        len(bundle.feature_vocab),
        device,
    )

    sr_ckpt_path = Path(args.sr_ckpt) if args.sr_ckpt else out_dir / "sr_pretrained.pt"
    pg_ckpt_path = Path(args.pg_ckpt) if args.pg_ckpt else out_dir / "pg_pretrained.pt"
    arts_ckpt_path = Path(args.arts_ckpt) if args.arts_ckpt else out_dir / "arts_best.pt"

    # =========================================================================
    # Stage 1: Pre-training (Full sequences, length l_s)
    # =========================================================================
    if args.stage in ("all", "pretrain"):
        pretrain_ds = PretrainSequenceDataset(
            user_sequences=bundle.user_sequences,
            num_items=bundle.num_items,
            max_seq_len=config.max_seq_len,
            num_negatives=config.num_negatives,
        )
        val_full_ds = EvalDataset(bundle.val_records, seq_len=config.max_seq_len)

        pretrain_loader = DataLoader(
            pretrain_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
        )
        val_full_loader = DataLoader(
            val_full_ds,
            batch_size=config.eval_batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )

        pretrainer = ARTSPretrainer(config=config, device=device, logger=logger)

        sr_module = build_sr_module(
            backbone=config.sr_backbone,
            num_items=config.num_items,
            hidden_size=config.hidden_size,
            max_seq_len=config.max_seq_len,
            num_layers=config.sr_num_layers,
            num_heads=config.sr_num_heads,
            dropout=config.dropout,
            num_intents=config.num_intents,
            intent_cl_weight=config.intent_cl_weight,
            seq_cl_weight=config.seq_cl_weight,
            cl_temperature=config.cl_temperature,
        )
        sr_ckpt_path = pretrainer.pretrain_sr(sr_module, pretrain_loader, val_full_loader)

        pg_module = SelfPromptGenerator(
            num_items=config.num_items,
            hidden_size=config.hidden_size,
            max_seq_len=config.max_seq_len,
            num_layers=config.pg_num_layers,
            num_heads=config.pg_num_heads,
            dropout=config.dropout,
        )
        pg_ckpt_path = pretrainer.pretrain_pg(pg_module, pretrain_loader, val_full_loader)

        if args.stage == "pretrain":
            return

    # =========================================================================
    # Stage 2: Alternating Multi-Task Prompt-Tuning (Short sequences, length l_t)
    # =========================================================================
    tokenizer = load_tokenizer(config.lm_name)
    model = ARTSModel(config=config)

    if args.stage in ("all", "prompt_tune"):
        sr_state = torch.load(sr_ckpt_path, map_location="cpu") if sr_ckpt_path.exists() else None
        pg_state = torch.load(pg_ckpt_path, map_location="cpu") if pg_ckpt_path.exists() else None
        if sr_state is None or pg_state is None:
            logger.warning(
                "Pre-trained checkpoints not found (%s, %s); proceeding with current initialization.",
                sr_ckpt_path,
                pg_ckpt_path,
            )
        model.load_pretrained_components(sr_state_dict=sr_state, pg_state_dict=pg_state)

        pt_train_ds = PromptTuningDataset(
            records=bundle.train_records,
            user_seen_items=bundle.user_seen_items,
            num_items=bundle.num_items,
            tokenizer=tokenizer,
            short_seq_len=config.short_seq_len,
            max_exp_len=config.max_exp_len,
            num_negatives=config.num_negatives,
        )
        val_short_ds = EvalDataset(bundle.val_records, seq_len=config.short_seq_len)

        pt_train_loader = DataLoader(
            pt_train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
        )
        val_short_loader = DataLoader(
            val_short_ds,
            batch_size=config.eval_batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )

        tuner = ARTSPromptTuner(
            model=model,
            tokenizer=tokenizer,
            config=config,
            device=device,
            logger=logger,
        )
        arts_ckpt_path = tuner.fit(pt_train_loader, val_short_loader)
    else:
        tuner = ARTSPromptTuner(
            model=model,
            tokenizer=tokenizer,
            config=config,
            device=device,
            logger=logger,
        )

    # =========================================================================
    # Test Evaluation (All-ranking HR/NDCG + BLEU/ROUGE/FMR/FCR/DIV)
    # =========================================================================
    if arts_ckpt_path.exists():
        checkpoint = torch.load(arts_ckpt_path, map_location=device)
        state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state, strict=True)
        logger.info("Loaded best ARTS model from %s for final test evaluation.", arts_ckpt_path)

    test_short_ds = EvalDataset(bundle.test_records, seq_len=config.short_seq_len)
    test_short_loader = DataLoader(
        test_short_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    tuner.evaluate_all(test_short_loader, feature_vocab=bundle.feature_vocab, save_outputs=True)


if __name__ == "__main__":
    main()
