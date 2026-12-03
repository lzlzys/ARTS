"""Configuration dataclass and YAML/CLI loader for ARTS."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

VALID_SR_BACKBONES = ("sasrec", "iclrec")


@dataclass
class ARTSConfig:
    """Hyper-parameters and paths for ARTS pre-training, prompt-tuning, and inference."""

    # Dataset & I/O
    dataset_name: str = "amazon_toys"
    data_dir: str = "data/amazon_toys"
    output_dir: str = "checkpoints/amazon_toys"

    # Model architecture (Section 4.5)
    sr_backbone: str = "sasrec"                  # "sasrec" (ARTSS) or "iclrec" (ARTSI)
    lm_name: str = "TurkuNLP/gpt3-finnish-small" # GPT-3 (Footnote 5) or "gpt2"
    hidden_size: int = 768
    sr_num_layers: int = 2
    sr_num_heads: int = 1
    pg_num_layers: int = 2
    pg_num_heads: int = 1
    dropout: float = 0.2

    # Sequence and explanation lengths (Section 3.1, 3.4, 4.5)
    max_seq_len: int = 100   # l_s during pre-training
    short_seq_len: int = 10  # l_t during prompt-tuning & online inference
    max_exp_len: int = 20    # BPE token limit for explanations

    # Optimization (Section 4.5)
    pretrain_epochs: int = 100
    prompt_tune_epochs: int = 100
    batch_size: int = 128
    eval_batch_size: int = 128
    lr_sr: float = 0.001
    lr_pg: float = 0.0001
    lr_eg: float = 0.0001
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    patience: int = 10
    num_negatives: int = 1

    # Multi-task & contrastive learning (Section 3.3.4, 3.5, 4.9)
    lambda_weight: float = 0.4   # 0.4 for Toys/Sports; 0.6 for Tampa/New Orleans
    gamma_weight: float = 0.1    # CL loss weight (Eq. 18 & Eq. 22)
    cl_temperature: float = 0.2  # tau in Eq. 17
    mask_ratio: float = 0.2      # random masking/dropout ratio for CL view 1
    noise_std: float = 0.1       # random Gaussian noise std for CL view 2

    # ICLRec backbone parameters (used when sr_backbone == "iclrec")
    num_intents: int = 256
    intent_cl_weight: float = 0.1
    seq_cl_weight: float = 0.1

    # Runtime & reproducibility
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"

    # Populated dynamically from dataset metadata
    num_users: int = 0
    num_items: int = 0

    def validate(self) -> None:
        if self.sr_backbone not in VALID_SR_BACKBONES:
            raise ValueError(
                f"Invalid sr_backbone '{self.sr_backbone}'. Must be one of {VALID_SR_BACKBONES}."
            )
        if self.short_seq_len <= 0 or self.max_seq_len <= 0:
            raise ValueError("max_seq_len and short_seq_len must be positive integers.")
        if not (0.0 <= self.lambda_weight <= 1.0):
            raise ValueError("lambda_weight must be in [0, 1].")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            if path.suffix in (".yaml", ".yml") and yaml is not None:
                yaml.safe_dump(self.to_dict(), f, sort_keys=False)
            else:
                json.dump(self.to_dict(), f, indent=2)


def _load_yaml_or_json(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    if yaml is not None:
        data = yaml.safe_load(text)
        return data or {}

    result: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = [part.strip() for part in line.split(":", 1)]
        if value.lower() in ("true", "false"):
            result[key] = value.lower() == "true"
        elif value.lower() in ("null", "none"):
            result[key] = None
        else:
            try:
                result[key] = int(value)
            except ValueError:
                try:
                    result[key] = float(value)
                except ValueError:
                    result[key] = value.strip("\"'")
    return result


def load_config(
    config_path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> ARTSConfig:
    """Load ARTSConfig from a YAML/JSON file and apply optional CLI overrides."""
    valid_field_names = {f.name for f in fields(ARTSConfig)}
    merged: Dict[str, Any] = {}

    if config_path is not None:
        loaded = _load_yaml_or_json(Path(config_path))
        for k, v in loaded.items():
            if k in valid_field_names:
                merged[k] = v

    if overrides:
        for k, v in overrides.items():
            if v is not None and k in valid_field_names:
                merged[k] = v

    cfg = ARTSConfig(**merged)
    cfg.validate()
    return cfg


def add_common_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard ARTS hyper-parameter CLI flags onto an ArgumentParser."""
    parser.add_argument("--config", type=str, default=None, help="Path to YAML/JSON config file.")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--sr_backbone", type=str, choices=VALID_SR_BACKBONES, default=None)
    parser.add_argument("--lm_name", type=str, default=None)
    parser.add_argument("--hidden_size", type=int, default=None)
    parser.add_argument("--sr_num_layers", type=int, default=None)
    parser.add_argument("--sr_num_heads", type=int, default=None)
    parser.add_argument("--pg_num_layers", type=int, default=None)
    parser.add_argument("--pg_num_heads", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--max_seq_len", type=int, default=None)
    parser.add_argument("--short_seq_len", type=int, default=None)
    parser.add_argument("--max_exp_len", type=int, default=None)
    parser.add_argument("--pretrain_epochs", type=int, default=None)
    parser.add_argument("--prompt_tune_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--lr_sr", type=float, default=None)
    parser.add_argument("--lr_pg", type=float, default=None)
    parser.add_argument("--lr_eg", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--lambda_weight", type=float, default=None)
    parser.add_argument("--gamma_weight", type=float, default=None)
    parser.add_argument("--cl_temperature", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser
