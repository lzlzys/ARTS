# ARTS: A General and Efficient Multi-Task Self-Prompt Framework for Explainable Sequential Recommendation

[![ACM TOIS 2025](https://img.shields.io/badge/ACM%20TOIS-2025-blue.svg)](https://doi.org/10.1145/3717833)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-brightgreen.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

English | [简体中文](README_zh.md)

Official PyTorch implementation of the ACM TOIS 2025 paper:

> **ARTS: A General and Efficient Multi-Task Self-Prompt Framework for Explainable Sequential Recommendation**  
> Zunlong Liu, Yang Xu\*, Gao Cong, Lei Zhu, Qinjun Qiu, and Huaxiang Zhang  
> *ACM Transactions on Information Systems (TOIS)*, Vol. 43, No. 3, Article 73, March 2025, 30 pages.  
> DOI: [10.1145/3717833](https://doi.org/10.1145/3717833)

---

## Overview

**ARTS** is a general and efficient multi-task self-prompt framework that synchronously generates accurate sequential recommendations and natural language explanations while significantly reducing online sequence length and inference cost.

### Key Components

1. **Self-Prompt Generator (`arts/models/prompt_generator.py`)**: A Transformer-based module with a prepended learnable `<CLS>` token that extracts global long-term user preferences from full interaction sequences during pre-training and captures short-term dynamics via dual-view Contrastive Learning (`Dropout` + `Noise`) during prompt-tuning.
2. **Short-Sequence Input Strategy (`l_s = 100 -> l_t = 10`)**: By prepending the personalized continuous prompt $\mathbf{p}$ to only the most recent $l_t = 10$ interactions for sequential recommendation, and feeding only a **3-token continuous prompt** $[\mathbf{u}, \mathbf{p}, \mathbf{i}]$ to the pre-trained LLM for explanation generation, ARTS resolves the trade-off between accuracy and time/space efficiency.
3. **Two-Stage Pre-training & Alternating Multi-Task Prompt-Tuning (`arts/trainers/`)**:
   - **Stage 1 (Pre-training)**: Pre-trains the Sequential Recommendation module (`SASRec` or `ICLRec`) and the Self-Prompt Generator on full interaction sequences ($l_s = 100$).
   - **Stage 2 (Alternating Prompt-Tuning)**: Uses the Self-Prompt Generator as a shared knowledge-transfer bridge and alternates updates between **Group A** (SR Module + Self-Prompt Generator, $\mathcal{L}_{SR\_PG} = \lambda \mathcal{L}_{SR} + \gamma \mathcal{L}_{CL}$) and **Group B** (Explanation Generator + Self-Prompt Generator, $\mathcal{L}_{EG\_PG} = (1 - \lambda)\mathcal{L}_{EG}$).

```text
Stage 1: Pre-training (Full Sequence, l_s = 100)
  ├── Sequential Recommendation Module (SASRec / ICLRec)  ──> L_SR (BPR)
  └── Self-Prompt Generator (<CLS> + Transformer + MF)    ──> L_PG = L_PG_predict + γ * L_CL

Stage 2: Alternating Prompt-Tuning (Short Sequence, l_t = 10)
  ├── Group A: [p, v_1, ..., v_{l_t}] -> SR Module        ──> L_{SR_PG} = λ * L_SR + γ * L_CL
  └── Group B: [u, p, i] + Review     -> GPT-2 / GPT-3    ──> L_{EG_PG} = (1 - λ) * L_EG
```

### Supported Model Variants

| Variant | SR Backbone (`--sr_backbone`) | Explanation Generator (`--lm_name`) |
| :--- | :--- | :--- |
| **ARTSS(GPT-2)** | `sasrec` | `gpt2` |
| **ARTSS(GPT-3)** | `sasrec` | `TurkuNLP/gpt3-finnish-small` |
| **ARTSI(GPT-2)** | `iclrec` | `gpt2` |
| **ARTSI(GPT-3)** | `iclrec` | `TurkuNLP/gpt3-finnish-small` |

---

## Repository Structure

```text
ARTS/
├── configs/
│   ├── amazon_toys.yaml         # Optimal hyper-parameters for Amazon-Toys (λ=0.4, γ=0.1)
│   ├── amazon_sports.yaml       # Optimal hyper-parameters for Amazon-Sports (λ=0.4, γ=0.1)
│   ├── yelp_tampa.yaml          # Optimal hyper-parameters for Yelp-Tampa (λ=0.6, γ=0.1)
│   ├── yelp_new_orleans.yaml    # Optimal hyper-parameters for Yelp-New Orleans (λ=0.6, γ=0.1)
│   └── demo.yaml                # Lightweight config for quick end-to-end verification
├── arts/
│   ├── config.py                # Dataclass config & YAML/CLI parser
│   ├── data/
│   │   ├── preprocess.py        # 10-core filtering, review cleaning, keyword extraction, 8:2 split
│   │   └── dataset.py           # PretrainSequenceDataset, PromptTuningDataset, EvalDataset
│   ├── models/
│   │   ├── layers.py            # Multi-Head Self-Attention, Prefix-CLS causal mask, FFN, CL views
│   │   ├── sr_module.py         # SASRec & ICLRec backbones
│   │   ├── prompt_generator.py  # Self-Prompt Generator + MF pre-training + Prompt CL loss
│   │   ├── explanation_generator.py # 3-token continuous prompt [u, p, i] GPT-2/GPT-3 generator
│   │   └── arts_framework.py    # Unified ARTS multi-task framework
│   ├── trainers/
│   │   ├── pretrainer.py        # Stage-1 pre-training engine with early stopping
│   │   └── prompt_tuner.py      # Stage-2 alternating prompt-tuning & full evaluation engine
│   └── utils/
│       ├── metrics.py           # HR@K, NDCG@K, BLEU-1/4, ROUGE-1/2 (P/R/F), FMR, FCR, DIV
│       ├── seed.py              # Reproducibility & device selection
│       └── logger.py            # Structured logger
├── scripts/
│   ├── generate_demo_data.py    # Synthetic dataset generator for quick start
│   ├── preprocess_data.py       # Preprocessing CLI for Amazon & Yelp raw datasets
│   ├── train.py                 # End-to-end / staged training & evaluation CLI
│   └── inference.py             # Online Top-K recommendation + explanation inference CLI
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── README.md
└── README_zh.md
```

---

## Installation

```bash
git clone https://github.com/lzlzys/ARTS.git
cd ARTS

conda create -n arts python=3.10 -y
conda activate arts
pip install -r requirements.txt
```

> **Note**: PyTorch with CUDA is recommended for training on real-world datasets (the paper uses an NVIDIA L40s GPU). Apple MPS and CPU are also supported automatically via `--device auto`.

---

## Quick Start (Synthetic Demo)

Run the full ARTS pipeline (data generation → Stage-1 pre-training → Stage-2 alternating prompt-tuning → test evaluation → online inference) in minutes:

```bash
# 1. Generate a lightweight synthetic dataset in data/demo/
python scripts/generate_demo_data.py --output_dir data/demo

# 2. Run Stage-1 pre-training, Stage-2 prompt-tuning, and test evaluation
python scripts/train.py --config configs/demo.yaml

# 3. Run online synchronous recommendation + explanation inference
python scripts/inference.py \
    --checkpoint checkpoints/demo/arts_best.pt \
    --data_dir data/demo \
    --num_examples 5 \
    --top_k 5
```

---

## Running on Paper Datasets

### 1. Download Datasets

Download the raw review datasets from their official sources:
- **Amazon-Toys** & **Amazon-Sports**: [Amazon Review Data](https://jmcauley.ucsd.edu/data/amazon/)
- **Yelp-Tampa** & **Yelp-New Orleans**: [Yelp Open Dataset](https://www.yelp.com/dataset)

| Dataset | #Users | #Items | #Interactions | Sparsity | #Keywords | Optimal $(\lambda, \gamma)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon-Toys** | 15,780 | 10,345 | 267,628 | 99.84% | 4,067 | $(0.4, 0.1)$ |
| **Amazon-Sports** | 33,816 | 17,142 | 533,041 | 99.99% | 5,587 | $(0.4, 0.1)$ |
| **Yelp-Tampa** | 6,109 | 6,006 | 168,284 | 99.60% | 2,489 | $(0.6, 0.1)$ |
| **Yelp-New Orleans** | 8,055 | 4,579 | 184,296 | 99.61% | 2,127 | $(0.6, 0.1)$ |

### 2. Preprocess Data (10-Core Filtering & 8:2 Chronological Split)

```bash
# Amazon-Toys
python scripts/preprocess_data.py \
    --platform amazon \
    --review_path raw_data/Toys_and_Games.json.gz \
    --output_dir data/amazon_toys \
    --k_core 10 \
    --max_words 20

# Yelp-Tampa
python scripts/preprocess_data.py \
    --platform yelp \
    --review_path raw_data/yelp_academic_dataset_review.json \
    --business_path raw_data/yelp_academic_dataset_business.json \
    --city "Tampa" \
    --output_dir data/yelp_tampa \
    --k_core 10 \
    --max_words 20
```

### 3. Train & Evaluate

```bash
# ARTSS(GPT-3) on Amazon-Toys (default config)
python scripts/train.py --config configs/amazon_toys.yaml

# ARTSI(GPT-3) on Yelp-New Orleans
python scripts/train.py --config configs/yelp_new_orleans.yaml --sr_backbone iclrec

# ARTSS(GPT-2) on Amazon-Sports
python scripts/train.py --config configs/amazon_sports.yaml --lm_name gpt2
```

You can also run each stage separately:

```bash
# Stage 1 only (Pre-training SR + Self-Prompt Generator on l_s=100)
python scripts/train.py --config configs/amazon_toys.yaml --stage pretrain

# Stage 2 only (Alternating Prompt-Tuning on l_t=10 + Test Evaluation)
python scripts/train.py --config configs/amazon_toys.yaml --stage prompt_tune

# Evaluation only from an existing checkpoint
python scripts/train.py --config configs/amazon_toys.yaml --stage eval \
    --arts_ckpt checkpoints/amazon_toys/arts_best.pt
```

### 4. Key Hyper-Parameters (Section 4.5 & 4.9)

| Parameter | Default Value | Description |
| :--- | :---: | :--- |
| `max_seq_len` ($l_s$) | `100` | Maximum interaction sequence length during Stage-1 pre-training |
| `short_seq_len` ($l_t$) | `10` | Short recent interaction sequence length during Stage-2 prompt-tuning & inference |
| `max_exp_len` | `20` | Maximum BPE token length of generated explanations |
| `hidden_size` ($d$) | `768` | Embedding and Transformer hidden dimension for SR & Self-Prompt Generator |
| `sr_num_layers` / `sr_num_heads` | `2` / `1` | Transformer layers and attention heads for SR module |
| `pg_num_layers` / `pg_num_heads` | `2` / `1` | Transformer layers and attention heads for Self-Prompt Generator |
| `lr_sr` / `lr_pg` / `lr_eg` | `1e-3` / `1e-4` / `1e-4` | Learning rates for SR, Self-Prompt Generator, and Explanation Generator |
| `patience` | `10` | Early stopping patience (epochs) on validation set |
| `lambda_weight` ($\lambda$) | `0.4` (Amazon) / `0.6` (Yelp) | Multi-task loss trade-off weight (Eq. 22 & Eq. 23) |
| `gamma_weight` ($\gamma$) | `0.1` | Contrastive learning weight (Eq. 18 & Eq. 22) |

---

## Paper Results Summary

### Sequential Recommendation (Table 2)

| Dataset | Variant | HR@5 | HR@10 | HR@20 | NDCG@5 | NDCG@10 | NDCG@20 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon-Toys** | ARTSS(GPT-3) | 0.0290 | 0.0431 | 0.0621 | 0.0202 | 0.0249 | 0.0301 |
| **Amazon-Toys** | ARTSI(GPT-3) | **0.0299** | **0.0442** | **0.0635** | **0.0209** | **0.0257** | **0.0312** |
| **Amazon-Sports** | ARTSS(GPT-3) | 0.0341 | 0.0409 | 0.0472 | 0.0293 | 0.0307 | **0.0332** |
| **Amazon-Sports** | ARTSI(GPT-3) | **0.0348** | **0.0420** | **0.0484** | **0.0307** | **0.0313** | 0.0329 |
| **Yelp-Tampa** | ARTSS(GPT-3) | 0.1047 | 0.1431 | **0.2037** | 0.0820 | 0.0946 | 0.1104 |
| **Yelp-Tampa** | ARTSI(GPT-3) | **0.1060** | **0.1432** | 0.2007 | **0.0828** | **0.0980** | **0.1129** |
| **Yelp-New Orleans** | ARTSS(GPT-3) | 0.1007 | 0.1734 | 0.2319 | 0.0621 | 0.0818 | 0.1019 |
| **Yelp-New Orleans** | ARTSI(GPT-3) | **0.1025** | **0.1818** | **0.2407** | **0.0653** | **0.0932** | **0.1063** |

### Explanation Generation (Table 3, ARTSS(GPT-3))

| Dataset | FMR ↑ | FCR ↑ | DIV ↓ | R1-F ↑ | R2-F ↑ | BLEU-1 ↑ | BLEU-4 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amazon-Toys** | 0.13 | 0.34 | 0.95 | 28.182 | 8.327 | 20.409 | 4.571 |
| **Amazon-Sports** | 0.12 | 0.31 | 1.55 | 24.331 | 4.264 | 18.618 | 1.925 |
| **Yelp-Tampa** | 0.14 | 0.41 | 1.11 | 23.101 | 3.245 | 21.312 | 2.337 |
| **Yelp-New Orleans** | 0.15 | 0.41 | 0.91 | 24.258 | 4.009 | 22.239 | 2.824 |

---

## Citation

If you find this repository helpful for your research, please cite our ACM TOIS 2025 paper:

```bibtex
@article{liu2025arts,
  author    = {Zunlong Liu and Yang Xu and Gao Cong and Lei Zhu and Qinjun Qiu and Huaxiang Zhang},
  title     = {ARTS: A General and Efficient Multi-Task Self-Prompt Framework for Explainable Sequential Recommendation},
  journal   = {ACM Transactions on Information Systems},
  volume    = {43},
  number    = {3},
  articleno = {73},
  numpages  = {30},
  year      = {2025},
  month     = {mar},
  publisher = {ACM},
  doi       = {10.1145/3717833},
  url       = {https://doi.org/10.1145/3717833}
}
```

## License

This project is released under the [MIT License](LICENSE).
