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
