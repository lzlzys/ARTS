# ARTS: 面向可解释序列推荐的通用高效多任务自提示框架

[![ACM TOIS 2025](https://img.shields.io/badge/ACM%20TOIS-2025-blue.svg)](https://doi.org/10.1145/3717833)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-brightgreen.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | 简体中文

本仓库为 ACM TOIS 2025 论文的 PyTorch 实现：

> **ARTS: A General and Efficient Multi-Task Self-Prompt Framework for Explainable Sequential Recommendation**  
> Zunlong Liu, Yang Xu\*, Gao Cong, Lei Zhu, Qinjun Qiu, and Huaxiang Zhang  
> *ACM Transactions on Information Systems (TOIS)*, Vol. 43, No. 3, Article 73, March 2025, 30 pages.  
> DOI: [10.1145/3717833](https://doi.org/10.1145/3717833)

---

## 框架简介

**ARTS** 提出了一种通用且高效的多任务自提示框架，能够同步生成精准的序列推荐结果与自然语言推荐解释，并有效缓解多任务联合优化困难与长序列推理开销过大的问题：

1. **自提示生成器（Self-Prompt Generator，`arts/models/prompt_generator.py`）**：基于 Transformer 编码器并在序列首位拼接可学习 `<CLS>` 令牌，在预训练阶段提取用户长期全局兴趣，在提示微调阶段通过双视图对比学习（`Dropout` 随机掩码 + `Noise` 随机噪声）融合短期动态偏好，生成个性化连续提示向量 $\mathbf{p}$。
2. **短序列输入策略（$l_s = 100 \rightarrow l_t = 10$）**：在提示微调和在线推理阶段，序列推荐模块仅需输入 `[\mathbf{p}, v_1, ..., v_{10}]` 短序列；解释生成模块仅需输入 **3 个连续提示令牌** $[\mathbf{u}, \mathbf{p}, \mathbf{i}]$，在保证精度提升的同时显著降低时间和显存开销。
3. **两阶段“预训练 + 交替多任务提示微调”策略（`arts/trainers/`）**：
   - **第一阶段（预训练）**：在完整历史序列（$l_s = 100$）上分别预训练序列推荐模块（支持 `SASRec` 和 `ICLRec`）与自提示生成器。
   - **第二阶段（交替提示微调）**：以自提示生成器作为共享知识桥梁，在短序列（$l_t = 10$）上交替优化 **Group A**（序列推荐模块 + 自提示生成器，$\mathcal{L}_{SR\_PG} = \lambda \mathcal{L}_{SR} + \gamma \mathcal{L}_{CL}$）与 **Group B**（解释生成模块 + 自提示生成器，$\mathcal{L}_{EG\_PG} = (1 - \lambda)\mathcal{L}_{EG}$）。

### 支持的模型变体

| 变体名称 | 序列推荐骨干（`--sr_backbone`） | 解释生成骨干（`--lm_name`） |
| :--- | :--- | :--- |
| **ARTSS(GPT-2)** | `sasrec` | `gpt2` |
| **ARTSS(GPT-3)** | `sasrec` | `TurkuNLP/gpt3-finnish-small` |
| **ARTSI(GPT-2)** | `iclrec` | `gpt2` |
| **ARTSI(GPT-3)** | `iclrec` | `TurkuNLP/gpt3-finnish-small` |

---

## 环境安装

```bash
git clone https://github.com/lzlzys/ARTS.git
cd ARTS

conda create -n arts python=3.10 -y
conda activate arts
pip install -r requirements.txt
```

---

## 快速上手（Demo 演示数据）

无需提前下载原始大数据集，使用内置合成数据即可端到端跑通完整流程（数据生成 → 第一阶段预训练 → 第二阶段交替提示微调 → 全量指标评估 → 在线推理）：

```bash
# 1. 生成轻量级合成演示数据集
python scripts/generate_demo_data.py --output_dir data/demo

# 2. 运行两阶段训练与测试集评估
python scripts/train.py --config configs/demo.yaml

# 3. 运行在线同步推荐 + 解释生成推理
python scripts/inference.py \
    --checkpoint checkpoints/demo/arts_best.pt \
    --data_dir data/demo \
    --num_examples 5 \
    --top_k 5
```

---

## 在论文真实数据集上运行

### 1. 数据预处理（10-core 过滤与 8:2 时序划分）

原始数据下载地址：
- **Amazon-Toys / Amazon-Sports**：[Amazon Review Data](https://jmcauley.ucsd.edu/data/amazon/)
- **Yelp-Tampa / Yelp-New Orleans**：[Yelp Open Dataset](https://www.yelp.com/dataset)

```bash
# 预处理 Amazon-Toys
python scripts/preprocess_data.py \
    --platform amazon \
    --review_path raw_data/Toys_and_Games.json.gz \
    --output_dir data/amazon_toys \
    --k_core 10 \
    --max_words 20

# 预处理 Yelp-Tampa
python scripts/preprocess_data.py \
    --platform yelp \
    --review_path raw_data/yelp_academic_dataset_review.json \
    --business_path raw_data/yelp_academic_dataset_business.json \
    --city "Tampa" \
    --output_dir data/yelp_tampa \
    --k_core 10 \
    --max_words 20
```

### 2. 启动训练与评估

```bash
# Amazon-Toys（默认 ARTSS(GPT-3)，λ=0.4, γ=0.1）
python scripts/train.py --config configs/amazon_toys.yaml

# Yelp-New Orleans（切换为 ARTSI(GPT-3)，λ=0.6, γ=0.1）
python scripts/train.py --config configs/yelp_new_orleans.yaml --sr_backbone iclrec

# Amazon-Sports（切换为 GPT-2）
python scripts/train.py --config configs/amazon_sports.yaml --lm_name gpt2
```

支持按阶段单独运行：

```bash
# 仅运行第一阶段预训练
python scripts/train.py --config configs/amazon_toys.yaml --stage pretrain

# 从已有预训练权重启动第二阶段交替提示微调并评估
python scripts/train.py --config configs/amazon_toys.yaml --stage prompt_tune

# 仅加载已训练权重在测试集上评估
python scripts/train.py --config configs/amazon_toys.yaml --stage eval \
    --arts_ckpt checkpoints/amazon_toys/arts_best.pt
```

---

## 论文引用

如果本代码对您的研究有所帮助，欢迎引用我们的论文：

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

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
