"""Core Transformer layers, attention masks, and sequence augmentations for ARTS."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention following Eq. (6)-(11) of the ARTS paper."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.2) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})."
            )
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.w_q = nn.Linear(hidden_size, hidden_size)
        self.w_k = nn.Linear(hidden_size, hidden_size)
        self.w_v = nn.Linear(hidden_size, hidden_size)
        self.w_o = nn.Linear(hidden_size, hidden_size)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, L, D).
            attn_mask: Additive attention mask of shape (B, 1, L, L) or (1, 1, L, L),
                with 0.0 for allowed positions and -inf (or large negative) for masked positions.
        Returns:
            Tensor of shape (B, L, D).
        """
        batch_size, seq_len, _ = x.shape

        # Eq. (9): Q = M W^Q, K = M W^K, V = M W^V
        q = self.w_q(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Eq. (6): A_{l, p} = (Q K^T) / sqrt(d_k) + Mask
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + attn_mask

        # Eq. (7)-(8): B_{l, p} = softmax(A_{l, p}), Z_{l, p} = B_{l, p} V
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        context = torch.matmul(attn_weights, v)

        # Eq. (11): Z^l = Concat(z^1, ..., z^c) W^O
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        projected = self.w_o(context)

        # Eq. (12): Residual + LayerNorm + Dropout
        return self.layer_norm(x + self.out_dropout(projected))


class PointWiseFeedForward(nn.Module):
    """Position-wise feed-forward sub-layer with residual connection and LayerNorm."""

    def __init__(self, hidden_size: int, dropout: float = 0.2, ffn_mult: int = 4) -> None:
        super().__init__()
        inner_dim = hidden_size * ffn_mult
        self.fc1 = nn.Linear(hidden_size, inner_dim)
        self.fc2 = nn.Linear(inner_dim, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.dropout(F.gelu(self.fc1(x))))
        return self.layer_norm(x + self.dropout(h))


class TransformerBlock(nn.Module):
    """Single Transformer block comprising multi-head self-attention and FFN."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.attention = MultiHeadSelfAttention(hidden_size, num_heads, dropout=dropout)
        self.ffn = PointWiseFeedForward(hidden_size, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = self.attention(x, attn_mask)
        x = self.ffn(x)
        return x


def build_causal_mask(
    pad_mask: torch.Tensor,
    prefix_len: int = 0,
) -> torch.Tensor:
    """Build additive autoregressive causal mask for SR Module (SASRec / ICLRec).

    Args:
        pad_mask: Boolean tensor of shape (B, L_items), True where item_id == 0 (padding).
        prefix_len: Number of prepended continuous prompt tokens (0 in pre-training, 1 in prompt-tuning).

    Returns:
        Additive float mask of shape (B, 1, L_total, L_total) with 0.0 (attend) / -1e9 (masked).
    """
    batch_size, item_len = pad_mask.shape
    total_len = prefix_len + item_len
    device = pad_mask.device

    # Lower-triangular causal constraint: position i attends to j <= i
    causal = torch.tril(torch.ones((total_len, total_len), dtype=torch.bool, device=device))

    # Valid key positions: prefix tokens are always valid; item tokens are valid when not padded
    if prefix_len > 0:
        prefix_valid = torch.ones((batch_size, prefix_len), dtype=torch.bool, device=device)
        key_valid = torch.cat([prefix_valid, ~pad_mask], dim=1)  # (B, L_total)
    else:
        key_valid = ~pad_mask  # (B, L_total)

    allow = causal.unsqueeze(0) & key_valid.unsqueeze(1)  # (B, L_total, L_total)

    # Ensure diagonal is always allowed so padded query rows never yield NaN in softmax
    eye = torch.eye(total_len, dtype=torch.bool, device=device).unsqueeze(0)
    allow = allow | eye

    mask = torch.zeros((batch_size, total_len, total_len), dtype=torch.float32, device=device)
    mask = mask.masked_fill(~allow, -1e9)
    return mask.unsqueeze(1)


def build_prefix_cls_causal_mask(item_pad_mask: torch.Tensor) -> torch.Tensor:
    """Build attention mask for the Self-Prompt Generator with prepended <CLS> token.

    Design rationale (Section 3.3.3, Eq. 5-10):
      - Position 0 (<CLS>) attends to itself AND all non-padding item tokens 1..L so that
        the <CLS> output vector p genuinely aggregates the user's global sequence semantics.
      - Item positions i >= 1 attend causally only to preceding non-padding item positions
        1 <= j <= i (blocking column 0 / <CLS>) so multi-layer Transformer blocks cannot
        leak future items through <CLS> during autoregressive pre-training (Eq. 14).

    Args:
        item_pad_mask: Boolean tensor of shape (B, L_items), True where item_id == 0 (padding).

    Returns:
        Additive float mask of shape (B, 1, L_items + 1, L_items + 1).
    """
    batch_size, item_len = item_pad_mask.shape
    total_len = item_len + 1
    device = item_pad_mask.device

    # Start with standard lower-triangular causal mask on items (indices 1..L)
    allow = torch.zeros((batch_size, total_len, total_len), dtype=torch.bool, device=device)

    valid_items = ~item_pad_mask  # (B, L_items)

    # Row 0 (<CLS>): attends to <CLS> itself and every non-padding item in the sequence
    allow[:, 0, 0] = True
    allow[:, 0, 1:] = valid_items

    # Rows 1..L (items): strictly causal over non-padding items 1..i (no access to future items or <CLS>)
    item_causal = torch.tril(torch.ones((item_len, item_len), dtype=torch.bool, device=device))
    allow[:, 1:, 1:] = item_causal.unsqueeze(0) & valid_items.unsqueeze(1)

    # Diagonal always allowed to guarantee finite softmax for padding queries
    eye = torch.eye(total_len, dtype=torch.bool, device=device).unsqueeze(0)
    allow = allow | eye

    mask = torch.zeros((batch_size, total_len, total_len), dtype=torch.float32, device=device)
    mask = mask.masked_fill(~allow, -1e9)
    return mask.unsqueeze(1)


def apply_sequence_augmentations(
    seq_embeds: torch.Tensor,
    pad_mask: torch.Tensor,
    mask_ratio: float = 0.2,
    noise_std: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate two augmented sequence views for Prompt Contrastive Learning (Section 3.3.4, Fig. 1).

    View 1 (Dropout / Random Masking): randomly masks `mask_ratio` of valid item embeddings.
    View 2 (Noise): perturbs valid item embeddings with zero-mean Gaussian noise.

    Args:
        seq_embeds: Tensor of shape (B, L, D).
        pad_mask: Boolean tensor of shape (B, L), True where padded.
        mask_ratio: Probability of masking an item position.
        noise_std: Standard deviation of additive Gaussian noise.

    Returns:
        Tuple (view_dropout, view_noise), each of shape (B, L, D).
    """
    valid_float = (~pad_mask).unsqueeze(-1).to(seq_embeds.dtype)

    # View 1: Random masking / token-level dropout
    if mask_ratio > 0.0:
        keep_prob = 1.0 - mask_ratio
        rand_keep = (torch.rand(seq_embeds.shape[:2], device=seq_embeds.device) < keep_prob).unsqueeze(-1)
        # Ensure at least one valid position remains unmasked per sequence when possible
        view_dropout = seq_embeds * rand_keep.to(seq_embeds.dtype) * valid_float
    else:
        view_dropout = seq_embeds * valid_float

    # View 2: Random Gaussian noise injection
    if noise_std > 0.0:
        noise = torch.randn_like(seq_embeds) * noise_std
        view_noise = (seq_embeds + noise) * valid_float
    else:
        view_noise = seq_embeds * valid_float

    return view_dropout, view_noise
