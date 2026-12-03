"""Self-Prompt Generator for ARTS (Sections 3.3.3 & 3.3.4, Eq. 4-18).

Transforms a user's interaction sequence into a personalized continuous prompt vector p
(via a prepended learnable <CLS> token over a Transformer encoder) and enhances prompt
personalization using dual-view Contrastive Learning (Dropout + Noise).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from arts.models.layers import (
    TransformerBlock,
    apply_sequence_augmentations,
    build_prefix_cls_causal_mask,
)


class SelfPromptGenerator(nn.Module):
    """Transformer-based Self-Prompt Generator with MF pre-training head and Prompt CL."""

    def __init__(
        self,
        num_items: int,
        hidden_size: int = 768,
        max_seq_len: int = 100,
        num_layers: int = 2,
        num_heads: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len

        # Random item embedding table f_theta used during PG pre-training (Eq. 4)
        self.item_embeddings = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        # MF output item matrix N in R^{|V| x d} (Eq. 13)
        self.mf_item_embeddings = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)

        # Learnable <CLS> token embedding (Eq. 5)
        self.cls_token = nn.Parameter(torch.empty(1, 1, hidden_size))
        # Learnable positional embedding matrix P in R^{(l_s + 1) x d} (Eq. 5)
        self.pos_embeddings = nn.Embedding(max_seq_len + 1, hidden_size)

        self.emb_layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.emb_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [TransformerBlock(hidden_size, num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_size, eps=1e-12)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.item_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.mf_item_embeddings.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_embeddings.weight[0].fill_(0.0)
            self.mf_item_embeddings.weight[0].fill_(0.0)
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embeddings.weight, mean=0.0, std=0.02)

    def forward_from_embeddings(
        self,
        seq_embeds: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run Self-Prompt Generator on pre-looked-up sequence embeddings (Eq. 5-12 & Eq. 19).

        Args:
            seq_embeds: FloatTensor of shape (B, L, D).
            pad_mask: BoolTensor of shape (B, L), True where item_id == 0 (padding).

        Returns:
            user_prompt: Continuous user-specific prompt p (<CLS> state), shape (B, D).
            item_hidden: Output item representations F^n_{1..L}, shape (B, L, D).
        """
        batch_size, seq_len, _ = seq_embeds.shape
        device = seq_embeds.device

        # Prepend learnable <CLS> token: [cls, h_1, ..., h_L]
        cls_tokens = self.cls_token.expand(batch_size, 1, -1)
        x = torch.cat([cls_tokens, seq_embeds], dim=1)  # (B, L + 1, D)

        # Eq. (5): M = [cls + P_1, h_1 + P_2, ..., h_L + P_{L+1}]
        positions = torch.arange(seq_len + 1, device=device).unsqueeze(0).expand(batch_size, seq_len + 1)
        x = self.emb_dropout(self.emb_layer_norm(x + self.pos_embeddings(positions)))

        attn_mask = build_prefix_cls_causal_mask(pad_mask)
        for layer in self.layers:
            x = layer(x, attn_mask)
        x = self.final_norm(x)

        user_prompt = x[:, 0, :]   # p: (B, D)
        item_hidden = x[:, 1:, :]  # F^n: (B, L, D)
        return user_prompt, item_hidden

    def forward(self, item_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lookup item embeddings from PG's own table and generate (user_prompt, item_hidden)."""
        pad_mask = item_ids == 0
        seq_embeds = self.item_embeddings(item_ids)
        return self.forward_from_embeddings(seq_embeds, pad_mask)

    def compute_predict_loss(
        self,
        item_hidden: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Pre-training MF next-item cross-entropy loss following Eq. (13)-(14):
            r_{v, t} = F^n_t N_v^T
            L_{PG_predict} = - sum [ log sigma(r_{v_{t+1}, t}) + sum_{j not in S^u} log(1 - sigma(r_{j, t})) ].
        """
        pos_emb = self.mf_item_embeddings(pos_ids)  # (B, L, D)
        pos_logits = (item_hidden * pos_emb).sum(dim=-1)  # (B, L)
        pos_loss = F.binary_cross_entropy_with_logits(
            pos_logits, torch.ones_like(pos_logits), reduction="none"
        )

        if neg_ids.dim() == 3:
            # Multiple negative items per step: (B, L, K)
            neg_emb = self.mf_item_embeddings(neg_ids)  # (B, L, K, D)
            neg_logits = (item_hidden.unsqueeze(2) * neg_emb).sum(dim=-1)  # (B, L, K)
            neg_loss = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits), reduction="none"
            ).sum(dim=-1)  # Eq. (14) sums over sampled negatives
        else:
            neg_emb = self.mf_item_embeddings(neg_ids)  # (B, L, D)
            neg_logits = (item_hidden * neg_emb).sum(dim=-1)
            neg_loss = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits), reduction="none"
            )

        valid = (pos_ids != 0).float()
        total_step_loss = (pos_loss + neg_loss) * valid
        return total_step_loss.sum() / valid.sum().clamp_min(1.0)

    def compute_prompt_cl_loss(
        self,
        seq_embeds: torch.Tensor,
        pad_mask: torch.Tensor,
        orig_prompt: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.2,
        noise_std: float = 0.1,
        temperature: float = 0.2,
    ) -> torch.Tensor:
        """Personalized Prompt Contrastive Learning loss following Eq. (15)-(17).

        Positive pairs: (p_O^u, p_R^u) and (p_O^u, p_D^u).
        Negative pairs: (p_O^u, p_R^{u'}) and (p_O^u, p_D^{u'}) for other users u' in the batch.
        """
        batch_size = seq_embeds.shape[0]
        if batch_size <= 1:
            return seq_embeds.new_tensor(0.0)

        if orig_prompt is None:
            orig_prompt, _ = self.forward_from_embeddings(seq_embeds, pad_mask)

        # Eq. (15)-(16): augmented views via Dropout (random masking) and Noise
        view_d_emb, view_r_emb = apply_sequence_augmentations(
            seq_embeds, pad_mask, mask_ratio=mask_ratio, noise_std=noise_std
        )
        prompt_d, _ = self.forward_from_embeddings(view_d_emb, pad_mask)
        prompt_r, _ = self.forward_from_embeddings(view_r_emb, pad_mask)

        p_o = F.normalize(orig_prompt, dim=-1)
        p_r = F.normalize(prompt_r, dim=-1)
        p_d = F.normalize(prompt_d, dim=-1)

        labels = torch.arange(batch_size, device=seq_embeds.device)
        # Eq. (17): cosine similarity InfoNCE loss for both augmented views
        logits_r = torch.matmul(p_o, p_r.T) / temperature
        logits_d = torch.matmul(p_o, p_d.T) / temperature

        loss_cl = F.cross_entropy(logits_r, labels) + F.cross_entropy(logits_d, labels)
        return loss_cl

    def compute_pretrain_loss(
        self,
        item_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        gamma: float = 0.1,
        mask_ratio: float = 0.2,
        noise_std: float = 0.1,
        temperature: float = 0.2,
    ) -> Dict[str, torch.Tensor]:
        """Full pre-training loss for Self-Prompt Generator (Eq. 18):
            L_PG = L_{PG_predict} + gamma * L_CL.
        """
        pad_mask = item_ids == 0
        seq_embeds = self.item_embeddings(item_ids)
        user_prompt, item_hidden = self.forward_from_embeddings(seq_embeds, pad_mask)

        loss_predict = self.compute_predict_loss(item_hidden, pos_ids, neg_ids)
        if gamma > 0.0:
            loss_cl = self.compute_prompt_cl_loss(
                seq_embeds=seq_embeds,
                pad_mask=pad_mask,
                orig_prompt=user_prompt,
                mask_ratio=mask_ratio,
                noise_std=noise_std,
                temperature=temperature,
            )
        else:
            loss_cl = loss_predict.new_tensor(0.0)

        total_loss = loss_predict + gamma * loss_cl
        return {
            "loss": total_loss,
            "loss_pg_predict": loss_predict.detach(),
            "loss_cl": loss_cl.detach(),
        }

    def predict_all_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Predict next-item scores for validation during PG pre-training."""
        _, item_hidden = self.forward(item_ids)
        last_repr = item_hidden[:, -1, :]
        logits = torch.matmul(last_repr, self.mf_item_embeddings.weight.T)
        logits[:, 0] = -1e9
        return logits
