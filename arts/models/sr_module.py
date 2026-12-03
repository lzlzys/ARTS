"""Sequential Recommendation Module backbones for ARTS (Section 3.3.1 & 4.4):

  - SASRecModule: Unidirectional Transformer sequential recommender (used in ARTSS).
  - ICLRecModule: Intent Contrastive Learning sequential recommender (used in ARTSI).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from arts.models.layers import TransformerBlock, apply_sequence_augmentations, build_causal_mask


class SASRecModule(nn.Module):
    """SASRec backbone supporting both full-sequence pre-training and prompt-enhanced tuning."""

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

        # Index 0 is reserved for padding
        self.item_embeddings = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        # +1 slot reserves space for the prepended user prompt token during prompt-tuning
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
        if self.item_embeddings.padding_idx is not None:
            with torch.no_grad():
                self.item_embeddings.weight[self.item_embeddings.padding_idx].fill_(0.0)
        nn.init.normal_(self.pos_embeddings.weight, mean=0.0, std=0.02)

    def get_item_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Lookup item embedding representations Z_theta(S^u) (Eq. 1 & Eq. 19)."""
        return self.item_embeddings(item_ids)

    def encode(
        self,
        item_ids: torch.Tensor,
        user_prompt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode user interaction sequence, optionally prepended with continuous user prompt p.

        Args:
            item_ids: LongTensor of shape (B, L), left-padded with 0.
            user_prompt: Optional FloatTensor of shape (B, D) or (B, 1, D) prepended as S^(0) = [p, v_1, ..., v_{l_t}].

        Returns:
            item_hidden: Contextualized representations at item positions, shape (B, L, D).
            user_repr: Latest preference representation u_o (last sequence position), shape (B, D).
        """
        batch_size, seq_len = item_ids.shape
        device = item_ids.device
        pad_mask = item_ids == 0  # (B, L)

        seq_emb = self.item_embeddings(item_ids)  # (B, L, D)

        prefix_len = 0
        if user_prompt is not None:
            if user_prompt.dim() == 2:
                user_prompt = user_prompt.unsqueeze(1)  # (B, 1, D)
            prefix_len = user_prompt.shape[1]
            x = torch.cat([user_prompt, seq_emb], dim=1)  # (B, prefix_len + L, D)
        else:
            x = seq_emb

        total_len = x.shape[1]
        positions = torch.arange(total_len, device=device).unsqueeze(0).expand(batch_size, total_len)
        x = self.emb_dropout(self.emb_layer_norm(x + self.pos_embeddings(positions)))

        attn_mask = build_causal_mask(pad_mask, prefix_len=prefix_len)
        for layer in self.layers:
            x = layer(x, attn_mask)
        x = self.final_norm(x)

        item_hidden = x[:, prefix_len:, :]  # (B, L, D)
        # Left-padded sequence: index -1 corresponds to the latest interaction v_{l_s} / v_{l_t}
        user_repr = item_hidden[:, -1, :]  # (B, D)
        return item_hidden, user_repr

    def compute_bpr_loss(
        self,
        item_hidden: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Pairwise BPR ranking loss following Eq. (3):
            L_SR = - sum log sigmoid(u_o^T v_pos - u_o^T v_neg).

        Supports both per-step targets (pos_ids shape (B, L)) and final-step targets (shape (B,)).
        """
        if pos_ids.dim() == 1:
            # Final-step prediction using u_o = item_hidden[:, -1, :]
            user_repr = item_hidden[:, -1, :]  # (B, D)
            pos_emb = self.item_embeddings(pos_ids)  # (B, D)
            pos_scores = (user_repr * pos_emb).sum(dim=-1)  # (B,)

            if neg_ids.dim() == 2:
                neg_emb = self.item_embeddings(neg_ids)  # (B, num_neg, D)
                neg_scores = torch.bmm(neg_emb, user_repr.unsqueeze(-1)).squeeze(-1)  # (B, num_neg)
                diff = pos_scores.unsqueeze(-1) - neg_scores
            else:
                neg_emb = self.item_embeddings(neg_ids)  # (B, D)
                neg_scores = (user_repr * neg_emb).sum(dim=-1)
                diff = pos_scores - neg_scores

            valid = (pos_ids != 0).float()
            loss = -F.logsigmoid(diff)
            if loss.dim() == 2:
                loss = loss.mean(dim=-1)
            return (loss * valid).sum() / valid.sum().clamp_min(1.0)

        # Autoregressive step-wise next-item BPR across all valid positions in the sequence
        pos_emb = self.item_embeddings(pos_ids)  # (B, L, D)
        pos_scores = (item_hidden * pos_emb).sum(dim=-1)  # (B, L)

        if neg_ids.dim() == 3:
            # Multiple negatives per step: (B, L, K)
            neg_emb = self.item_embeddings(neg_ids)  # (B, L, K, D)
            neg_scores = (item_hidden.unsqueeze(2) * neg_emb).sum(dim=-1)  # (B, L, K)
            diff = pos_scores.unsqueeze(-1) - neg_scores
            step_loss = -F.logsigmoid(diff).mean(dim=-1)  # (B, L)
        else:
            neg_emb = self.item_embeddings(neg_ids)  # (B, L, D)
            neg_scores = (item_hidden * neg_emb).sum(dim=-1)  # (B, L)
            step_loss = -F.logsigmoid(pos_scores - neg_scores)  # (B, L)

        valid = (pos_ids != 0).float()
        return (step_loss * valid).sum() / valid.sum().clamp_min(1.0)

    def predict_all_items(
        self,
        item_ids: torch.Tensor,
        user_prompt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score all items under the all-ranking protocol (Section 4.3)."""
        _, user_repr = self.encode(item_ids, user_prompt=user_prompt)  # (B, D)
        logits = torch.matmul(user_repr, self.item_embeddings.weight.T)  # (B, num_items + 1)
        logits[:, 0] = -1e9  # Exclude padding ID 0 from ranking
        return logits


class ICLRecModule(SASRecModule):
    """ICLRec backbone (Chen et al., WWW 2022) used for ARTSI(GPT-2) and ARTSI(GPT-3).

    Augments SASRec with K-Means latent user intent prototypes and dual contrastive learning
    (Sequence-level CL + Intent-level CL).
    """

    def __init__(
        self,
        num_items: int,
        hidden_size: int = 768,
        max_seq_len: int = 100,
        num_layers: int = 2,
        num_heads: int = 2,
        dropout: float = 0.2,
        num_intents: int = 256,
        intent_cl_weight: float = 0.1,
        seq_cl_weight: float = 0.1,
        cl_temperature: float = 0.2,
    ) -> None:
        super().__init__(
            num_items=num_items,
            hidden_size=hidden_size,
            max_seq_len=max_seq_len,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.num_intents = num_intents
        self.intent_cl_weight = intent_cl_weight
        self.seq_cl_weight = seq_cl_weight
        self.cl_temperature = cl_temperature

        # Intent cluster centroids updated via E-step K-Means clustering
        self.register_buffer(
            "intent_centroids",
            F.normalize(torch.randn(num_intents, hidden_size), dim=-1),
        )
        self.register_buffer("centroids_initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def update_intent_centroids(self, sequence_representations: torch.Tensor, max_iters: int = 20) -> None:
        """E-step: cluster user sequence representations into K intent prototypes."""
        reps = F.normalize(sequence_representations.detach().float(), dim=-1)
        n_samples = reps.shape[0]
        if n_samples == 0:
            return

        k = min(self.num_intents, n_samples)
        device = self.intent_centroids.device
        reps = reps.to(device)

        # Pure PyTorch cosine K-Means (avoids external FAISS dependency)
        perm = torch.randperm(n_samples, device=device)[:k]
        centroids = reps[perm].clone()

        for _ in range(max_iters):
            sims = torch.matmul(reps, centroids.T)  # (N, k)
            assignments = sims.argmax(dim=-1)
            new_centroids = torch.zeros_like(centroids)
            counts = torch.zeros(k, device=device, dtype=reps.dtype)
            new_centroids.index_add_(0, assignments, reps)
            counts.index_add_(0, assignments, torch.ones(n_samples, device=device, dtype=reps.dtype))

            non_empty = counts > 0
            new_centroids[non_empty] = F.normalize(
                new_centroids[non_empty] / counts[non_empty].unsqueeze(-1), dim=-1
            )
            new_centroids[~non_empty] = centroids[~non_empty]
            if torch.allclose(centroids, new_centroids, atol=1e-4):
                centroids = new_centroids
                break
            centroids = new_centroids

        if k < self.num_intents:
            pad_extra = F.normalize(torch.randn(self.num_intents - k, self.hidden_size, device=device), dim=-1)
            centroids = torch.cat([centroids, pad_extra], dim=0)

        self.intent_centroids.copy_(centroids)
        self.centroids_initialized.fill_(True)

    def _info_nce(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        logits = torch.matmul(z1, z2.T) / self.cl_temperature
        labels = torch.arange(z1.shape[0], device=z1.device)
        return F.cross_entropy(logits, labels)

    def compute_icl_aux_loss(
        self,
        item_ids: torch.Tensor,
        user_prompt: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.2,
        noise_std: float = 0.1,
    ) -> torch.Tensor:
        """M-step auxiliary loss: Sequence-level CL + Intent Prototype CL."""
        batch_size, seq_len = item_ids.shape
        if batch_size <= 1:
            return item_ids.new_tensor(0.0, dtype=torch.float32)

        pad_mask = item_ids == 0
        seq_emb = self.item_embeddings(item_ids)
        view1_emb, view2_emb = apply_sequence_augmentations(
            seq_emb, pad_mask, mask_ratio=mask_ratio, noise_std=noise_std
        )

        z1 = self._encode_from_embeds(view1_emb, pad_mask, user_prompt=user_prompt)
        z2 = self._encode_from_embeds(view2_emb, pad_mask, user_prompt=user_prompt)

        seq_cl_loss = 0.5 * (self._info_nce(z1, z2) + self._info_nce(z2, z1))

        intent_cl_loss = seq_cl_loss.new_tensor(0.0)
        if bool(self.centroids_initialized.item()):
            # Map each sequence view to its nearest intent centroid
            z1_norm = F.normalize(z1, dim=-1)
            z2_norm = F.normalize(z2, dim=-1)
            c_idx1 = torch.matmul(z1_norm, self.intent_centroids.T).argmax(dim=-1)
            c_idx2 = torch.matmul(z2_norm, self.intent_centroids.T).argmax(dim=-1)
            c1 = self.intent_centroids[c_idx1]
            c2 = self.intent_centroids[c_idx2]
            intent_cl_loss = 0.5 * (self._info_nce(z1, c2) + self._info_nce(z2, c1))

        return self.seq_cl_weight * seq_cl_loss + self.intent_cl_weight * intent_cl_loss

    def _encode_from_embeds(
        self,
        seq_emb: torch.Tensor,
        pad_mask: torch.Tensor,
        user_prompt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = seq_emb.shape[0]
        device = seq_emb.device
        prefix_len = 0
        if user_prompt is not None:
            if user_prompt.dim() == 2:
                user_prompt = user_prompt.unsqueeze(1)
            prefix_len = user_prompt.shape[1]
            x = torch.cat([user_prompt, seq_emb], dim=1)
        else:
            x = seq_emb

        total_len = x.shape[1]
        positions = torch.arange(total_len, device=device).unsqueeze(0).expand(batch_size, total_len)
        x = self.emb_dropout(self.emb_layer_norm(x + self.pos_embeddings(positions)))

        attn_mask = build_causal_mask(pad_mask, prefix_len=prefix_len)
        for layer in self.layers:
            x = layer(x, attn_mask)
        x = self.final_norm(x)
        return x[:, -1, :]


def build_sr_module(
    backbone: str,
    num_items: int,
    hidden_size: int = 768,
    max_seq_len: int = 100,
    num_layers: int = 2,
    num_heads: int = 1,
    dropout: float = 0.2,
    num_intents: int = 256,
    intent_cl_weight: float = 0.1,
    seq_cl_weight: float = 0.1,
    cl_temperature: float = 0.2,
) -> SASRecModule:
    """Factory to instantiate SASRec (ARTSS) or ICLRec (ARTSI)."""
    if backbone == "sasrec":
        return SASRecModule(
            num_items=num_items,
            hidden_size=hidden_size,
            max_seq_len=max_seq_len,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
    if backbone == "iclrec":
        return ICLRecModule(
            num_items=num_items,
            hidden_size=hidden_size,
            max_seq_len=max_seq_len,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            num_intents=num_intents,
            intent_cl_weight=intent_cl_weight,
            seq_cl_weight=seq_cl_weight,
            cl_temperature=cl_temperature,
        )
    raise ValueError(f"Unsupported sequential recommendation backbone: {backbone}")
