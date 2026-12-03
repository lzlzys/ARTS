"""ARTS Multi-Task Self-Prompt Framework (Sections 3.2-3.5).

Integrates three collaborative modules:
  1. Sequential Recommendation Module (SASRec or ICLRec)
  2. Self-Prompt Generator (shared module generating personalized continuous prompts p)
  3. Explanation Generator (GPT-2 / GPT-3 conditioned on compact 3-token prompts [u, p, i])
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from arts.config import ARTSConfig
from arts.models.explanation_generator import ExplanationGenerator
from arts.models.prompt_generator import SelfPromptGenerator
from arts.models.sr_module import ICLRecModule, SASRecModule, build_sr_module


class ARTSModel(nn.Module):
    """Multi-task ARTS framework for simultaneous sequential recommendation and explanation."""

    def __init__(
        self,
        config: ARTSConfig,
        lm_model: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.config = config

        # 1. Sequential Recommendation Module (SASRec for ARTSS, ICLRec for ARTSI)
        self.sr_module: SASRecModule = build_sr_module(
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

        # 2. Shared Self-Prompt Generator
        self.prompt_generator = SelfPromptGenerator(
            num_items=config.num_items,
            hidden_size=config.hidden_size,
            max_seq_len=config.max_seq_len,
            num_layers=config.pg_num_layers,
            num_heads=config.pg_num_heads,
            dropout=config.dropout,
        )

        # 3. Explanation Generator (GPT-2 or GPT-3)
        self.explanation_generator = ExplanationGenerator(
            num_users=config.num_users,
            hidden_size=config.hidden_size,
            lm_name=config.lm_name,
            lm_model=lm_model,
        )

    def load_pretrained_components(
        self,
        sr_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        pg_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """Load Stage-1 pre-trained SR module and Self-Prompt Generator weights."""
        if sr_state_dict is not None:
            self.sr_module.load_state_dict(sr_state_dict, strict=False)
        if pg_state_dict is not None:
            self.prompt_generator.load_state_dict(pg_state_dict, strict=False)

    def generate_user_prompt(
        self,
        short_seq_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate continuous user prompt p from short recent sequence S^u_{short} (Eq. 19).

        Uses the pre-trained SR module's item embeddings Z_theta(S^u_{short}) as input to the
        pre-trained Self-Prompt Generator.
        """
        pad_mask = short_seq_ids == 0
        seq_embeds = self.sr_module.get_item_embedding(short_seq_ids)
        user_prompt, _ = self.prompt_generator.forward_from_embeddings(seq_embeds, pad_mask)
        return user_prompt, seq_embeds, pad_mask

    def compute_group_a_loss(
        self,
        short_seq_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        neg_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Group A alternating objective (Eq. 22):
            L_{SR_PG} = lambda * L_SR + gamma * L_CL.
        """
        user_prompt, seq_embeds, pad_mask = self.generate_user_prompt(short_seq_ids)

        item_hidden, _ = self.sr_module.encode(short_seq_ids, user_prompt=user_prompt)
        loss_sr = self.sr_module.compute_bpr_loss(item_hidden, pos_ids, neg_ids)

        if isinstance(self.sr_module, ICLRecModule):
            loss_sr = loss_sr + self.sr_module.compute_icl_aux_loss(
                short_seq_ids,
                user_prompt=user_prompt,
                mask_ratio=self.config.mask_ratio,
                noise_std=self.config.noise_std,
            )

        if self.config.gamma_weight > 0.0:
            loss_cl = self.prompt_generator.compute_prompt_cl_loss(
                seq_embeds=seq_embeds,
                pad_mask=pad_mask,
                orig_prompt=user_prompt,
                mask_ratio=self.config.mask_ratio,
                noise_std=self.config.noise_std,
                temperature=self.config.cl_temperature,
            )
        else:
            loss_cl = loss_sr.new_tensor(0.0)

        total_loss = self.config.lambda_weight * loss_sr + self.config.gamma_weight * loss_cl
        return {
            "loss": total_loss,
            "loss_sr": loss_sr.detach(),
            "loss_cl": loss_cl.detach(),
        }

    def compute_group_b_loss(
        self,
        short_seq_ids: torch.Tensor,
        user_ids: torch.Tensor,
        target_item_ids: torch.Tensor,
        exp_input_ids: torch.Tensor,
        exp_attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Group B alternating objective (Eq. 23):
            L_{EG_PG} = (1 - lambda) * L_EG.
        """
        user_prompt, _, _ = self.generate_user_prompt(short_seq_ids)
        item_embed = self.sr_module.get_item_embedding(target_item_ids)

        loss_eg = self.explanation_generator(
            user_ids=user_ids,
            item_embed=item_embed,
            exp_input_ids=exp_input_ids,
            exp_attention_mask=exp_attention_mask,
            user_prompt=user_prompt,
        )

        total_loss = (1.0 - self.config.lambda_weight) * loss_eg
        return {
            "loss": total_loss,
            "loss_eg": loss_eg.detach(),
        }

    @torch.no_grad()
    def predict_next_items(self, short_seq_ids: torch.Tensor) -> torch.Tensor:
        """All-ranking item scores using only the short sequence S^u_{short} and prompt p."""
        user_prompt, _, _ = self.generate_user_prompt(short_seq_ids)
        return self.sr_module.predict_all_items(short_seq_ids, user_prompt=user_prompt)

    @torch.no_grad()
    def generate_explanations(
        self,
        short_seq_ids: torch.Tensor,
        user_ids: torch.Tensor,
        target_item_ids: torch.Tensor,
        tokenizer: PreTrainedTokenizerBase,
        max_new_tokens: Optional[int] = None,
    ) -> List[str]:
        """Generate natural language explanations from the 3-token prompt [u, p, i]."""
        user_prompt, _, _ = self.generate_user_prompt(short_seq_ids)
        item_embed = self.sr_module.get_item_embedding(target_item_ids)
        return self.explanation_generator.generate(
            user_ids=user_ids,
            item_embed=item_embed,
            tokenizer=tokenizer,
            user_prompt=user_prompt,
            max_new_tokens=max_new_tokens or self.config.max_exp_len,
        )

    @torch.no_grad()
    def recommend_and_explain(
        self,
        short_seq_ids: torch.Tensor,
        user_ids: torch.Tensor,
        tokenizer: PreTrainedTokenizerBase,
        top_k: int = 5,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[str]]:
        """Online synchronous inference: predict Top-K items and generate an explanation for Top-1."""
        scores = self.predict_next_items(short_seq_ids)
        topk_items = torch.topk(scores, k=top_k, dim=-1).indices
        explanations = self.generate_explanations(
            short_seq_ids=short_seq_ids,
            user_ids=user_ids,
            target_item_ids=topk_items[:, 0],
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
        )
        return topk_items, explanations
