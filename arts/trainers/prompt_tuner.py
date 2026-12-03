"""Stage-2 Alternating Multi-Task Prompt-Tuning Engine for ARTS (Sections 3.4-3.5 & Figure 1(b)).

Alternates optimization between two groups sharing the Self-Prompt Generator on short recent
interaction sequences (l_t = 10):
  - Group A (SR Module + Self-Prompt Generator): L_{SR_PG} = lambda * L_SR + gamma * L_CL  (Eq. 22)
  - Group B (Explanation Generator + Self-Prompt Generator): L_{EG_PG} = (1 - lambda) * L_EG (Eq. 23)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase

from arts.config import ARTSConfig
from arts.models.arts_framework import ARTSModel
from arts.models.sr_module import ICLRecModule
from arts.utils.metrics import compute_rec_metrics, evaluate_explanations


class ARTSPromptTuner:
    """Alternating prompt-tuning trainer and full multi-task evaluator for ARTS."""

    def __init__(
        self,
        model: ARTSModel,
        tokenizer: PreTrainedTokenizerBase,
        config: ARTSConfig,
        device: torch.device,
        logger: logging.Logger,
    ) -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.logger = logger
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Group A optimizer: SR Module (lr_sr=0.001) + Self-Prompt Generator (lr_pg=0.0001)
        self.opt_group_a = torch.optim.Adam(
            [
                {"params": self.model.sr_module.parameters(), "lr": config.lr_sr},
                {"params": self.model.prompt_generator.parameters(), "lr": config.lr_pg},
            ],
            weight_decay=config.weight_decay,
        )

        # Group B optimizer: Explanation Generator (lr_eg=0.0001) + Self-Prompt Generator (lr_pg=0.0001)
        # + shared item embeddings from SR module (Section 3.4)
        self.opt_group_b = torch.optim.Adam(
            [
                {"params": self.model.explanation_generator.parameters(), "lr": config.lr_eg},
                {"params": self.model.prompt_generator.parameters(), "lr": config.lr_pg},
                {"params": self.model.sr_module.item_embeddings.parameters(), "lr": config.lr_eg},
            ],
            weight_decay=config.weight_decay,
        )

    @torch.no_grad()
    def _refresh_icl_centroids_prompt_tuning(self, train_loader: DataLoader) -> None:
        if not isinstance(self.model.sr_module, ICLRecModule):
            return
        self.model.eval()
        reps: List[torch.Tensor] = []
        for batch in train_loader:
            short_seq = batch["short_seq_ids"].to(self.device)
            user_prompt, _, _ = self.model.generate_user_prompt(short_seq)
            _, user_repr = self.model.sr_module.encode(short_seq, user_prompt=user_prompt)
            reps.append(user_repr.detach())
        if reps:
            self.model.sr_module.update_intent_centroids(torch.cat(reps, dim=0))

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Path:
        """Run Stage-2 alternating multi-task prompt-tuning with early stopping."""
        best_score = -1.0
        no_improve = 0
        best_ckpt = self.output_dir / "arts_best.pt"

        self.logger.info(
            "Starting Stage-2 Alternating Prompt-Tuning for up to %d epochs "
            "(l_t=%d, lambda=%.2f, gamma=%.4f, lr_sr=%.5f, lr_pg=%.5f, lr_eg=%.5f).",
            self.config.prompt_tune_epochs,
            self.config.short_seq_len,
            self.config.lambda_weight,
            self.config.gamma_weight,
            self.config.lr_sr,
            self.config.lr_pg,
            self.config.lr_eg,
        )

        for epoch in range(1, self.config.prompt_tune_epochs + 1):
            self._refresh_icl_centroids_prompt_tuning(train_loader)

            self.model.train()
            sum_sr = 0.0
            sum_cl = 0.0
            sum_eg = 0.0
            num_steps = 0

            pbar = tqdm(train_loader, desc=f"[Prompt-Tuning] Epoch {epoch}", leave=False)
            for batch in pbar:
                short_seq_ids = batch["short_seq_ids"].to(self.device)
                pos_ids = batch["pos_ids"].to(self.device)
                neg_ids = batch["neg_ids"].to(self.device)
                user_ids = batch["user_id"].to(self.device)
                target_item_ids = batch["target_item_id"].to(self.device)
                exp_input_ids = batch["exp_input_ids"].to(self.device)
                exp_attention_mask = batch["exp_attention_mask"].to(self.device)

                # --- Step A: Optimize Group A (SR Module + Self-Prompt Generator), Eq. (22) ---
                self.opt_group_a.zero_grad()
                out_a = self.model.compute_group_a_loss(
                    short_seq_ids=short_seq_ids,
                    pos_ids=pos_ids,
                    neg_ids=neg_ids,
                )
                out_a["loss"].backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.sr_module.parameters())
                    + list(self.model.prompt_generator.parameters()),
                    self.config.max_grad_norm,
                )
                self.opt_group_a.step()

                # --- Step B: Optimize Group B (Explanation Generator + Self-Prompt Generator), Eq. (23) ---
                self.opt_group_b.zero_grad()
                out_b = self.model.compute_group_b_loss(
                    short_seq_ids=short_seq_ids,
                    user_ids=user_ids,
                    target_item_ids=target_item_ids,
                    exp_input_ids=exp_input_ids,
                    exp_attention_mask=exp_attention_mask,
                )
                out_b["loss"].backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.explanation_generator.parameters())
                    + list(self.model.prompt_generator.parameters())
                    + list(self.model.sr_module.item_embeddings.parameters()),
                    self.config.max_grad_norm,
                )
                self.opt_group_b.step()

                sum_sr += float(out_a["loss_sr"].item())
                sum_cl += float(out_a["loss_cl"].item())
                sum_eg += float(out_b["loss_eg"].item())
                num_steps += 1
                pbar.set_postfix(
                    sr=f"{sum_sr / num_steps:.3f}",
                    cl=f"{sum_cl / num_steps:.3f}",
                    eg=f"{sum_eg / num_steps:.3f}",
                )

            val_rec = self.evaluate_recommendation(val_loader)
            monitor = val_rec["NDCG@10"]
            self.logger.info(
                "[Prompt-Tuning][Epoch %03d] L_SR=%.4f L_CL=%.4f L_EG=%.4f | "
                "Val HR@5=%.4f HR@10=%.4f HR@20=%.4f NDCG@5=%.4f NDCG@10=%.4f NDCG@20=%.4f",
                epoch,
                sum_sr / max(num_steps, 1),
                sum_cl / max(num_steps, 1),
                sum_eg / max(num_steps, 1),
                val_rec["HR@5"],
                val_rec["HR@10"],
                val_rec["HR@20"],
                val_rec["NDCG@5"],
                val_rec["NDCG@10"],
                val_rec["NDCG@20"],
            )

            if monitor > best_score:
                best_score = monitor
                no_improve = 0
                torch.save(
                    {
                        "config": self.config.to_dict(),
                        "model_state_dict": self.model.state_dict(),
                    },
                    best_ckpt,
                )
            else:
                no_improve += 1
                if no_improve >= self.config.patience:
                    self.logger.info(
                        "Early stopping prompt-tuning at epoch %d (best Val NDCG@10=%.4f).",
                        epoch,
                        best_score,
                    )
                    break

        if not best_ckpt.exists():
            torch.save(
                {
                    "config": self.config.to_dict(),
                    "model_state_dict": self.model.state_dict(),
                },
                best_ckpt,
            )
        self.logger.info("Saved best ARTS checkpoint to %s", best_ckpt)
        return best_ckpt

    @torch.no_grad()
    def evaluate_recommendation(
        self,
        data_loader: DataLoader,
        ks: Tuple[int, ...] = (5, 10, 20),
    ) -> Dict[str, float]:
        """Evaluate sequential recommendation under the all-ranking protocol (Section 4.3)."""
        self.model.eval()
        ranked_lists: List[List[int]] = []
        targets: List[int] = []
        max_k = max(ks)

        for batch in data_loader:
            seq_ids = batch["seq_ids"].to(self.device)
            target_ids = batch["target_item_id"].tolist()
            scores = self.model.predict_next_items(seq_ids)
            topk_ids = torch.topk(scores, k=min(max_k, scores.shape[-1]), dim=-1).indices.cpu().tolist()
            ranked_lists.extend(topk_ids)
            targets.extend(target_ids)

        return compute_rec_metrics(ranked_lists, targets, ks=ks)

    @torch.no_grad()
    def evaluate_all(
        self,
        test_loader: DataLoader,
        feature_vocab: Iterable[str],
        ks: Tuple[int, ...] = (5, 10, 20),
        save_outputs: bool = True,
    ) -> Dict[str, float]:
        """Full multi-task evaluation: all-ranking HR/NDCG + BLEU/ROUGE/FMR/FCR/DIV."""
        self.model.eval()
        max_k = max(ks)

        ranked_lists: List[List[int]] = []
        target_items: List[int] = []
        references: List[str] = []
        hypotheses: List[str] = []
        gt_features: List[str] = []
        sample_records: List[Dict[str, Any]] = []

        pbar = tqdm(test_loader, desc="[Evaluating ARTS]", leave=False)
        for batch in pbar:
            seq_ids = batch["seq_ids"].to(self.device)
            user_ids = batch["user_id"].to(self.device)
            target_ids = batch["target_item_id"].to(self.device)

            # 1. Sequential recommendation all-ranking scores
            scores = self.model.predict_next_items(seq_ids)
            topk_ids = torch.topk(scores, k=min(max_k, scores.shape[-1]), dim=-1).indices.cpu().tolist()
            ranked_lists.extend(topk_ids)
            target_items.extend(target_ids.cpu().tolist())

            # 2. Natural language explanation generation conditioned on [u, p, i]
            generated = self.model.generate_explanations(
                short_seq_ids=seq_ids,
                user_ids=user_ids,
                target_item_ids=target_ids,
                tokenizer=self.tokenizer,
                max_new_tokens=self.config.max_exp_len,
            )

            batch_refs = list(batch["review"])
            batch_feats = list(batch["feature"])
            references.extend(batch_refs)
            hypotheses.extend(generated)
            gt_features.extend(batch_feats)

            if len(sample_records) < 50:
                for u, it, top5, ref, hyp, feat in zip(
                    user_ids.cpu().tolist(),
                    target_ids.cpu().tolist(),
                    topk_ids,
                    batch_refs,
                    generated,
                    batch_feats,
                ):
                    if len(sample_records) >= 50:
                        break
                    sample_records.append(
                        {
                            "user_id": u,
                            "target_item_id": it,
                            "top5_predicted_items": top5[:5],
                            "feature": feat,
                            "ground_truth_explanation": ref,
                            "generated_explanation": hyp,
                        }
                    )

        rec_metrics = compute_rec_metrics(ranked_lists, target_items, ks=ks)
        exp_metrics = evaluate_explanations(
            references=references,
            hypotheses=hypotheses,
            gt_features=gt_features,
            feature_vocab=feature_vocab,
        )

        all_metrics: Dict[str, float] = {}
        all_metrics.update(rec_metrics)
        all_metrics.update(exp_metrics)

        self.logger.info("=== Test Sequential Recommendation Results ===")
        self.logger.info(
            "HR@5=%.4f | HR@10=%.4f | HR@20=%.4f | NDCG@5=%.4f | NDCG@10=%.4f | NDCG@20=%.4f",
            all_metrics["HR@5"],
            all_metrics["HR@10"],
            all_metrics["HR@20"],
            all_metrics["NDCG@5"],
            all_metrics["NDCG@10"],
            all_metrics["NDCG@20"],
        )
        self.logger.info("=== Test Explanation Generation Results ===")
        self.logger.info(
            "FMR=%.4f | FCR=%.4f | DIV=%.4f | R1-P=%.3f R1-R=%.3f R1-F=%.3f | "
            "R2-P=%.3f R2-R=%.3f R2-F=%.3f | B-1=%.3f | B-4=%.3f",
            all_metrics["FMR"],
            all_metrics["FCR"],
            all_metrics["DIV"],
            all_metrics["R1-P"],
            all_metrics["R1-R"],
            all_metrics["R1-F"],
            all_metrics["R2-P"],
            all_metrics["R2-R"],
            all_metrics["R2-F"],
            all_metrics["B-1"],
            all_metrics["B-4"],
        )

        if save_outputs:
            (self.output_dir / "test_metrics.json").write_text(
                json.dumps(all_metrics, indent=2), encoding="utf-8"
            )
            with (self.output_dir / "sample_explanations.jsonl").open("w", encoding="utf-8") as f:
                for rec in sample_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return all_metrics
