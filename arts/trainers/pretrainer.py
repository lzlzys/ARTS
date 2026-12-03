"""Stage-1 Pre-training Engine for ARTS (Section 3.3 & Figure 1(a)).

Pre-trains two modules independently on full user interaction sequences (max length l_s = 100):
  1. Sequential Recommendation Module (SASRec or ICLRec) via Eq. (3)
  2. Self-Prompt Generator via Eq. (13)-(18) (MF next-item prediction + Prompt CL)

The Explanation Generator (GPT-2 / GPT-3) is already pre-trained and frozen out of Stage 1.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from arts.config import ARTSConfig
from arts.models.prompt_generator import SelfPromptGenerator
from arts.models.sr_module import ICLRecModule, SASRecModule
from arts.utils.metrics import compute_rec_metrics


@torch.no_grad()
def evaluate_full_seq_recommender(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    ks: Tuple[int, ...] = (5, 10, 20),
) -> Dict[str, float]:
    """Evaluate SR module or Self-Prompt Generator on validation set under all-ranking protocol."""
    model.eval()
    ranked_lists: List[List[int]] = []
    targets: List[int] = []
    max_k = max(ks)

    for batch in val_loader:
        seq_ids = batch["seq_ids"].to(device)
        target_ids = batch["target_item_id"].tolist()
        scores = model.predict_all_items(seq_ids)
        topk_ids = torch.topk(scores, k=min(max_k, scores.shape[-1]), dim=-1).indices.cpu().tolist()
        ranked_lists.extend(topk_ids)
        targets.extend(target_ids)

    return compute_rec_metrics(ranked_lists, targets, ks=ks)


class ARTSPretrainer:
    """Handles Stage-1 pre-training of SR Module and Self-Prompt Generator with early stopping."""

    def __init__(
        self,
        config: ARTSConfig,
        device: torch.device,
        logger: logging.Logger,
    ) -> None:
        self.config = config
        self.device = device
        self.logger = logger
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def _refresh_icl_centroids(
        self,
        sr_module: ICLRecModule,
        train_loader: DataLoader,
    ) -> None:
        """E-step for ICLRec: collect all sequence representations and run K-Means clustering."""
        sr_module.eval()
        reps: List[torch.Tensor] = []
        for batch in train_loader:
            input_ids = batch["input_ids"].to(self.device)
            _, user_repr = sr_module.encode(input_ids)
            reps.append(user_repr.detach())
        if reps:
            all_reps = torch.cat(reps, dim=0)
            sr_module.update_intent_centroids(all_reps)

    def pretrain_sr(
        self,
        sr_module: SASRecModule,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Path:
        """Pre-train the Sequential Recommendation Module (Section 3.3.1)."""
        sr_module.to(self.device)
        optimizer = torch.optim.Adam(
            sr_module.parameters(),
            lr=self.config.lr_sr,
            weight_decay=self.config.weight_decay,
        )

        best_score = -1.0
        no_improve = 0
        ckpt_path = self.output_dir / "sr_pretrained.pt"

        self.logger.info(
            "Starting Stage-1 SR Pre-training (%s) for up to %d epochs (l_s=%d, lr=%.5f).",
            self.config.sr_backbone.upper(),
            self.config.pretrain_epochs,
            self.config.max_seq_len,
            self.config.lr_sr,
        )

        for epoch in range(1, self.config.pretrain_epochs + 1):
            if isinstance(sr_module, ICLRecModule):
                self._refresh_icl_centroids(sr_module, train_loader)

            sr_module.train()
            total_loss = 0.0
            num_steps = 0

            pbar = tqdm(train_loader, desc=f"[Pretrain SR] Epoch {epoch}", leave=False)
            for batch in pbar:
                input_ids = batch["input_ids"].to(self.device)
                pos_ids = batch["pos_ids"].to(self.device)
                neg_ids = batch["neg_ids"].to(self.device)

                optimizer.zero_grad()
                item_hidden, _ = sr_module.encode(input_ids)
                loss = sr_module.compute_bpr_loss(item_hidden, pos_ids, neg_ids)

                if isinstance(sr_module, ICLRecModule):
                    loss = loss + sr_module.compute_icl_aux_loss(
                        input_ids,
                        mask_ratio=self.config.mask_ratio,
                        noise_std=self.config.noise_std,
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(sr_module.parameters(), self.config.max_grad_norm)
                optimizer.step()

                total_loss += float(loss.item())
                num_steps += 1
                pbar.set_postfix(loss=f"{total_loss / num_steps:.4f}")

            val_metrics = evaluate_full_seq_recommender(sr_module, val_loader, self.device)
            monitor = val_metrics["NDCG@10"]
            self.logger.info(
                "[Pretrain SR][Epoch %03d] loss=%.4f | Val HR@10=%.4f NDCG@10=%.4f HR@20=%.4f NDCG@20=%.4f",
                epoch,
                total_loss / max(num_steps, 1),
                val_metrics["HR@10"],
                val_metrics["NDCG@10"],
                val_metrics["HR@20"],
                val_metrics["NDCG@20"],
            )

            if monitor > best_score:
                best_score = monitor
                no_improve = 0
                torch.save(sr_module.state_dict(), ckpt_path)
            else:
                no_improve += 1
                if no_improve >= self.config.patience:
                    self.logger.info(
                        "Early stopping SR pre-training at epoch %d (best Val NDCG@10=%.4f).",
                        epoch,
                        best_score,
                    )
                    break

        if not ckpt_path.exists():
            torch.save(sr_module.state_dict(), ckpt_path)
        self.logger.info("Saved best pre-trained SR checkpoint to %s", ckpt_path)
        return ckpt_path

    def pretrain_pg(
        self,
        pg_module: SelfPromptGenerator,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Path:
        """Pre-train the Self-Prompt Generator with MF prediction + Prompt CL (Sections 3.3.3-3.3.4)."""
        pg_module.to(self.device)
        optimizer = torch.optim.Adam(
            pg_module.parameters(),
            lr=self.config.lr_pg,
            weight_decay=self.config.weight_decay,
        )

        best_score = -1.0
        no_improve = 0
        ckpt_path = self.output_dir / "pg_pretrained.pt"

        self.logger.info(
            "Starting Stage-1 Self-Prompt Generator Pre-training for up to %d epochs (l_s=%d, lr=%.5f, gamma=%.4f).",
            self.config.pretrain_epochs,
            self.config.max_seq_len,
            self.config.lr_pg,
            self.config.gamma_weight,
        )

        for epoch in range(1, self.config.pretrain_epochs + 1):
            pg_module.train()
            total_loss = 0.0
            total_pred = 0.0
            total_cl = 0.0
            num_steps = 0

            pbar = tqdm(train_loader, desc=f"[Pretrain PG] Epoch {epoch}", leave=False)
            for batch in pbar:
                input_ids = batch["input_ids"].to(self.device)
                pos_ids = batch["pos_ids"].to(self.device)
                neg_ids = batch["neg_ids"].to(self.device)

                optimizer.zero_grad()
                out = pg_module.compute_pretrain_loss(
                    item_ids=input_ids,
                    pos_ids=pos_ids,
                    neg_ids=neg_ids,
                    gamma=self.config.gamma_weight,
                    mask_ratio=self.config.mask_ratio,
                    noise_std=self.config.noise_std,
                    temperature=self.config.cl_temperature,
                )
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(pg_module.parameters(), self.config.max_grad_norm)
                optimizer.step()

                total_loss += float(out["loss"].item())
                total_pred += float(out["loss_pg_predict"].item())
                total_cl += float(out["loss_cl"].item())
                num_steps += 1
                pbar.set_postfix(loss=f"{total_loss / num_steps:.4f}")

            val_metrics = evaluate_full_seq_recommender(pg_module, val_loader, self.device)
            monitor = val_metrics["NDCG@10"]
            self.logger.info(
                "[Pretrain PG][Epoch %03d] loss=%.4f (pred=%.4f, cl=%.4f) | Val HR@10=%.4f NDCG@10=%.4f",
                epoch,
                total_loss / max(num_steps, 1),
                total_pred / max(num_steps, 1),
                total_cl / max(num_steps, 1),
                val_metrics["HR@10"],
                val_metrics["NDCG@10"],
            )

            if monitor > best_score:
                best_score = monitor
                no_improve = 0
                torch.save(pg_module.state_dict(), ckpt_path)
            else:
                no_improve += 1
                if no_improve >= self.config.patience:
                    self.logger.info(
                        "Early stopping PG pre-training at epoch %d (best Val NDCG@10=%.4f).",
                        epoch,
                        best_score,
                    )
                    break

        if not ckpt_path.exists():
            torch.save(pg_module.state_dict(), ckpt_path)
        self.logger.info("Saved best pre-trained Self-Prompt Generator checkpoint to %s", ckpt_path)
        return ckpt_path
