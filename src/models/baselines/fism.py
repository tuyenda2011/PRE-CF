"""FISM: Factored Item Similarity Models for Top-N Recommender Systems (Kabbur et al., KDD 2013)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.utils.runtime import amp_context


@dataclass(frozen=True)
class FISMConfig:
    embedding_dim: int = 64
    alpha: float = 0.5
    learning_rate: float = 0.01
    reg_weight: float = 1e-7
    num_negatives: int = 4
    loss_type: str = "bce"  # "bce" (implicit FISM from NAIS) or "full_softmax"


class FISM(nn.Module):
    """Inductive Factored Item Similarity Model without graph diffusion."""

    def __init__(self, num_users: int, num_items: int, config: FISMConfig | None = None) -> None:
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.config = config or FISMConfig()

        dim = self.config.embedding_dim
        self.source_embedding = nn.Embedding(self.num_items, dim)
        self.target_embedding = nn.Embedding(self.num_items, dim)
        nn.init.trunc_normal_(self.source_embedding.weight, std=0.01, a=-0.02, b=0.02)
        nn.init.trunc_normal_(self.target_embedding.weight, std=0.01, a=-0.02, b=0.02)
        self.item_bias = nn.Parameter(torch.zeros(self.num_items))

        self.register_buffer("user_degree", torch.zeros(self.num_users))
        self.register_buffer("item_degree", torch.zeros(self.num_items))
        self.register_buffer("history_offsets", torch.zeros(self.num_users + 1, dtype=torch.long))
        self.register_buffer("history_items", torch.empty(0, dtype=torch.long))

    def set_history(self, users: np.ndarray | torch.Tensor, items: np.ndarray | torch.Tensor) -> None:
        device = self.target_embedding.weight.device
        dtype = self.target_embedding.weight.dtype
        u_t = torch.as_tensor(users, dtype=torch.long, device=device)
        i_t = torch.as_tensor(items, dtype=torch.long, device=device)
        keys = torch.unique((u_t * self.num_items + i_t).sort().values)
        u_t = keys // self.num_items
        i_t = keys % self.num_items

        self.user_degree = torch.bincount(u_t, minlength=self.num_users).to(dtype)
        self.item_degree = torch.bincount(i_t, minlength=self.num_items).to(dtype)
        counts = self.user_degree.long()
        self.history_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        self.history_items = i_t
        self.cold_item_indices = torch.nonzero(self.item_degree == 0, as_tuple=False).squeeze(-1)

    def _pool_user_sum(self, users: torch.Tensor) -> torch.Tensor:
        selected, inverse = users.unique(return_inverse=True)
        counts = self.user_degree[selected].long()
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        rows = torch.repeat_interleave(torch.arange(len(selected), device=users.device), counts)
        pos = torch.arange(rows.numel(), device=users.device) - offsets[rows] + self.history_offsets[selected[rows]]
        pooled = F.embedding_bag(
            self.history_items[pos],
            self.source_embedding.weight,
            offsets,
            mode="sum",
            include_last_offset=True,
        )
        return pooled[inverse]

    def _loo_context(self, users: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
        deg_rem = (self.user_degree[users] - 1.0).clamp_min(0.0)
        raw_sum = self._pool_user_sum(users) - self.source_embedding(positives)
        scale = torch.where(
            deg_rem > 0,
            deg_rem.clamp_min(1.0).pow(-self.config.alpha),
            torch.zeros_like(deg_rem),
        )
        return raw_sum * scale[:, None]

    def training_loss(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ctx = self._loo_context(users, positives)
        if self.config.loss_type == "full_softmax":
            with amp_context(ctx.device, enabled=True):
                logits = ctx @ self.target_embedding.weight.T + self.item_bias
            logits = logits.float()
            if hasattr(self, "cold_item_indices") and self.cold_item_indices.numel() > 0:
                logits.index_fill_(1, self.cold_item_indices, float("-inf"))
            counts = self.user_degree[users].long()
            total_edges = int(counts.sum().item())
            if total_edges > 0:
                rows = torch.repeat_interleave(torch.arange(len(users), device=users.device), counts)
                starts = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
                pos = torch.arange(total_edges, device=users.device) - starts[rows] + self.history_offsets[users[rows]]
                seen = self.history_items[pos]
                keep = seen != positives[rows]
                logits[rows[keep], seen[keep]] = float("-inf")
            rank_loss = F.cross_entropy(logits, positives)
            reg = 0.5 * self.config.reg_weight * (
                self.source_embedding.weight.square().mean()
                + self.target_embedding.weight.square().mean()
                + self.item_bias.square().mean()
            )
        else:
            if negatives is None:
                raise ValueError("FISM BCE mode requires sampled negatives (B, K_neg)")
            pos_vec = self.target_embedding(positives)  # (B, D)
            pos_logits = (ctx * pos_vec).sum(dim=-1) + self.item_bias[positives]  # (B,)
            neg_vec = self.target_embedding(negatives)  # (B, K, D)
            # Only the scored item is excluded. Unseen negatives use all history.
            scale = self.user_degree[users].clamp_min(1).pow(-self.config.alpha)
            full_ctx = self._pool_user_sum(users) * scale[:, None]
            neg_logits = torch.bmm(neg_vec, full_ctx.unsqueeze(-1)).squeeze(-1) + self.item_bias[negatives]  # (B, K)

            all_logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
            labels = torch.zeros_like(all_logits)
            labels[:, 0] = 1.0
            rank_loss = F.binary_cross_entropy_with_logits(all_logits, labels)
            reg = self.config.reg_weight * (
                self.source_embedding.weight.square().sum() + self.target_embedding.weight.square().sum()
            )
        total = rank_loss + reg
        return total, {"loss": float(total.detach()), "ranking": float(rank_loss.detach()), "penalty": float(reg.detach())}

    @torch.no_grad()
    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        all_u = torch.arange(self.num_users, device=self.target_embedding.weight.device)
        raw_sum = self._pool_user_sum(all_u)
        deg = self.user_degree
        scale = torch.where(deg > 0, deg.clamp_min(1.0).pow(-self.config.alpha), torch.zeros_like(deg))
        return raw_sum * scale[:, None], self.target_embedding.weight

    def get_user_rating_scores(
        self,
        users: torch.Tensor,
        all_users: torch.Tensor,
        all_items: torch.Tensor,
    ) -> torch.Tensor:
        return all_users[users] @ all_items.T + self.item_bias
