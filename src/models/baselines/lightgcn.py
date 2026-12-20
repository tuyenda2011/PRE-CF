"""LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation (He et al., SIGIR 2020)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.data.graph import sparse_matmul


@dataclass(frozen=True)
class LightGCNConfig:
    embedding_dim: int = 64
    num_layers: int = 3
    learning_rate: float = 1e-3
    reg_weight: float = 1e-4


class LightGCN(nn.Module):
    """Transductive LightGCN baseline trained with BPR + initial-embedding L2 regularization."""

    def __init__(self, num_users: int, num_items: int, config: LightGCNConfig | None = None) -> None:
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.config = config or LightGCNConfig()

        self.user_embedding = nn.Embedding(self.num_users, self.config.embedding_dim)
        self.item_embedding = nn.Embedding(self.num_items, self.config.embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        self.norm_adj: torch.Tensor | None = None

    def set_graph(self, norm_adj: torch.Tensor) -> None:
        self.norm_adj = norm_adj

    def propagate(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.norm_adj is None:
            raise RuntimeError("Call set_graph(norm_adj) before forwarding LightGCN")
        current = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        total = current
        for _ in range(self.config.num_layers):
            current = sparse_matmul(self.norm_adj, current)
            total = total + current
        final = total / float(self.config.num_layers + 1)
        return torch.split(final, [self.num_users, self.num_items], dim=0)

    def bpr_loss(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        all_u, all_i = self.propagate()
        u_emb = all_u[users]
        pos_emb = all_i[positives]
        neg_emb = all_i[negatives]

        pos_scores = (u_emb * pos_emb).sum(dim=-1)
        neg_scores = (u_emb * neg_emb).sum(dim=-1)
        bpr = -F.logsigmoid(pos_scores - neg_scores).mean()

        u0 = self.user_embedding(users)
        p0 = self.item_embedding(positives)
        n0 = self.item_embedding(negatives)
        reg = 0.5 * self.config.reg_weight * (
            u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2)
        ) / float(len(users))
        total = bpr + reg
        return total, {"loss": float(total.detach()), "ranking": float(bpr.detach()), "penalty": float(reg.detach())}

    @torch.no_grad()
    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.propagate()

    def get_user_rating_scores(
        self,
        users: torch.Tensor,
        all_users: torch.Tensor,
        all_items: torch.Tensor,
    ) -> torch.Tensor:
        return all_users[users] @ all_items.T
