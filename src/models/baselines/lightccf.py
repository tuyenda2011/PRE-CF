"""LightCCF (Zhang et al., SIGIR 2025): Lightweight Collaborative Contrastive Filtering."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.data.graph import sparse_matmul


def _neighbor_rows(u: torch.Tensor, i: torch.Tensor, start: int, tau: float) -> torch.Tensor:
    rows = u[start : start + 512]
    pos = (rows * i[start : start + len(rows)]).sum(1) / tau
    joint = (rows @ i.T + rows @ u.T) / tau
    return -(torch.exp(pos - joint.logsumexp(1)) + 1e-5).log().sum()


def neighbor_loss(users: torch.Tensor, items: torch.Tensor, tau: float) -> torch.Tensor:
    u, i = F.normalize(users), F.normalize(items)
    return sum(
        checkpoint(_neighbor_rows, u, i, start, tau, use_reentrant=False) for start in range(0, len(u), 512)
    ) / len(u)


@dataclass(frozen=True)
class LightCCFConfig:
    embedding_dim: int = 64
    num_layers: int = 1
    ssl_weight: float = 0.1
    temperature: float = 0.2
    learning_rate: float = 1e-3
    reg_weight: float = 1e-4


class LightCCF(nn.Module):
    """LightCCF (SIGIR 2025): BPR + Neighborhood Aggregation Contrastive Loss."""

    def __init__(self, num_users: int, num_items: int, config: LightCCFConfig | None = None) -> None:
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.config = config or LightCCFConfig()

        self.user_embedding = nn.Embedding(self.num_users, self.config.embedding_dim)
        self.item_embedding = nn.Embedding(self.num_items, self.config.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        self.norm_adj: torch.Tensor | None = None

    def set_graph(self, norm_adj: torch.Tensor) -> None:
        self.norm_adj = norm_adj

    def propagate(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.num_layers == 0:
            return self.user_embedding.weight, self.item_embedding.weight
        if self.norm_adj is None:
            raise RuntimeError("Call set_graph before LightCCF graph propagation")
        current = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        total = current
        for _ in range(self.config.num_layers):
            current = sparse_matmul(self.norm_adj, current)
            total = total + current
        final = total / float(self.config.num_layers + 1)
        return torch.split(final, [self.num_users, self.num_items], dim=0)

    def training_loss(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        all_u, all_i = self.propagate()
        u_emb = all_u[users]
        p_emb = all_i[positives]
        n_emb = all_i[negatives]

        difference = (u_emb * p_emb).sum(-1) - (u_emb * n_emb).sum(-1)
        bpr = -(torch.sigmoid(difference) + 1e-7).log().mean()
        nacl = neighbor_loss(u_emb, p_emb, self.config.temperature)

        u0 = self.user_embedding(users)
        p0 = self.item_embedding(positives)
        n0 = self.item_embedding(negatives)
        reg = (
            0.5
            * self.config.reg_weight
            * (u0.norm(2).pow(2) + p0.norm(2).pow(2) + n0.norm(2).pow(2))
            / float(len(users))
        )

        total = bpr + self.config.ssl_weight * nacl + reg
        return total, {
            "loss": float(total.detach()),
            "ranking": float(bpr.detach()),
            "penalty": float((self.config.ssl_weight * nacl + reg).detach()),
        }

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
