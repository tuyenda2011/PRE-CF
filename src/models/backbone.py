"""Shared inductive backbone of PRE-CF (Eq. 1): FISM-style n_u^(-0.5) history pooling over items filtered by
the degree-2 zero-diagonal graph filter F(T^o), trained with full-catalog softmax.

The paper configuration is `configs/precf.yaml` -> `backbone` (zero_diagonal = true,
singleton_history_weight = 1.0, no short-context subsampling). Setting singleton_history_weight = 0.0 zeroes the
history vector of users with a single interaction, and zero_diagonal = false keeps the self-loops of T.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.data.samplers import ShortContextBatch
from src.models.inductive_base import _InductiveHistoryBase
from src.utils.runtime import amp_context


@dataclass(frozen=True)
class BackboneConfig:
    embedding_dim: int = 64
    learning_rate: float = 3e-4
    item_regularization: float = 0.1
    item_bias_regularization: float = 1e-4
    item_radius: float = 100.0
    history_normalization: float = 0.5
    singleton_history_weight: float = 0.0
    ranking_temperature: float = 1.0
    zero_diagonal: bool = False
    use_short_history_training: bool = False
    short_context_prob: float = 0.7
    max_short_len: int = 5
    short_length_dist: str = "inverse"
    mask_target_edges: bool = False


class BackboneCF(_InductiveHistoryBase):
    """Inductive dual-table history factorization backbone with degree-2 polynomial graph filter."""

    def __init__(self, num_users: int, num_items: int, config: BackboneConfig | None = None) -> None:
        super().__init__(num_users, num_items)
        self.config = config or BackboneConfig()

        dim = self.config.embedding_dim
        self.item_embedding = nn.Embedding(self.num_items, dim)
        nn.init.normal_(self.item_embedding.weight, std=1.0 / math.sqrt(dim))
        self.history_embedding = nn.Embedding.from_pretrained(
            self.item_embedding.weight.detach().clone(),
            freeze=False,
        )
        self.item_bias = nn.Parameter(torch.zeros(self.num_items))
        self.project_parameters()

    def _denom(self, counts: torch.Tensor) -> torch.Tensor:
        return counts.to(dtype=self.item_embedding.weight.dtype).clamp_min(1.0).pow(
            self.config.history_normalization
        )[:, None]

    def _history_scale(self, degrees: torch.Tensor) -> torch.Tensor:
        return torch.where(degrees == 1, self.config.singleton_history_weight, 1.0)

    def _logits_and_loss(
        self,
        context: torch.Tensor,
        items: torch.Tensor,
        users: torch.Tensor,
        positives: torch.Tensor,
        *,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with amp_context(context.device, enabled=use_amp):
            logits = (context @ items.T + self.item_bias) / self.config.ranking_temperature
        masked_logits = self._mask_seen_and_cold(logits.float(), users, positives)
        ranking = F.cross_entropy(masked_logits, positives, reduction="mean")
        parts = self.regularization_components()
        penalty = parts["item_ridge"] + parts["bias_penalty"]
        total = ranking + penalty
        return total, {
            "loss": float(total.detach()),
            "ranking": float(ranking.detach()),
            "penalty": float(penalty.detach()),
        }

    def loo_ranking_loss(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        *,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Standard LOO full-catalog softmax loss (Ablations 1 & 2)."""
        assert self.inference_graph is not None
        graph = self._graph(training_mode=True)
        items = graph.filter_items(self.item_embedding.weight, zero_diagonal=self.config.zero_diagonal)
        source = graph.filter_items(self.history_embedding.weight, zero_diagonal=self.config.zero_diagonal)

        deg = self.inference_graph.user_degree[users]
        raw_ctx = (self._retained_history_sum(users, source) - source[positives]) / self._denom(deg - 1.0)
        context = self._history_scale(deg)[:, None] * raw_ctx
        return self._logits_and_loss(context, items, users, positives, use_amp=use_amp)

    def short_context_ranking_loss(
        self,
        batch: ShortContextBatch,
        *,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Non-leaking short-history full-catalog softmax loss without Bayesian fusion (Ablation 3)."""
        assert self.inference_graph is not None
        graph = self._graph(training_mode=True)
        items = graph.filter_items(self.item_embedding.weight, zero_diagonal=self.config.zero_diagonal)
        source = graph.filter_items(self.history_embedding.weight, zero_diagonal=self.config.zero_diagonal)

        B = len(batch.users)
        dim = source.shape[1]
        context = torch.zeros((B, dim), device=source.device, dtype=source.dtype)

        full_mask = (~batch.use_short) & (~batch.is_empty)
        if bool(full_mask.any()):
            f_users = batch.users[full_mask]
            f_pos = batch.positives[full_mask]
            f_deg = self.inference_graph.user_degree[f_users] - 1.0
            f_sum = self._retained_history_sum(f_users, source) - source[f_pos]
            f_ctx = f_sum / self._denom(f_deg)
            context[full_mask] = self._history_scale(f_deg)[:, None] * f_ctx

        if bool(batch.use_short.any()):
            gathered = source[batch.short_items] * batch.short_mask.unsqueeze(-1).to(source.dtype)
            s_sum = gathered.sum(dim=1)
            s_len = batch.short_lengths.to(source.dtype)
            s_ctx = s_sum / self._denom(s_len)
            context[batch.use_short] = self._history_scale(s_len)[:, None] * s_ctx

        return self._logits_and_loss(context, items, batch.users, batch.positives, use_amp=use_amp)

    @torch.no_grad()
    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference representations on full retained history and full training graph."""
        graph = self._graph(training_mode=False)
        items = graph.filter_items(self.item_embedding.weight, zero_diagonal=self.config.zero_diagonal)
        source = graph.filter_items(self.history_embedding.weight, zero_diagonal=self.config.zero_diagonal)
        pooled = graph.pool_user_sum(source) / self._denom(graph.user_degree)
        user_vecs = self._history_scale(graph.user_degree)[:, None] * pooled
        return user_vecs, items
