"""Shared history-storage, zero-copy masking, exposure-ridge, and projection base for BackboneCF and PEFCF.

All 7 Section 6 baselines remain completely independent nn.Module classes; this base class is shared
ONLY between BackboneCF and PEFCF to eliminate duplicate buffer/masking plumbing while preserving
strict separation of their forward/posterior/loss logic.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.data.graph import TransitionGraph


class _InductiveHistoryBase(nn.Module):
    """Common CSR history buffers, in-place candidate masking, ridge penalty, and L2-ball projection."""

    num_users: int
    num_items: int
    item_embedding: nn.Embedding
    history_embedding: nn.Embedding
    item_bias: nn.Parameter
    config: object

    def __init__(self, num_users: int, num_items: int) -> None:
        super().__init__()
        if num_users < 1 or num_items < 1:
            raise ValueError("Catalog dimensions must be positive")
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.inference_graph: TransitionGraph | None = None
        self.active_train_graph: TransitionGraph | None = None
        self.register_buffer("history_offsets", torch.zeros(self.num_users + 1, dtype=torch.long))
        self.register_buffer("history_items", torch.empty(0, dtype=torch.long))
        self.register_buffer("cold_item_indices", torch.empty(0, dtype=torch.long), persistent=False)

    def _cooc_include_self(self) -> bool:
        return bool(getattr(self.config, "cooc_include_self", False))

    def set_history(self, users: np.ndarray | torch.Tensor, items: np.ndarray | torch.Tensor) -> None:
        """Register full retained training edges for inference, candidate masking, and exposure ridge."""
        device = self.item_embedding.weight.device
        dtype = self.item_embedding.weight.dtype
        graph = TransitionGraph(
            users,
            items,
            self.num_users,
            self.num_items,
            device=device,
            dtype=dtype,
            cooc_include_self=self._cooc_include_self(),
        )
        self.inference_graph = graph
        self.active_train_graph = graph

        counts = graph.user_degree.long()
        self.history_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        self.history_items = graph.edge_items
        self.cold_item_indices = torch.nonzero(graph.item_degree == 0, as_tuple=False).squeeze(-1)

    def set_epoch_masked_graph(self, users: np.ndarray | torch.Tensor, items: np.ndarray | torch.Tensor) -> None:
        """Rebuild active training transition graph T^o from E \\ M in O(|E|)."""
        device = self.item_embedding.weight.device
        dtype = self.item_embedding.weight.dtype
        self.active_train_graph = TransitionGraph(
            users,
            items,
            self.num_users,
            self.num_items,
            device=device,
            dtype=dtype,
            cooc_include_self=self._cooc_include_self(),
        )

    def _graph(self, training_mode: bool) -> TransitionGraph:
        graph = self.active_train_graph if training_mode else self.inference_graph
        if graph is None:
            raise RuntimeError(f"Call set_history() before forwarding {type(self).__name__}")
        return graph

    def _retained_history_sum(self, users: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """Sum rows of `table` (|I|, D) over each user's full retained history H_u in a single bag op."""
        assert self.inference_graph is not None
        selected, inverse = users.unique(return_inverse=True)
        counts = self.inference_graph.user_degree[selected].long()
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        rows = torch.repeat_interleave(torch.arange(len(selected), device=users.device), counts)
        pos = torch.arange(rows.numel(), device=users.device) - offsets[:-1][rows] + self.history_offsets[selected[rows]]
        is_1d = table.ndim == 1
        src = table.unsqueeze(-1) if is_1d else table
        pooled = F.embedding_bag(
            self.history_items[pos],
            src,
            offsets,
            mode="sum",
            include_last_offset=True,
        )
        out = pooled[inverse]
        return out.squeeze(-1) if is_1d else out

    def _mask_seen_and_cold(self, logits: torch.Tensor, users: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
        """Mask other seen history items and cold catalog items in-place (zero extra B x |I| tensor allocation).

        Safe for autograd because `logits = context @ items.T + bias` does not need output values for backward
        and `F.cross_entropy` runs after this masking step.
        """
        assert self.inference_graph is not None
        if logits.dtype != torch.float32:
            logits = logits.float()
        if self.cold_item_indices.numel() > 0:
            logits.index_fill_(1, self.cold_item_indices, float("-inf"))

        counts = self.inference_graph.user_degree[users].long()
        total_edges = int(counts.sum().item())
        if total_edges > 0:
            rows = torch.repeat_interleave(torch.arange(len(users), device=users.device), counts)
            starts = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
            pos = torch.arange(total_edges, device=users.device) - starts[rows] + self.history_offsets[users[rows]]
            seen = self.history_items[pos]
            keep = seen != positives[rows]
            logits[rows[keep], seen[keep]] = float("-inf")
        return logits

    def regularization_components(self) -> dict[str, torch.Tensor]:
        assert self.inference_graph is not None
        sq = 0.5 * (
            self.item_embedding.weight.square().sum(dim=-1)
            + self.history_embedding.weight.square().sum(dim=-1)
        )
        item_ridge = 0.5 * float(self.config.item_regularization) * (self.inference_graph.positive_exposure * sq).sum()
        bias_pen = 0.5 * float(self.config.item_bias_regularization) * self.item_bias.square().sum()
        return {"item_ridge": item_ridge, "bias_penalty": bias_pen}

    def get_user_rating_scores(
        self,
        users: torch.Tensor,
        all_users: torch.Tensor,
        all_items: torch.Tensor,
    ) -> torch.Tensor:
        return all_users[users] @ all_items.T + self.item_bias

    def constrained_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.item_embedding.weight, self.history_embedding.weight

    def parameter_radii(self) -> tuple[float, float]:
        r = float(self.config.item_radius)
        return r, r

    @torch.no_grad()
    def project_parameters(self) -> list[float]:
        fractions: list[float] = []
        for table, radius in zip(self.constrained_tables(), self.parameter_radii()):
            lengths = table.norm(dim=1, keepdim=True)
            fractions.append(float((lengths > radius).float().mean()))
            table.mul_((radius / lengths.clamp_min(1e-12)).clamp_max(1.0))
        return fractions
