"""Query and non-leaking short-history epoch samplers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


class QuerySampler:
    """Standard LOO query sampler: u ~ Unif(U_+), i^+ ~ Unif(H_u)."""

    def __init__(self, train_df: pd.DataFrame) -> None:
        ordered = train_df.sort_values(["u_idx", "i_idx"], kind="mergesort")
        self.users, self.starts, self.counts = np.unique(
            ordered["u_idx"].to_numpy(dtype=np.int64),
            return_index=True,
            return_counts=True,
        )
        self.items = ordered["i_idx"].to_numpy(dtype=np.int64)
        self.num_edges = int(len(self.items))

    def sample(self, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        chosen = rng.integers(len(self.users), size=size)
        positives = self.items[self.starts[chosen] + rng.integers(self.counts[chosen])]
        return self.users[chosen], positives


@dataclass
class EpochMaskState:
    """Per-epoch non-leaking target edge mask M and remaining graph edges E \\ M."""

    unmasked_users: np.ndarray
    unmasked_items: np.ndarray
    held_target_per_active_user: np.ndarray  # aligned with sampler.active_users
    held_offset_per_active_user: np.ndarray  # local offset in [0, n_u - 1]
    masked_edge_count: int


@dataclass
class ShortContextBatch:
    """GPU batch descriptor supporting hybrid short-context (rho) and full-LOO (1 - rho) queries."""

    users: torch.Tensor             # (B,) int64 global user IDs
    positives: torch.Tensor         # (B,) int64 positive target item IDs
    use_short: torch.Tensor         # (B,) bool: True -> short context items; False -> full H_u \ {i^+}
    is_empty: torch.Tensor          # (B,) bool: True when n_u == 1 (remaining context is empty)
    short_items: torch.Tensor       # (B_short, max_L) int64 sampled context item IDs
    short_mask: torch.Tensor        # (B_short, max_L) bool valid positions
    short_lengths: torch.Tensor     # (B_short,) int64 sampled context length L in [1, max_L]


class ShortHistoryEpochSampler:
    """Non-leaking short-history training protocol.

    1. Start of each epoch (`begin_epoch`):
       - For every user with n_u >= 2, draws 1 target edge i^+_u in H_u to form mask set M.
       - Produces E \\ M in O(|E|) so T^o and phi_j are rebuilt without target leakage.
    2. Mini-batch context sampling (`make_batch`):
       - With probability `rho` (for n_u >= 2), samples L ~ p(L) on {1, ..., min(max_short_len, n_u - 1)}
         and draws an exact uniform without-replacement subset of H_u \\ {i^+_u} on GPU.
       - With probability `1 - rho`, uses full remaining history H_u \\ {i^+_u}.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        num_users: int,
        num_items: int,
        device: torch.device,
        rho: float = 0.7,
        max_short_len: int = 5,
        length_dist: str = "inverse",
        mask_target_edges: bool = True,
    ) -> None:
        if not 0.0 <= rho <= 1.0:
            raise ValueError("rho must be in [0, 1]")
        if max_short_len < 1:
            raise ValueError("max_short_len must be >= 1")
        if length_dist not in {"uniform", "inverse"}:
            raise ValueError("length_dist must be 'uniform' or 'inverse'")

        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.device = device
        self.rho = float(rho)
        self.max_short_len = int(max_short_len)
        self.length_dist = length_dist
        self.mask_target_edges = bool(mask_target_edges)

        ordered = train_df.sort_values(["u_idx", "i_idx"], kind="mergesort")
        u_arr = ordered["u_idx"].to_numpy(dtype=np.int64)
        i_arr = ordered["i_idx"].to_numpy(dtype=np.int64)
        # Deduplicate just in case
        keys = u_arr * self.num_items + i_arr
        _, uniq_idx = np.unique(keys, return_index=True)
        uniq_idx.sort()
        self.edge_users = u_arr[uniq_idx]
        self.edge_items = i_arr[uniq_idx]
        self.num_edges = int(len(self.edge_items))

        self.active_users, self.active_starts, self.active_counts = np.unique(
            self.edge_users,
            return_index=True,
            return_counts=True,
        )
        self.num_active_users = int(len(self.active_users))

        # Full-user CSR indexing on GPU for O(1) slice lookups
        full_counts = np.bincount(self.edge_users, minlength=self.num_users).astype(np.int64)
        full_offsets = np.concatenate(([0], np.cumsum(full_counts)))
        self.gpu_user_counts = torch.from_numpy(full_counts).to(device=device, dtype=torch.long)
        self.gpu_history_offsets = torch.from_numpy(full_offsets).to(device=device, dtype=torch.long)
        self.gpu_history_items = torch.from_numpy(self.edge_items).to(device=device, dtype=torch.long)

        # Precompute CDF table for L in {1, ..., K} for each cap K in {1, ..., max_short_len}
        cdfs = np.zeros((self.max_short_len + 1, self.max_short_len), dtype=np.float32)
        for cap in range(1, self.max_short_len + 1):
            lengths = np.arange(1, cap + 1, dtype=np.float64)
            weights = (1.0 / lengths) if self.length_dist == "inverse" else np.ones_like(lengths)
            weights /= weights.sum()
            cdfs[cap, :cap] = np.cumsum(weights)
            cdfs[cap, cap:] = 1.0
        self.gpu_length_cdfs = torch.from_numpy(cdfs).to(device=device, dtype=torch.float32)

        self._current_state: EpochMaskState | None = None
        self._gpu_held_offset_full = torch.zeros(self.num_users, dtype=torch.long, device=device)

    def begin_epoch(self, rng: np.random.Generator) -> EpochMaskState:
        """Draw 1 target edge per user (masking n_u >= 2 edges from graph when mask_target_edges=True)."""
        held_offsets = rng.integers(self.active_counts)
        held_edge_indices = self.active_starts + held_offsets
        held_targets = self.edge_items[held_edge_indices]

        if self.mask_target_edges:
            multi_mask = self.active_counts >= 2
            masked_indices = held_edge_indices[multi_mask]
            keep = np.ones(self.num_edges, dtype=bool)
            keep[masked_indices] = False
            unmasked_users = self.edge_users[keep]
            unmasked_items = self.edge_items[keep]
            masked_count = int(len(masked_indices))
        else:
            # Ablation 9: no target edge masking (T^o built on full E, while queries still use LOO/short contexts)
            unmasked_users = self.edge_users
            unmasked_items = self.edge_items
            masked_count = 0

        full_held_offsets = np.zeros(self.num_users, dtype=np.int64)
        full_held_offsets[self.active_users] = held_offsets
        self._gpu_held_offset_full = torch.from_numpy(full_held_offsets).to(device=self.device, dtype=torch.long)

        state = EpochMaskState(
            unmasked_users=unmasked_users,
            unmasked_items=unmasked_items,
            held_target_per_active_user=held_targets,
            held_offset_per_active_user=held_offsets,
            masked_edge_count=masked_count,
        )
        self._current_state = state
        return state

    def sample_epoch_queries(
        self,
        rng: np.random.Generator,
        num_queries: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample `num_queries` (default |E|) uniform-over-user queries for the current epoch."""
        if self._current_state is None:
            raise RuntimeError("Call begin_epoch(rng) before sample_epoch_queries")
        total = self.num_edges if num_queries is None else int(num_queries)
        chosen_active = rng.integers(self.num_active_users, size=total)
        users = self.active_users[chosen_active]
        if self.mask_target_edges:
            positives = self._current_state.held_target_per_active_user[chosen_active]
            offsets = self._current_state.held_offset_per_active_user[chosen_active]
        else:
            # When edge masking is disabled (Ablation 9), sample any positive from H_u uniformly
            offsets = rng.integers(self.active_counts[chosen_active])
            positives = self.edge_items[self.active_starts[chosen_active] + offsets]
        return users, positives, offsets

    def make_batch(
        self,
        batch_users: np.ndarray | torch.Tensor,
        batch_positives: np.ndarray | torch.Tensor,
        batch_held_offsets: np.ndarray | torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> ShortContextBatch:
        """Build vectorized GPU batch with exact without-replacement short-context sampling."""
        users = torch.as_tensor(batch_users, dtype=torch.long, device=self.device)
        positives = torch.as_tensor(batch_positives, dtype=torch.long, device=self.device)
        held_offsets = torch.as_tensor(batch_held_offsets, dtype=torch.long, device=self.device)

        counts = self.gpu_user_counts[users]
        rem_counts = counts - 1  # number of items in H_u \ {i^+}
        is_empty = rem_counts <= 0

        if self.rho <= 0.0:
            use_short = torch.zeros_like(is_empty)
        elif self.rho >= 1.0:
            use_short = ~is_empty
        else:
            draws = torch.rand(len(users), device=self.device, generator=generator)
            use_short = (~is_empty) & (draws < self.rho)

        if not bool(use_short.any()):
            empty_items = torch.empty((0, self.max_short_len), dtype=torch.long, device=self.device)
            empty_mask = torch.empty((0, self.max_short_len), dtype=torch.bool, device=self.device)
            empty_lens = torch.empty(0, dtype=torch.long, device=self.device)
            return ShortContextBatch(
                users=users,
                positives=positives,
                use_short=use_short,
                is_empty=is_empty,
                short_items=empty_items,
                short_mask=empty_mask,
                short_lengths=empty_lens,
            )

        s_users = users[use_short]
        s_held = held_offsets[use_short]
        s_rem = rem_counts[use_short]  # >= 1
        n_short = int(s_users.numel())

        # Sample context length L in {1, ..., min(max_short_len, n_u - 1)} from precomputed CDF
        caps = s_rem.clamp_max(self.max_short_len)  # (n_short,) in [1, max_short_len]
        u_len = torch.rand((n_short, 1), device=self.device, generator=generator)
        cdf_rows = self.gpu_length_cdfs[caps]  # (n_short, max_short_len)
        short_lengths = (u_len > cdf_rows).sum(dim=1) + 1
        short_lengths = torch.minimum(short_lengths, caps)

        # Sample min(max_short_len, m_max) indices uniformly without replacement from {0, ..., s_rem - 1}
        m_max = int(s_rem.max().item())
        k_pick = min(self.max_short_len, m_max)
        col_idx = torch.arange(m_max, device=self.device)[None, :]  # (1, m_max)
        noise = torch.rand((n_short, m_max), device=self.device, generator=generator)
        noise = noise.masked_fill(col_idx >= s_rem[:, None], float("inf"))
        _, picked = torch.topk(noise, k=k_pick, dim=1, largest=False)  # (n_short, k_pick) in [0, s_rem - 1]

        if k_pick < self.max_short_len:
            pad = torch.zeros((n_short, self.max_short_len - k_pick), dtype=torch.long, device=self.device)
            picked = torch.cat((picked, pad), dim=1)

        # Bijection from {0, ..., n_u - 2} -> {0, ..., n_u - 1} \ {held_offset}
        local_offsets = picked + (picked >= s_held[:, None]).long()
        global_positions = self.gpu_history_offsets[s_users][:, None] + local_offsets
        # Clamp padded slots safely into valid range before indexing, then mask out via short_mask
        global_positions = global_positions.clamp(0, len(self.gpu_history_items) - 1)
        short_items = self.gpu_history_items[global_positions]  # (n_short, max_short_len)
        slot_idx = torch.arange(self.max_short_len, device=self.device)[None, :]
        short_mask = slot_idx < short_lengths[:, None]

        return ShortContextBatch(
            users=users,
            positives=positives,
            use_short=use_short,
            is_empty=is_empty,
            short_items=short_items,
            short_mask=short_mask,
            short_lengths=short_lengths,
        )
