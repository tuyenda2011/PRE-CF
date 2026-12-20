"""Mult-VAE: Variational Autoencoders for Collaborative Filtering (Liang et al., WWW 2018).

Inductive trained baseline that maps a user's normalized bag-of-items history x_u to a Gaussian
latent distribution N(mu_u, diag(sigma_u^2)) via an MLP encoder, and reconstructs full-catalog
multinomial probabilities via an MLP decoder with linear KL annealing.

Uses an exact sparse first-layer input projection over user history indices so memory is O(|E_batch| * H)
instead of O(B * |I|), yielding 100% mathematically identical outputs to dense Mult-VAE at a fraction of VRAM.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MultVAEConfig:
    latent_dim: int = 64
    hidden_dim: int = 256
    input_dropout: float = 0.5
    anneal_cap: float = 0.2
    total_anneal_steps: int = 200000
    learning_rate: float = 1e-3
    weight_decay: float = 0.0


class MultVAE(nn.Module):
    """Inductive Multinomial Variational Autoencoder for Top-K Collaborative Filtering."""

    def __init__(self, num_users: int, num_items: int, config: MultVAEConfig | None = None) -> None:
        super().__init__()
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.config = config or MultVAEConfig()

        h_dim = self.config.hidden_dim
        z_dim = self.config.latent_dim

        # Encoder: |I| -> h_dim -> 2 * z_dim (sparse lookup table for exact W_enc^T @ x_u)
        self.enc_item_weights = nn.Embedding(self.num_items, h_dim)
        self.enc_bias1 = nn.Parameter(torch.zeros(h_dim))
        self.enc_fc2 = nn.Linear(h_dim, 2 * z_dim)

        # Decoder: z_dim -> h_dim -> |I|
        self.dec_fc1 = nn.Linear(z_dim, h_dim)
        self.dec_fc2 = nn.Linear(h_dim, self.num_items)

        nn.init.xavier_uniform_(self.enc_item_weights.weight)
        nn.init.xavier_uniform_(self.enc_fc2.weight)
        nn.init.zeros_(self.enc_fc2.bias)
        nn.init.xavier_uniform_(self.dec_fc1.weight)
        nn.init.zeros_(self.dec_fc1.bias)
        nn.init.xavier_uniform_(self.dec_fc2.weight)
        nn.init.zeros_(self.dec_fc2.bias)

        self.register_buffer("user_degree", torch.zeros(self.num_users))
        self.register_buffer("item_degree", torch.zeros(self.num_items))
        self.register_buffer("history_offsets", torch.zeros(self.num_users + 1, dtype=torch.long))
        self.register_buffer("history_items", torch.empty(0, dtype=torch.long))
        self._update_steps: int = 0

    def set_history(self, users: np.ndarray | torch.Tensor, items: np.ndarray | torch.Tensor) -> None:
        device = self.enc_bias1.device
        dtype = self.enc_bias1.dtype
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

    def _gather_user_edges(self, users: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (flat_item_ids, bag_offsets, per_user_counts) for a 1D tensor of user IDs."""
        counts = self.user_degree[users].long()
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        rows = torch.repeat_interleave(torch.arange(len(users), device=users.device), counts)
        pos = torch.arange(rows.numel(), device=users.device) - offsets[:-1][rows] + self.history_offsets[users[rows]]
        return self.history_items[pos], offsets, counts

    def encode(self, users: torch.Tensor, apply_dropout: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode normalized user histories into (mu_u, logvar_u) of shape (B, latent_dim)."""
        flat_items, offsets, counts = self._gather_user_edges(users)
        dtype = self.enc_bias1.dtype

        if flat_items.numel() == 0:
            h1 = self.enc_bias1.unsqueeze(0).expand(len(users), -1)
        else:
            # L2-normalized binary input x_u / ||x_u||_2 has nonzero entry 1 / sqrt(n_u)
            rows = torch.repeat_interleave(torch.arange(len(users), device=users.device), counts)
            per_edge_weight = counts[rows].to(dtype).clamp_min(1.0).rsqrt()
            if apply_dropout and self.config.input_dropout > 0.0:
                keep_prob = 1.0 - self.config.input_dropout
                drop_mask = (torch.rand_like(per_edge_weight) < keep_prob).to(dtype) / keep_prob
                per_edge_weight = per_edge_weight * drop_mask

            pooled = F.embedding_bag(
                flat_items,
                self.enc_item_weights.weight,
                offsets,
                per_sample_weights=per_edge_weight,
                mode="sum",
                include_last_offset=True,
            )
            h1 = pooled + self.enc_bias1

        h = torch.tanh(h1)
        stats = self.enc_fc2(h)
        mu, logvar = torch.chunk(stats, 2, dim=-1)
        logvar = logvar.clamp(-15.0, 10.0)
        return mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec_fc2(torch.tanh(self.dec_fc1(z)))

    def user_batch_loss(self, users: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Multinomial negative log-likelihood + linearly annealed KL divergence (Liang et al., 2018)."""
        if self.config.total_anneal_steps > 0:
            anneal = min(self.config.anneal_cap, self._update_steps / float(self.config.total_anneal_steps))
        else:
            anneal = self.config.anneal_cap

        self._update_steps += 1
        mu, logvar = self.encode(users, apply_dropout=True)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        logits = self.decode(z).float()
        # Exclude inactive catalog items from multinomial denominator
        logits.masked_fill_((self.item_degree == 0)[None, :], float("-inf"))
        log_softmax = F.log_softmax(logits, dim=-1)
        del logits

        flat_items, _offsets, counts = self._gather_user_edges(users)
        rows = torch.repeat_interleave(torch.arange(len(users), device=users.device), counts)
        # Sum -log pi_u(i) over all i in H_u for each user u, then average across batch users
        per_user_nll = torch.zeros(len(users), device=users.device, dtype=torch.float32)
        if flat_items.numel() > 0:
            per_user_nll.scatter_add_(0, rows, -log_softmax[rows, flat_items])
        nll = per_user_nll.mean()

        mu_f = mu.float()
        logvar_f = logvar.float()
        kl = -0.5 * torch.sum(1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp(), dim=-1).mean()
        total = nll + anneal * kl
        return total, {
            "loss": float(total.detach()),
            "ranking": float(nll.detach()),
            "penalty": float((anneal * kl).detach()),
            "anneal": float(anneal),
        }

    @torch.no_grad()
    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute deterministic latent mean mu_u for all users; decode per batch during scoring."""
        device = self.enc_bias1.device
        all_mu = torch.empty((self.num_users, self.config.latent_dim), device=device, dtype=self.enc_bias1.dtype)
        step = 4096
        for start in range(0, self.num_users, step):
            stop = min(start + step, self.num_users)
            u_chunk = torch.arange(start, stop, device=device, dtype=torch.long)
            mu_chunk, _ = self.encode(u_chunk, apply_dropout=False)
            all_mu[start:stop] = mu_chunk
        return all_mu, torch.empty(0, device=device)

    @torch.no_grad()
    def get_user_rating_scores(
        self,
        users: torch.Tensor,
        all_users: torch.Tensor,
        all_items: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if all_users.numel() == 0:
            mu, _ = self.encode(users.to(self.enc_bias1.device), apply_dropout=False)
        else:
            mu = all_users[users]
        return self.decode(mu)
