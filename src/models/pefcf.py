"""PEF-CF: Precision-weighted Evidence Fusion for Inductive Collaborative Filtering (diagnostic model of the reliability-collapse experiment).

Generative Bayesian model:
  theta_u ~ N(mu_0, tau_0^-1 I)
  S_j ~ N(theta_u, tau_j^-1 I)        (direct evidence, j in H_u)
  M_j ~ N(theta_u, tilde_tau_j^-1 I)  (graph-diffused evidence M = 0.5 T^o S + 0.5 (T^o)^2 S)

Closed-form posterior:
  Lambda_u = tau_0 + sum_{j in H_u} (tau_j + tilde_tau_j)
  mu_u = (tau_0 mu_0 + sum_{j in H_u} (tau_j S_j + tilde_tau_j M_j)) / Lambda_u
  s(u, i) = mu_u^T tilde_V_i + b_i - (beta / 2) * Lambda_u^-1 * ||tilde_V_i||_2^2

Inductive structural item precision:
  tau_j = softplus(w^T phi_j + c),   tilde_tau_j = softplus(tilde_w^T phi_j + tilde_c)
  phi_j = [log(1 + c_j), 1 - t_self_j, log(1 + sum_{k != j} C_{jk})]
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.data.graph import TransitionGraph
from src.data.samplers import ShortContextBatch
from src.models.inductive_base import _InductiveHistoryBase
from src.utils.runtime import amp_context


def _inv_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inv_softplus requires positive value")
    return math.log(math.expm1(value)) if value < 20.0 else value


@dataclass(frozen=True)
class PEFCFConfig:
    embedding_dim: int = 64
    learning_rate: float = 3e-4
    precision_lr: float = 2e-3
    item_regularization: float = 0.1
    item_bias_regularization: float = 1e-4
    item_radius: float = 100.0
    ranking_temperature: float = 1.0

    # Fusion & Precision controls (covering full PEF-CF + Ablations 4..10 & 7b)
    fusion_mode: str = "bayesian"          # "bayesian" | "heuristic_length" | "free_dual_gates"
    precision_mode: str = "inductive"      # "inductive" | "constant" | "item_id"
    use_diffusion: bool = True             # False -> Ablation 6 (tilde_tau_j == 0)
    use_prior: bool = True                 # False -> Ablation 7b without prior (tau_0 == 0)
    learn_mu0: bool = False                # True -> learned global prior mean mu_0 in R^f
    mask_isolated_diffusion: bool = True   # Zero tilde_tau_j when 1 - t_self_j == 0 (no neighbors exist)
    cooc_include_self: bool = False        # Off-diagonal sum_{k != j} C_{jk} by default
    history_power: float = 1.0             # Posterior denominator exponent (1.0 = exact Bayes)

    # Initial precision values
    init_tau0: float = 1.0
    init_tau_direct: float = 1.0
    init_tau_diffused: float = 1.0
    precision_eps: float = 1e-6

    # Section 3.3 Optional Uncertainty-Aware Ranking
    uncertainty_beta: float = 0.0
    learn_uncertainty_beta: bool = False

    # Section 3.4 Non-leaking Short-History Training Protocol
    short_context_prob: float = 0.7        # rho in [0, 1]; 0.0 -> Ablation 8
    max_short_len: int = 5
    short_length_dist: str = "inverse"     # "inverse" (1/L) or "uniform"
    mask_target_edges: bool = True         # False -> Ablation 9


class PEFCF(_InductiveHistoryBase):
    """Precision-weighted Bayesian Evidence Fusion for Inductive Short-History CF."""

    def __init__(self, num_users: int, num_items: int, config: PEFCFConfig | None = None) -> None:
        super().__init__(num_users, num_items)
        self.config = config or PEFCFConfig()
        if self.config.fusion_mode not in {"bayesian", "heuristic_length", "free_dual_gates"}:
            raise ValueError(f"Unsupported fusion_mode: {self.config.fusion_mode}")
        if self.config.precision_mode not in {"inductive", "constant", "item_id"}:
            raise ValueError(f"Unsupported precision_mode: {self.config.precision_mode}")

        dim = self.config.embedding_dim
        self.item_embedding = nn.Embedding(self.num_items, dim)
        nn.init.normal_(self.item_embedding.weight, std=1.0 / math.sqrt(dim))
        self.history_embedding = nn.Embedding.from_pretrained(
            self.item_embedding.weight.detach().clone(),
            freeze=False,
        )
        self.item_bias = nn.Parameter(torch.zeros(self.num_items))

        if self.config.use_prior:
            self.raw_tau0 = nn.Parameter(torch.tensor(_inv_softplus(self.config.init_tau0), dtype=torch.float32))
        else:
            self.register_buffer("raw_tau0", torch.tensor(0.0, dtype=torch.float32))

        if self.config.learn_mu0:
            self.mu0 = nn.Parameter(torch.zeros(dim))
        else:
            self.register_buffer("mu0", torch.zeros(dim))

        if self.config.fusion_mode == "bayesian":
            if self.config.precision_mode == "inductive":
                self.w_direct = nn.Parameter(torch.zeros(3))
                self.c_direct = nn.Parameter(torch.tensor(_inv_softplus(self.config.init_tau_direct)))
                if self.config.use_diffusion:
                    self.w_diffused = nn.Parameter(torch.zeros(3))
                    self.c_diffused = nn.Parameter(torch.tensor(_inv_softplus(self.config.init_tau_diffused)))
            elif self.config.precision_mode == "constant":
                self.c_direct = nn.Parameter(torch.tensor(_inv_softplus(self.config.init_tau_direct)))
                if self.config.use_diffusion:
                    self.c_diffused = nn.Parameter(torch.tensor(_inv_softplus(self.config.init_tau_diffused)))
            elif self.config.precision_mode == "item_id":
                self.id_raw_direct = nn.Parameter(
                    torch.full((self.num_items,), _inv_softplus(self.config.init_tau_direct))
                )
                if self.config.use_diffusion:
                    self.id_raw_diffused = nn.Parameter(
                        torch.full((self.num_items,), _inv_softplus(self.config.init_tau_diffused))
                    )
        elif self.config.fusion_mode == "free_dual_gates":
            self.free_gate_alpha = nn.Linear(6, 1)
            self.free_gate_g = nn.Linear(6, 1)
            nn.init.zeros_(self.free_gate_alpha.weight)
            nn.init.constant_(self.free_gate_alpha.bias, 0.5)
            nn.init.zeros_(self.free_gate_g.weight)
            nn.init.zeros_(self.free_gate_g.bias)

        if self.config.learn_uncertainty_beta:
            init_b = max(self.config.uncertainty_beta, 0.05)
            self.raw_beta = nn.Parameter(torch.tensor(_inv_softplus(init_b), dtype=torch.float32))
        else:
            self.register_buffer("raw_beta", torch.tensor(float(self.config.uncertainty_beta), dtype=torch.float32))

        self.project_parameters()

    def parameter_groups(self) -> list[dict[str, Any]]:
        """Separate learning rates for dense item tables vs low-dimensional precision/gate parameters."""
        table_ids = {id(self.item_embedding.weight), id(self.history_embedding.weight), id(self.item_bias)}
        table_params = [p for p in self.parameters() if p.requires_grad and id(p) in table_ids]
        gate_params = [p for p in self.parameters() if p.requires_grad and id(p) not in table_ids]
        groups = [{"params": table_params, "lr": self.config.learning_rate}]
        if gate_params:
            lr_gate = (
                self.config.learning_rate * 2.0
                if self.config.precision_mode == "item_id"
                else self.config.precision_lr
            )
            groups.append({"params": gate_params, "lr": lr_gate})
        return groups

    def extra_parameter_count(self) -> int:
        backbone_ids = {id(self.item_embedding.weight), id(self.history_embedding.weight), id(self.item_bias)}
        return sum(p.numel() for p in self.parameters() if p.requires_grad and id(p) not in backbone_ids)

    def prior_precision(self) -> torch.Tensor:
        if not self.config.use_prior:
            return torch.zeros((), device=self.item_embedding.weight.device, dtype=self.item_embedding.weight.dtype)
        return F.softplus(self.raw_tau0) + self.config.precision_eps

    def effective_beta(self) -> torch.Tensor:
        if self.config.learn_uncertainty_beta:
            return F.softplus(self.raw_beta)
        return self.raw_beta.clamp_min(0.0)

    def item_precisions(self, graph: TransitionGraph) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.config.precision_eps
        if self.config.precision_mode == "inductive":
            tau_dir = F.softplus(graph.phi @ self.w_direct + self.c_direct) + eps
            if self.config.use_diffusion:
                tau_diff = F.softplus(graph.phi @ self.w_diffused + self.c_diffused)
            else:
                tau_diff = torch.zeros_like(tau_dir)
        elif self.config.precision_mode == "constant":
            val_dir = F.softplus(self.c_direct) + eps
            tau_dir = val_dir.expand(self.num_items)
            if self.config.use_diffusion:
                tau_diff = F.softplus(self.c_diffused).expand(self.num_items)
            else:
                tau_diff = torch.zeros_like(tau_dir)
        elif self.config.precision_mode == "item_id":
            tau_dir = F.softplus(self.id_raw_direct) + eps
            if self.config.use_diffusion:
                tau_diff = F.softplus(self.id_raw_diffused)
            else:
                tau_diff = torch.zeros_like(tau_dir)
        else:
            raise RuntimeError("Unreachable precision_mode")

        if self.config.use_diffusion and self.config.mask_isolated_diffusion:
            has_neighbors = (graph.collab_support > 0.0).to(tau_diff.dtype)
            tau_diff = tau_diff * has_neighbors
        return tau_dir, tau_diff

    def _compute_batch_posterior_bayesian(
        self,
        batch: ShortContextBatch,
        graph: TransitionGraph,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (mu_u, Lambda_u) with fused (f+1)-dim pooling (single embedding_bag per batch)."""
        assert self.inference_graph is not None
        S = self.history_embedding.weight
        M = graph.diffused_evidence(S) if self.config.use_diffusion else torch.zeros_like(S)
        tau_dir, tau_diff = self.item_precisions(graph)

        weighted_item_evidence = tau_dir[:, None] * S + tau_diff[:, None] * M  # (|I|, f)
        item_total_tau = tau_dir + tau_diff  # (|I|,)
        # Fuse [weighted_evidence, total_tau] into one (|I|, f + 1) table for a single bag op
        packed_table = torch.cat((weighted_item_evidence, item_total_tau[:, None]), dim=-1)

        B = len(batch.users)
        dim = S.shape[1]
        dtype = S.dtype
        device = S.device

        evidence_sum = torch.zeros((B, dim), device=device, dtype=dtype)
        sigma_u = torch.zeros(B, device=device, dtype=dtype)
        ctx_len = torch.zeros(B, device=device, dtype=dtype)

        full_mask = (~batch.use_short) & (~batch.is_empty)
        if bool(full_mask.any()):
            f_u = batch.users[full_mask]
            f_p = batch.positives[full_mask]
            pooled_packed = self._retained_history_sum(f_u, packed_table) - packed_table[f_p]
            evidence_sum[full_mask] = pooled_packed[:, :-1]
            sigma_u[full_mask] = pooled_packed[:, -1].clamp_min(0.0)
            ctx_len[full_mask] = (self.inference_graph.user_degree[f_u] - 1.0).clamp_min(1.0)

        if bool(batch.use_short.any()):
            m_float = batch.short_mask.to(dtype)
            packed_g = (packed_table[batch.short_items] * m_float.unsqueeze(-1)).sum(dim=1)
            evidence_sum[batch.use_short] = packed_g[:, :-1]
            sigma_u[batch.use_short] = packed_g[:, -1].clamp_min(0.0)
            ctx_len[batch.use_short] = batch.short_lengths.to(dtype).clamp_min(1.0)

        tau0 = self.prior_precision()
        lambda_u = (tau0 + sigma_u).clamp_min(self.config.precision_eps)
        mu_u = (tau0 * self.mu0[None, :] + evidence_sum) / lambda_u[:, None]
        if self.config.history_power != 1.0:
            active = ~batch.is_empty
            scale = torch.ones_like(ctx_len)
            scale[active] = ctx_len[active].pow(1.0 - self.config.history_power)
            mu_u = mu_u * scale[:, None]
        return mu_u, lambda_u

    def _compute_batch_heuristic_length(
        self,
        batch: ShortContextBatch,
        graph: TransitionGraph,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.inference_graph is not None
        filtered_s = graph.filter_items(self.history_embedding.weight, zero_diagonal=True)
        B = len(batch.users)
        dim = filtered_s.shape[1]
        dtype = filtered_s.dtype
        device = filtered_s.device

        z_u = torch.zeros((B, dim), device=device, dtype=dtype)
        lengths = torch.zeros(B, device=device, dtype=dtype)

        full_mask = (~batch.use_short) & (~batch.is_empty)
        if bool(full_mask.any()):
            f_u = batch.users[full_mask]
            f_p = batch.positives[full_mask]
            f_len = (self.inference_graph.user_degree[f_u] - 1.0).clamp_min(1.0)
            f_sum = self._retained_history_sum(f_u, filtered_s) - filtered_s[f_p]
            z_u[full_mask] = f_sum / f_len.sqrt()[:, None]
            lengths[full_mask] = f_len

        if bool(batch.use_short.any()):
            m_float = batch.short_mask.to(dtype)
            s_sum = (filtered_s[batch.short_items] * m_float.unsqueeze(-1)).sum(dim=1)
            s_len = batch.short_lengths.to(dtype).clamp_min(1.0)
            z_u[batch.use_short] = s_sum / s_len.sqrt()[:, None]
            lengths[batch.use_short] = s_len

        tau0 = self.prior_precision()
        alpha_u = lengths / (lengths + tau0).clamp_min(self.config.precision_eps)
        lambda_u = (tau0 + lengths).clamp_min(self.config.precision_eps)
        return alpha_u[:, None] * z_u, lambda_u

    def _free_dual_features(
        self,
        h_u: torch.Tensor,
        d_u: torch.Tensor,
        lengths: torch.Tensor,
        mean_log_deg: torch.Tensor,
        mean_collab: torch.Tensor,
    ) -> torch.Tensor:
        h_norm = h_u.norm(dim=-1)
        d_norm = d_u.norm(dim=-1)
        cos_hd = (h_u * d_u).sum(dim=-1) / (h_norm * d_norm + 1e-8)
        return torch.stack(
            (
                torch.log1p(lengths),
                mean_log_deg,
                mean_collab,
                cos_hd,
                torch.log1p(h_norm),
                torch.log1p(d_norm),
            ),
            dim=-1,
        )

    def _compute_batch_free_dual_gates(
        self,
        batch: ShortContextBatch,
        graph: TransitionGraph,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.inference_graph is not None
        S = self.history_embedding.weight
        M = graph.diffused_evidence(S)
        log_deg = torch.log1p(graph.item_degree)
        collab = graph.collab_support
        # Fuse [S, M, log_deg, collab] into a single (|I|, 2f + 2) table for one embedding_bag call
        dim = S.shape[1]
        packed = torch.cat((S, M, log_deg[:, None], collab[:, None]), dim=-1)

        B = len(batch.users)
        dtype = S.dtype
        device = S.device
        h_u = torch.zeros((B, dim), device=device, dtype=dtype)
        d_u = torch.zeros((B, dim), device=device, dtype=dtype)
        lengths = torch.zeros(B, device=device, dtype=dtype)
        mean_ld = torch.zeros(B, device=device, dtype=dtype)
        mean_cs = torch.zeros(B, device=device, dtype=dtype)

        full_mask = (~batch.use_short) & (~batch.is_empty)
        if bool(full_mask.any()):
            f_u = batch.users[full_mask]
            f_p = batch.positives[full_mask]
            f_len = (self.inference_graph.user_degree[f_u] - 1.0).clamp_min(1.0)
            p_sum = (self._retained_history_sum(f_u, packed) - packed[f_p]) / f_len[:, None]
            h_u[full_mask] = p_sum[:, :dim]
            d_u[full_mask] = p_sum[:, dim : 2 * dim]
            mean_ld[full_mask] = p_sum[:, 2 * dim]
            mean_cs[full_mask] = p_sum[:, 2 * dim + 1]
            lengths[full_mask] = f_len

        if bool(batch.use_short.any()):
            m_float = batch.short_mask.to(dtype)
            s_len = batch.short_lengths.to(dtype).clamp_min(1.0)
            p_sum = (packed[batch.short_items] * m_float.unsqueeze(-1)).sum(dim=1) / s_len[:, None]
            h_u[batch.use_short] = p_sum[:, :dim]
            d_u[batch.use_short] = p_sum[:, dim : 2 * dim]
            mean_ld[batch.use_short] = p_sum[:, 2 * dim]
            mean_cs[batch.use_short] = p_sum[:, 2 * dim + 1]
            lengths[batch.use_short] = s_len

        feats = self._free_dual_features(h_u, d_u, lengths, mean_ld, mean_cs)
        alpha_u = torch.sigmoid(self.free_gate_alpha(feats)).squeeze(-1)
        g_u = torch.sigmoid(self.free_gate_g(feats)).squeeze(-1)
        active = (~batch.is_empty).to(dtype)
        z_u = (active * alpha_u)[:, None] * ((1.0 - g_u)[:, None] * h_u + g_u[:, None] * d_u)
        return z_u, (1.0 + lengths)

    def short_context_ranking_loss(
        self,
        batch: ShortContextBatch,
        *,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Full-catalog softmax cross-entropy (bf16 GEMM + fp32 softmax) + exposure-weighted ridge."""
        graph = self._graph(training_mode=True)
        items = graph.filter_items(self.item_embedding.weight, zero_diagonal=True)

        if self.config.fusion_mode == "bayesian":
            mu_u, lambda_u = self._compute_batch_posterior_bayesian(batch, graph)
        elif self.config.fusion_mode == "heuristic_length":
            mu_u, lambda_u = self._compute_batch_heuristic_length(batch, graph)
        else:
            mu_u, lambda_u = self._compute_batch_free_dual_gates(batch, graph)

        beta = self.effective_beta()
        with amp_context(mu_u.device, enabled=use_amp):
            logits = mu_u @ items.T + self.item_bias
            if bool((beta > 0.0).item()) or self.config.learn_uncertainty_beta:
                item_norm_sq = items.square().sum(dim=-1)
                inv_lambda = lambda_u.reciprocal()
                logits = logits - 0.5 * beta * inv_lambda[:, None] * item_norm_sq[None, :]
            if self.config.ranking_temperature != 1.0:
                logits = logits / self.config.ranking_temperature

        masked_logits = self._mask_seen_and_cold(logits.float(), batch.users, batch.positives)
        ranking = F.cross_entropy(masked_logits, batch.positives, reduction="mean")
        parts = self.regularization_components()
        penalty = parts["item_ridge"] + parts["bias_penalty"]
        total = ranking + penalty
        return total, {
            "loss": float(total.detach()),
            "ranking": float(ranking.detach()),
            "penalty": float(penalty.detach()),
            "tau0": float(self.prior_precision().detach()),
            "beta": float(beta.detach()),
        }

    @torch.no_grad()
    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-graph inference representations using single fused sparse matmul."""
        graph = self._graph(training_mode=False)
        items = graph.filter_items(self.item_embedding.weight, zero_diagonal=True)
        S = self.history_embedding.weight

        if self.config.fusion_mode == "bayesian":
            M = graph.diffused_evidence(S) if self.config.use_diffusion else torch.zeros_like(S)
            tau_dir, tau_diff = self.item_precisions(graph)
            weighted_ev = tau_dir[:, None] * S + tau_diff[:, None] * M
            total_tau = tau_dir + tau_diff
            packed_out = graph.pool_user_sum(torch.cat((weighted_ev, total_tau[:, None]), dim=-1))
            ev_sum = packed_out[:, :-1]
            sigma_u = packed_out[:, -1].clamp_min(0.0)
            tau0 = self.prior_precision()
            lambda_u = (tau0 + sigma_u).clamp_min(self.config.precision_eps)
            user_vecs = (tau0 * self.mu0[None, :] + ev_sum) / lambda_u[:, None]
            if self.config.history_power != 1.0:
                deg = graph.user_degree
                scale = torch.where(deg > 0, deg.clamp_min(1.0).pow(1.0 - self.config.history_power), torch.ones_like(deg))
                user_vecs = user_vecs * scale[:, None]
        elif self.config.fusion_mode == "heuristic_length":
            filtered_s = graph.filter_items(S, zero_diagonal=True)
            deg = graph.user_degree
            pooled = graph.pool_user_sum(filtered_s) / deg.clamp_min(1.0).sqrt()[:, None]
            tau0 = self.prior_precision()
            alpha_u = deg / (deg + tau0).clamp_min(self.config.precision_eps)
            user_vecs = alpha_u[:, None] * pooled
            lambda_u = (tau0 + deg).clamp_min(self.config.precision_eps)
        else:
            M = graph.diffused_evidence(S)
            dim = S.shape[1]
            deg = graph.user_degree
            denom = deg.clamp_min(1.0)
            packed = torch.cat((S, M, torch.log1p(graph.item_degree)[:, None], graph.collab_support[:, None]), dim=-1)
            pooled = graph.pool_user_sum(packed) / denom[:, None]
            h_u = pooled[:, :dim]
            d_u = pooled[:, dim : 2 * dim]
            mean_ld = pooled[:, 2 * dim]
            mean_cs = pooled[:, 2 * dim + 1]
            feats = self._free_dual_features(h_u, d_u, deg, mean_ld, mean_cs)
            alpha_u = torch.sigmoid(self.free_gate_alpha(feats)).squeeze(-1)
            g_u = torch.sigmoid(self.free_gate_g(feats)).squeeze(-1)
            active = (deg > 0).to(S.dtype)
            user_vecs = (active * alpha_u)[:, None] * ((1.0 - g_u)[:, None] * h_u + g_u[:, None] * d_u)
            lambda_u = (1.0 + deg).clamp_min(self.config.precision_eps)

        beta = self.effective_beta()
        if float(beta.item()) > 0.0:
            u_extra = (-0.5 * beta * lambda_u.reciprocal()).unsqueeze(-1)
            i_extra = items.square().sum(dim=-1, keepdim=True)
            user_vecs = torch.cat([user_vecs, u_extra], dim=-1)
            items = torch.cat([items, i_extra], dim=-1)

        return user_vecs, items

    @torch.no_grad()
    def posterior_summary(self) -> dict[str, Any]:
        """Extract learned precisions tau_j, tilde_tau_j and emergent user gates alpha_u, g_u for RQ4."""
        graph = self._graph(training_mode=False)
        tau_dir, tau_diff = self.item_precisions(graph)
        tau0 = float(self.prior_precision().item())
        beta = float(self.effective_beta().item())

        packed_tau = graph.pool_user_sum(torch.stack((tau_dir, tau_diff), dim=-1)).clamp_min(0.0)
        sum_dir = packed_tau[:, 0]
        sum_diff = packed_tau[:, 1]
        sigma_u = sum_dir + sum_diff
        lambda_u = tau0 + sigma_u
        alpha_u = sigma_u / lambda_u.clamp_min(self.config.precision_eps)
        g_u = torch.where(sigma_u > 0, sum_diff / sigma_u.clamp_min(self.config.precision_eps), torch.zeros_like(sigma_u))

        params: dict[str, Any] = {
            "tau0": tau0,
            "beta": beta,
            "extra_parameter_count": self.extra_parameter_count(),
        }
        if self.config.fusion_mode == "bayesian" and self.config.precision_mode == "inductive":
            params["w_direct"] = self.w_direct.detach().cpu().tolist()
            params["c_direct"] = float(self.c_direct.detach().cpu().item())
            if self.config.use_diffusion:
                params["w_diffused"] = self.w_diffused.detach().cpu().tolist()
                params["c_diffused"] = float(self.c_diffused.detach().cpu().item())

        return {
            "tau_direct": tau_dir.detach().cpu().numpy(),
            "tau_diffused": tau_diff.detach().cpu().numpy(),
            "alpha_u": alpha_u.detach().cpu().numpy(),
            "g_u": g_u.detach().cpu().numpy(),
            "lambda_u": lambda_u.detach().cpu().numpy(),
            "parameters": params,
        }
