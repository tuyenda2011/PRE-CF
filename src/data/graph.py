"""Sparse bipartite interaction graphs, zero-diagonal transition operator T^o, and structural item features."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly disabled")
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


class _SparseMatmul(torch.autograd.Function):
    """Differentiable sparse @ dense multiplication using a precomputed transpose CSR matrix."""

    @staticmethod
    def forward(ctx, matrix: torch.Tensor, transpose: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        ctx.transpose = transpose
        return torch.sparse.mm(matrix, dense)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return None, None, torch.sparse.mm(ctx.transpose, grad)


def sparse_matmul(
    matrix: torch.Tensor,
    dense: torch.Tensor,
    transpose: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute `matrix @ dense` with fast CSR backward pass."""
    return _SparseMatmul.apply(matrix, matrix if transpose is None else transpose, dense)


def to_csr(matrix: torch.Tensor) -> torch.Tensor:
    """Convert a PyTorch sparse tensor to CSR layout if not already CSR."""
    return matrix if matrix.layout == torch.sparse_csr else matrix.coalesce().to_sparse_csr()


def build_lightgcn_norm_adj(
    train_df: pd.DataFrame,
    num_users: int,
    num_items: int,
    device: torch.device,
) -> torch.Tensor:
    """Build symmetric normalized bipartite adjacency D^(-1/2) A D^(-1/2) in CSR layout for LightGCN."""
    u_idx = train_df["u_idx"].to_numpy(dtype=np.int64)
    i_idx = train_df["i_idx"].to_numpy(dtype=np.int64)
    r_mat = sp.csr_matrix(
        (np.ones(len(train_df), dtype=np.float32), (u_idx, i_idx)),
        shape=(num_users, num_items),
    )
    adj = sp.bmat([[None, r_mat], [r_mat.T, None]], format="csr", dtype=np.float32)
    rowsum = np.asarray(adj.sum(axis=1), dtype=np.float32).ravel()
    inv_sqrt = np.zeros_like(rowsum, dtype=np.float32)
    nz = rowsum > 0
    inv_sqrt[nz] = np.power(rowsum[nz], -0.5)
    d_mat = sp.diags(inv_sqrt)
    norm_adj = d_mat.dot(adj).dot(d_mat).tocoo()

    indices = torch.from_numpy(np.vstack((norm_adj.row, norm_adj.col)).astype(np.int64))
    values = torch.from_numpy(norm_adj.data.astype(np.float32))
    coo = torch.sparse_coo_tensor(
        indices,
        values,
        size=norm_adj.shape,
        device=device,
        is_coalesced=False,
    ).coalesce()
    return to_csr(coo)


class TransitionGraph:
    """Implicit two-step random-walk operator T and zero-diagonal T^o = T - diag(t_self).

    Built in O(|E|) time and O(|E| + |U| + |I|) space without materializing an |I| x |I| matrix.
    Exposes exact item structural features phi_j = [log(1 + c_j), 1 - t_self_j, log(1 + sum_k C_jk)].
    """

    def __init__(
        self,
        users: torch.Tensor | np.ndarray,
        items: torch.Tensor | np.ndarray,
        num_users: int,
        num_items: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        cooc_include_self: bool = False,
    ) -> None:
        if num_users < 1 or num_items < 1:
            raise ValueError("num_users and num_items must be positive")
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.device = device
        self.dtype = dtype
        self.cooc_include_self = bool(cooc_include_self)

        if isinstance(users, torch.Tensor):
            u_t = users.to(device=device, dtype=torch.long)
        else:
            u_arr = np.asarray(users, dtype=np.int64)
            u_t = torch.from_numpy(u_arr if u_arr.flags.writeable else u_arr.copy()).to(device=device)

        if isinstance(items, torch.Tensor):
            i_t = items.to(device=device, dtype=torch.long)
        else:
            i_arr = np.asarray(items, dtype=np.int64)
            i_t = torch.from_numpy(i_arr if i_arr.flags.writeable else i_arr.copy()).to(device=device)
        if u_t.ndim != 1 or u_t.shape != i_t.shape:
            raise ValueError("users and items must be matching 1D edge arrays")
        if u_t.numel() > 0:
            keys = (u_t * self.num_items + i_t).sort().values
            keys = torch.unique_consecutive(keys)
            u_t = keys // self.num_items
            i_t = keys % self.num_items
        else:
            keys = torch.empty(0, dtype=torch.long, device=device)

        self.edge_keys = keys
        self.edge_users = u_t
        self.edge_items = i_t

        self.user_degree = torch.bincount(u_t, minlength=self.num_users).to(dtype=dtype) if u_t.numel() else torch.zeros(self.num_users, device=device, dtype=dtype)
        self.item_degree = torch.bincount(i_t, minlength=self.num_items).to(dtype=dtype) if i_t.numel() else torch.zeros(self.num_items, device=device, dtype=dtype)

        ones = torch.ones(len(keys), device=device, dtype=dtype)
        fwd_coo = torch.sparse_coo_tensor(
            torch.stack((u_t, i_t)) if len(keys) else torch.empty((2, 0), dtype=torch.long, device=device),
            ones,
            size=(self.num_users, self.num_items),
            device=device,
        ).coalesce()
        rev_coo = fwd_coo.transpose(0, 1).coalesce()
        self.forward_csr = to_csr(fwd_coo)
        self.reverse_csr = to_csr(rev_coo)

        # Exact diagonal t_self_j = (1 / c_j) * sum_{u: X_{uj}=1} (1 / n_u), with fallback 1.0 for c_j == 0.
        inv_user_deg = torch.where(self.user_degree > 0, self.user_degree.reciprocal(), torch.zeros_like(self.user_degree))
        diag_accum = torch.zeros(self.num_items, device=device, dtype=dtype)
        if len(keys):
            diag_accum.scatter_add_(0, i_t, inv_user_deg[u_t])
        self.t_self = torch.where(
            self.item_degree > 0,
            (diag_accum / self.item_degree.clamp_min(1.0)).clamp(0.0, 1.0),
            torch.ones_like(self.item_degree),
        )
        self.collab_support = (1.0 - self.t_self).clamp(0.0, 1.0)

        # Exact co-occurrence row sums: sum_k C_{jk} = sum_{u: X_{uj}=1} n_u; off-diagonal subtracts c_j.
        cooc_total = torch.zeros(self.num_items, device=device, dtype=dtype)
        if len(keys):
            cooc_total.scatter_add_(0, i_t, self.user_degree[u_t])
        self.cooc_total = cooc_total
        self.cooc_offdiag = (cooc_total - self.item_degree).clamp_min(0.0)
        cooc_feature = self.cooc_total if self.cooc_include_self else self.cooc_offdiag

        # Structural inductive feature vector phi_j in R^3:
        # [log(1 + c_j), 1 - t_self_j, log(1 + sum_k C_jk)]
        self.phi = torch.stack(
            (
                torch.log1p(self.item_degree),
                self.collab_support,
                torch.log1p(cooc_feature),
            ),
            dim=-1,
        )

        # Positive exposure mass pi_i = (1 / |U_+|) sum_{u in U_+} X_{ui} / n_u  (sum_i pi_i = 1)
        self.positive_exposure = diag_accum / (self.user_degree > 0).sum().clamp_min(1).to(dtype=dtype)

    def apply_T(self, item_vectors: torch.Tensor) -> torch.Tensor:
        """Apply two-step transition T = D_I^-1 X^T D_U^-1 X (identity fallback on isolated items)."""
        user_means = sparse_matmul(self.forward_csr, item_vectors, self.reverse_csr) / self.user_degree.clamp_min(1.0)[:, None]
        item_out = sparse_matmul(self.reverse_csr, user_means, self.forward_csr) / self.item_degree.clamp_min(1.0)[:, None]
        return torch.where(self.item_degree[:, None] > 0, item_out, item_vectors)

    def apply_T_circ(self, item_vectors: torch.Tensor) -> torch.Tensor:
        """Apply zero-diagonal transition T^o = T - diag(t_self) in O(|E| f)."""
        full_step = self.apply_T(item_vectors)
        return full_step - self.t_self[:, None] * item_vectors

    def diffused_evidence(self, source_vectors: torch.Tensor) -> torch.Tensor:
        """Compute pure graph-diffused evidence M = 0.5 T^o S + 0.5 (T^o)^2 S."""
        hop1 = self.apply_T_circ(source_vectors)
        hop2 = self.apply_T_circ(hop1)
        return 0.5 * hop1 + 0.5 * hop2

    def filter_items(self, base_vectors: torch.Tensor, zero_diagonal: bool = True) -> torch.Tensor:
        """Apply degree-2 polynomial filter F(Op) E = (0.5 I + 0.25 Op + 0.25 Op^2) E."""
        step_fn = self.apply_T_circ if zero_diagonal else self.apply_T
        hop1 = step_fn(base_vectors)
        hop2 = step_fn(hop1)
        return 0.5 * base_vectors + 0.25 * hop1 + 0.25 * hop2

    def pool_user_sum(self, item_vectors: torch.Tensor) -> torch.Tensor:
        """Compute X @ item_vectors of shape (num_users, dim)."""
        return sparse_matmul(self.forward_csr, item_vectors, self.reverse_csr)
