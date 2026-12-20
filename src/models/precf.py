"""PRE-CF (Pair-Reliable Evidence for Collaborative Filtering), pair-level evidence: how far to trust the link between a user's history and one candidate item.

  score(u, i) = base(u, i) + gamma * log(1 + N_ui / kappa) + delta * log(1 + c_i)
  N_ui = sum_{j in H_u} sum_{v holds j and i} (n_v - 1)^(-a)

N_ui counts the training users who link candidate i to the history H_u. kappa is the number of votes needed
before a link is trusted: at N_ui << kappa the term stays near zero. With no link the score is the base score.
c_i is the number of training users of item i; delta is a popularity prior that the validation set may switch off
(delta = 0). kappa = 1, a = 0 is the plain log co-occurrence count (the control without a reliability strength).
gamma, kappa, a and delta are hyperparameters chosen on validation; they are not learned with the training loss.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch


@dataclass(frozen=True)
class PRECFConfig:
    gamma: float = 1.0
    kappa: float = 1.0
    user_weight: float = 0.0
    popularity: float = 0.0

    def __post_init__(self) -> None:
        if self.gamma < 0 or self.kappa <= 0 or self.user_weight < 0 or self.popularity < 0:
            raise ValueError("gamma, user_weight and popularity must be >= 0 and kappa > 0")


class PairVotes:
    """Sparse co-user votes N_ui for batches of users, computed from training edges only."""

    def __init__(self, users: np.ndarray, items: np.ndarray, num_users: int, num_items: int) -> None:
        x = sp.csr_matrix((np.ones(len(users), dtype=np.float32), (users, items)), shape=(num_users, num_items))
        x.data[:] = 1.0  # repeated edges count once
        self.x = x
        self.xt = x.T.tocsr()
        self._others = np.maximum(np.diff(x.indptr) - 1, 1).astype(np.float32)
        self.log_popularity = np.log1p(np.diff(self.xt.indptr)).astype(np.float32)

    def __call__(self, users: np.ndarray, user_weights: tuple[float, ...] = (0.0,)) -> list[np.ndarray]:
        """Dense (len(users), num_items) votes, one array per exponent `a`.

        Entries on the user's own history include the user's own vote; callers mask those items anyway.
        """
        shared = (self.x[users] @ self.xt).tocsr()  # history items that each co-user shares with the user
        return [(shared @ sp.diags(self._others ** -a) @ self.x).toarray() for a in user_weights]


def evidence_term(votes: torch.Tensor, config: PRECFConfig,
                  log_popularity: torch.Tensor | None = None) -> torch.Tensor:
    """Term added to the base scores; `log_popularity` (= log(1 + c_i)) is needed when config.popularity > 0."""
    term = config.gamma * torch.log1p(votes / config.kappa)
    if config.popularity:
        if log_popularity is None:
            raise ValueError("popularity > 0 needs log_popularity")
        term = term + config.popularity * log_popularity
    return term
