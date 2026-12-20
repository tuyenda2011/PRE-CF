"""Deterministic MostPop popularity reference and binary interaction CSR builder."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from src.evaluation.evaluator import Evaluator


def build_interaction_csr(train_df: pd.DataFrame, num_users: int, num_items: int) -> sparse.csr_matrix:
    """Build binary user-item CSR matrix X of shape (num_users, num_items)."""
    dedup = train_df.drop_duplicates(["u_idx", "i_idx"])
    u = dedup["u_idx"].to_numpy(dtype=np.int64)
    i = dedup["i_idx"].to_numpy(dtype=np.int64)
    data = np.ones(len(dedup), dtype=np.float32)
    return sparse.csr_matrix((data, (u, i)), shape=(num_users, num_items), dtype=np.float32)


def mostpop_predictions(x: sparse.csr_matrix, evaluator: Evaluator, max_k: int = 20) -> torch.Tensor:
    """Deterministic active-catalog popularity ranking, parallelized across CPU threads."""
    counts = np.asarray(x.sum(axis=0)).ravel()
    active = np.asarray(sorted(evaluator.candidate_items), dtype=np.int64)
    ordered = active[np.lexsort((active, -counts[active]))].tolist()
    eval_users = evaluator.eval_users
    history = evaluator.train_history

    def _rank_chunk(user_chunk: list[int]) -> np.ndarray:
        out = np.empty((len(user_chunk), max_k), dtype=np.int64)
        for row_idx, user in enumerate(user_chunk):
            seen = history.get(int(user))
            if not seen:
                out[row_idx] = ordered[:max_k]
                continue
            filled = 0
            for item_id in ordered:
                if item_id not in seen:
                    out[row_idx, filled] = item_id
                    filled += 1
                    if filled == max_k:
                        break
            if filled != max_k:
                raise ValueError(f"User {user} lacks {max_k} eligible candidates for MostPop")
        return out

    n_users = len(eval_users)
    workers = min(8, max(1, (os.cpu_count() or 4) // 2))
    if n_users >= 4096 and workers > 1:
        chunk_size = (n_users + workers - 1) // workers
        chunks = [eval_users[i : i + chunk_size] for i in range(0, n_users, chunk_size)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_rank_chunk, chunks))
        return torch.from_numpy(np.vstack(parts))
    return torch.from_numpy(_rank_chunk(eval_users))
