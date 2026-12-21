"""Validation-only grid search for PRE-CF pair-level shrinkage hyperparameters (gamma, kappa, a, delta).

Nothing is trained and the test split is never accessed.
Writes `<results-dir>/<dataset>/d<pct>/precf/validation.{json,npz}`.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from common import (
    add_common_args,
    density_tag,
    device,
    load_backbone_checkpoint,
    load_protocol,
    load_yaml,
    per_user_ndcg20,
    rel_path,
    write_json,
)

from src.evaluation.evaluator import STRATA_DEFINITIONS
from src.models.precf import PRECFConfig, PairVotes, evidence_term
from src.training.trainer import build_protocol_evaluators

_GRID_CFG = load_yaml("precf.yaml")["precf_grid"]
GAMMAS: tuple[float, ...] = tuple(float(x) for x in _GRID_CFG["gamma"])
KAPPAS: tuple[float, ...] = tuple(float(x) for x in _GRID_CFG["kappa"])
USER_WEIGHTS: tuple[float, ...] = tuple(float(x) for x in _GRID_CFG["user_weight"])
POPULARITY: tuple[float, ...] = tuple(float(x) for x in _GRID_CFG["popularity"])


def grid() -> list[PRECFConfig]:
    return (
        [PRECFConfig(g, k, a, p) for p, a, k, g in product(POPULARITY, USER_WEIGHTS, KAPPAS, GAMMAS)]
        + [PRECFConfig(0.0, 1.0, 0.0, p) for p in POPULARITY[1:]]
    )


@torch.no_grad()
def score_grid(models, protocol, evaluator, configs: list[PRECFConfig], batch_size: int = 2048) -> np.ndarray:
    """Compute per-user NDCG@20 of shape (seeds, 1 + len(configs), users); index 0 is the backbone."""
    run_device = next(models[0].parameters()).device
    votes = PairVotes(
        protocol.train_df["u_idx"].to_numpy(),
        protocol.train_df["i_idx"].to_numpy(),
        protocol.num_users,
        protocol.num_items,
    )
    users = np.asarray(evaluator.eval_users, dtype=np.int64)
    targets = evaluator.single_targets
    excluded, _, _ = evaluator._masks(run_device)
    tables = [(*m(), m.item_bias) for m in models]
    log_pop = torch.from_numpy(votes.log_popularity).to(run_device)
    out = np.zeros((len(models), 1 + len(configs), len(users)), dtype=np.float32)

    for start in range(0, len(users), batch_size):
        u = users[start : start + batch_size]
        t = torch.as_tensor(targets[start : start + batch_size], device=run_device)[:, None]
        seen = [(row, i) for row, user in enumerate(u) for i in evaluator.train_history.get(int(user), ())]
        if seen:
            rows, items = torch.as_tensor(np.array(seen, dtype=np.int64).reshape(-1, 2).T, device=run_device)
        else:
            rows = items = torch.empty(0, dtype=torch.long, device=run_device)
        by_weight = {a: torch.from_numpy(v).to(run_device) for a, v in zip(USER_WEIGHTS, votes(u, USER_WEIGHTS))}
        base = [z[torch.as_tensor(u, device=run_device)].float() @ v.float().T + b.float() for z, v, b in tables]

        for c, config in enumerate([None, *configs]):
            term = 0.0 if config is None else evidence_term(by_weight[config.user_weight], config, log_pop)
            for s, scores in enumerate(base):
                total = scores + term
                if excluded is not None:
                    total[:, excluded] = float("-inf")
                if len(rows):
                    total[rows, items] = float("-inf")
                rank = (total > total.gather(1, t)).sum(dim=1)
                gain = torch.where(rank < 20, 1.0 / torch.log2(rank + 2.0), 0.0)
                out[s, c, start : start + len(u)] = gain.cpu().numpy()
    return out


def two_fold(scores: np.ndarray, allowed: list[int], half: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Seed-averaged per-user NDCG@20 using 2-fold cross-selection over validation users."""
    mean = scores.mean(axis=0)
    out, picked = np.zeros(mean.shape[1]), []
    for pick in (half, ~half):
        best = max(allowed, key=lambda c: mean[c, pick].mean())
        out[~pick] = mean[best, ~pick]
        picked.append(best)
    return out, picked


def ablation_families(configs: list[PRECFConfig]) -> dict[str, list[int]]:
    """Grid index subsets (1-based; 0 = backbone) corresponding to each ablation family."""
    everything = list(range(1, 1 + len(configs)))

    def subset(pred):
        return [c for c in everything if pred(configs[c - 1])]

    return {
        "popularity prior only": subset(lambda f: f.gamma == 0),
        "log count (no kappa)": subset(lambda f: f.gamma > 0 and f.kappa == 1.0 and f.user_weight == 0.0 and f.popularity == 0),
        "PRE-CF without popularity prior": subset(lambda f: f.gamma > 0 and f.popularity == 0),
        "PRE-CF": everything,
    }


def paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 0, draws: int = 1000) -> list[float]:
    """Relative change (%) of `a` over `b` with a 95% paired user bootstrap interval."""
    rng = np.random.default_rng(seed)
    diff = a - b
    denom = float(b.mean())
    if denom == 0.0:
        return [0.0, 0.0, 0.0]
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(draws)]
    return [float(100.0 * x / denom) for x in (diff.mean(), *np.quantile(boot, [0.025, 0.975]))]


def main(argv: list[str] | None = None) -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--base", type=Path, required=True, help="Backbone run directory containing seed<s>/")
    parser.add_argument("--compare", type=Path, nargs="*", default=[])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)
    if len(args.densities) != 1:
        parser.error("Provide exactly one density matching --base")

    density = args.densities[0]
    protocol = load_protocol(args.dataset, density, args.density_seed)
    evaluator, _ = build_protocol_evaluators(protocol)
    models = [load_backbone_checkpoint(args.base / f"seed{s}", protocol, device())[0] for s in args.seeds]
    configs = grid()
    scores = score_grid(models, protocol, evaluator, configs)
    users = np.asarray(evaluator.eval_users, dtype=np.int64)
    half = np.random.default_rng(2026).random(len(users)) < 0.5

    rows = {"backbone": scores[:, 0].mean(axis=0)}
    picked = {}
    for name, allowed in ablation_families(configs).items():
        rows[name], picked[name] = two_fold(scores, allowed, half)
    for path in args.compare:
        runs = [p for p in (path / f"seed{s}" for s in args.seeds) if (p / "val_predictions.npy").is_file()]
        if not runs:
            raise FileNotFoundError(f"{path}: no saved validation predictions")
        label = path.parent.name if path.name.startswith("trial") else path.name
        rows[f"{label} [{len(runs)} seeds]"] = np.mean([per_user_ndcg20(p, "val", evaluator) for p in runs], axis=0)

    degrees = protocol.user_train_degrees[users]
    report = {
        "dataset": args.dataset,
        "density": density,
        "base": rel_path(args.base),
        "seeds": args.seeds,
        "picked": {k: [vars(configs[c - 1]) for c in v] for k, v in picked.items()},
        "strata": {},
    }
    for stratum, mask_fn in STRATA_DEFINITIONS:
        m = mask_fn(degrees)
        if not m.any():
            continue
        report["strata"][stratum] = {
            name: {
                "NDCG@20": float(x[m].mean()),
                "precf_change_pct": None if name == "PRE-CF" else paired_ci(rows["PRE-CF"][m], x[m]),
            }
            for name, x in rows.items()
        }

    out = args.results_dir / args.dataset / density_tag(density) / "precf"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "validation.json", report)
    np.savez_compressed(out / "validation.npz", users=users, half=half, scores=scores)
    print(f"Saved validation grid to {out}", flush=True)


if __name__ == "__main__":
    main()
