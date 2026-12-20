"""Validation-frozen ablation study for PRE-CF (Table 4).

Evaluates each ablated variant after freezing its best validation setting:
  - w/o popularity prior  (delta = 0)
  - w/o shrinkage         (kappa = 1, a = 0, delta = 0)
  - w/o pair evidence     (gamma = 0)
  - w/o backbone          (co-purchase evidence only, deterministic)
It also writes the link coverage (share of held-out targets with N_ui > 0) to `ablation/link_coverage.json`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import torch
from common import (
    add_common_args,
    density_tag,
    device,
    ensure_mostpop,
    finalize_predictions,
    load_protocol,
    read_json,
    write_json,
)
from evaluate_precf import score_and_save
from validate_precf import KAPPAS, USER_WEIGHTS, ablation_families, grid, score_grid

from src.evaluation.evaluator import STRATA_DEFINITIONS
from src.models.precf import PRECFConfig, PairVotes, evidence_term
from src.training.trainer import build_protocol_evaluators

ROWS = {
    "popularity prior only": "popularity_only",
    "log count (no kappa)": "log_count",
    "PRE-CF without popularity prior": "no_popularity",
}


COOC_POPULARITY: tuple[float, ...] = (0.01, 0.1, 0.25, 0.5, 1.0)  # 0.01 only breaks ties among unlinked items


class _ZeroModel(torch.nn.Module):
    """Stands in for a trained backbone: all embeddings and biases are zero, so only the evidence term ranks."""

    def __init__(self, num_users: int, num_items: int, run_device: torch.device) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, device=run_device))
        self.users = torch.zeros(num_users, 1, device=run_device)
        self.items = torch.zeros(num_items, 1, device=run_device)
        self.item_bias = torch.zeros(num_items, device=run_device)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.users, self.items


def link_coverage(votes: PairVotes, evaluator, degrees: np.ndarray, batch: int = 2048) -> dict[str, float]:
    """Share of held-out targets i with N_ui > 0 (co-purchased with the user's history), per user group."""
    users = np.asarray(evaluator.eval_users, dtype=np.int64)
    targets = np.asarray(evaluator.single_targets)
    linked = np.zeros(len(users), dtype=bool)
    for s in range(0, len(users), batch):
        n = votes(users[s : s + batch], (0.0,))[0]
        linked[s : s + batch] = n[np.arange(len(n)), targets[s : s + batch]] > 0
    return {name: float(linked[m].mean()) for name, fn in STRATA_DEFINITIONS if (m := fn(degrees)).any()}


@torch.no_grad()
def run_cooccurrence_only(protocol, val_eval, test_eval, mostpop, votes: PairVotes, out_dir: Path) -> dict:
    """w/o backbone ablation: score = log(1 + N_ui / kappa) + delta * log(1 + c_i), no embeddings.

    kappa, a and delta are chosen on all validation users and written to `cooccurrence_only_frozen.json`
    before test is scored. The row is deterministic, so it is saved as seed0.
    """
    run_device = device()
    configs = [PRECFConfig(1.0, k, a, p) for p, a, k in product(COOC_POPULARITY, USER_WEIGHTS, KAPPAS)]
    zero = _ZeroModel(protocol.num_users, protocol.num_items, run_device)
    mean = score_grid([zero], protocol, val_eval, configs)[0].mean(axis=1)  # index 0 = all-zero scores
    best = int(np.argmax(mean[1:])) + 1
    config = configs[best - 1]
    frozen = {
        "config": asdict(config),
        "val_ndcg20": float(mean[best]),
        "rule": "argmax of NDCG@20 on all validation users; no backbone",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cooccurrence_only_frozen.json"
    if path.is_file() and read_json(path)["config"] != frozen["config"]:
        raise SystemExit(f"{path} already holds {read_json(path)['config']}; refusing to overwrite")
    write_json(path, frozen)

    log_pop = torch.from_numpy(votes.log_popularity).to(run_device)

    def score(u: torch.Tensor, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        n = torch.from_numpy(votes(u.cpu().numpy(), (config.user_weight,))[0]).to(u.device)
        return evidence_term(n, config, log_pop)

    preds = {}
    for split, ev in (("val", val_eval), ("test", test_eval)):
        ev.score_fn = score
        preds[split] = ev.get_predictions(*zero(), run_device, use_amp=False)[0].numpy()

    run = out_dir / "cooccurrence_only" / "seed0"
    run.mkdir(parents=True, exist_ok=True)
    for split, ev in (("val", val_eval), ("test", test_eval)):
        np.save(run / f"{split}_predictions.npy", preds[split].astype(np.int64))
        np.save(run / f"{split}_users.npy", np.asarray(ev.eval_users, dtype=np.int64))
    summary = finalize_predictions(
        protocol, "cooccurrence_only", asdict(config), preds["val"], preds["test"], val_eval, test_eval, mostpop,
        {"deterministic": True},
    )
    write_json(run / "completed.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)

    density = args.densities[0]
    root = args.results_dir / args.dataset / density_tag(density)
    out = root / "precf"
    proposed = read_json(out / "frozen.json")["config"]
    configs = grid()
    mean = np.load(out / "validation.npz")["scores"].mean(axis=(0, 2))
    allowed = ablation_families(configs)

    frozen = {}
    for name, slug in ROWS.items():
        best = max(allowed[name], key=lambda c: mean[c])
        frozen[slug] = {
            "row": name,
            "config": asdict(configs[best - 1]),
            "val_ndcg20_seed_mean": float(mean[best]),
            "same_as_proposed": asdict(configs[best - 1]) == proposed,
        }

    path = out / "ablation" / "frozen.json"
    if path.is_file():
        old = read_json(path)
        if {k: v["config"] for k, v in old.items()} != {k: v["config"] for k, v in frozen.items()}:
            raise SystemExit(f"{path} already holds other settings; refusing to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, frozen)

    protocol = load_protocol(args.dataset, density, args.density_seed)
    val_eval, test_eval = build_protocol_evaluators(protocol)
    mostpop = ensure_mostpop(protocol, root)
    votes = PairVotes(
        protocol.train_df["u_idx"].to_numpy(),
        protocol.train_df["i_idx"].to_numpy(),
        protocol.num_users,
        protocol.num_items,
    )
    for slug, f in frozen.items():
        if not f["same_as_proposed"]:
            score_and_save(
                PRECFConfig(**f["config"]),
                args.base,
                args.seeds,
                protocol,
                val_eval,
                test_eval,
                mostpop,
                votes,
                out / "ablation" / slug,
                f"backbone+{slug}",
            )
    coverage = {
        split: link_coverage(votes, ev, protocol.user_train_degrees[np.asarray(ev.eval_users)])
        for split, ev in (("val", val_eval), ("test", test_eval))
    }
    write_json(out / "ablation" / "link_coverage.json", coverage)
    print(f"  link coverage (test, all users): {coverage['test']['all']:.4f}", flush=True)
    cooc = run_cooccurrence_only(protocol, val_eval, test_eval, mostpop, votes, out / "ablation")
    print(f"  cooccurrence_only: test NDCG@20={cooc['test_metrics']['NDCG@20']:.5f}", flush=True)


if __name__ == "__main__":
    main()
