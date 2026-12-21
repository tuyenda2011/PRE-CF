"""Freeze the validation-selected PRE-CF tuple and evaluate test once in float32.

1. Reads `<results-dir>/<dataset>/d<pct>/precf/validation.npz`, selects the single tuple maximizing
   seed-averaged validation NDCG@20, and writes `frozen.json` before accessing test.
2. Evaluates validation and test in float32 for every seed and writes `seed<s>/completed.json` and `test_report.json`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from common import (
    add_common_args,
    density_tag,
    device,
    ensure_mostpop,
    finalize_predictions,
    load_backbone_checkpoint,
    load_protocol,
    per_user_ndcg20,
    read_json,
    rel_path,
    write_json,
)
from validate_precf import grid, paired_ci

from src.evaluation.evaluator import STRATA_DEFINITIONS
from src.models.precf import PRECFConfig, PairVotes, evidence_term
from src.training.trainer import build_protocol_evaluators


def score_and_save(
    config: PRECFConfig,
    base: Path,
    seeds: list[int],
    protocol,
    val_eval,
    test_eval,
    mostpop,
    votes: PairVotes,
    out_dir: Path,
    model_name: str,
) -> dict[str, list[np.ndarray]]:
    """Score validation and test with one frozen PRE-CF setting (float32) across all seeds."""
    run_device = device()
    log_pop = torch.from_numpy(votes.log_popularity).to(run_device)
    ours: dict[str, list[np.ndarray]] = {"val": [], "test": []}

    for seed in seeds:
        model, _ = load_backbone_checkpoint(base / f"seed{seed}", protocol, run_device)
        with torch.no_grad():
            users_emb, items_emb = model()
        bias = model.item_bias.detach().float()

        def score(u: torch.Tensor, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            n = torch.from_numpy(votes(u.cpu().numpy(), (config.user_weight,))[0]).to(u.device)
            return z[u].float() @ v.float().T + bias + evidence_term(n, config, log_pop)

        preds = {}
        for split, ev in (("val", val_eval), ("test", test_eval)):
            ev.score_fn = score
            preds[split] = ev.get_predictions(users_emb, items_emb, run_device, use_amp=False)[0].numpy()

        run = out_dir / f"seed{seed}"
        run.mkdir(parents=True, exist_ok=True)
        for split, ev in (("val", val_eval), ("test", test_eval)):
            np.save(run / f"{split}_predictions.npy", preds[split].astype(np.int64))
            np.save(run / f"{split}_users.npy", np.asarray(ev.eval_users, dtype=np.int64))
            ours[split].append(per_user_ndcg20(run, split, ev))

        summary = finalize_predictions(
            protocol,
            model_name,
            asdict(config),
            preds["val"],
            preds["test"],
            val_eval,
            test_eval,
            mostpop,
            {"seed": seed, "base": rel_path(base / f"seed{seed}")},
        )
        write_json(run / "completed.json", summary)
        print(
            f"  {model_name} seed {seed}: val {summary['val_metrics']['NDCG@20']:.5f} "
            f"test {summary['test_metrics']['NDCG@20']:.5f}",
            flush=True,
        )
        del model
    return ours


def main(argv: list[str] | None = None) -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--compare", type=Path, nargs="*", default=[])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)

    density = args.densities[0]
    root = args.results_dir / args.dataset / density_tag(density)
    out = root / "precf"
    saved = np.load(out / "validation.npz")
    configs = grid()
    mean = saved["scores"].mean(axis=(0, 2))
    best = int(np.argmax(mean[1:])) + 1
    config = configs[best - 1]
    frozen = {
        "config": asdict(config),
        "val_ndcg20_seed_mean": float(mean[best]),
        "backbone_val_ndcg20": float(mean[0]),
        "base": rel_path(args.base),
        "seeds": args.seeds,
        "rule": "argmax of seed-averaged NDCG@20 on all validation users",
    }
    if (out / "frozen.json").is_file():
        old = read_json(out / "frozen.json")
        if old["config"] != frozen["config"]:
            raise SystemExit(f"{out}/frozen.json already holds {old['config']}; refusing to overwrite")
    write_json(out / "frozen.json", frozen)
    print(f"FROZEN before test: {frozen['config']} (val {mean[best]:.5f}, backbone {mean[0]:.5f})", flush=True)

    protocol = load_protocol(args.dataset, density, args.density_seed)
    val_eval, test_eval = build_protocol_evaluators(protocol)
    mostpop = ensure_mostpop(protocol, root)
    votes = PairVotes(
        protocol.train_df["u_idx"].to_numpy(),
        protocol.train_df["i_idx"].to_numpy(),
        protocol.num_users,
        protocol.num_items,
    )
    ours = score_and_save(config, args.base, args.seeds, protocol, val_eval, test_eval, mostpop, votes, out, "PRE-CF")

    degrees = protocol.user_train_degrees[np.asarray(test_eval.eval_users)]
    rows = {
        "PRE-CF": np.mean(ours["test"], axis=0),
        "backbone": np.mean([per_user_ndcg20(args.base / f"seed{s}", "test", test_eval) for s in args.seeds], axis=0),
    }
    for path in args.compare:
        runs = [p for p in (path / f"seed{s}" for s in args.seeds) if (p / "test_predictions.npy").is_file()]
        label = path.parent.name if path.name.startswith("trial") else path.name
        rows[f"{label} [{len(runs)} seeds]"] = np.mean([per_user_ndcg20(p, "test", test_eval) for p in runs], axis=0)

    report = {"frozen": frozen, "test": {}}
    for stratum, mask_fn in STRATA_DEFINITIONS:
        m = mask_fn(degrees)
        if not m.any():
            continue
        report["test"][stratum] = {
            k: {
                "NDCG@20": float(x[m].mean()),
                "precf_change_pct": None if k == "PRE-CF" else paired_ci(rows["PRE-CF"][m], x[m]),
            }
            for k, x in rows.items()
        }
    write_json(out / "test_report.json", report)


if __name__ == "__main__":
    main()
