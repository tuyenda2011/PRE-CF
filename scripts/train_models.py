"""Train the shared zero-diagonal inductive backbone, official baselines, or diagnostic PEF-CF.

Examples:
  python scripts/train_models.py --dataset amazon_electronics --densities 0.25 0.5 0.75 1.0 --models backbone
  python scripts/train_models.py --dataset amazon_electronics --densities 0.5 --models fism multvae lightgcn lightccf
  python scripts/train_models.py --dataset amazon_electronics --densities 0.25 0.5 --models pefcf --seeds 42
"""
from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
from typing import Any

import yaml
from common import (
    add_common_args,
    device,
    ensure_mostpop,
    load_protocol,
    load_yaml,
    run_root,
    short_table,
    write_json,
)

from src.models.backbone import BackboneCF, BackboneConfig
from src.models.baselines import (
    BASELINE_NAMES,
    FISM,
    FISMConfig,
    LightCCF,
    LightCCFConfig,
    LightGCN,
    LightGCNConfig,
    MultVAE,
    MultVAEConfig,
)
from src.models.pefcf import PEFCF, PEFCFConfig
from src.training.trainer import train_inductive_model, train_sampled_baseline
from src.utils.seed import set_seed

BASELINES = {
    "fism": (FISM, FISMConfig),
    "multvae": (MultVAE, MultVAEConfig),
    "lightgcn": (LightGCN, LightGCNConfig),
    "lightccf": (LightCCF, LightCCFConfig),
}


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not key or not sep:
            raise ValueError(f"Override must look like key=value, got {pair!r}")
        out[key] = yaml.safe_load(value)
    return out


def build_config(cls, defaults: dict[str, Any], overrides: dict[str, Any]):
    cfg = dict(defaults)
    cfg.update(overrides)
    valid = {f.name for f in fields(cls)}
    if unknown := set(cfg) - valid:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**cfg)


def baseline_config(name: str, params: dict[str, Any], dim: int):
    _, cfg_cls = BASELINES[name]
    valid = {f.name for f in fields(cfg_cls)}
    if unknown := set(params) - valid:
        raise ValueError(f"Unknown {name} options: {sorted(unknown)}")
    kwargs = dict(params)
    if "embedding_dim" in valid:
        kwargs.setdefault("embedding_dim", dim)
    if "latent_dim" in valid:
        kwargs.setdefault("latent_dim", dim)
    return cfg_cls(**kwargs)


def run_inductive(name: str, protocol, root: Path, mostpop, args, overrides: dict[str, Any]) -> None:
    models_cfg = load_yaml("precf.yaml")
    folder = root / (args.run_name or ("backbone_zero_diag" if name == "backbone" else "pefcf"))
    for seed in args.seeds:
        set_seed(seed)  # seed the initial weights, not only training
        if name == "backbone":
            dataset_cfg = models_cfg.get("backbone_dataset_overrides", {}).get(protocol.dataset_name, {})
            cfg = build_config(BackboneConfig, {**models_cfg["backbone"], **dataset_cfg}, overrides)
            model = BackboneCF(protocol.num_users, protocol.num_items, cfg)
        else:
            cfg = build_config(PEFCFConfig, models_cfg["diagnostic_pefcf"], overrides)
            model = PEFCF(protocol.num_users, protocol.num_items, cfg)
        res = train_inductive_model(
            model,
            protocol,
            output_dir=folder / f"seed{seed}",
            seed=seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            patience=args.patience,
            eval_every=args.eval_every,
            device=device(),
            mostpop_val_preds=mostpop["val"],
            mostpop_test_preds=mostpop["test"],
        )
        print(f"[DONE] {name} seed={seed}: val {res['val_metrics']['NDCG@20']:.5f} | {short_table(res)}", flush=True)


def run_baseline(name: str, protocol, root: Path, mostpop, args) -> None:
    grid = load_yaml("baselines.yaml")[name]["grid"]
    model_cls, _ = BASELINES[name]
    dim = load_yaml("precf.yaml")["backbone"]["embedding_dim"]
    bsz = args.multvae_batch_size if name == "multvae" else args.baseline_batch_size

    # Step 1: tune strictly on validation (seed 42)
    best_idx, best_val = 0, -1.0
    tuning_seed = args.seeds[0]
    for idx, params in enumerate(grid):
        cfg = baseline_config(name, params, dim)
        set_seed(tuning_seed)
        res = train_sampled_baseline(
            model_cls(protocol.num_users, protocol.num_items, cfg),
            protocol,
            output_dir=root / name / f"trial{idx}" / f"seed{tuning_seed}",
            seed=tuning_seed,
            epochs=args.epochs,
            batch_size=bsz,
            eval_batch_size=args.eval_batch_size,
            patience=args.patience,
            eval_every=args.eval_every,
            device=device(),
            mostpop_val_preds=mostpop["val"],
            mostpop_test_preds=mostpop["test"],
        )
        val_ndcg = res["val_metrics"]["NDCG@20"]
        if val_ndcg > best_val:
            best_idx, best_val = idx, val_ndcg
        print(f"  [TUNE] {name} trial{idx}: val NDCG@20={val_ndcg:.5f}", flush=True)

    write_json(
        root / name / "selected_trial.json",
        {"trial": best_idx, "params": grid[best_idx], "tuning_seed": tuning_seed, "val_ndcg20": best_val},
    )

    # Step 2: train remaining seeds for the validation-selected trial
    cfg = baseline_config(name, grid[best_idx], dim)
    for seed in args.seeds[1:]:
        set_seed(seed)
        res = train_sampled_baseline(
            model_cls(protocol.num_users, protocol.num_items, cfg),
            protocol,
            output_dir=root / name / f"trial{best_idx}" / f"seed{seed}",
            seed=seed,
            epochs=args.epochs,
            batch_size=bsz,
            eval_batch_size=args.eval_batch_size,
            patience=args.patience,
            eval_every=args.eval_every,
            device=device(),
            mostpop_val_preds=mostpop["val"],
            mostpop_test_preds=mostpop["test"],
        )
        print(f"[DONE] {name} trial{best_idx} seed={seed}: {short_table(res)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    defaults = load_yaml("precf.yaml")["training"]
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("backbone", "pefcf", *BASELINE_NAMES),
        default=["backbone"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=defaults["seeds"])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--baseline-batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--multvae-batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--eval-batch-size", type=int, default=defaults["eval_batch_size"])
    parser.add_argument("--patience", type=int, default=defaults["patience"])
    parser.add_argument("--eval-every", type=int, default=defaults["eval_every"])
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Model config override key=value")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args(argv)
    overrides = parse_overrides(args.overrides)

    for density in args.densities:
        protocol = load_protocol(args.dataset, density, args.density_seed)
        root = run_root(args.results_dir, args.dataset, density)
        mostpop = ensure_mostpop(protocol, root, eval_batch_size=args.eval_batch_size)
        for name in args.models:
            if name in ("backbone", "pefcf"):
                run_inductive(name, protocol, root, mostpop, args, overrides)
            else:
                run_baseline(name, protocol, root, mostpop, args)


if __name__ == "__main__":
    main()
