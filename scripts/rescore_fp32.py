"""Re-score finished Backbone and baseline checkpoints in float32 for exact precision parity with PRE-CF."""
from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from common import (
    add_common_args,
    density_tag,
    device,
    load_protocol,
    per_user_ndcg20,
    read_json,
    rel_path,
    write_json,
)
from validate_precf import paired_ci

from src.data.graph import build_lightgcn_norm_adj
from src.evaluation.evaluator import STRATA_DEFINITIONS
from src.models.backbone import BackboneCF, BackboneConfig
from src.models.baselines import (
    FISM,
    FISMConfig,
    LightCCF,
    LightCCFConfig,
    LightGCN,
    LightGCNConfig,
    MultVAE,
    MultVAEConfig,
)
from src.training.checkpoints import protocol_key
from src.training.trainer import build_protocol_evaluators

CLASSES = {
    "BackboneCF": (BackboneCF, BackboneConfig),
    "FISM": (FISM, FISMConfig),
    "MultVAE": (MultVAE, MultVAEConfig),
    "LightGCN": (LightGCN, LightGCNConfig),
    "LightCCF": (LightCCF, LightCCFConfig),
}


def load_run(run_dir: Path, protocol, run_device: torch.device):
    summary = read_json(run_dir / "completed.json")
    if read_json(run_dir / "identity.json")["protocol"] != protocol_key(protocol):
        raise ValueError(f"{run_dir}: trained on a different protocol")
    model_cls, config_cls = CLASSES[summary["model_class"]]
    valid = {f.name for f in fields(config_cls)}
    model = model_cls(
        protocol.num_users,
        protocol.num_items,
        config_cls(**{k: v for k, v in summary["config"].items() if k in valid}),
    ).to(run_device)
    if isinstance(model, (LightGCN, LightCCF)):
        model.set_graph(build_lightgcn_norm_adj(protocol.train_df, protocol.num_users, protocol.num_items, run_device))
    else:
        model.set_history(
            protocol.train_df["u_idx"].to_numpy(dtype=np.int64),
            protocol.train_df["i_idx"].to_numpy(dtype=np.int64),
        )
    saved = torch.load(run_dir / "best.pt", map_location=run_device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    return model.eval()


def main(argv: list[str] | None = None) -> None:
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run folders holding seed<s>/best.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)

    density = args.densities[0]
    tag = density_tag(density)
    protocol = load_protocol(args.dataset, density, args.density_seed)
    val_eval, test_eval = build_protocol_evaluators(protocol)
    run_device = device()
    out_root = args.results_dir / "fp32_rescore" / args.dataset / tag
    proposed = args.results_dir / args.dataset / tag / "precf"

    rows = {"PRE-CF": np.mean([per_user_ndcg20(proposed / f"seed{s}", "test", test_eval) for s in args.seeds], axis=0)}
    shift = {}
    for path in args.runs:
        name = path.parent.name if path.name.startswith("trial") else path.name
        fp32, bf16 = [], []
        for seed in args.seeds:
            model = load_run(path / f"seed{seed}", protocol, run_device)
            for ev in (val_eval, test_eval):
                ev.score_fn = model.get_user_rating_scores
            with torch.no_grad():
                users_emb, items_emb = model()
            run = out_root / name / f"seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            for split, ev in (("val", val_eval), ("test", test_eval)):
                preds = ev.get_predictions(users_emb, items_emb, run_device, use_amp=False)[0].numpy()
                np.save(run / f"{split}_predictions.npy", preds.astype(np.int64))
                np.save(run / f"{split}_users.npy", np.asarray(ev.eval_users, dtype=np.int64))
            fp32.append(per_user_ndcg20(run, "test", test_eval))
            bf16.append(per_user_ndcg20(path / f"seed{seed}", "test", test_eval))
            del model, users_emb, items_emb
            if run_device.type == "cuda":
                torch.cuda.empty_cache()
        rows[name] = np.mean(fp32, axis=0)
        shift[name] = (float(np.mean(bf16)), float(np.mean(fp32)))
        print(f"  {name:20s} test NDCG@20 bf16 {shift[name][0]:.5f} -> fp32 {shift[name][1]:.5f}", flush=True)

    degrees = protocol.user_train_degrees[np.asarray(test_eval.eval_users)]
    report = {"runs": [rel_path(p) for p in args.runs], "bf16_to_fp32": shift, "test": {}}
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
    write_json(out_root / "test_report.json", report)


if __name__ == "__main__":
    main()
