"""Shared utilities for PRE-CF experiment scripts: protocol loading, MostPop, and checkpoints."""
from __future__ import annotations

import argparse
from dataclasses import fields
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import DensityProtocol, load_dataset_split, prepare_density_protocol
from src.evaluation.evaluator import Evaluator, evaluate_stratified_predictions
from src.evaluation.metrics import per_user_ranking_arrays
from src.models.backbone import BackboneCF, BackboneConfig
from src.models.baselines.mostpop import build_interaction_csr, mostpop_predictions
from src.models.pefcf import PEFCF, PEFCFConfig
from src.training.checkpoints import guard_directory, protocol_key
from src.training.trainer import build_protocol_evaluators
from src.utils.io import edge_hash, read_json, write_json

RESULTS_DIR = ROOT / "results"
INDUCTIVE_CLASSES = {"BackboneCF": (BackboneCF, BackboneConfig), "PEFCF": (PEFCF, PEFCFConfig)}


def load_yaml(name: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def dataset_dir(name: str) -> Path:
    candidate = ROOT / "data" / name
    if not candidate.is_dir():
        raise FileNotFoundError(f"Unknown dataset {name!r}; expected processed splits in {candidate}")
    return candidate


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--dataset", default="amazon_electronics")
    parser.add_argument("--densities", type=float, nargs="+", default=[0.5])
    parser.add_argument("--density-seed", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser


def density_tag(density: float) -> str:
    return f"d{round(density * 100):03d}"


def run_root(results_dir: Path, dataset: str, density: float) -> Path:
    return Path(results_dir) / dataset / density_tag(density)


def rel_path(path: Path) -> str:
    """Portable POSIX path relative to the repository root when possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def load_protocol(dataset: str, density: float, density_seed: int = 42) -> DensityProtocol:
    split = load_dataset_split(dataset_dir(dataset), name=dataset)
    return prepare_density_protocol(split, density=density, density_seed=density_seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone_checkpoint(run_dir: Path, protocol: DensityProtocol, run_device: torch.device):
    """Load a verified BackboneCF (or diagnostic PEFCF) checkpoint matching `protocol`."""
    summary = read_json(run_dir / "completed.json")
    model_name = summary["model_class"]
    if model_name not in INDUCTIVE_CLASSES:
        raise ValueError(f"{run_dir}: expected one of {sorted(INDUCTIVE_CLASSES)}, got {model_name}")
    if (run_dir / "identity.json").is_file():
        same = read_json(run_dir / "identity.json")["protocol"] == protocol_key(protocol)
    else:
        same = read_json(run_dir.parents[1] / "protocol.json")["train_edge_sha256"] == edge_hash(protocol.train_df)
    if not same:
        raise ValueError(f"{run_dir}: checkpoint was trained on a different protocol")
    model_cls, config_cls = INDUCTIVE_CLASSES[model_name]
    valid = {f.name for f in fields(config_cls)}
    model = model_cls(
        protocol.num_users,
        protocol.num_items,
        config_cls(**{k: v for k, v in summary["config"].items() if k in valid}),
    ).to(run_device)
    model.set_history(
        protocol.train_df["u_idx"].to_numpy(dtype=np.int64),
        protocol.train_df["i_idx"].to_numpy(dtype=np.int64),
    )
    saved = torch.load(run_dir / "best.pt", map_location=run_device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    return model.eval(), int(saved["epoch"])


def ensure_mostpop(protocol: DensityProtocol, root: Path, eval_batch_size: int = 2048) -> dict[str, np.ndarray]:
    """Compute or load deterministic MostPop Top-20 predictions for MostPopOverlap@20."""
    folder = root / "mostpop"
    guard_directory(folder, protocol_key(protocol))
    paths = {s: folder / f"{s}_predictions.npy" for s in ("val", "test")}
    if (
        all(p.is_file() and (folder / f"{split}_users.npy").is_file() for split, p in paths.items())
        and (folder / "completed.json").is_file()
    ):
        return {s: np.load(p) for s, p in paths.items()}

    folder.mkdir(parents=True, exist_ok=True)
    val_eval, test_eval = build_protocol_evaluators(protocol, eval_batch_size=eval_batch_size)
    x = build_interaction_csr(protocol.train_df, protocol.num_users, protocol.num_items)
    preds = {"val": mostpop_predictions(x, val_eval).numpy(), "test": mostpop_predictions(x, test_eval).numpy()}
    summary = finalize_predictions(protocol, "MostPop", {}, preds["val"], preds["test"], val_eval, test_eval, None)
    for s, p in paths.items():
        np.save(p, preds[s])
    np.save(folder / "val_users.npy", np.asarray(val_eval.eval_users, dtype=np.int64))
    np.save(folder / "test_users.npy", np.asarray(test_eval.eval_users, dtype=np.int64))
    write_json(folder / "completed.json", summary)
    write_json(
        root / "protocol.json",
        {
            "dataset": protocol.dataset_name,
            "density": protocol.density,
            "density_seed": protocol.density_seed,
            "train_edges": len(protocol.train_df),
            "train_edge_sha256": edge_hash(protocol.train_df),
            "active_items": len(protocol.candidate_items),
            "val_cohort": protocol.val_cohort_info,
            "test_cohort": protocol.test_cohort_info,
        },
    )
    return preds


def finalize_predictions(
    protocol: DensityProtocol,
    model_name: str,
    config: dict[str, Any],
    val_preds: np.ndarray,
    test_preds: np.ndarray,
    val_eval: Evaluator,
    test_eval: Evaluator,
    mostpop: dict[str, np.ndarray] | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute stratified validation and test metrics from saved Top-K prediction arrays."""
    retained = np.bincount(protocol.train_df["i_idx"].to_numpy(dtype=np.int64), minlength=protocol.num_items)
    full = np.bincount(protocol.full_train_df["i_idx"].to_numpy(dtype=np.int64), minlength=protocol.num_items)
    out: dict[str, Any] = {
        "model_class": model_name,
        "dataset": protocol.dataset_name,
        "density": protocol.density,
        "config": config,
    }
    for split_name, preds, ev in (("val", val_preds, val_eval), ("test", test_preds, test_eval)):
        strat = evaluate_stratified_predictions(
            preds,
            ev,
            protocol.user_train_degrees,
            retained,
            full_item_counts=full,
            mostpop_predictions=None if mostpop is None else mostpop[split_name],
        )
        out[f"{split_name}_metrics"] = {k: v for k, v in strat["overall"].items() if "@" in k}
        out[f"{split_name}_strata"] = strat["strata"]
    if extra:
        out.update(extra)
    return out


def per_user_ndcg20(run_dir: Path, split: str, evaluator: Evaluator) -> np.ndarray:
    """Per-user NDCG@20 aligned with evaluator.eval_users, recomputed from saved Top-K predictions."""
    preds = np.load(run_dir / f"{split}_predictions.npy")
    users_path = run_dir / f"{split}_users.npy"
    if users_path.is_file():
        users = np.load(users_path)
        if not np.array_equal(users, np.asarray(evaluator.eval_users, dtype=np.int64)):
            raise ValueError(f"{run_dir}: saved {split} users do not match the evaluator cohort")
    if evaluator.single_targets is None:
        raise ValueError("Per-user NDCG requires a single-target cohort")
    return per_user_ranking_arrays(preds, evaluator.single_targets, (20,))["NDCG@20"]


def short_table(summary: dict[str, Any], split: str = "test") -> str:
    strata = summary[f"{split}_strata"]
    cells = []
    for key in ("n_u==1", "n_u==2", "n_u<=2", "3<=n_u<=5", "n_u>5", "all"):
        entry = strata.get(key, {})
        if entry.get("n_users"):
            cells.append(f"{key}: {entry['NDCG@20']:.5f}")
    return " | ".join(cells)
