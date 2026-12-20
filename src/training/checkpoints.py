"""Experiment identity and atomic recovery at validation boundaries."""

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.utils.io import read_json, write_json


def protocol_key(protocol):
    digest = hashlib.sha256()
    for frame in (
        protocol.full_train_df,
        protocol.train_df,
        protocol.warm_val_df,
        protocol.warm_test_df,
        protocol.val_mask_df,
        protocol.test_mask_df,
    ):
        edges = frame[["u_idx", "i_idx"]].to_numpy(dtype="<i8")
        digest.update(len(edges).to_bytes(8, "little"))
        digest.update(edges.tobytes())
    digest.update(np.asarray(sorted(protocol.candidate_items), dtype="<i8").tobytes())
    return [
        protocol.dataset_name,
        float(protocol.density),
        int(protocol.density_seed),
        int(protocol.num_users),
        int(protocol.num_items),
        digest.hexdigest(),
    ]


def mismatch(path):
    raise ValueError(
        f"Incompatible or incomplete results at {path}. Use a fresh output directory (--results-dir for run_trained.py)."
    )


def guard_directory(out, identity):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "identity.json"
    identity = json.loads(json.dumps(identity, allow_nan=False))
    if manifest.exists():
        recorded = read_json(manifest)
        # Original v3 MultVAE capped train at 2048 but wrote the requested
        # 8192 into both manifests. Only accept that exact historical pair.
        if isinstance(recorded, dict) and recorded.get("version") == 3 and recorded.get("model") in ("multvae", "MultVAE"):
            batch = recorded.get("training", recorded)
            if batch.get("batch_size") == 8192 and batch.get("eval_batch_size") == 2048:
                batch["batch_size"] = 2048
        if recorded != identity:
            mismatch(out)
    elif any(out.iterdir()):
        mismatch(out)
    else:
        write_json(manifest, identity)


def check_run(out, identity):
    guard_directory(out, identity)
    if (out / "completed.json").is_file():
        for name in (
            "val_users.npy",
            "test_users.npy",
            "val_predictions.npy",
            "test_predictions.npy",
            "best.pt",
            "history.csv",
        ):
            if not (out / name).is_file():
                mismatch(out)
        return read_json(out / "completed.json")
    return None


def atomic_save(state, path: Path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def save_best(path, model, epoch, seed, metrics):
    atomic_save(
        {
            "epoch": epoch,
            "seed": seed,
            "config": asdict(model.config),
            "val_metrics": metrics,
            "model_state_dict": model.state_dict(),
        },
        path,
    )


def save_progress(path, model, optimizer, rng, generator, rows, best_epoch, best_score, stale):
    device = next(model.parameters()).device
    atomic_save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rows": rows,
            "best_epoch": best_epoch,
            "best_score": best_score,
            "stale": stale,
            "steps": getattr(model, "_update_steps", None),
            "python": random.getstate(),
            "rng": rng.bit_generator.state,
            "numpy": _numpy_state(),
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "generator": generator.get_state() if generator is not None else None,
        },
        path,
    )


def _numpy_state():
    # Keep the NumPy array out of the weights_only checkpoint.
    kind, keys, pos, gaussian, cached = np.random.get_state()
    return kind, keys.tolist(), pos, gaussian, cached


def restore_progress(path, model, optimizer, rng, generator):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if state["steps"] is not None:
        model._update_steps = state["steps"]
    random.setstate(state["python"])
    rng.bit_generator.state = state["rng"]
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], next(model.parameters()).device)
    if generator is not None:
        generator.set_state(state["generator"])
    return state["rows"], state["best_epoch"], state["best_score"], state["stale"]
