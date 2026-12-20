"""Unified GPU training loops for PEF-CF, BackboneCF, and all Trained Baselines.

Every run automatically persists full parameters, environment metadata, and complete logs:
  - `run_config.json`: written at start of run (all model hyperparameters, training args, dataset & GPU specs)
  - `train.log`: full timestamped training log (header, every epoch's loss/grad/val metrics, final test strata)
  - `history.csv`: incrementally flushed per-epoch metrics, timings, gradient norms, GPU VRAM, and PEF-CF precisions
  - `best.pt`: best validation NDCG@20 checkpoint
  - `val_predictions.npy`, `test_predictions.npy`, `val_users.npy`, `test_users.npy`
  - `completed.json`: full structured run summary, parameters, timing, hardware, and stratified metrics
"""
from __future__ import annotations

import math
import platform
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.dataset import DensityProtocol
from src.data.graph import build_lightgcn_norm_adj
from src.data.samplers import QuerySampler, ShortHistoryEpochSampler
from src.evaluation.evaluator import Evaluator, evaluate_stratified_predictions
from src.models.backbone import BackboneCF
from src.models.baselines.fism import FISM
from src.models.baselines.lightccf import LightCCF
from src.models.baselines.lightgcn import LightGCN
from src.models.baselines.multvae import MultVAE
from src.models.pefcf import PEFCF
from src.training.checkpoints import check_run, protocol_key, restore_progress, save_best, save_progress
from src.training.projected_optimizer import project_adam_parameter
from src.utils.io import write_json
from src.utils.runtime import amp_context, configure_runtime, release_gpu_memory
from src.utils.seed import set_seed

TrainedBaselineModel = FISM | MultVAE | LightGCN | LightCCF


def _env_metadata(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "platform": platform.platform(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_vram_mb"] = round(props.total_memory / (1024 ** 2), 1)
    return info


def _gpu_mem_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    return 0.0


def _total_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class _RunLogger:
    """Writes timestamped lines to `<output_dir>/train.log` and optionally mirrors to stdout."""

    def __init__(self, log_path: Path, verbose: bool = True) -> None:
        self.log_path = log_path
        self.verbose = verbose
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.log_path.open("a", encoding="utf-8")

    def log(self, message: str, *, echo: bool | None = None) -> None:
        ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        self._fp.write(f"[{ts}] {message}\n")
        self._fp.flush()
        if (self.verbose if echo is None else echo):
            print(message, flush=True)

    def log_header(self, run_meta: dict[str, Any]) -> None:
        self.log("=" * 90, echo=False)
        self.log(
            f"START RUN | model={run_meta['model_class']} | dataset={run_meta['dataset']} | "
            f"d={run_meta['density']} | seed={run_meta['seed']}",
            echo=False,
        )
        self.log(f"Environment: {run_meta['env']}", echo=False)
        self.log(
            f"Catalog: users={run_meta['num_users']:,}, items={run_meta['num_items']:,}, "
            f"train_edges={run_meta['train_edges']:,}, active_items={run_meta['active_items']:,}",
            echo=False,
        )
        self.log(
            f"Parameters: total_trainable={run_meta['total_parameters']:,}, "
            f"extra_pefcf={run_meta['extra_parameters']:,}",
            echo=False,
        )
        self.log(f"Model config: {run_meta['config']}", echo=False)
        self.log(f"Training args: {run_meta['training_args']}", echo=False)
        self.log("=" * 90, echo=False)

    def log_final_strata(self, split_name: str, strata: dict[str, Any]) -> None:
        self.log(f"--- Final {split_name.upper()} Stratified Metrics ---", echo=False)
        for key in ("n_u==1", "n_u==2", "n_u<=2", "3<=n_u<=5", "n_u>5", "all"):
            st = strata.get(key, {})
            if not st.get("n_users"):
                continue
            ov = st.get("MostPopOverlap@20")
            ov_str = f" | PopOverlap@20={ov:.4f}" if ov is not None else ""
            self.log(
                f"  [{key:9s}] n={st['n_users']:6d} | NDCG@10={st['NDCG@10']:.5f} | "
                f"NDCG@20={st['NDCG@20']:.5f} | Recall@10={st['Recall@10']:.5f} | "
                f"Recall@20={st['Recall@20']:.5f} | Cov@20={st['Coverage@20']:.4f}{ov_str}",
                echo=False,
            )

    def close(self) -> None:
        self._fp.close()


class ActiveNegativeSampler:
    """Fast vectorized negative item sampler over active catalog items excluding user history."""

    def __init__(self, train_df: pd.DataFrame, num_users: int, num_items: int) -> None:
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.active_items = np.sort(train_df["i_idx"].unique().astype(np.int64))
        self.num_active = len(self.active_items)
        edges = train_df[["u_idx", "i_idx"]].drop_duplicates()
        keys = edges["u_idx"].to_numpy(dtype=np.int64) * self.num_items + edges["i_idx"].to_numpy(dtype=np.int64)
        self.seen_keys = np.sort(keys)

    def sample(self, users: np.ndarray, k_neg: int, rng: np.random.Generator) -> np.ndarray:
        B = len(users)
        neg = self.active_items[rng.integers(self.num_active, size=(B, k_neg))]
        u_base = users.astype(np.int64)[:, None] * self.num_items
        for _ in range(6):
            q_keys = (u_base + neg).ravel()
            idx = np.minimum(np.searchsorted(self.seen_keys, q_keys), len(self.seen_keys) - 1)
            collision = (self.seen_keys[idx] == q_keys).reshape(B, k_neg)
            n_col = int(collision.sum())
            if n_col == 0:
                return neg
            neg[collision] = self.active_items[rng.integers(self.num_active, size=n_col)]
        # The last redraw can still collide. Sample exactly from the complement.
        keys = u_base + neg
        idx = np.searchsorted(self.seen_keys, keys).clip(max=len(self.seen_keys) - 1)
        bad = self.seen_keys[idx] == keys
        for user in np.unique(users[bad.any(axis=1)]):
            base = int(user) * self.num_items
            lo, hi = np.searchsorted(self.seen_keys, [base, base + self.num_items])
            available = np.setdiff1d(self.active_items, self.seen_keys[lo:hi] - base, assume_unique=True)
            if not len(available):
                raise ValueError(f"User {user} has no unseen active item")
            mask = bad & (users[:, None] == user)
            neg[mask] = rng.choice(available, size=int(mask.sum()))
        return neg


def build_protocol_evaluators(
    protocol: DensityProtocol,
    eval_batch_size: int = 2048,
) -> tuple[Evaluator, Evaluator]:
    val_eval = Evaluator(
        mask_history_df=protocol.val_mask_df,
        eval_df=protocol.warm_val_df,
        num_users=protocol.num_users,
        num_items=protocol.num_items,
        k_list=[10, 20],
        batch_size=eval_batch_size,
        candidate_items=protocol.candidate_items,
    )
    test_eval = Evaluator(
        mask_history_df=protocol.test_mask_df,
        eval_df=protocol.warm_test_df,
        num_users=protocol.num_users,
        num_items=protocol.num_items,
        k_list=[10, 20],
        batch_size=eval_batch_size,
        candidate_items=protocol.candidate_items,
    )
    return val_eval, test_eval


def _pefcf_precision_snapshot(model: PEFCF) -> dict[str, Any]:
    snap: dict[str, Any] = {
        "tau0": float(model.prior_precision().detach().cpu().item()),
        "beta": float(model.effective_beta().detach().cpu().item()),
    }
    if model.config.fusion_mode == "bayesian" and model.config.precision_mode == "inductive":
        w_d = model.w_direct.detach().cpu().tolist()
        snap.update(
            {
                "w_direct_0": w_d[0],
                "w_direct_1": w_d[1],
                "w_direct_2": w_d[2],
                "c_direct": float(model.c_direct.detach().cpu().item()),
            }
        )
        if model.config.use_diffusion:
            w_m = model.w_diffused.detach().cpu().tolist()
            snap.update(
                {
                    "w_diffused_0": w_m[0],
                    "w_diffused_1": w_m[1],
                    "w_diffused_2": w_m[2],
                    "c_diffused": float(model.c_diffused.detach().cpu().item()),
                }
            )
    return snap


def _should_stop(stale_epochs: int, patience: int) -> bool:
    return patience > 0 and stale_epochs >= patience


def _resume(latest, model, optimizer, rng, generator, seed, logger, verbose):
    rows, best_epoch, best_score, stale = restore_progress(latest, model, optimizer, rng, generator)
    last = rows[-1]
    best_path = latest.with_name("best.pt")
    # last.pt commits first, so a crash may have interrupted the best.pt write.
    if last["epoch"] == best_epoch:
        metrics = {k: v for k, v in last.items() if "@" in k}
        save_best(best_path, model, best_epoch, seed, metrics)
    elif not best_path.exists():
        raise FileNotFoundError(f"Cannot recover best epoch {best_epoch}: missing {best_path}")
    pd.DataFrame(rows).to_csv(latest.with_name("history.csv"), index=False)
    logger.log(f"  Restored through epoch {last['epoch']}.", echo=verbose)
    return rows, best_epoch, best_score, stale


def train_inductive_model(
    model: PEFCF | BackboneCF,
    protocol: DensityProtocol,
    output_dir: Path | str,
    *,
    seed: int = 42,
    epochs: int = 300,
    batch_size: int = 8192,
    patience: int = 0,
    eval_every: int = 1,
    eval_batch_size: int | None = None,
    device: torch.device | None = None,
    mostpop_val_preds: torch.Tensor | np.ndarray | None = None,
    mostpop_test_preds: torch.Tensor | np.ndarray | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train PEFCF or BackboneCF with full parameter/log recording and best validation NDCG@20 checkpoint."""
    if eval_batch_size is None:
        eval_batch_size = 2048
    if min(batch_size, eval_batch_size) <= 0:
        raise ValueError("Batch sizes must be positive")
    if patience < 0:
        raise ValueError("patience must be nonnegative")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    completed_path = out / "completed.json"
    run_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cached = check_run(out, {
        "version": 2, "model": type(model).__name__, "config": asdict(model.config),
        "protocol": protocol_key(protocol), "seed": seed, "epochs": epochs,
        "batch_size": batch_size, "patience": patience, "eval_every": eval_every,
        "eval_batch_size": eval_batch_size, "device": str(run_device),
    })
    if cached is not None:
        return cached
    runtime_info = configure_runtime(run_device)
    if run_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(run_device)

    set_seed(seed)
    rng = np.random.default_rng(seed)
    torch_gen = torch.Generator(device=run_device)
    torch_gen.manual_seed(seed)

    model = model.to(run_device)
    u_np = protocol.train_df["u_idx"].to_numpy(dtype=np.int64)
    i_np = protocol.train_df["i_idx"].to_numpy(dtype=np.int64)
    model.set_history(u_np, i_np)

    training_args = {
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "patience": int(patience),
        "eval_every": int(eval_every),
        "eval_batch_size": int(eval_batch_size),
    }
    env_info = {**_env_metadata(run_device), **runtime_info}
    total_params = _total_params(model)
    extra_params = model.extra_parameter_count() if isinstance(model, PEFCF) else 0
    run_meta = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "model_class": type(model).__name__,
        "dataset": protocol.dataset_name,
        "density": protocol.density,
        "density_seed": protocol.density_seed,
        "seed": int(seed),
        "num_users": protocol.num_users,
        "num_items": protocol.num_items,
        "train_edges": len(protocol.train_df),
        "active_items": len(protocol.candidate_items),
        "total_parameters": total_params,
        "extra_parameters": extra_params,
        "config": asdict(model.config),
        "training_args": training_args,
        "env": env_info,
    }
    write_json(out / "run_config.json", run_meta)

    run_logger = _RunLogger(out / "train.log", verbose=verbose)
    run_logger.log_header(run_meta)

    use_short_protocol = isinstance(model, PEFCF) or bool(getattr(model.config, "use_short_history_training", False))
    if use_short_protocol:
        epoch_sampler = ShortHistoryEpochSampler(
            protocol.train_df,
            num_users=protocol.num_users,
            num_items=protocol.num_items,
            device=run_device,
            rho=float(model.config.short_context_prob),
            max_short_len=int(model.config.max_short_len),
            length_dist=str(model.config.short_length_dist),
            mask_target_edges=bool(model.config.mask_target_edges),
        )
        loo_sampler = None
    else:
        epoch_sampler = None
        loo_sampler = QuerySampler(protocol.train_df)

    param_groups = model.parameter_groups() if isinstance(model, PEFCF) else model.parameters()
    optimizer = torch.optim.Adam(param_groups, lr=model.config.learning_rate, weight_decay=0.0)

    val_eval, test_eval = build_protocol_evaluators(protocol, eval_batch_size=eval_batch_size)
    val_eval.score_fn = model.get_user_rating_scores
    test_eval.score_fn = model.get_user_rating_scores

    best_ndcg20 = -math.inf
    best_epoch = 0
    stale_evals = 0
    history_rows: list[dict[str, Any]] = []
    ckpt_path = out / "best.pt"
    started = time.perf_counter()
    num_train_edges = len(protocol.train_df)

    try:
        latest = out / "last.pt"
        if latest.exists():
            history_rows, best_epoch, best_ndcg20, stale_evals = _resume(
                latest, model, optimizer, rng, torch_gen, seed, run_logger, verbose
            )
            started = time.perf_counter() - history_rows[-1]["elapsed_seconds"]
        first_epoch = history_rows[-1]["epoch"] + 1 if history_rows else 1
        if history_rows and _should_stop(stale_evals, patience):
            first_epoch = epochs + 1
        for epoch in range(first_epoch, epochs + 1):
            ep_start = time.perf_counter()
            model.train()

            loss_sum = 0.0
            rank_sum = 0.0
            pen_sum = 0.0
            grad_sum = 0.0
            grad_max = 0.0

            if epoch_sampler is not None:
                mask_state = epoch_sampler.begin_epoch(rng)
                if model.config.mask_target_edges:
                    model.set_epoch_masked_graph(mask_state.unmasked_users, mask_state.unmasked_items)
                q_users, q_pos, q_off = epoch_sampler.sample_epoch_queries(rng, num_queries=num_train_edges)
                for offset in range(0, num_train_edges, batch_size):
                    sl = slice(offset, offset + batch_size)
                    bsz = len(q_users[sl])
                    batch = epoch_sampler.make_batch(q_users[sl], q_pos[sl], q_off[sl], generator=torch_gen)
                    optimizer.zero_grad(set_to_none=True)
                    loss, parts = model.short_context_ranking_loss(batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
                    loss.backward()
                    g_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=50.0, error_if_nonfinite=True))
                    optimizer.step()
                    for table, radius in zip(model.constrained_tables(), model.parameter_radii()):
                        project_adam_parameter(table, radius, optimizer)
                    loss_sum += bsz * parts["loss"]
                    rank_sum += bsz * parts["ranking"]
                    pen_sum += bsz * parts["penalty"]
                    grad_sum += bsz * g_norm
                    grad_max = max(grad_max, g_norm)
            else:
                assert loo_sampler is not None
                assert isinstance(model, BackboneCF)
                q_users, q_pos = loo_sampler.sample(num_train_edges, rng)
                for offset in range(0, num_train_edges, batch_size):
                    sl = slice(offset, offset + batch_size)
                    bsz = len(q_users[sl])
                    u_t = torch.as_tensor(q_users[sl], dtype=torch.long, device=run_device)
                    p_t = torch.as_tensor(q_pos[sl], dtype=torch.long, device=run_device)
                    optimizer.zero_grad(set_to_none=True)
                    loss, parts = model.loo_ranking_loss(u_t, p_t)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite LOO loss at epoch {epoch}")
                    loss.backward()
                    g_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=50.0, error_if_nonfinite=True))
                    optimizer.step()
                    for table, radius in zip(model.constrained_tables(), model.parameter_radii()):
                        project_adam_parameter(table, radius, optimizer)
                    loss_sum += bsz * parts["loss"]
                    rank_sum += bsz * parts["ranking"]
                    pen_sum += bsz * parts["penalty"]
                    grad_sum += bsz * g_norm
                    grad_max = max(grad_max, g_norm)

            mean_loss = loss_sum / max(1, num_train_edges)
            mean_rank = rank_sum / max(1, num_train_edges)
            mean_pen = pen_sum / max(1, num_train_edges)
            mean_grad = grad_sum / max(1, num_train_edges)

            should_eval = (epoch % eval_every == 0) or (epoch == epochs)
            if should_eval:
                model.eval()
                with torch.no_grad():
                    u_emb, i_emb = model()
                    val_metrics, _, _ = val_eval.evaluate(u_emb, i_emb, run_device)
                ndcg20 = val_metrics["NDCG@20"]
                improved = ndcg20 > best_ndcg20
                if improved:
                    best_ndcg20 = ndcg20
                    best_epoch = epoch
                    stale_evals = 0
                else:
                    stale_evals = epoch - best_epoch

                ep_sec = time.perf_counter() - ep_start
                elapsed_sec = time.perf_counter() - started
                gpu_mb = _gpu_mem_mb(run_device)
                row: dict[str, Any] = {
                    "epoch": epoch,
                    "loss": mean_loss,
                    "ranking_loss": mean_rank,
                    "penalty": mean_pen,
                    "grad_norm_mean": mean_grad,
                    "grad_norm_max": grad_max,
                    "seconds": ep_sec,
                    "elapsed_seconds": elapsed_sec,
                    "gpu_mem_mb": gpu_mb,
                    **val_metrics,
                }
                pef_info = ""
                if isinstance(model, PEFCF):
                    snap = _pefcf_precision_snapshot(model)
                    row.update(snap)
                    pef_info = f" | tau0={snap['tau0']:.4f} beta={snap['beta']:.4f}"
                history_rows.append(row)
                pd.DataFrame(history_rows).to_csv(out / "history.csv", index=False)

                save_progress(latest, model, optimizer, rng, torch_gen, history_rows,
                              best_epoch, best_ndcg20, stale_evals)
                if improved:
                    save_best(ckpt_path, model, epoch, seed, val_metrics)
                tag = "[BEST]" if improved else (f"[stale {stale_evals}/{patience}]" if patience else "")
                line = (
                    f"  [seed{seed}] Ep {epoch:03d}/{epochs} ({ep_sec:.1f}s, total {elapsed_sec:.0f}s) | "
                    f"Loss {mean_loss:.4f} (rank={mean_rank:.4f}, pen={mean_pen:.4f}, g={mean_grad:.2f}) | "
                    f"Val NDCG@10 {val_metrics['NDCG@10']:.6f} | NDCG@20 {ndcg20:.6f} | "
                    f"Recall@20 {val_metrics['Recall@20']:.6f}{pef_info} {tag}"
                )
                run_logger.log(line, echo=verbose and (improved or epoch == 1 or epoch % 5 == 0))
                if _should_stop(stale_evals, patience):
                    run_logger.log(f"  Early stopping triggered at epoch {epoch} (best_epoch={best_epoch}).", echo=verbose)
                    break

        total_train_sec = time.perf_counter() - started
        saved = torch.load(ckpt_path, map_location=run_device, weights_only=True)
        model.load_state_dict(saved["model_state_dict"])
        model.eval()
        with torch.no_grad():
            u_emb, i_emb = model()
            val_metrics_final, val_preds, val_lat = val_eval.evaluate(u_emb, i_emb, run_device)
            test_metrics_final, test_preds, test_lat = test_eval.evaluate(u_emb, i_emb, run_device)

        retained_item_counts = np.bincount(protocol.train_df["i_idx"].to_numpy(dtype=np.int64), minlength=protocol.num_items)
        full_item_counts = np.bincount(protocol.full_train_df["i_idx"].to_numpy(dtype=np.int64), minlength=protocol.num_items)

        val_strat = evaluate_stratified_predictions(
            val_preds,
            val_eval,
            protocol.user_train_degrees,
            retained_item_counts,
            full_item_counts=full_item_counts,
            mostpop_predictions=mostpop_val_preds,
        )
        test_strat = evaluate_stratified_predictions(
            test_preds,
            test_eval,
            protocol.user_train_degrees,
            retained_item_counts,
            full_item_counts=full_item_counts,
            mostpop_predictions=mostpop_test_preds,
        )

        np.save(out / "val_predictions.npy", val_preds.numpy().astype(np.int64, copy=False))
        np.save(out / "val_users.npy", np.asarray(val_eval.eval_users, dtype=np.int64))
        np.save(out / "test_predictions.npy", test_preds.numpy().astype(np.int64, copy=False))
        np.save(out / "test_users.npy", np.asarray(test_eval.eval_users, dtype=np.int64))

        learned_prec = _pefcf_precision_snapshot(model) if isinstance(model, PEFCF) else None
        peak_vram = _gpu_mem_mb(run_device)

        run_logger.log(
            f"FINISHED | best_epoch={best_epoch} | train_seconds={total_train_sec:.1f}s | peak_vram={peak_vram:.1f}MB",
            echo=False,
        )
        if learned_prec is not None:
            run_logger.log(f"Learned PEF-CF precision parameters: {learned_prec}", echo=False)
        run_logger.log_final_strata("val", val_strat["strata"])
        run_logger.log_final_strata("test", test_strat["strata"])

        summary: dict[str, Any] = {
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "model_class": type(model).__name__,
            "dataset": protocol.dataset_name,
            "density": protocol.density,
            "seed": int(seed),
            "config": asdict(model.config),
            "training_args": training_args,
            "env": env_info,
            "total_parameters": total_params,
            "extra_parameters": extra_params,
            "learned_precision_parameters": learned_prec,
            "best_epoch": best_epoch,
            "epochs_run": history_rows[-1]["epoch"],
            "train_seconds": total_train_sec,
            "peak_gpu_memory_mb": peak_vram,
            "val_inference_ms_per_user": val_lat,
            "test_inference_ms_per_user": test_lat,
            "log_file": "train.log",
            "config_file": "run_config.json",
            "val_metrics": val_metrics_final,
            "test_metrics": test_metrics_final,
            "val_strata": val_strat["strata"],
            "test_strata": test_strat["strata"],
        }
        write_json(completed_path, summary)
        latest.unlink(missing_ok=True)
        return summary
    finally:
        run_logger.close()
        release_gpu_memory(run_device)


def train_sampled_baseline(
    model: TrainedBaselineModel,
    protocol: DensityProtocol,
    output_dir: Path | str,
    *,
    seed: int = 42,
    epochs: int = 300,
    batch_size: int = 8192,
    patience: int = 0,
    eval_every: int = 1,
    eval_batch_size: int | None = None,
    device: torch.device | None = None,
    mostpop_val_preds: torch.Tensor | np.ndarray | None = None,
    mostpop_test_preds: torch.Tensor | np.ndarray | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train any Section 6 trained baseline with full parameter/log recording and best val checkpoint."""
    if eval_batch_size is None:
        eval_batch_size = 2048
    if min(batch_size, eval_batch_size) <= 0:
        raise ValueError("Batch sizes must be positive")
    if patience < 0:
        raise ValueError("patience must be nonnegative")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    completed_path = out / "completed.json"
    run_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cached = check_run(out, {
        "version": 4 if isinstance(model, MultVAE) and batch_size > 2048 else 3,
        "model": type(model).__name__, "config": asdict(model.config),
        "protocol": protocol_key(protocol), "seed": seed, "epochs": epochs,
        "batch_size": batch_size, "patience": patience, "eval_every": eval_every,
        "eval_batch_size": eval_batch_size, "device": str(run_device),
    })
    if cached is not None:
        return cached
    runtime_info = configure_runtime(run_device)
    if run_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(run_device)

    set_seed(seed)
    rng = np.random.default_rng(seed)

    model = model.to(run_device)
    u_np = protocol.train_df["u_idx"].to_numpy(dtype=np.int64)
    i_np = protocol.train_df["i_idx"].to_numpy(dtype=np.int64)
    if isinstance(model, (LightGCN, LightCCF)):
        norm_adj = build_lightgcn_norm_adj(protocol.train_df, protocol.num_users, protocol.num_items, run_device)
        model.set_graph(norm_adj)
    else:
        model.set_history(u_np, i_np)

    training_args = {
        "optimizer": "Adagrad" if isinstance(model, FISM) else "Adam",
        "sampling": ("uniform_user_positive" if isinstance(model, LightGCN) else
                     "shuffled_users" if isinstance(model, MultVAE) else "shuffled_edges"),
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "patience": int(patience),
        "eval_every": int(eval_every),
        "eval_batch_size": int(eval_batch_size),
    }
    env_info = {**_env_metadata(run_device), **runtime_info}
    total_params = _total_params(model)
    run_meta = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "model_class": type(model).__name__,
        "dataset": protocol.dataset_name,
        "density": protocol.density,
        "density_seed": protocol.density_seed,
        "seed": int(seed),
        "num_users": protocol.num_users,
        "num_items": protocol.num_items,
        "train_edges": len(protocol.train_df),
        "active_items": len(protocol.candidate_items),
        "total_parameters": total_params,
        "extra_parameters": 0,
        "config": asdict(model.config),
        "training_args": training_args,
        "env": env_info,
    }
    write_json(out / "run_config.json", run_meta)

    run_logger = _RunLogger(out / "train.log", verbose=verbose)
    run_logger.log_header(run_meta)

    wd = float(getattr(model.config, "weight_decay", 0.0))
    if isinstance(model, FISM):
        optimizer = torch.optim.Adagrad(model.parameters(), lr=model.config.learning_rate,
                                        initial_accumulator_value=1e-8)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=model.config.learning_rate, weight_decay=wd)
    q_sampler = QuerySampler(protocol.train_df)
    neg_sampler = ActiveNegativeSampler(protocol.train_df, protocol.num_users, protocol.num_items)

    val_eval, test_eval = build_protocol_evaluators(protocol, eval_batch_size=eval_batch_size)
    val_eval.score_fn = model.get_user_rating_scores
    test_eval.score_fn = model.get_user_rating_scores

    best_ndcg20 = -math.inf
    best_epoch = 0
    stale_evals = 0
    history_rows: list[dict[str, Any]] = []
    ckpt_path = out / "best.pt"
    started = time.perf_counter()
    num_train_edges = len(protocol.train_df)
    active_users = q_sampler.users
    torch_gen = None

    try:
        latest = out / "last.pt"
        if latest.exists():
            history_rows, best_epoch, best_ndcg20, stale_evals = _resume(
                latest, model, optimizer, rng, torch_gen, seed, run_logger, verbose
            )
            started = time.perf_counter() - history_rows[-1]["elapsed_seconds"]
        first_epoch = history_rows[-1]["epoch"] + 1 if history_rows else 1
        if history_rows and _should_stop(stale_evals, patience):
            first_epoch = epochs + 1
        for epoch in range(first_epoch, epochs + 1):
            ep_start = time.perf_counter()
            model.train()
            loss_sum = 0.0
            rank_sum = 0.0
            pen_sum = 0.0
            grad_sum = 0.0
            grad_max = 0.0

            if isinstance(model, MultVAE):
                perm_users = active_users[rng.permutation(len(active_users))]
                for offset in range(0, len(perm_users), batch_size):
                    bu = perm_users[offset : offset + batch_size]
                    u_t = torch.as_tensor(bu, dtype=torch.long, device=run_device)
                    optimizer.zero_grad(set_to_none=True)
                    with amp_context(run_device, enabled=True):
                        loss, parts = model.user_batch_loss(u_t)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite MultVAE loss at epoch {epoch}")
                    loss.backward()
                    g_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=50.0, error_if_nonfinite=True))
                    optimizer.step()
                    loss_sum += len(bu) * parts["loss"]
                    rank_sum += len(bu) * parts["ranking"]
                    pen_sum += len(bu) * parts["penalty"]
                    grad_sum += len(bu) * g_norm
                    grad_max = max(grad_max, g_norm)
                denom_cnt = max(1, len(perm_users))
            else:
                if isinstance(model, LightGCN):
                    q_users, q_pos = q_sampler.sample(num_train_edges, rng)
                else:
                    order = rng.permutation(num_train_edges)
                    q_users, q_pos = u_np[order], i_np[order]
                for offset in range(0, num_train_edges, batch_size):
                    sl = slice(offset, offset + batch_size)
                    bu = q_users[sl]
                    bp = q_pos[sl]
                    bsz = len(bu)
                    u_t = torch.as_tensor(bu, dtype=torch.long, device=run_device)
                    p_t = torch.as_tensor(bp, dtype=torch.long, device=run_device)

                    optimizer.zero_grad(set_to_none=True)
                    if isinstance(model, LightGCN):
                        neg_1d = neg_sampler.sample(bu, 1, rng)[:, 0]
                        n_t = torch.as_tensor(neg_1d, dtype=torch.long, device=run_device)
                        loss, parts = model.bpr_loss(u_t, p_t, n_t)
                    elif isinstance(model, LightCCF):
                        neg_1d = neg_sampler.sample(bu, 1, rng)[:, 0]
                        n_t = torch.as_tensor(neg_1d, dtype=torch.long, device=run_device)
                        loss, parts = model.training_loss(u_t, p_t, n_t)
                    elif isinstance(model, FISM):
                        if model.config.loss_type == "full_softmax":
                            loss, parts = model.training_loss(u_t, p_t, None)
                        else:
                            neg_2d = neg_sampler.sample(bu, model.config.num_negatives, rng)
                            n_t = torch.as_tensor(neg_2d, dtype=torch.long, device=run_device)
                            loss, parts = model.training_loss(u_t, p_t, n_t)
                    else:
                        raise TypeError(f"Unsupported baseline model: {type(model).__name__}")

                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite baseline loss in {type(model).__name__} at epoch {epoch}")
                    loss.backward()
                    g_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=50.0, error_if_nonfinite=True))
                    optimizer.step()
                    loss_sum += bsz * parts["loss"]
                    rank_sum += bsz * parts["ranking"]
                    pen_sum += bsz * parts["penalty"]
                    grad_sum += bsz * g_norm
                    grad_max = max(grad_max, g_norm)
                denom_cnt = max(1, num_train_edges)

            mean_loss = loss_sum / denom_cnt
            mean_rank = rank_sum / denom_cnt
            mean_pen = pen_sum / denom_cnt
            mean_grad = grad_sum / denom_cnt

            should_eval = (epoch % eval_every == 0) or (epoch == epochs)
            if should_eval:
                model.eval()
                with torch.no_grad():
                    u_emb, i_emb = model()
                    val_metrics, _, _ = val_eval.evaluate(u_emb, i_emb, run_device)
                ndcg20 = val_metrics["NDCG@20"]
                improved = ndcg20 > best_ndcg20
                if improved:
                    best_ndcg20 = ndcg20
                    best_epoch = epoch
                    stale_evals = 0
                else:
                    stale_evals = epoch - best_epoch

                ep_sec = time.perf_counter() - ep_start
                elapsed_sec = time.perf_counter() - started
                gpu_mb = _gpu_mem_mb(run_device)
                history_rows.append(
                    {
                        "epoch": epoch,
                        "loss": mean_loss,
                        "ranking_loss": mean_rank,
                        "penalty": mean_pen,
                        "grad_norm_mean": mean_grad,
                        "grad_norm_max": grad_max,
                        "seconds": ep_sec,
                        "elapsed_seconds": elapsed_sec,
                        "gpu_mem_mb": gpu_mb,
                        **val_metrics,
                    }
                )
                pd.DataFrame(history_rows).to_csv(out / "history.csv", index=False)

                save_progress(latest, model, optimizer, rng, torch_gen, history_rows,
                              best_epoch, best_ndcg20, stale_evals)
                if improved:
                    save_best(ckpt_path, model, epoch, seed, val_metrics)
                tag = "[BEST]" if improved else (f"[stale {stale_evals}/{patience}]" if patience else "")
                line = (
                    f"  [{type(model).__name__} seed{seed}] Ep {epoch:03d}/{epochs} ({ep_sec:.1f}s, total {elapsed_sec:.0f}s) | "
                    f"Loss {mean_loss:.4f} (rank={mean_rank:.4f}, pen={mean_pen:.4f}, g={mean_grad:.2f}) | "
                    f"Val NDCG@10 {val_metrics['NDCG@10']:.6f} | NDCG@20 {ndcg20:.6f} | "
                    f"Recall@20 {val_metrics['Recall@20']:.6f} {tag}"
                )
                run_logger.log(line, echo=verbose and (improved or epoch == eval_every or epoch % 10 == 0))
                if _should_stop(stale_evals, patience):
                    run_logger.log(f"  Early stopping triggered at epoch {epoch} (best_epoch={best_epoch}).", echo=verbose)
                    break

        total_train_sec = time.perf_counter() - started
        saved = torch.load(ckpt_path, map_location=run_device, weights_only=True)
        model.load_state_dict(saved["model_state_dict"])
        model.eval()
        with torch.no_grad():
            u_emb, i_emb = model()
            val_metrics_final, val_preds, val_lat = val_eval.evaluate(u_emb, i_emb, run_device)
            test_metrics_final, test_preds, test_lat = test_eval.evaluate(u_emb, i_emb, run_device)

        retained_item_counts = np.bincount(protocol.train_df["i_idx"].to_numpy(dtype=np.int64), minlength=protocol.num_items)
        full_item_counts = np.bincount(protocol.full_train_df["i_idx"].to_numpy(dtype=np.int64), minlength=protocol.num_items)

        val_strat = evaluate_stratified_predictions(
            val_preds,
            val_eval,
            protocol.user_train_degrees,
            retained_item_counts,
            full_item_counts=full_item_counts,
            mostpop_predictions=mostpop_val_preds,
        )
        test_strat = evaluate_stratified_predictions(
            test_preds,
            test_eval,
            protocol.user_train_degrees,
            retained_item_counts,
            full_item_counts=full_item_counts,
            mostpop_predictions=mostpop_test_preds,
        )

        np.save(out / "val_predictions.npy", val_preds.numpy().astype(np.int64, copy=False))
        np.save(out / "val_users.npy", np.asarray(val_eval.eval_users, dtype=np.int64))
        np.save(out / "test_predictions.npy", test_preds.numpy().astype(np.int64, copy=False))
        np.save(out / "test_users.npy", np.asarray(test_eval.eval_users, dtype=np.int64))

        peak_vram = _gpu_mem_mb(run_device)
        run_logger.log(
            f"FINISHED | best_epoch={best_epoch} | train_seconds={total_train_sec:.1f}s | peak_vram={peak_vram:.1f}MB",
            echo=False,
        )
        run_logger.log_final_strata("val", val_strat["strata"])
        run_logger.log_final_strata("test", test_strat["strata"])

        summary = {
            "completed_at_utc": datetime.now(UTC).isoformat(),
            "model_class": type(model).__name__,
            "dataset": protocol.dataset_name,
            "density": protocol.density,
            "seed": int(seed),
            "config": asdict(model.config),
            "training_args": training_args,
            "env": env_info,
            "total_parameters": total_params,
            "best_epoch": best_epoch,
            "epochs_run": history_rows[-1]["epoch"],
            "train_seconds": total_train_sec,
            "peak_gpu_memory_mb": peak_vram,
            "val_inference_ms_per_user": val_lat,
            "test_inference_ms_per_user": test_lat,
            "log_file": "train.log",
            "config_file": "run_config.json",
            "val_metrics": val_metrics_final,
            "test_metrics": test_metrics_final,
            "val_strata": val_strat["strata"],
            "test_strata": test_strat["strata"],
        }
        write_json(completed_path, summary)
        latest.unlink(missing_ok=True)
        return summary
    finally:
        run_logger.close()
        release_gpu_memory(run_device)
