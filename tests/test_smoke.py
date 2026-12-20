"""End-to-end smoke and unit tests for the PRE-CF standalone codebase.

Runs entirely on a fast synthetic short-history dataset on CPU (no external data downloads).
Verifies:
  1. Controlled density protocol and zero-diagonal transition graph T^o.
  2. Exact PairVotes (N_ui) math, activity exponent a, log shrinkage, and fallback identity.
  3. Two-epoch training & checkpointing for BackboneCF, diagnostic PEFCF, FISM, Mult-VAE, LightGCN, LightCCF.
  4. Zero training-history leakage, unique Top-20 full-catalog float32 predictions, and MostPop overlap.
  5. Full PRE-CF pipeline: validation grid search -> freeze -> float32 test -> ablation -> fp32 rescore -> bootstrap CI.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from common import ensure_mostpop, load_backbone_checkpoint, load_yaml
from evaluate_precf import score_and_save
from rescore_fp32 import load_run
from run_ablation import run_cooccurrence_only
from train_models import baseline_config, build_config
from validate_precf import ablation_families, grid, paired_ci, score_grid, two_fold

from src.data.dataset import DatasetSplit, DensityProtocol, prepare_density_protocol
from src.data.graph import TransitionGraph, build_lightgcn_norm_adj
from src.evaluation.statistics import paired_bootstrap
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
from src.models.precf import PRECFConfig, PairVotes, evidence_term
from src.training.trainer import build_protocol_evaluators, train_inductive_model, train_sampled_baseline


def make_synthetic_split(num_users: int = 60, num_items: int = 45, seed: int = 7) -> DatasetSplit:
    """Create a realistic short-history DatasetSplit covering n_u = 1, 2, 3..5, and >5."""
    rng = np.random.default_rng(seed)
    train_rows: list[tuple[int, int, int]] = []
    val_rows: list[tuple[int, int, int]] = []
    test_rows: list[tuple[int, int, int]] = []

    # Assign structured history lengths so every stratum (1, 2, 3-5, >5) is populated
    lengths = ([1] * 15) + ([2] * 15) + ([4] * 18) + ([7] * (num_users - 48))
    assert len(lengths) == num_users

    ts = 1
    for u, hist_len in enumerate(lengths):
        # Cluster users into 3 latent preference groups so co-purchasing signal exists
        group = u % 3
        pref_pool = np.arange(group * 15, (group + 1) * 15)
        other_pool = np.setdiff1d(np.arange(num_items), pref_pool)
        n_pref = min(hist_len + 2, len(pref_pool))
        chosen_pref = rng.choice(pref_pool, size=n_pref, replace=False).tolist()
        if len(chosen_pref) < hist_len + 2:
            extra = rng.choice(other_pool, size=(hist_len + 2 - len(chosen_pref)), replace=False).tolist()
            items = chosen_pref + extra
        else:
            items = chosen_pref

        for i in items[:hist_len]:
            train_rows.append((u, int(i), ts))
            ts += 1
        val_rows.append((u, int(items[hist_len]), ts))
        ts += 1
        test_rows.append((u, int(items[hist_len + 1]), ts))
        ts += 1

    # Guarantee every item appears at least once in train so active catalog is well-formed
    seen_items = {row[1] for row in train_rows}
    for item in range(num_items):
        if item not in seen_items:
            train_rows.append((item % num_users, item, ts))
            ts += 1

    cols = ["u_idx", "i_idx", "timestamp"]
    train_df = pd.DataFrame(train_rows, columns=cols).drop_duplicates(["u_idx", "i_idx"]).reset_index(drop=True)
    val_df = pd.DataFrame(val_rows, columns=cols)
    test_df = pd.DataFrame(test_rows, columns=cols)
    return DatasetSplit(
        name="synthetic_smoke",
        num_users=num_users,
        num_items=num_items,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )


@pytest.fixture(scope="module")
def synthetic_protocol() -> DensityProtocol:
    split = make_synthetic_split()
    return prepare_density_protocol(split, density=1.0, density_seed=42)


def _assert_valid_predictions(preds: np.ndarray, evaluator) -> None:
    assert preds.shape == (len(evaluator.eval_users), 20)
    for row_idx, user in enumerate(evaluator.eval_users):
        row = preds[row_idx]
        assert len(set(row.tolist())) == 20, "Top-20 predictions must contain 20 distinct items"
        seen = evaluator.train_history.get(int(user), set())
        overlap = seen.intersection(row.tolist())
        assert not overlap, f"User {user} received seen training items in Top-20: {overlap}"


def test_configs_and_yaml_schema() -> None:
    datasets_cfg = load_yaml("datasets.yaml")
    models_cfg = load_yaml("precf.yaml")
    baselines_cfg = load_yaml("baselines.yaml")

    assert "controlled_dataset" in datasets_cfg and "natural_dataset" in datasets_cfg
    bb_cfg = build_config(BackboneConfig, models_cfg["backbone"], {})
    assert bb_cfg.zero_diagonal is True
    assert bb_cfg.embedding_dim == 64

    pef_cfg = build_config(PEFCFConfig, models_cfg["diagnostic_pefcf"], {})
    assert pef_cfg.fusion_mode == "bayesian"

    assert set(baselines_cfg.keys()) == set(BASELINE_NAMES)
    for name in BASELINE_NAMES:
        trials = baselines_cfg[name]["grid"]
        assert len(trials) == 3
        for params in trials:
            cfg = baseline_config(name, params, dim=64)
            assert cfg is not None


def test_density_protocol_and_zero_diag_graph() -> None:
    split = make_synthetic_split()
    proto_half = prepare_density_protocol(split, density=0.5, density_seed=42)
    proto_full = prepare_density_protocol(split, density=1.0, density_seed=42)
    assert len(proto_half.train_df) < len(proto_full.train_df)
    assert proto_half.user_train_degrees.min() >= 1

    u = proto_full.train_df["u_idx"].to_numpy(dtype=np.int64)
    i = proto_full.train_df["i_idx"].to_numpy(dtype=np.int64)
    graph = TransitionGraph(u, i, proto_full.num_users, proto_full.num_items, torch.device("cpu"))
    # Verify exact zero-diagonal T^o: applying T^o to I must have zero diagonal
    eye = torch.eye(proto_full.num_items, dtype=torch.float32)
    t_off = graph.apply_T_circ(eye)
    assert torch.allclose(torch.diag(t_off), torch.zeros(proto_full.num_items), atol=1e-6)

    norm_adj = build_lightgcn_norm_adj(proto_full.train_df, proto_full.num_users, proto_full.num_items, torch.device("cpu"))
    n_total = proto_full.num_users + proto_full.num_items
    assert norm_adj.shape == (n_total, n_total)


def test_precf_pair_votes_and_shrinkage_exact() -> None:
    # Exact toy graph from Fig. 2 of the paper:
    # u=0: {0, 1};  v1=1: {0, 1, 3};  v2=2: {1, 2, 3}
    users = np.array([0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    items = np.array([0, 1, 0, 1, 3, 1, 2, 3], dtype=np.int64)
    votes = PairVotes(users, items, num_users=3, num_items=4)

    v_a0, v_a05 = votes(np.array([0], dtype=np.int64), user_weights=(0.0, 0.5))
    # For candidate i=3: v1 shares {0,1} (2 paths), v2 shares {1} (1 path) -> N_{0,3}(a=0) = 3.0
    assert np.isclose(v_a0[0, 3], 3.0, atol=1e-6)
    # For candidate j3=2: only v2 shares {1} -> N_{0,2}(a=0) = 1.0
    assert np.isclose(v_a0[0, 2], 1.0, atol=1e-6)
    # With a=0.5, n_{v1}=n_{v2}=3 -> weight (3-1)^(-0.5) = 2^(-0.5)
    assert np.isclose(v_a05[0, 3], 3.0 * (2.0 ** -0.5), atol=1e-5)

    # Fallback identity: gamma=0, popularity=0 -> zero evidence term
    t_votes = torch.from_numpy(v_a0)
    t_pop = torch.from_numpy(votes.log_popularity)
    zero_term = evidence_term(t_votes, PRECFConfig(gamma=0.0, kappa=1.0, user_weight=0.0, popularity=0.0), t_pop)
    assert torch.allclose(zero_term, torch.zeros_like(t_votes))

    # Shrinkage monotonicity: higher kappa shrinks small N_ui more strongly
    s_small_k = evidence_term(t_votes, PRECFConfig(gamma=2.0, kappa=1.0), t_pop)
    s_large_k = evidence_term(t_votes, PRECFConfig(gamma=2.0, kappa=10.0), t_pop)
    assert float(s_large_k[0, 2]) < float(s_small_k[0, 2])
    assert float(s_large_k[0, 3]) > float(s_large_k[0, 2])

    # Invalid parameter guards
    with pytest.raises(ValueError):
        PRECFConfig(gamma=-1.0)
    with pytest.raises(ValueError):
        PRECFConfig(kappa=0.0)
    with pytest.raises(ValueError):
        evidence_term(t_votes, PRECFConfig(gamma=1.0, popularity=0.5), log_popularity=None)


def test_train_all_four_official_baselines_and_pefcf(synthetic_protocol: DensityProtocol, tmp_path: Path) -> None:
    cpu = torch.device("cpu")
    val_eval, test_eval = build_protocol_evaluators(synthetic_protocol, eval_batch_size=32)
    mostpop = ensure_mostpop(synthetic_protocol, tmp_path / "ref", eval_batch_size=32)
    _assert_valid_predictions(mostpop["val"], val_eval)
    _assert_valid_predictions(mostpop["test"], test_eval)

    # 1) Diagnostic PEF-CF (Fig. 1)
    pefcf = PEFCF(
        synthetic_protocol.num_users,
        synthetic_protocol.num_items,
        PEFCFConfig(embedding_dim=16, short_context_prob=0.5),
    )
    pef_res = train_inductive_model(
        pefcf,
        synthetic_protocol,
        output_dir=tmp_path / "pefcf" / "seed42",
        seed=42,
        epochs=2,
        batch_size=32,
        eval_batch_size=32,
        patience=0,
        device=cpu,
        mostpop_val_preds=mostpop["val"],
        mostpop_test_preds=mostpop["test"],
        verbose=False,
    )
    assert 0.0 <= pef_res["test_metrics"]["NDCG@20"] <= 1.0
    assert (tmp_path / "pefcf" / "seed42" / "history.csv").is_file()

    # 2) All 4 official baselines: FISM, Mult-VAE, LightGCN, LightCCF
    baseline_specs = [
        ("fism", FISM(synthetic_protocol.num_users, synthetic_protocol.num_items, FISMConfig(embedding_dim=16, num_negatives=2))),
        ("multvae", MultVAE(synthetic_protocol.num_users, synthetic_protocol.num_items, MultVAEConfig(latent_dim=16, hidden_dim=32))),
        ("lightgcn", LightGCN(synthetic_protocol.num_users, synthetic_protocol.num_items, LightGCNConfig(embedding_dim=16, num_layers=2))),
        ("lightccf", LightCCF(synthetic_protocol.num_users, synthetic_protocol.num_items, LightCCFConfig(embedding_dim=16, num_layers=1))),
    ]
    for name, model in baseline_specs:
        run_dir = tmp_path / name / "seed42"
        res = train_sampled_baseline(
            model,
            synthetic_protocol,
            output_dir=run_dir,
            seed=42,
            epochs=2,
            batch_size=32,
            eval_batch_size=32,
            patience=0,
            device=cpu,
            mostpop_val_preds=mostpop["val"],
            mostpop_test_preds=mostpop["test"],
            verbose=False,
        )
        assert 0.0 <= res["val_metrics"]["NDCG@20"] <= 1.0
        assert 0.0 <= res["test_metrics"]["NDCG@20"] <= 1.0
        assert "Coverage@20" in res["test_strata"]["all"]
        assert "MostPopOverlap@20" in res["test_strata"]["all"]
        preds_test = np.load(run_dir / "test_predictions.npy")
        _assert_valid_predictions(preds_test, test_eval)

        # Verify fp32 checkpoint reload via rescore_fp32.load_run
        reloaded = load_run(run_dir, synthetic_protocol, cpu)
        with torch.no_grad():
            u_emb, i_emb = reloaded()
        assert torch.isfinite(u_emb).all() and torch.isfinite(i_emb).all()


def test_full_precf_pipeline_end_to_end(synthetic_protocol: DensityProtocol, tmp_path: Path) -> None:
    cpu = torch.device("cpu")
    val_eval, test_eval = build_protocol_evaluators(synthetic_protocol, eval_batch_size=32)
    mostpop = ensure_mostpop(synthetic_protocol, tmp_path / "proto", eval_batch_size=32)

    # 1) Train shared zero-diagonal inductive backbone (2 seeds)
    bb_root = tmp_path / "backbone_zero_diag"
    seeds = [42, 43]
    for seed in seeds:
        bb = BackboneCF(
            synthetic_protocol.num_users,
            synthetic_protocol.num_items,
            BackboneConfig(embedding_dim=16, zero_diagonal=True),
        )
        train_inductive_model(
            bb,
            synthetic_protocol,
            output_dir=bb_root / f"seed{seed}",
            seed=seed,
            epochs=2,
            batch_size=32,
            eval_batch_size=32,
            patience=0,
            device=cpu,
            mostpop_val_preds=mostpop["val"],
            mostpop_test_preds=mostpop["test"],
            verbose=False,
        )

    # 2) Validation-only grid search (PRE-CF 163 configs: 160 + 3 pop-only)
    models = [load_backbone_checkpoint(bb_root / f"seed{s}", synthetic_protocol, cpu)[0] for s in seeds]
    configs = grid()
    assert len(configs) == 163
    scores = score_grid(models, synthetic_protocol, val_eval, configs, batch_size=32)
    assert scores.shape == (len(seeds), 1 + len(configs), len(val_eval.eval_users))
    assert np.isfinite(scores).all()

    half = np.arange(len(val_eval.eval_users)) % 2 == 0
    fams = ablation_families(configs)
    for fam_name, allowed in fams.items():
        cv_scores, picked = two_fold(scores, allowed, half)
        assert cv_scores.shape == (len(val_eval.eval_users),)
        assert len(picked) == 2, f"Expected 2 fold picks for {fam_name}"

    # 3) Freeze best validation setting and evaluate test once in float32
    mean = scores.mean(axis=(0, 2))
    best_idx = int(np.argmax(mean[1:])) + 1
    frozen_cfg = configs[best_idx - 1]
    votes = PairVotes(
        synthetic_protocol.train_df["u_idx"].to_numpy(),
        synthetic_protocol.train_df["i_idx"].to_numpy(),
        synthetic_protocol.num_users,
        synthetic_protocol.num_items,
    )
    precf_out = tmp_path / "precf"
    ours = score_and_save(
        frozen_cfg, bb_root, seeds, synthetic_protocol, val_eval, test_eval, mostpop, votes, precf_out, "PRE-CF"
    )
    assert len(ours["test"]) == len(seeds)
    for seed in seeds:
        preds = np.load(precf_out / f"seed{seed}" / "test_predictions.npy")
        _assert_valid_predictions(preds, test_eval)

    # 4) Verify deterministic w/o backbone ablation + paired bootstrap CI
    cooc = run_cooccurrence_only(synthetic_protocol, val_eval, test_eval, mostpop, votes, precf_out / "ablation")
    assert 0.0 <= cooc["test_metrics"]["NDCG@20"] <= 1.0

    ci = paired_ci(np.mean(ours["test"], axis=0), scores[:, 0].mean(axis=0), seed=0, draws=200)
    assert len(ci) == 3 and ci[1] <= ci[0] <= ci[2]
    boot = paired_bootstrap(np.mean(ours["val"], axis=0), np.mean(ours["test"], axis=0), repeats=200, seed=0)
    assert "ci95" in boot and boot["ci95"][0] <= boot["ci95"][1]


def test_all_scripts_import_cleanly() -> None:
    import importlib

    for mod_name in (
        "common",
        "prepare_datasets",
        "train_models",
        "validate_precf",
        "evaluate_precf",
        "run_ablation",
        "rescore_fp32",
        "summarize_results",
        "run_pipeline",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None


@pytest.mark.skipif(
    not (ROOT / "data" / "amazon_electronics").is_dir() or not (ROOT / "data" / "amazon2023_video_games").is_dir(),
    reason="Processed benchmark splits not present locally in data/",
)
def test_real_datasets_match_paper_table1() -> None:
    from common import load_protocol

    expected = [
        ("amazon_electronics", 0.25, 124_895, 44_803, 214_548),
        ("amazon_electronics", 0.50, 124_895, 44_803, 429_096),
        ("amazon_electronics", 0.75, 124_895, 44_803, 643_644),
        ("amazon_electronics", 1.00, 124_895, 44_803, 858_192),
        ("amazon2023_video_games", 1.00, 210_238, 28_714, 631_723),
    ]
    for name, density, exp_u, exp_active_i, exp_edges in expected:
        proto = load_protocol(name, density, density_seed=42)
        assert proto.num_users == exp_u
        assert len(proto.candidate_items) == exp_active_i
        assert len(proto.train_df) == exp_edges




def test_configs_match_paper_runs() -> None:
    """The training settings behind the paper's results: no early stopping, batch 8192, singleton users kept."""
    from common import load_yaml

    cfg = load_yaml("precf.yaml")
    assert cfg["training"]["patience"] == 0
    assert cfg["training"]["epochs"] == 300
    assert cfg["training"]["batch_size"] == 8192
    elec = build_config(BackboneConfig, cfg["backbone"], {})
    assert elec.singleton_history_weight == 1.0 and elec.zero_diagonal
    assert (elec.learning_rate, elec.item_regularization) == (0.0006, 0.1)
    games = build_config(
        BackboneConfig, {**cfg["backbone"], **cfg["backbone_dataset_overrides"]["amazon2023_video_games"]}, {}
    )
    assert (games.learning_rate, games.item_regularization) == (0.003, 0.03)
