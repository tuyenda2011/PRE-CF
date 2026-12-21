"""Aggregate float32 three-seed test metrics into summary JSON and Markdown tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from common import (
    RESULTS_DIR,
    density_tag,
    ensure_mostpop,
    finalize_predictions,
    load_protocol,
    read_json,
    rel_path,
    write_json,
)

from src.training.trainer import build_protocol_evaluators

SEEDS = (42, 43, 44)
ABLATION = {
    "no_popularity": "w/o popularity prior",
    "log_count": "w/o shrinkage",
    "popularity_only": "w/o pair evidence",
}
METRICS = ("NDCG@10", "NDCG@20", "Recall@10", "Recall@20")
EXTRA = ("Coverage@20", "MostPopOverlap@20")
GROUPS = ("n_u<=2", "3<=n_u<=5", "n_u>5", "all")


def fp32_completed(protocol, run: Path, folder: str, mostpop, evaluators) -> dict:
    path = run / "completed.json"
    if not path.is_file():
        val_eval, test_eval = evaluators
        preds = {}
        for split, ev in (("val", val_eval), ("test", test_eval)):
            users = np.load(run / f"{split}_users.npy")
            if not np.array_equal(users, np.asarray(ev.eval_users)):
                raise ValueError(f"{run}: {split} users differ from the protocol")
            preds[split] = np.load(run / f"{split}_predictions.npy")
        write_json(
            path,
            finalize_predictions(
                protocol, folder, {}, preds["val"], preds["test"], val_eval, test_eval, mostpop, {"scoring": "fp32"}
            ),
        )
    return read_json(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="amazon_electronics")
    parser.add_argument("--densities", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--backbone-name", default="backbone_zero_diag")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    report, lines = {}, []
    for density in args.densities:
        tag = density_tag(density)
        protocol = load_protocol(args.dataset, density, 42)
        evaluators = build_protocol_evaluators(protocol)
        root = args.results_dir / args.dataset / tag
        mostpop = ensure_mostpop(protocol, root)
        pe = root / "precf"
        frozen = read_json(pe / "ablation" / "frozen.json")
        fp = args.results_dir / "fp32_rescore" / args.dataset / tag

        rows = {"PRE-CF": pe}
        for slug, label in ABLATION.items():
            rows[label] = pe if frozen[slug]["same_as_proposed"] else pe / "ablation" / slug
        rows["w/o backbone"] = pe / "ablation" / "cooccurrence_only"
        rows["Backbone"] = fp / args.backbone_name
        for bname, key in (("FISM", "fism"), ("Mult-VAE", "multvae"), ("LightGCN", "lightgcn"), ("LightCCF", "lightccf")):
            if (fp / key).is_dir():
                rows[bname] = fp / key

        table = {}
        for name, rdir in rows.items():
            seed_dirs = [rdir / f"seed{s}" for s in SEEDS if (rdir / f"seed{s}").is_dir()] or [rdir / "seed0"]
            runs = [
                fp32_completed(protocol, sdir, rdir.name, mostpop, evaluators)
                if rdir.is_relative_to(fp)
                else read_json(sdir / "completed.json")
                for sdir in seed_dirs
            ]
            table[name] = {
                g: {m: [r["test_strata"][g][m] for r in runs] for m in (*METRICS, *EXTRA)}
                for g in GROUPS
                if g in runs[0]["test_strata"] and runs[0]["test_strata"][g]["n_users"] > 0
            }
            table[name]["source"] = rel_path(rdir)

        label = f"{args.dataset} {int(density * 100)}%"
        report[label] = table
        lines.append(f"\n## {label} (test, float32, mean ± sd)\n")
        for g in GROUPS:
            if g not in table["PRE-CF"]:
                continue
            cols = (*METRICS, *EXTRA) if g == "all" else METRICS
            lines.append(f"\n**{g}**\n")
            lines.append("| Model | " + " | ".join(cols) + " |")
            lines.append("|---|" + "---|" * len(cols))
            for row_name, data in table.items():
                cells = [f"{np.mean(data[g][m]):.5f} ± {np.std(data[g][m]):.5f}" for m in cols]
                lines.append(f"| {row_name} | " + " | ".join(cells) + " |")

    out = args.results_dir / "summary" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "results.json", report)
    (out / "tables.md").write_text("# PRE-CF Test Results\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out / 'tables.md'}", flush=True)


if __name__ == "__main__":
    main()
