"""Run the full PRE-CF experiment pipeline in order, on any OS (Windows cmd, PowerShell, Linux, macOS).

Steps (each calls one of the scripts in this folder with the paper settings):
  train    train the backbone and the four baselines (3 seeds)
  pefcf    diagnostic PEF-CF experiment (seed 42)
  precf    validate -> freeze -> test PRE-CF, ablation and link coverage
  rescore  float32 re-scoring of the backbone and the validation-selected baseline trials
  summary  three-seed results tables

Examples:
  python scripts/run_pipeline.py --dry-run
  python scripts/run_pipeline.py
  python scripts/run_pipeline.py --datasets electronics --steps precf rescore summary
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
BASELINES = ("fism", "multvae", "lightgcn", "lightccf")
STEPS = ("train", "pefcf", "precf", "rescore", "summary")

# dataset key -> (dataset name, densities of the main experiments, densities of the PEF-CF diagnostic)
DATASETS = {
    "electronics": ("amazon_electronics", (0.25, 0.5, 0.75, 1.0), (0.25, 0.5)),
    "games": ("amazon2023_video_games", (1.0,), (1.0,)),
}


def density_tag(density: float) -> str:
    return f"d{round(density * 100):03d}"


def run(script: str, args: list[str], dry_run: bool) -> None:
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print(">", " ".join(["python", f"scripts/{script}", *args]), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True, cwd=ROOT)


def selected_run(results: Path, dataset: str, density: float, model: str, dry_run: bool) -> str:
    """Run folder of the validation-selected trial, read from selected_trial.json written in the train step."""
    folder = results / dataset / density_tag(density) / model
    path = folder / "selected_trial.json"
    if not path.is_file():
        if dry_run:
            return str(folder / "trial<selected>")
        raise FileNotFoundError(f"{path} not found: run the train step first")
    return str(folder / f"trial{json.loads(path.read_text(encoding='utf-8'))['trial']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    args = parser.parse_args(argv)
    results = args.results_dir.resolve()
    common = ["--results-dir", str(results)]

    for key in args.datasets:
        dataset, densities, pefcf_densities = DATASETS[key]
        dens = [str(d) for d in densities]
        print(f"\n=== {dataset}", flush=True)
        if "train" in args.steps:
            run("train_models.py", ["--dataset", dataset, "--densities", *dens,
                                    "--models", "backbone", *BASELINES, *common], args.dry_run)
        if "pefcf" in args.steps:
            run("train_models.py", ["--dataset", dataset, "--densities", *(str(d) for d in pefcf_densities),
                                    "--models", "pefcf", "--seeds", "42", *common], args.dry_run)
        for density in densities:
            root = results / dataset / density_tag(density)
            one = ["--dataset", dataset, "--densities", str(density), *common]
            base = ["--base", str(root / "backbone_zero_diag")]
            if "precf" in args.steps:
                for script in ("validate_precf.py", "evaluate_precf.py", "run_ablation.py"):
                    run(script, [*one, *base], args.dry_run)
            if "rescore" in args.steps:
                runs = [str(root / "backbone_zero_diag")]
                runs += [selected_run(results, dataset, density, m, args.dry_run) for m in BASELINES]
                run("rescore_fp32.py", [*one, "--runs", *runs], args.dry_run)
        if "summary" in args.steps:
            run("summarize_results.py", ["--dataset", dataset, "--densities", *dens, *common], args.dry_run)


if __name__ == "__main__":
    main()
