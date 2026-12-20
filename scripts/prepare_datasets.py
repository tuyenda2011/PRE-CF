"""Download and preprocess Amazon Reviews 2023 (0-core) naturally sparse dataset (Video Games)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.natural_sparse import build_natural_sparse_dataset, download_amazon2023_0core_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", type=str, default="Video_Games")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw_amazon2023")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--min-rating", type=float, default=4.0)
    parser.add_argument("--min-user", type=int, default=3)
    parser.add_argument("--min-item", type=int, default=5)
    args = parser.parse_args(argv)

    csv_path = download_amazon2023_0core_csv(args.category, raw_dir=args.raw_dir)
    out_dir = args.data_root / f"amazon2023_{args.category.lower()}"
    stats = build_natural_sparse_dataset(
        raw_csv_path=csv_path,
        output_dir=out_dir,
        category=args.category,
        min_rating=args.min_rating,
        min_user_interactions=args.min_user,
        min_item_interactions=args.min_item,
        enforce_criteria=True,
    )
    print(
        f"[Dataset] {args.category}: users={stats['num_users']:,}, items={stats['num_items']:,}, "
        f"train={stats['train_edges']:,}, warm_test_n_u<=2={stats['warm_test_by_train_degree']['n_u<=2']:,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
