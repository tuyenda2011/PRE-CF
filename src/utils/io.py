"""Atomic file I/O and hashing helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def edge_hash(frame: pd.DataFrame) -> str:
    """Deterministic SHA-256 hash of sorted (u_idx, i_idx) pairs."""
    edges = frame[["u_idx", "i_idx"]].sort_values(["u_idx", "i_idx"]).to_numpy(dtype="int64")
    return hashlib.sha256(edges.tobytes()).hexdigest()


def write_json(path: Path | str, payload: Any) -> None:
    """Atomically write JSON with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(target)


def read_json(path: Path | str) -> Any:
    """Read UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
