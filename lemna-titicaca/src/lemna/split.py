"""Partición anti-fuga por bloques espaciales (1x1 km) y fechas completas reservadas."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


def compute_spatial_block_ids(
    xs: np.ndarray,
    ys: np.ndarray,
    block_size_m: float = 1000.0,
) -> np.ndarray:
    """Asigna un identificador determinista 'bx_by' a cada coordenada UTM según bloque espacial."""
    bx = np.floor(np.asarray(xs, dtype=np.float64) / float(block_size_m)).astype(np.int64)
    by = np.floor(np.asarray(ys, dtype=np.float64) / float(block_size_m)).astype(np.int64)
    return np.array([f"{x}_{y}" for x, y in zip(bx, by)], dtype=object)


def create_spatiotemporal_split(
    df: pd.DataFrame,
    date_col: str = "date",
    x_col: str = "x",
    y_col: str = "y",
    block_size_m: float = 1000.0,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    holdout_test_dates: Sequence[str] | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Asigna split ('train', 'val', 'test') sin fuga espacial ni temporal.

    Reglas (Sección 5.2 de ARQUITECTURA_DESARROLLO.md):
      - Al menos una fecha completa se reserva exclusivamente para test.
      - En las fechas restantes, la partición se realiza por bloques espaciales (p. ej. 1x1 km).
      - Devuelve un diccionario serializable a split.json con su split_hash determinista.
    """
    out = df.copy()
    out["block_id"] = compute_spatial_block_ids(out[x_col].to_numpy(), out[y_col].to_numpy(), block_size_m)

    unique_dates = sorted(out[date_col].astype(str).unique().tolist())
    if not unique_dates:
        raise ValueError("El DataFrame no contiene fechas.")

    if holdout_test_dates:
        test_dates = sorted(set(str(d) for d in holdout_test_dates))
    else:
        # Si no se especifica, reserva la fecha más reciente como test temporal completo
        test_dates = [unique_dates[-1]] if len(unique_dates) > 1 else []

    remaining_mask = ~out[date_col].astype(str).isin(test_dates)
    remaining_blocks = sorted(out.loc[remaining_mask, "block_id"].unique().tolist())

    rng = np.random.default_rng(seed)
    shuffled_blocks = list(remaining_blocks)
    rng.shuffle(shuffled_blocks)

    n_blocks = len(shuffled_blocks)
    n_test_blocks = int(round(n_blocks * test_ratio)) if not test_dates else max(1, int(round(n_blocks * (test_ratio / 2))))
    n_val_blocks = max(1, int(round(n_blocks * val_ratio))) if n_blocks >= 3 else 0

    if n_test_blocks + n_val_blocks >= n_blocks and n_blocks >= 2:
        n_test_blocks = min(n_test_blocks, max(0, n_blocks - 2))
        n_val_blocks = min(n_val_blocks, max(1, n_blocks - n_test_blocks - 1))

    test_blocks = sorted(shuffled_blocks[:n_test_blocks])
    val_blocks = sorted(shuffled_blocks[n_test_blocks : n_test_blocks + n_val_blocks])
    train_blocks = sorted(shuffled_blocks[n_test_blocks + n_val_blocks :])

    block_to_split = {b: "train" for b in train_blocks}
    block_to_split.update({b: "val" for b in val_blocks})
    block_to_split.update({b: "test" for b in test_blocks})

    out["split"] = out["block_id"].map(block_to_split).fillna("train")
    if test_dates:
        out.loc[out[date_col].astype(str).isin(test_dates), "split"] = "test"

    spec = {
        "block_size_m": float(block_size_m),
        "seed": int(seed),
        "holdout_test_dates": test_dates,
        "train_blocks": train_blocks,
        "val_blocks": val_blocks,
        "test_blocks": test_blocks,
    }
    spec["split_hash"] = compute_split_hash(spec)
    return out, spec


def compute_split_hash(spec: dict[str, Any]) -> str:
    """Calcula un hash corto (8 hex) estable sobre la definición del split."""
    clean = {k: v for k, v in spec.items() if k != "split_hash"}
    payload = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:8]


def save_split(spec: dict[str, Any], path: str | Path) -> Path:
    """Guarda split.json en disco."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def load_split(path: str | Path) -> dict[str, Any]:
    """Carga split.json desde disco."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
