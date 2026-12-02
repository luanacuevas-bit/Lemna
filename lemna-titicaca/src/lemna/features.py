"""Construcción de matriz de features: bandas + índices + textura local 3x3 (con ablaciones)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import ndimage

RED_EDGE_BANDS = {"B05", "B06", "B07", "B8A"}
RED_EDGE_INDICES = {"NDRE", "CIRE"}


def local_mean_std(layer: np.ndarray, window_size: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Calcula media y desviación estándar local en ventana NxN manejando NaN de forma segura."""
    arr = layer.astype(np.float32)
    valid = np.isfinite(arr).astype(np.float32)
    filled = np.where(np.isfinite(arr), arr, 0.0)

    count = ndimage.uniform_filter(valid, size=window_size, mode="nearest")
    mean_sum = ndimage.uniform_filter(filled, size=window_size, mode="nearest")
    sq_sum = ndimage.uniform_filter(filled * filled, size=window_size, mode="nearest")

    mean = np.full(arr.shape, np.nan, dtype=np.float32)
    std = np.full(arr.shape, np.nan, dtype=np.float32)
    ok = count > 1e-6
    mean[ok] = mean_sum[ok] / count[ok]
    var = np.maximum(0.0, (sq_sum[ok] / count[ok]) - (mean[ok] ** 2))
    std[ok] = np.sqrt(var)
    return mean, std


def build_feature_stack(
    bands: dict[str, np.ndarray],
    indices: dict[str, np.ndarray],
    feature_cfg: dict[str, Any],
    extra_layers: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Construye un cubo (F, H, W) y la lista ordenada de nombres de features según rf.yaml."""
    include_red_edge = bool(feature_cfg.get("include_red_edge", True))
    layers: list[np.ndarray] = []
    names: list[str] = []

    for b in feature_cfg.get("bands", []):
        if not include_red_edge and b in RED_EDGE_BANDS:
            continue
        if b in bands:
            layers.append(bands[b].astype(np.float32))
            names.append(b)

    for idx_name in feature_cfg.get("indices", []):
        if not include_red_edge and idx_name in RED_EDGE_INDICES:
            continue
        if idx_name in indices:
            layers.append(indices[idx_name].astype(np.float32))
            names.append(idx_name)

    tex_cfg = feature_cfg.get("texture", {})
    if tex_cfg.get("enabled", False):
        win = int(tex_cfg.get("window_size", 3))
        stats = set(tex_cfg.get("stats", ["mean", "std"]))
        combined = {**bands, **indices}
        for target in tex_cfg.get("target_layers", []):
            if target not in combined:
                continue
            mean_l, std_l = local_mean_std(combined[target], window_size=win)
            if "mean" in stats:
                layers.append(mean_l)
                names.append(f"{target}_mean_{win}x{win}")
            if "std" in stats:
                layers.append(std_l)
                names.append(f"{target}_std_{win}x{win}")

    if extra_layers:
        for k, arr in extra_layers.items():
            layers.append(arr.astype(np.float32))
            names.append(k)

    if not layers:
        raise ValueError("No se generó ninguna feature; verifique las bandas e índices en la config.")
    return np.stack(layers, axis=0), names


def feature_stack_to_table(
    feature_stack: np.ndarray,
    feature_names: Sequence[str],
    mask: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Extrae matriz tabular (N_valid, F) y coordenadas (rows, cols) para píxeles dentro de mask."""
    rows, cols = np.where(mask)
    X = feature_stack[:, rows, cols].T
    return X.astype(np.float32), (rows, cols)
