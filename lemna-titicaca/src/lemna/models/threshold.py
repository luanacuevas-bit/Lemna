"""Nivel 1 — Línea base por umbrales espectrales (FAI, NDVI, NDAVI)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def predict_threshold_mask(
    fai: np.ndarray,
    ndvi: np.ndarray,
    valid_water_mask: np.ndarray,
    fai_min: float = 0.02,
    ndvi_min: float = 0.20,
    ndvi_max: float = 0.85,
    ndavi: np.ndarray | None = None,
    ndavi_min: float = 0.15,
    use_ndavi: bool = False,
) -> np.ndarray:
    """Genera máscara binaria (uint8: 0 agua/fondo, 1 lemna) por umbrales espectrales."""
    valid = valid_water_mask.astype(bool) & np.isfinite(fai) & np.isfinite(ndvi)
    is_lemna = (
        valid
        & (fai >= float(fai_min))
        & (ndvi >= float(ndvi_min))
        & (ndvi <= float(ndvi_max))
    )
    if use_ndavi and ndavi is not None:
        is_lemna = is_lemna & np.isfinite(ndavi) & (ndavi >= float(ndavi_min))
    return is_lemna.astype(np.uint8)


def grid_search_thresholds(
    fai_vals: np.ndarray,
    ndvi_vals: np.ndarray,
    y_true_binary: np.ndarray,
    fai_grid: Sequence[float] = (0.005, 0.01, 0.02, 0.03, 0.04, 0.05),
    ndvi_grid: Sequence[float] = (0.10, 0.15, 0.20, 0.25, 0.30),
    ndvi_max: float = 0.85,
) -> dict[str, Any]:
    """Busca la mejor pareja (fai_min, ndvi_min) maximizando F1 de Lemna en el conjunto train."""
    y_true = (np.asarray(y_true_binary) == 1).astype(np.uint8)
    valid = np.isfinite(fai_vals) & np.isfinite(ndvi_vals)
    f_arr = fai_vals[valid]
    n_arr = ndvi_vals[valid]
    y_arr = y_true[valid]

    best: dict[str, Any] = {"fai_min": float(fai_grid[0]), "ndvi_min": float(ndvi_grid[0]), "f1_lemna": -1.0, "iou_lemna": 0.0}
    history = []

    for f_th in fai_grid:
        for n_th in ndvi_grid:
            pred = ((f_arr >= f_th) & (n_arr >= n_th) & (n_arr <= ndvi_max)).astype(np.uint8)
            tp = int(np.sum((pred == 1) & (y_arr == 1)))
            fp = int(np.sum((pred == 1) & (y_arr == 0)))
            fn = int(np.sum((pred == 0) & (y_arr == 1)))
            denom_f1 = 2 * tp + fp + fn
            denom_iou = tp + fp + fn
            f1 = (2 * tp / denom_f1) if denom_f1 > 0 else 0.0
            iou = (tp / denom_iou) if denom_iou > 0 else 0.0
            entry = {"fai_min": float(f_th), "ndvi_min": float(n_th), "f1_lemna": f1, "iou_lemna": iou}
            history.append(entry)
            if f1 > best["f1_lemna"]:
                best = entry

    return {"best": best, "grid_results": history}
