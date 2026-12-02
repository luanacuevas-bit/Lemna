"""Estadísticas locales de textura (media y desviación estándar en ventana NxN)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def compute_local_mean(layer_arr: np.ndarray, window_px: int = 3) -> np.ndarray:
    """Calcula la media local en ventana cuadrada ignorando valores ``NaN``.

    Parameters
    ----------
    layer_arr : np.ndarray
        Banda o índice 2D ``(H, W)``.
    window_px : int, optional
        Tamaño impar de la ventana en píxeles (por defecto 3).

    Returns
    -------
    np.ndarray
        Media local en ``float32`` con forma ``(H, W)``.
    """
    if layer_arr.ndim != 2:
        raise ValueError(f"Se esperaba array 2D (H, W), recibido shape={layer_arr.shape}")
    arr_f = layer_arr.astype(np.float32)
    is_valid = np.isfinite(arr_f).astype(np.float32)
    filled = np.where(np.isfinite(arr_f), arr_f, 0.0)

    valid_weight = ndimage.uniform_filter(is_valid, size=window_px, mode="nearest")
    weighted_sum = ndimage.uniform_filter(filled, size=window_px, mode="nearest")

    mean_arr = np.full(arr_f.shape, np.nan, dtype=np.float32)
    has_data = valid_weight > 1e-6
    mean_arr[has_data] = weighted_sum[has_data] / valid_weight[has_data]
    return mean_arr


def compute_local_std(layer_arr: np.ndarray, window_px: int = 3) -> np.ndarray:
    """Calcula la desviación estándar local en ventana cuadrada ignorando ``NaN``.

    Parameters
    ----------
    layer_arr : np.ndarray
        Banda o índice 2D ``(H, W)``.
    window_px : int, optional
        Tamaño impar de la ventana en píxeles (por defecto 3).

    Returns
    -------
    np.ndarray
        Desviación estándar local en ``float32`` con forma ``(H, W)``.
    """
    if layer_arr.ndim != 2:
        raise ValueError(f"Se esperaba array 2D (H, W), recibido shape={layer_arr.shape}")
    arr_f = layer_arr.astype(np.float32)
    is_valid = np.isfinite(arr_f).astype(np.float32)
    filled = np.where(np.isfinite(arr_f), arr_f, 0.0)

    valid_weight = ndimage.uniform_filter(is_valid, size=window_px, mode="nearest")
    mean_arr = compute_local_mean(arr_f, window_px=window_px)
    sq_sum = ndimage.uniform_filter(filled * filled, size=window_px, mode="nearest")

    std_arr = np.full(arr_f.shape, np.nan, dtype=np.float32)
    has_data = valid_weight > 1e-6
    variance = np.maximum(0.0, (sq_sum[has_data] / valid_weight[has_data]) - mean_arr[has_data] ** 2)
    std_arr[has_data] = np.sqrt(variance)
    return std_arr
