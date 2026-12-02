"""Máscaras de nubes/sombras (SCL), cuerpo de agua (JRC / polígono / MNDWI) y buffer de orilla."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage


def build_cloud_mask(
    scl: np.ndarray,
    invalid_classes: Sequence[int] = (0, 1, 3, 8, 9, 10),
    dilate_pixels: int = 1,
) -> np.ndarray:
    """Devuelve máscara booleana (True = nube/sombra/inválido) a partir de la banda SCL."""
    invalid = np.isin(scl, list(invalid_classes))
    if dilate_pixels > 0:
        struct = ndimage.generate_binary_structure(2, 2)
        invalid = ndimage.binary_dilation(invalid, structure=struct, iterations=int(dilate_pixels))
    return invalid.astype(bool)


def build_water_mask_from_jrc(
    jrc_occurrence: np.ndarray,
    min_occurrence_pct: float = 20.0,
) -> np.ndarray:
    """Crea máscara booleana de agua a partir de ocurrencia JRC Global Surface Water (0-100)."""
    return (jrc_occurrence >= float(min_occurrence_pct)) & (jrc_occurrence <= 100)


def build_water_mask_from_mndwi(
    mndwi: np.ndarray,
    threshold: float = 0.0,
) -> np.ndarray:
    """Crea máscara booleana de agua dinámica a partir de MNDWI."""
    return np.isfinite(mndwi) & (mndwi >= float(threshold))


def apply_shore_buffer(
    water_mask: np.ndarray,
    buffer_m: float = 10.0,
    resolution_m: float = 10.0,
) -> np.ndarray:
    """Erosiona la máscara de agua para excluir píxeles mixtos de orilla/totora ribereña."""
    if buffer_m <= 0:
        return water_mask.astype(bool)
    iterations = max(1, int(round(float(buffer_m) / float(resolution_m))))
    struct = ndimage.generate_binary_structure(2, 1)
    return ndimage.binary_erosion(water_mask.astype(bool), structure=struct, iterations=iterations)


def combine_valid_water_mask(
    water_mask: np.ndarray,
    cloud_mask: np.ndarray,
    shore_buffer_m: float = 0.0,
    resolution_m: float = 10.0,
) -> np.ndarray:
    """Combina máscara de agua (con buffer opcional) excluyendo píxeles de nube/sombra."""
    water_clean = apply_shore_buffer(water_mask, buffer_m=shore_buffer_m, resolution_m=resolution_m)
    return water_clean & (~cloud_mask.astype(bool))


def compute_aoi_cloud_fraction(cloud_mask: np.ndarray, water_mask: np.ndarray | None = None) -> float:
    """Calcula la fracción de píxeles cubiertos por nube (dentro del espejo de agua si se provee)."""
    if water_mask is not None:
        total = int(np.sum(water_mask))
        if total == 0:
            return 1.0
        return float(np.sum(cloud_mask & water_mask) / total)
    return float(np.mean(cloud_mask))
