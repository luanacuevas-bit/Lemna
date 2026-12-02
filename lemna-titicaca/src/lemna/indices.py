"""Índices espectrales para detección de vegetación flotante (Lemna) en Sentinel-2."""

from __future__ import annotations

import numpy as np

# Longitudes de onda centrales aproximadas Sentinel-2A/B (nm) para FAI (Hu, 2009)
LAMBDA_RED_NM = 665.0   # B04
LAMBDA_NIR_NM = 842.0   # B08
LAMBDA_SWIR_NM = 1610.0 # B11
EPS = 1e-6


def _safe_norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_f = a.astype(np.float32)
    b_f = b.astype(np.float32)
    denom = a_f + b_f
    out = np.full(denom.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(denom) & (np.abs(denom) > EPS)
    out[valid] = (a_f[valid] - b_f[valid]) / denom[valid]
    return out


def ndvi(b08: np.ndarray, b04: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index: (B08 - B04) / (B08 + B04)."""
    return _safe_norm_diff(b08, b04)


def ndavi(b08: np.ndarray, b02: np.ndarray) -> np.ndarray:
    """Normalized Difference Aquatic Vegetation Index: (B08 - B02) / (B08 + B02)."""
    return _safe_norm_diff(b08, b02)


def mndwi(b03: np.ndarray, b11: np.ndarray) -> np.ndarray:
    """Modified Normalized Difference Water Index: (B03 - B11) / (B03 + B11)."""
    return _safe_norm_diff(b03, b11)


def ndre(b8a: np.ndarray, b05: np.ndarray) -> np.ndarray:
    """Normalized Difference Red-Edge Index: (B8A - B05) / (B8A + B05)."""
    return _safe_norm_diff(b8a, b05)


def cire(b07: np.ndarray, b05: np.ndarray) -> np.ndarray:
    """Chlorophyll Index Red-Edge: (B07 / B05) - 1."""
    b7 = b07.astype(np.float32)
    b5 = b05.astype(np.float32)
    out = np.full(b7.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(b7) & np.isfinite(b5) & (np.abs(b5) > EPS)
    out[valid] = (b7[valid] / b5[valid]) - 1.0
    return out


def fai(
    b04: np.ndarray,
    b08: np.ndarray,
    b11: np.ndarray,
    lambda_red: float = LAMBDA_RED_NM,
    lambda_nir: float = LAMBDA_NIR_NM,
    lambda_swir: float = LAMBDA_SWIR_NM,
) -> np.ndarray:
    """Floating Algae Index (Hu, 2009) adaptado a Sentinel-2 (B04, B08, B11).

    FAI = R_NIR - [ R_Red + (R_SWIR - R_Red) * (lambda_NIR - lambda_Red) / (lambda_SWIR - lambda_Red) ]
    """
    r_red = b04.astype(np.float32)
    r_nir = b08.astype(np.float32)
    r_swir = b11.astype(np.float32)
    weight = (lambda_nir - lambda_red) / (lambda_swir - lambda_red)
    baseline = r_red + (r_swir - r_red) * weight
    return (r_nir - baseline).astype(np.float32)


def compute_all_indices(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Calcula todos los índices disponibles dado un diccionario de bandas en reflectancia BOA."""
    out: dict[str, np.ndarray] = {}
    if "B08" in bands and "B04" in bands:
        out["NDVI"] = ndvi(bands["B08"], bands["B04"])
    if "B04" in bands and "B08" in bands and "B11" in bands:
        out["FAI"] = fai(bands["B04"], bands["B08"], bands["B11"])
    if "B08" in bands and "B02" in bands:
        out["NDAVI"] = ndavi(bands["B08"], bands["B02"])
    if "B03" in bands and "B11" in bands:
        out["MNDWI"] = mndwi(bands["B03"], bands["B11"])
    if "B8A" in bands and "B05" in bands:
        out["NDRE"] = ndre(bands["B8A"], bands["B05"])
    if "B07" in bands and "B05" in bands:
        out["CIRE"] = cire(bands["B07"], bands["B05"])
    return out
