"""Rasterización de etiquetas GeoJSON (QGIS) a la grilla Sentinel-2 de 10 m."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

CLASS_NAME_TO_ID = {
    "agua": 0,
    "lemna": 1,
    "totora": 2,
    "nube_sombra": 3,
    "nube": 3,
    "sombra": 3,
}

IGNORE_LABEL = 255


def normalize_class_value(val: Any) -> int:
    """Normaliza etiquetas textuales o numéricas al código entero estándar (0..3)."""
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv in {0, 1, 2, 3}:
            return iv
    key = str(val).strip().lower()
    if key in CLASS_NAME_TO_ID:
        return CLASS_NAME_TO_ID[key]
    raise ValueError(f"Clase desconocida en etiqueta GeoJSON: {val!r}")


def rasterize_labels(
    geojson_path: str | Path,
    reference_profile: dict[str, Any],
    class_column: str = "class",
    ignore_value: int = IGNORE_LABEL,
) -> np.ndarray:
    """Rasteriza polígonos GeoJSON exactamente sobre la grilla (transform, H, W, CRS) dada."""
    import geopandas as gpd
    from rasterio.features import rasterize

    gdf = gpd.read_file(geojson_path)
    if gdf.empty:
        return np.full(
            (reference_profile["height"], reference_profile["width"]),
            ignore_value,
            dtype=np.uint8,
        )

    target_crs = reference_profile["crs"]
    if gdf.crs is not None and str(gdf.crs) != str(target_crs):
        gdf = gdf.to_crs(target_crs)

    if class_column not in gdf.columns:
        raise KeyError(f"La columna '{class_column}' no existe en {geojson_path}. Columnas: {list(gdf.columns)}")

    shapes = [
        (geom, normalize_class_value(cls_val))
        for geom, cls_val in zip(gdf.geometry, gdf[class_column])
        if geom is not None and not geom.is_empty
    ]

    raster = rasterize(
        shapes=shapes,
        out_shape=(reference_profile["height"], reference_profile["width"]),
        transform=reference_profile["transform"],
        fill=ignore_value,
        dtype=np.uint8,
        all_touched=False,
    )
    return raster
