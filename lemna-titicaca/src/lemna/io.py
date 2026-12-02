"""Lectura y escritura estandarizada de COG, GeoJSON y GeoParquet."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np


def write_cog(
    array: np.ndarray,
    profile: dict[str, Any],
    output_path: str | Path,
    band_descriptions: Sequence[str] | None = None,
    nodata: float | int | None = None,
) -> Path:
    """Escribe un arreglo 2D o 3D (C, H, W) como GeoTIFF optimizado (COG-like tiled + deflate)."""
    import rasterio

    arr = array[np.newaxis, ...] if array.ndim == 2 else array
    if arr.ndim != 3:
        raise ValueError(f"Se esperaba arreglo 2D o 3D (C, H, W), recibido shape={array.shape}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prof = profile.copy()
    prof.update(
        driver="GTiff",
        count=arr.shape[0],
        height=arr.shape[1],
        width=arr.shape[2],
        dtype=str(arr.dtype),
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        predictor=2 if np.issubdtype(arr.dtype, np.integer) else 3,
    )
    if nodata is not None:
        prof["nodata"] = nodata

    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(arr)
        if band_descriptions:
            for idx, desc in enumerate(band_descriptions, start=1):
                if idx <= arr.shape[0]:
                    dst.set_band_description(idx, str(desc))
    return out_path


def read_raster(path: str | Path) -> tuple[np.ndarray, dict[str, Any], tuple[str | None, ...]]:
    """Lee un raster completo y devuelve (array (C,H,W), profile, descripciones de bandas)."""
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read()
        profile = src.profile.copy()
        descriptions = src.descriptions
    return arr, profile, descriptions


def read_vector(path: str | Path, target_crs: str | None = None):
    """Lee un archivo vectorial (GeoJSON / GeoPackage / GeoParquet) con geopandas."""
    import geopandas as gpd

    p = Path(path)
    if p.suffix.lower() == ".parquet":
        gdf = gpd.read_parquet(p)
    else:
        gdf = gpd.read_file(p)
    if target_crs and gdf.crs is not None and str(gdf.crs) != str(target_crs):
        gdf = gdf.to_crs(target_crs)
    return gdf


def write_vector(gdf, output_path: str | Path) -> Path:
    """Guarda un GeoDataFrame en GeoJSON, GeoPackage o GeoParquet según extensión."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix == ".parquet":
        gdf.to_parquet(out_path, index=False)
    elif suffix == ".gpkg":
        gdf.to_file(out_path, driver="GPKG")
    elif suffix in {".geojson", ".json"}:
        gdf.to_file(out_path, driver="GeoJSON")
    else:
        gdf.to_file(out_path)
    return out_path
