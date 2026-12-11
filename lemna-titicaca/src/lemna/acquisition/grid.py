"""Definición de la grilla fija del AOI para descarga y alineación espacial."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from lemna.constants import TARGET_CRS, TARGET_RESOLUTION_M


@dataclass(frozen=True)
class AoiGrid:
    """Grilla ráster fija en CRS proyectado para todas las escenas."""

    crs: str
    resolution_m: int
    width: int
    height: int
    transform: Any
    bounds: tuple[float, float, float, float]


def build_aoi_grid(
    bbox_wgs84: Sequence[float],
    target_crs: str = TARGET_CRS,
    resolution_m: int = TARGET_RESOLUTION_M,
) -> AoiGrid:
    """Construye una grilla fija alineada a múltiplos de ``resolution_m`` desde un bbox WGS84."""
    import rasterio
    from rasterio.warp import transform_bounds

    west, south, east, north = transform_bounds("EPSG:4326", target_crs, *bbox_wgs84)
    west = float(np.floor(west / resolution_m) * resolution_m)
    south = float(np.floor(south / resolution_m) * resolution_m)
    east = float(np.ceil(east / resolution_m) * resolution_m)
    north = float(np.ceil(north / resolution_m) * resolution_m)

    width = max(1, int(round((east - west) / resolution_m)))
    height = max(1, int(round((north - south) / resolution_m)))
    transform = rasterio.transform.from_origin(west, north, resolution_m, resolution_m)
    return AoiGrid(
        crs=target_crs,
        resolution_m=resolution_m,
        width=width,
        height=height,
        transform=transform,
        bounds=(west, south, east, north),
    )


def build_aoi_mask(aoi_gdf: Any, grid: AoiGrid) -> np.ndarray:
    """Rasteriza el polígono del AOI como máscara booleana ``(H, W)`` sobre ``grid``."""
    from rasterio.features import rasterize

    aligned = aoi_gdf.to_crs(grid.crs) if str(aoi_gdf.crs) != str(grid.crs) else aoi_gdf
    shapes = [(geom, 1) for geom in aligned.geometry if geom is not None and not geom.is_empty]
    if not shapes:
        return np.zeros((grid.height, grid.width), dtype=bool)
    mask = rasterize(
        shapes=shapes,
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    )
    return mask.astype(bool)
