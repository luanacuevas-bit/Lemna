"""Búsqueda y descarga de recortes Sentinel-2 L2A vía STAC (Planetary Computer)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from lemna.io import write_cog


def apply_s2_radiometric_offset(
    dn_array: np.ndarray,
    scene_date: str,
    scale_factor: float = 10000.0,
    baseline_0400_date: str = "2022-01-25",
    baseline_0400_offset: float = -1000.0,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> np.ndarray:
    """Convierte DN de Sentinel-2 L2A a reflectancia BOA corrigiendo Baseline >= 04.00.

    Sentinel-2 L2A introduce un offset de +1000 en DN a partir del 25-01-2022
    (BOA = (DN - 1000) / 10000).
    """
    arr = dn_array.astype(np.float32)
    dt_scene = datetime.strptime(scene_date[:10], "%Y-%m-%d")
    dt_base = datetime.strptime(baseline_0400_date[:10], "%Y-%m-%d")

    nodata_mask = dn_array == 0
    if dt_scene >= dt_base:
        arr = arr + float(baseline_0400_offset)
    arr = arr / float(scale_factor)
    arr = np.clip(arr, clip_min, clip_max)
    arr[nodata_mask] = np.nan
    return arr


def search_sentinel2(
    bbox_wgs84: Sequence[float],
    start_date: str,
    end_date: str,
    max_cloud_cover: float = 25.0,
    stac_api_url: str = "https://planetarycomputer.microsoft.com/api/stac/v1",
    collection: str = "sentinel-2-l2a",
):
    """Consulta el catálogo STAC y devuelve la lista de ítems ordenados cronológicamente."""
    import planetary_computer
    import pystac_client

    catalog = pystac_client.Client.open(
        stac_api_url,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[collection],
        bbox=list(bbox_wgs84),
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": float(max_cloud_cover)}},
    )
    items = list(search.items())
    items.sort(key=lambda item: item.datetime)
    return items


def items_to_catalog_df(items: Sequence[Any]) -> pd.DataFrame:
    """Convierte ítems STAC en una tabla resumen para guardar como data/raw/catalogo.csv."""
    rows = []
    for item in items:
        props = item.properties
        dt = item.datetime
        rows.append(
            {
                "item_id": item.id,
                "date": dt.strftime("%Y-%m-%d") if dt else "",
                "scene_dir": dt.strftime("%Y%m%d") if dt else "",
                "cloud_cover_pct": props.get("eo:cloud_cover"),
                "platform": props.get("platform"),
                "mgrs_tile": props.get("s2:mgrs_tile"),
                "processing_baseline": props.get("s2:processing_baseline"),
            }
        )
    return pd.DataFrame(rows)


def download_scene_clip(
    item: Any,
    bbox_wgs84: Sequence[float],
    bands: Sequence[str],
    output_dir: str | Path,
    target_crs: str = "EPSG:32719",
    resolution_m: float = 10.0,
    scl_band: str | None = "SCL",
) -> Path:
    """Descarga y recorta al vuelo (COG) las bandas pedidas de un ítem STAC en grilla fija."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject, transform_bounds

    dt_str = item.datetime.strftime("%Y%m%d")
    scene_dir = Path(output_dir) / "s2" / dt_str
    scene_dir.mkdir(parents=True, exist_ok=True)

    west, south, east, north = transform_bounds("EPSG:4326", target_crs, *bbox_wgs84)
    width = int(np.ceil((east - west) / resolution_m))
    height = int(np.ceil((north - south) / resolution_m))
    dst_transform = rasterio.transform.from_origin(west, north, resolution_m, resolution_m)

    requested = list(bands) + ([scl_band] if scl_band and scl_band not in bands else [])
    for band in requested:
        if band not in item.assets:
            continue
        href = item.assets[band].href
        is_categorical = band == scl_band
        resampling = Resampling.nearest if is_categorical else Resampling.bilinear

        with rasterio.open(href) as src:
            dst_dtype = np.uint8 if is_categorical else np.uint16
            dst_arr = np.zeros((height, width), dtype=dst_dtype)
            reproject(
                source=rasterio.band(src, 1),
                destination=dst_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=target_crs,
                resampling=resampling,
            )
            profile = {
                "crs": target_crs,
                "transform": dst_transform,
                "height": height,
                "width": width,
                "dtype": str(dst_dtype),
                "count": 1,
            }
            write_cog(dst_arr, profile, scene_dir / f"{band}.tif", band_descriptions=[band])
    return scene_dir
