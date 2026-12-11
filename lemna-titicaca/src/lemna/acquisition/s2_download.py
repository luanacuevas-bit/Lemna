"""Descarga idempotente y paralela de bandas Sentinel-2 L2A recortadas al AOI."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lemna.acquisition.grid import AoiGrid
from lemna.config import DownloadConfig
from lemna.constants import SCL_INVALID_CLASSES, TARGET_CRS, TARGET_RESOLUTION_M
from lemna.io.raster import write_cog
from lemna.logging_utils import get_logger

logger = get_logger(__name__)

_GDAL_FAST_COG_ENV: dict[str, Any] = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "67108864",
}


def _mosaic_band_to_grid(
    items: Sequence[Any],
    band_name: str,
    grid: AoiGrid,
) -> np.ndarray:
    """Lee y reproyecta uno o varios tiles de una banda sobre ``grid``."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    is_scl = band_name == "SCL"
    dst_dtype = np.uint8 if is_scl else np.uint16
    resampling = Resampling.nearest if is_scl else Resampling.bilinear
    mosaic_arr = np.zeros((grid.height, grid.width), dtype=dst_dtype)

    with rasterio.Env(**_GDAL_FAST_COG_ENV):
        for item in items:
            if band_name not in item.assets:
                continue
            tile_arr = np.zeros((grid.height, grid.width), dtype=dst_dtype)
            with rasterio.open(item.assets[band_name].href) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tile_arr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=grid.transform,
                    dst_crs=grid.crs,
                    resampling=resampling,
                )
            empty_mask = mosaic_arr == 0
            mosaic_arr[empty_mask] = tile_arr[empty_mask]
    return mosaic_arr


def _download_single_band(
    items: Sequence[Any],
    band_name: str,
    scene_dir: Path,
    grid: AoiGrid,
) -> str:
    """Descarga una banda individual de forma idempotente y la guarda como COG."""
    out_path = scene_dir / f"{band_name}.tif"
    if out_path.exists() and out_path.stat().st_size > 0:
        return "cached"

    arr = _mosaic_band_to_grid(items, band_name, grid)
    profile = {
        "crs": grid.crs,
        "transform": grid.transform,
        "height": grid.height,
        "width": grid.width,
        "dtype": str(arr.dtype),
        "count": 1,
    }
    write_cog(arr, profile, out_path, band_descriptions=[band_name], nodata=0)
    return "downloaded"


def download_s2_scene(
    item: Any,
    bbox_wgs84: Sequence[float],
    scene_dir: Path,
    download_cfg: DownloadConfig,
    target_crs: str = TARGET_CRS,
    resolution_m: int = TARGET_RESOLUTION_M,
    max_workers: int = 6,
) -> Path:
    """Descarga y recorta al vuelo una escena Sentinel-2 L2A usando lectura paralela de COGs."""
    from lemna.acquisition.grid import build_aoi_grid

    grid = build_aoi_grid(bbox_wgs84, target_crs=target_crs, resolution_m=resolution_m)
    scene_dir.mkdir(parents=True, exist_ok=True)
    requested_bands = list(download_cfg.bands)
    if download_cfg.include_scl and "SCL" not in requested_bands:
        requested_bands.append("SCL")

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_download_single_band, [item], band, scene_dir, grid): band
            for band in requested_bands
        }
        for fut in as_completed(futures):
            fut.result()

    logger.info("Escena descargada en %s", scene_dir)
    return scene_dir


def download_s2_series(
    items_by_date: dict[str, list[Any]],
    raw_s2_dir: Path,
    grid: AoiGrid,
    aoi_mask: np.ndarray,
    download_cfg: DownloadConfig,
    sign_item: Callable[[Any], Any] | None = None,
    max_workers: int = 6,
) -> pd.DataFrame:
    """Descarga en paralelo una serie temporal organizada por ``YYYY/MM/DD``.

    Estrategia de velocidad óptima:
    1. Si la fecha ya está completa en disco, omite cualquier llamada HTTP.
    2. Descarga primero ``SCL``; si la nubosidad dentro del ``aoi_mask`` supera
       ``cloud_cover_max_pct``, omite las 10 bandas espectrales.
    3. Descarga las bandas restantes en paralelo con ``ThreadPoolExecutor``.
    """
    requested_bands = list(download_cfg.bands)
    all_bands = requested_bands + (["SCL"] if download_cfg.include_scl and "SCL" not in requested_bands else [])
    rows: list[dict[str, Any]] = []

    for scene_date, day_items in sorted(items_by_date.items()):
        year, month, day = scene_date.split("-")
        scene_dir = raw_s2_dir / year / month / day
        scene_dir.mkdir(parents=True, exist_ok=True)

        # Verificar caché completo antes de firmar o abrir red
        if all((scene_dir / f"{b}.tif").exists() and (scene_dir / f"{b}.tif").stat().st_size > 0 for b in all_bands):
            rows.append({
                "date": scene_date,
                "year": int(year),
                "month": int(month),
                "day": int(day),
                "aoi_cloud_pct": np.nan,
                "status": "cached",
            })
            continue

        signed_items = [sign_item(it) if sign_item is not None else it for it in day_items]

        # Pre-filtro rápido con SCL dentro del AOI
        aoi_cloud_pct = 0.0
        if download_cfg.include_scl:
            scl_path = scene_dir / "SCL.tif"
            if not (scl_path.exists() and scl_path.stat().st_size > 0):
                _download_single_band(signed_items, "SCL", scene_dir, grid)
            import rasterio

            with rasterio.open(scl_path) as scl_ds:
                scl_arr = scl_ds.read(1)
            if np.any(aoi_mask):
                scl_aoi = scl_arr[aoi_mask]
                aoi_cloud_pct = 100.0 * float(np.mean(np.isin(scl_aoi, SCL_INVALID_CLASSES)))

            if aoi_cloud_pct > download_cfg.cloud_cover_max_pct:
                rows.append({
                    "date": scene_date,
                    "year": int(year),
                    "month": int(month),
                    "day": int(day),
                    "aoi_cloud_pct": round(aoi_cloud_pct, 2),
                    "status": "skipped_cloudy_aoi",
                })
                continue

        # Descarga paralela de bandas espectrales
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_download_single_band, signed_items, band, scene_dir, grid): band
                for band in requested_bands
            }
            for fut in as_completed(futures):
                fut.result()

        rows.append({
            "date": scene_date,
            "year": int(year),
            "month": int(month),
            "day": int(day),
            "aoi_cloud_pct": round(aoi_cloud_pct, 2),
            "status": "downloaded",
        })

    return pd.DataFrame(rows)
