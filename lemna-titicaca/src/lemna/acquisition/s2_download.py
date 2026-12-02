"""Descarga idempotente de bandas Sentinel-2 L2A recortadas al AOI."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lemna.config import DownloadConfig
from lemna.constants import TARGET_CRS, TARGET_RESOLUTION_M
from lemna.io.raster import write_cog
from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def download_s2_scene(
    item: Any,
    bbox_wgs84: Sequence[float],
    scene_dir: Path,
    download_cfg: DownloadConfig,
    target_crs: str = TARGET_CRS,
    resolution_m: int = TARGET_RESOLUTION_M,
) -> Path:
    """Descarga y recorta al vuelo las bandas Sentinel-2 L2A de forma idempotente.

    Si una banda ya existe en disco y no está vacía, se omite su descarga.

    Parameters
    ----------
    item : pystac.Item
        Ítem STAC firmado de Sentinel-2 L2A.
    bbox_wgs84 : Sequence of float
        Caja delimitadora ``[min_lon, min_lat, max_lon, max_lat]`` en EPSG:4326.
    scene_dir : Path
        Carpeta destino ``data/raw/s2/<YYYY-MM-DD>/``.
    download_cfg : DownloadConfig
        Lista de bandas y bandera ``include_scl``.
    target_crs : str, optional
        CRS proyectado destino (por defecto ``EPSG:32719``).
    resolution_m : int, optional
        Resolución espacial fija en metros (por defecto 10 m).

    Returns
    -------
    Path
        Carpeta donde quedaron guardadas las bandas recortadas.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds

    scene_dir.mkdir(parents=True, exist_ok=True)
    west, south, east, north = transform_bounds("EPSG:4326", target_crs, *bbox_wgs84)
    width = int(np.ceil((east - west) / resolution_m))
    height = int(np.ceil((north - south) / resolution_m))
    dst_transform = rasterio.transform.from_origin(west, north, resolution_m, resolution_m)

    requested_bands = list(download_cfg.bands)
    if download_cfg.include_scl and "SCL" not in requested_bands:
        requested_bands.append("SCL")

    for band_name in requested_bands:
        out_path = scene_dir / f"{band_name}.tif"
        if out_path.exists() and out_path.stat().st_size > 0:
            logger.debug("Banda ya descargada, se omite: %s", out_path)
            continue
        if band_name not in item.assets:
            logger.warning("Banda %s ausente en ítem %s", band_name, item.id)
            continue

        is_scl = band_name == "SCL"
        dst_dtype = np.uint8 if is_scl else np.uint16
        resampling = Resampling.nearest if is_scl else Resampling.bilinear
        dst_arr = np.zeros((height, width), dtype=dst_dtype)

        with rasterio.open(item.assets[band_name].href) as src:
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
        write_cog(dst_arr, profile, out_path, band_descriptions=[band_name], nodata=0)

    logger.info("Escena descargada en %s", scene_dir)
    return scene_dir
