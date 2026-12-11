"""Búsqueda remota de escenas Sentinel-2 L2A mediante STAC API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from lemna.config import DateRangeConfig, DownloadConfig
from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def search_s2_items(
    bbox_wgs84: Sequence[float],
    date_range: DateRangeConfig,
    download_cfg: DownloadConfig,
) -> list[Any]:
    """Consulta el catálogo STAC de Planetary Computer sin descargar rasters.

    Parameters
    ----------
    bbox_wgs84 : Sequence of float
        Caja delimitadora ``[min_lon, min_lat, max_lon, max_lat]`` en EPSG:4326.
    date_range : DateRangeConfig
        Rango de fechas ISO 8601 ``(start_date, end_date)``.
    download_cfg : DownloadConfig
        Configuración de endpoint STAC, colección y nubosidad máxima.

    Returns
    -------
    list
        Ítems STAC ordenados cronológicamente.
    """
    import planetary_computer
    import pystac_client

    catalog = pystac_client.Client.open(
        download_cfg.stac_api_url,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[download_cfg.collection],
        bbox=list(bbox_wgs84),
        datetime=f"{date_range.start_date}/{date_range.end_date}",
        query={"eo:cloud_cover": {"lt": download_cfg.cloud_cover_max_pct}},
    )
    items = sorted(search.items(), key=lambda item: item.datetime)
    logger.info(
        "STAC devolvió %d escenas entre %s y %s (nubes < %.1f %%)",
        len(items),
        date_range.start_date,
        date_range.end_date,
        download_cfg.cloud_cover_max_pct,
    )
    return items


def group_items_by_date(items: Sequence[Any]) -> dict[str, list[Any]]:
    """Agrupa ítems STAC por fecha ISO ``YYYY-MM-DD`` manteniendo orden cronológico."""
    grouped: dict[str, list[Any]] = {}
    for item in items:
        if not item.datetime:
            continue
        date_str = item.datetime.strftime("%Y-%m-%d")
        grouped.setdefault(date_str, []).append(item)
    return dict(sorted(grouped.items(), key=lambda kv: kv[0]))


def build_s2_catalog(items: Sequence[Any] | dict[str, list[Any]]) -> pd.DataFrame:
    """Construye la tabla inventario ``s2_catalog.csv`` con columnas año/mes/día.

    Acepta tanto una lista de ítems STAC como un diccionario ``{fecha: [items]}``.
    """
    if isinstance(items, dict):
        rows = []
        for date_str, day_items in sorted(items.items()):
            year, month, day = (int(p) for p in date_str.split("-"))
            cloud_vals = [
                float(it.properties["eo:cloud_cover"])
                for it in day_items
                if it.properties.get("eo:cloud_cover") is not None
            ]
            rows.append(
                {
                    "date": date_str,
                    "year": year,
                    "month": month,
                    "day": day,
                    "n_tiles": len(day_items),
                    "tile_cloud_pct": round(float(sum(cloud_vals) / len(cloud_vals)), 2) if cloud_vals else None,
                    "item_ids": ",".join(it.id for it in day_items),
                    "platform": day_items[0].properties.get("platform"),
                    "mgrs_tiles": ",".join(
                        str(it.properties.get("s2:mgrs_tile", "")) for it in day_items
                    ),
                    "processing_baseline": str(day_items[0].properties.get("s2:processing_baseline", "")),
                }
            )
        return pd.DataFrame(rows)

    rows = []
    for item in items:
        date_str = item.datetime.strftime("%Y-%m-%d") if item.datetime else ""
        parts = date_str.split("-")
        year, month, day = (int(parts[0]), int(parts[1]), int(parts[2])) if len(parts) == 3 else (None, None, None)
        rows.append(
            {
                "date": date_str,
                "year": year,
                "month": month,
                "day": day,
                "item_id": item.id,
                "tile_cloud_pct": item.properties.get("eo:cloud_cover"),
                "platform": item.properties.get("platform"),
                "mgrs_tile": item.properties.get("s2:mgrs_tile"),
                "processing_baseline": item.properties.get("s2:processing_baseline"),
            }
        )
    return pd.DataFrame(rows)
