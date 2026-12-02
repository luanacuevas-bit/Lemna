"""Postproceso común a los 3 niveles: morfología, componentes conexos, vectorización y atributos."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage


def clean_binary_mask(
    mask: np.ndarray,
    opening_radius: int = 1,
    closing_radius: int = 1,
    min_area_pixels: int = 4,
    connectivity: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica apertura/cierre morfológico, filtra manchas pequeñas y etiqueta componentes conexos.

    Devuelve (clean_mask_bool, labeled_instances_int32).
    """
    binary = mask.astype(bool)
    struct_morph = ndimage.generate_binary_structure(2, 1)

    if opening_radius > 0:
        binary = ndimage.binary_opening(binary, structure=struct_morph, iterations=int(opening_radius))
    if closing_radius > 0:
        binary = ndimage.binary_closing(binary, structure=struct_morph, iterations=int(closing_radius))

    struct_conn = ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    labeled, n_comp = ndimage.label(binary, structure=struct_conn)

    if n_comp == 0:
        return np.zeros_like(binary, dtype=bool), np.zeros_like(labeled, dtype=np.int32)

    counts = np.bincount(labeled.ravel())
    keep = counts >= int(min_area_pixels)
    keep[0] = False
    clean = keep[labeled]

    # Re-etiquetar consecutivamente 1..K para instancias limpias
    relabeled, _ = ndimage.label(clean, structure=struct_conn)
    return clean.astype(bool), relabeled.astype(np.int32)


def split_touching_instances_watershed(
    clean_mask: np.ndarray,
    fai_array: np.ndarray | None = None,
    min_distance_px: int = 3,
) -> np.ndarray:
    """Separa manchas en contacto en instancias individuales mediante Watershed (opcional)."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    binary = clean_mask.astype(bool)
    if not np.any(binary):
        return np.zeros(binary.shape, dtype=np.int32)

    guide = (
        np.where(binary & np.isfinite(fai_array), fai_array, 0.0)
        if fai_array is not None
        else ndimage.distance_transform_edt(binary)
    )
    coords = peak_local_max(guide, min_distance=int(min_distance_px), labels=binary.astype(np.int32))
    if len(coords) == 0:
        labeled, _ = ndimage.label(binary)
        return labeled.astype(np.int32)

    markers = np.zeros(binary.shape, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[r, c] = idx
    return watershed(-guide, markers, mask=binary).astype(np.int32)


def mask_to_polygons(
    mask: np.ndarray,
    transform: Any,
    crs: str,
    date_str: str,
    fai_array: np.ndarray | None = None,
    water_mask: np.ndarray | None = None,
    resolution_m: float = 10.0,
    opening_radius: int = 1,
    closing_radius: int = 1,
    min_area_pixels: int = 4,
    connectivity: int = 8,
    watershed_split: bool = False,
    densa_fai_min: float = 0.08,
):
    """Convierte una máscara binaria en GeoDataFrame de polígonos de instancias con atributos."""
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import shape

    clean, labeled = clean_binary_mask(
        mask,
        opening_radius=opening_radius,
        closing_radius=closing_radius,
        min_area_pixels=min_area_pixels,
        connectivity=connectivity,
    )
    if watershed_split:
        labeled = split_touching_instances_watershed(clean, fai_array=fai_array)

    # Mapa de distancia euclidiana a la orilla (borde de water_mask) en metros
    dist_shore = None
    if water_mask is not None:
        dist_shore = ndimage.distance_transform_edt(water_mask.astype(bool)) * float(resolution_m)

    records = []
    for geom_dict, val in shapes(labeled, mask=labeled > 0, transform=transform):
        inst_id = int(val)
        geom = shape(geom_dict)
        if geom.is_empty or geom.area <= 0:
            continue

        area_m2 = float(geom.area)
        area_ha = area_m2 / 10000.0
        perimeter_m = float(geom.length)
        compactness = float(4.0 * math.pi * area_m2 / (perimeter_m**2)) if perimeter_m > 0 else 0.0
        centroid = geom.centroid

        inst_pixels = labeled == inst_id
        fai_mean = float(np.nanmean(fai_array[inst_pixels])) if fai_array is not None else float("nan")
        fai_p90 = float(np.nanpercentile(fai_array[inst_pixels], 90)) if fai_array is not None else float("nan")
        density = "densa" if (np.isfinite(fai_mean) and fai_mean >= densa_fai_min) else "dispersa"
        dist_m = float(np.nanmean(dist_shore[inst_pixels])) if dist_shore is not None else float("nan")

        records.append(
            {
                "instance_id": inst_id,
                "date": date_str,
                "area_ha": round(area_ha, 4),
                "perimeter_m": round(perimeter_m, 2),
                "compactness": round(compactness, 4),
                "centroid_x": round(float(centroid.x), 2),
                "centroid_y": round(float(centroid.y), 2),
                "dist_shore_m": round(dist_m, 2) if np.isfinite(dist_m) else np.nan,
                "fai_mean": round(fai_mean, 5) if np.isfinite(fai_mean) else np.nan,
                "fai_p90": round(fai_p90, 5) if np.isfinite(fai_p90) else np.nan,
                "density_class": density,
                "geometry": geom,
            }
        )

    if not records:
        return gpd.GeoDataFrame(
            columns=[
                "instance_id",
                "date",
                "area_ha",
                "perimeter_m",
                "compactness",
                "centroid_x",
                "centroid_y",
                "dist_shore_m",
                "fai_mean",
                "fai_p90",
                "density_class",
                "geometry",
            ],
            crs=crs,
        )

    return gpd.GeoDataFrame(records, crs=crs)
