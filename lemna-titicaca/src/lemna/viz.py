"""Funciones de visualización: RGB, falso color (B8-B4-B3), confusión, series y mapa Folium."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def stretch_percentile(arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    """Normaliza una banda o composición RGB a [0, 1] por percentiles para visualización."""
    out = np.zeros_like(arr, dtype=np.float32)
    if arr.ndim == 2:
        valid = arr[np.isfinite(arr)]
        if valid.size == 0:
            return out
        lo, hi = np.percentile(valid, [p_low, p_high])
        if hi > lo:
            out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        return np.nan_to_num(out, nan=0.0)
    for c in range(arr.shape[-1]):
        out[..., c] = stretch_percentile(arr[..., c], p_low=p_low, p_high=p_high)
    return out


def make_rgb_composite(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Construye composición RGB/falso color (H, W, 3) normalizada a [0, 1]."""
    stack = np.stack([r, g, b], axis=-1).astype(np.float32)
    return stretch_percentile(stack)


def plot_natural_and_false_color(
    bands: dict[str, np.ndarray],
    title: str = "Sentinel-2 L2A — Bahía de Puno",
):
    """Dibuja lado a lado color natural (B04-B03-B02) y falso color (B08-B04-B03)."""
    rgb = make_rgb_composite(bands["B04"], bands["B03"], bands["B02"])
    fcc = make_rgb_composite(bands["B08"], bands["B04"], bands["B03"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("Color natural (B04-B03-B02)")
    axes[0].axis("off")

    axes[1].imshow(fcc)
    axes[1].set_title("Falso color vegetación (B08-B04-B03)")
    axes[1].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm_df: pd.DataFrame, title: str = "Matriz de confusión (Test)"):
    """Genera figura matplotlib de la matriz de confusión."""
    fig, ax = plt.subplots(figsize=(6, 5))
    vals = cm_df.to_numpy()
    im = ax.imshow(vals, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(cm_df.columns)))
    ax.set_xticklabels(cm_df.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(cm_df.index)))
    ax.set_yticklabels(cm_df.index)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    ax.set_title(title)

    thresh = vals.max() / 2.0 if vals.size else 0
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            color = "white" if vals[i, j] > thresh else "black"
            ax.text(j, i, f"{vals[i, j]:,}", ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout()
    return fig


def build_folium_map(
    polygons_by_date: dict[str, Any],
    output_html: str | Path,
    center: Sequence[float] = (-15.83, -69.98),
    zoom_start: int = 12,
) -> Path:
    """Genera el mapa web interactivo en Folium/Leaflet con capas de Lemna por fecha."""
    import folium

    m = folium.Map(location=list(center), zoom_start=zoom_start, tiles="CartoDB positron")
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)

    for date_str, gdf in polygons_by_date.items():
        if gdf is None or gdf.empty:
            continue
        gdf_wgs = gdf.to_crs("EPSG:4326")
        layer = folium.GeoJson(
            gdf_wgs.__geo_interface__,
            name=f"Lemna {date_str}",
            style_function=lambda feat: {
                "fillColor": "#1b9e77" if feat["properties"].get("density_class") == "densa" else "#a6d854",
                "color": "#005a32",
                "weight": 1.2,
                "fillOpacity": 0.65,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[c for c in ("date", "area_ha", "density_class", "fai_mean") if c in gdf_wgs.columns],
                aliases=["Fecha", "Área (ha)", "Densidad", "FAI medio"],
            ),
        )
        layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out))
    return out
