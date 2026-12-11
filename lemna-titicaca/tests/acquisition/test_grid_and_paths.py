"""Pruebas unitarias para la grilla AOI, estructura YYYY/MM/DD y catálogo STAC."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
from shapely.geometry import box

from lemna.acquisition.grid import build_aoi_grid, build_aoi_mask
from lemna.acquisition.stac_search import build_s2_catalog, group_items_by_date
from lemna.paths import ProjectPaths, list_scene_dirs


def test_paths_date_hierarchy_and_list_scene_dirs(tmp_path: Path) -> None:
    paths = ProjectPaths(repo_root=tmp_path, storage_root=tmp_path)
    raw_dir = paths.raw_s2_scene_dir("2025-11-15")
    interim_dir = paths.interim_scene_dir("2025-11-15")

    assert raw_dir == tmp_path / "data" / "raw" / "s2" / "2025" / "11" / "15"
    assert interim_dir == tmp_path / "data" / "interim" / "2025" / "11" / "15"

    raw_dir.mkdir(parents=True, exist_ok=True)
    legacy_dir = paths.raw_s2_dir / "2025-10-01"
    legacy_dir.mkdir(parents=True, exist_ok=True)

    discovered = list_scene_dirs(paths.raw_s2_dir)
    assert discovered == [("2025-10-01", legacy_dir), ("2025-11-15", raw_dir)]


def test_aoi_grid_and_catalog_year_month_day() -> None:
    bbox = (-70.05, -15.86, -69.98, -15.80)
    grid = build_aoi_grid(bbox)
    assert grid.width > 0 and grid.height > 0

    aoi_gdf = gpd.GeoDataFrame(geometry=[box(*bbox)], crs="EPSG:4326")
    mask = build_aoi_mask(aoi_gdf, grid)
    assert mask.shape == (grid.height, grid.width)
    assert mask.any()

    fake_items = [
        SimpleNamespace(
            id="S2A_1",
            datetime=datetime(2025, 11, 15, 14, 50),
            properties={"eo:cloud_cover": 5.0, "platform": "sentinel-2a", "s2:mgrs_tile": "19LDC", "s2:processing_baseline": "05.11"},
        )
    ]
    grouped = group_items_by_date(fake_items)
    assert "2025-11-15" in grouped
    cat = build_s2_catalog(grouped)
    assert int(cat.loc[0, "year"]) == 2025
    assert int(cat.loc[0, "month"]) == 11
    assert int(cat.loc[0, "day"]) == 15
