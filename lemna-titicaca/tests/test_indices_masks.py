"""Pruebas unitarias para índices espectrales, offset radiométrico y máscaras."""

from __future__ import annotations

import numpy as np

from lemna.indices import compute_all_indices, fai, ndavi, ndvi
from lemna.masks import build_cloud_mask, combine_valid_water_mask
from lemna.stac import apply_s2_radiometric_offset


def test_radiometric_offset_before_and_after_baseline_0400():
    dn = np.array([[2000, 0]], dtype=np.uint16)
    pre = apply_s2_radiometric_offset(dn, "2021-06-15")
    post = apply_s2_radiometric_offset(dn, "2024-06-15")

    assert np.isclose(pre[0, 0], 0.20, atol=1e-5)
    assert np.isclose(post[0, 0], 0.10, atol=1e-5)
    assert np.isnan(pre[0, 1]) and np.isnan(post[0, 1])


def test_spectral_indices_separate_lemna_from_open_water():
    # Píxel 0: agua abierta (NIR y SWIR muy bajos); Píxel 1: Lemna densa (NIR alto, Red bajo)
    bands = {
        "B02": np.array([[0.05, 0.04]], dtype=np.float32),
        "B03": np.array([[0.06, 0.08]], dtype=np.float32),
        "B04": np.array([[0.04, 0.04]], dtype=np.float32),
        "B05": np.array([[0.03, 0.09]], dtype=np.float32),
        "B07": np.array([[0.02, 0.30]], dtype=np.float32),
        "B08": np.array([[0.02, 0.42]], dtype=np.float32),
        "B8A": np.array([[0.02, 0.40]], dtype=np.float32),
        "B11": np.array([[0.01, 0.14]], dtype=np.float32),
    }
    idx = compute_all_indices(bands)
    assert idx["NDVI"][0, 1] > 0.7 and idx["NDVI"][0, 0] < 0.0
    assert idx["FAI"][0, 1] > 0.30 and idx["FAI"][0, 0] < 0.0
    assert idx["NDAVI"][0, 1] > 0.7
    assert idx["MNDWI"][0, 0] > 0.5
    assert np.isclose(ndvi(bands["B08"], bands["B04"])[0, 1], idx["NDVI"][0, 1])
    assert np.isclose(ndavi(bands["B08"], bands["B02"])[0, 1], idx["NDAVI"][0, 1])
    assert np.isclose(fai(bands["B04"], bands["B08"], bands["B11"])[0, 1], idx["FAI"][0, 1])


def test_cloud_and_water_masks():
    scl = np.full((7, 7), 6, dtype=np.uint8)  # 6 = agua
    scl[3, 3] = 9  # nube prob alta
    cloud = build_cloud_mask(scl, dilate_pixels=1)
    assert cloud[3, 3] and cloud[2, 2]
    assert not cloud[0, 0]

    water = np.ones((7, 7), dtype=bool)
    valid = combine_valid_water_mask(water, cloud, shore_buffer_m=10.0, resolution_m=10.0)
    assert not valid[0, 0]  # erosionado por buffer de orilla
    assert not valid[3, 3]  # excluido por nube
    assert valid[1, 1]
