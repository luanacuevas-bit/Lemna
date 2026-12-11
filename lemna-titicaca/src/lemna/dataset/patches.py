"""Extracción de parches 64x64 (.npz) para el entrenamiento opcional Nivel 3 (U-Net)."""

from __future__ import annotations

from typing import Any

import numpy as np

from lemna.constants import IGNORE_CLASS_ID
from lemna.dataset.spatial_split import SpatialSplit, assign_spatial_blocks


def extract_patches(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    patch_size_px: int = 64,
    stride_px: int = 32,
    min_labeled_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrae ventanas deslizantes ``(N, C, P, P)`` y etiquetas ``(N, P, P)`` válidas.

    Parameters
    ----------
    image_chw : np.ndarray
        Imagen multibanda con forma ``(C, H, W)``.
    label_hw : np.ndarray
        Ráster de etiquetas ``uint8`` con forma ``(H, W)`` y ``255`` como ignorado.
    patch_size_px : int, optional
        Tamaño cuadrado del parche en píxeles (por defecto 64).
    stride_px : int, optional
        Paso de la ventana deslizante en píxeles (por defecto 32).
    min_labeled_fraction : float, optional
        Proporción mínima de píxeles etiquetados para conservar el parche.

    Returns
    -------
    tuple of np.ndarray
        Par ``(patches_x, patches_y)`` en ``float32`` y ``uint8`` respectivamente.
    """
    if image_chw.ndim != 3:
        raise ValueError(f"Se esperaba image_chw 3D (C, H, W), recibido shape={image_chw.shape}")
    if image_chw.shape[1:] != label_hw.shape:
        raise ValueError(
            f"Dimensiones espaciales incompatibles: {image_chw.shape[1:]} vs {label_hw.shape}"
        )

    channels, height, width = image_chw.shape
    patches_x_list: list[np.ndarray] = []
    patches_y_list: list[np.ndarray] = []

    for row in range(0, height - patch_size_px + 1, stride_px):
        for col in range(0, width - patch_size_px + 1, stride_px):
            label_patch = label_hw[row : row + patch_size_px, col : col + patch_size_px]
            labeled_fraction = float(np.mean(label_patch != IGNORE_CLASS_ID))
            if labeled_fraction < min_labeled_fraction:
                continue
            img_patch = np.nan_to_num(
                image_chw[:, row : row + patch_size_px, col : col + patch_size_px],
                nan=0.0,
            )
            patches_x_list.append(img_patch.astype(np.float32))
            patches_y_list.append(label_patch.astype(np.uint8))

    if not patches_x_list:
        return (
            np.empty((0, channels, patch_size_px, patch_size_px), dtype=np.float32),
            np.empty((0, patch_size_px, patch_size_px), dtype=np.uint8),
        )
    return np.stack(patches_x_list, axis=0), np.stack(patches_y_list, axis=0)


def extract_patches_with_splits(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    transform: Any,
    spatial_split: SpatialSplit,
    scene_date: str,
    patch_size_px: int = 64,
    stride_px: int = 32,
    min_labeled_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrae parches asignando cada parche a ``train``, ``val`` o ``test`` sin fuga.

    Los parches que cruzan la frontera entre bloques espaciales de distintos splits
    se descartan para impedir solapamiento entre conjuntos.
    """
    if image_chw.ndim != 3:
        raise ValueError(f"Se esperaba image_chw 3D (C, H, W), recibido shape={image_chw.shape}")
    if image_chw.shape[1:] != label_hw.shape:
        raise ValueError(
            f"Dimensiones espaciales incompatibles: {image_chw.shape[1:]} vs {label_hw.shape}"
        )

    channels, height, width = image_chw.shape
    is_holdout = str(scene_date) in set(spatial_split.holdout_test_dates)

    if not is_holdout:
        block_to_split = {b: "train" for b in spatial_split.train_blocks}
        block_to_split.update({b: "val" for b in spatial_split.val_blocks})
        block_to_split.update({b: "test" for b in spatial_split.test_blocks})

        cols_idx = np.arange(width, dtype=np.float64)
        rows_idx = np.arange(height, dtype=np.float64)
        x_coords = transform.c + (cols_idx + 0.5) * transform.a
        y_coords = transform.f + (rows_idx + 0.5) * transform.e
        grid_x, grid_y = np.meshgrid(x_coords, y_coords)
        blocks_flat = assign_spatial_blocks(
            grid_x.ravel(), grid_y.ravel(), block_size_m=spatial_split.block_size_m
        )
        split_grid = np.array(
            [block_to_split.get(b, "train") for b in blocks_flat], dtype=object
        ).reshape(height, width)
    else:
        split_grid = None

    patches_x_list: list[np.ndarray] = []
    patches_y_list: list[np.ndarray] = []
    splits_list: list[str] = []

    for row in range(0, height - patch_size_px + 1, stride_px):
        for col in range(0, width - patch_size_px + 1, stride_px):
            label_patch = label_hw[row : row + patch_size_px, col : col + patch_size_px]
            labeled_fraction = float(np.mean(label_patch != IGNORE_CLASS_ID))
            if labeled_fraction < min_labeled_fraction:
                continue

            if is_holdout:
                patch_split = "test"
            else:
                assert split_grid is not None
                unique_splits = np.unique(
                    split_grid[row : row + patch_size_px, col : col + patch_size_px]
                )
                if len(unique_splits) != 1:
                    # Descartar parche de frontera para evitar fuga espacial entre splits
                    continue
                patch_split = str(unique_splits[0])

            img_patch = np.nan_to_num(
                image_chw[:, row : row + patch_size_px, col : col + patch_size_px],
                nan=0.0,
            )
            patches_x_list.append(img_patch.astype(np.float32))
            patches_y_list.append(label_patch.astype(np.uint8))
            splits_list.append(patch_split)

    if not patches_x_list:
        return (
            np.empty((0, channels, patch_size_px, patch_size_px), dtype=np.float32),
            np.empty((0, patch_size_px, patch_size_px), dtype=np.uint8),
            np.empty((0,), dtype=object),
        )
    return (
        np.stack(patches_x_list, axis=0),
        np.stack(patches_y_list, axis=0),
        np.array(splits_list, dtype=object),
    )
