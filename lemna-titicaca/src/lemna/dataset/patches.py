"""Extracción de parches 64x64 (.npz) para el entrenamiento opcional Nivel 3 (U-Net)."""

from __future__ import annotations

import numpy as np

from lemna.constants import IGNORE_CLASS_ID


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
