"""Nivel 2 — Clasificadores supervisados por píxel (Random Forest y XGBoost)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from lemna.config import PixelModelConfig
from lemna.constants import CLASS_IDS
from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def build_pixel_classifier(
    pixel_cfg: PixelModelConfig,
    random_seed: int = 42,
) -> Any:
    """Instancia el clasificador por píxel según ``pixel_cfg.algorithm``.

    Parameters
    ----------
    pixel_cfg : PixelModelConfig
        Hiperparámetros del experimento N2.
    random_seed : int, optional
        Semilla global reproducible.

    Returns
    -------
    sklearn.base.BaseEstimator
        Clasificador sin entrenar listo para ``fit``.
    """
    algorithm = pixel_cfg.algorithm.lower().strip()
    if algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=pixel_cfg.n_estimators,
            max_depth=pixel_cfg.max_depth,
            min_samples_leaf=pixel_cfg.min_samples_leaf,
            class_weight=pixel_cfg.class_weight,
            n_jobs=-1,
            random_state=random_seed,
        )
    if algorithm == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=pixel_cfg.n_estimators,
            max_depth=pixel_cfg.max_depth,
            learning_rate=pixel_cfg.learning_rate,
            subsample=pixel_cfg.subsample,
            colsample_bytree=pixel_cfg.colsample_bytree,
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=random_seed,
        )
    raise ValueError(
        f"Algoritmo no soportado: {pixel_cfg.algorithm!r}. Use 'random_forest' o 'xgboost'."
    )


def _extract_feature_array(pixels_df: pd.DataFrame, feature_names: tuple[str, ...]) -> np.ndarray:
    """Extrae las columnas de features requeridas validando ausencia de columnas faltantes."""
    missing = [col for col in feature_names if col not in pixels_df.columns]
    if missing:
        raise ValueError(f"Faltan features requeridas en pixels_df: {missing}")
    return pixels_df[list(feature_names)].to_numpy(dtype=np.float32)


def train_pixel_classifier(
    train_df: pd.DataFrame,
    pixel_cfg: PixelModelConfig,
    random_seed: int = 42,
    label_column: str = "class_id",
) -> Any:
    """Entrena un clasificador por píxel sobre ``train_df`` usando las features de la config.

    Parameters
    ----------
    train_df : pandas.DataFrame
        Subconjunto de entrenamiento con features y columna ``class_id``.
    pixel_cfg : PixelModelConfig
        Configuración tipada del modelo por píxel.
    random_seed : int, optional
        Semilla fija del proyecto.
    label_column : str, optional
        Columna objetivo (por defecto ``class_id``).

    Returns
    -------
    sklearn.base.BaseEstimator
        Modelo entrenado.
    """
    features_arr = _extract_feature_array(train_df, pixel_cfg.features)
    target_arr = train_df[label_column].to_numpy(dtype=np.int64)
    classifier = build_pixel_classifier(pixel_cfg, random_seed=random_seed)
    classifier.fit(features_arr, target_arr)
    logger.info(
        "Modelo %s entrenado con %d píxeles y %d features",
        pixel_cfg.algorithm,
        len(train_df),
        len(pixel_cfg.features),
    )
    return classifier


def evaluate_spatial_cv(
    train_df: pd.DataFrame,
    pixel_cfg: PixelModelConfig,
    random_seed: int = 42,
    label_column: str = "class_id",
) -> dict[str, float | list[float]]:
    """Ejecuta validación cruzada espacial ``GroupKFold`` por ``block_id`` sobre train.

    Parameters
    ----------
    train_df : pandas.DataFrame
        Subconjunto de entrenamiento con columna ``block_id``.
    pixel_cfg : PixelModelConfig
        Configuración del clasificador.
    random_seed : int, optional
        Semilla fija del proyecto.
    label_column : str, optional
        Nombre de la columna objetivo.

    Returns
    -------
    dict
        Diccionario con ``fold_lemna_f1``, ``mean_lemna_f1`` y ``std_lemna_f1``.
    """
    features_arr = _extract_feature_array(train_df, pixel_cfg.features)
    target_arr = train_df[label_column].to_numpy(dtype=np.int64)
    groups_arr = train_df["block_id"].to_numpy()
    n_splits = min(pixel_cfg.cv_folds, len(np.unique(groups_arr)))
    if n_splits < 2:
        raise ValueError("Se requieren al menos 2 bloques espaciales distintos para GroupKFold.")

    splitter = GroupKFold(n_splits=n_splits)
    fold_scores: list[float] = []
    lemna_id = CLASS_IDS["lemna"]

    for tr_idx, va_idx in splitter.split(features_arr, target_arr, groups=groups_arr):
        clf = build_pixel_classifier(pixel_cfg, random_seed=random_seed)
        clf.fit(features_arr[tr_idx], target_arr[tr_idx])
        preds = clf.predict(features_arr[va_idx])
        score = f1_score(
            (target_arr[va_idx] == lemna_id).astype(int),
            (preds == lemna_id).astype(int),
            zero_division=0,
        )
        fold_scores.append(float(score))

    return {
        "fold_lemna_f1": fold_scores,
        "mean_lemna_f1": float(np.mean(fold_scores)),
        "std_lemna_f1": float(np.std(fold_scores)),
    }


def predict_pixel_classes(
    classifier: Any,
    pixels_df: pd.DataFrame,
    pixel_cfg: PixelModelConfig,
) -> np.ndarray:
    """Predice clases sobre ``pixels_df`` aplicando ``pixel_cfg.features``."""
    features_arr = _extract_feature_array(pixels_df, pixel_cfg.features)
    return classifier.predict(features_arr).astype(np.uint8)
