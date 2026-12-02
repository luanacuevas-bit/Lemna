"""Nivel 2 — Modelos supervisados por píxel (Random Forest y XGBoost) con GroupKFold."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold


def build_pixel_classifier(model_type: str = "rf", **params: Any):
    """Instancia el clasificador por píxel (Random Forest base o XGBoost variante)."""
    mtype = model_type.lower().strip()
    if mtype == "rf":
        defaults = {
            "n_estimators": 300,
            "max_depth": 18,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "n_jobs": -1,
            "random_state": 42,
        }
        defaults.update(params)
        return RandomForestClassifier(**defaults)
    if mtype in {"xgb", "xgboost"}:
        from xgboost import XGBClassifier

        defaults = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "mlogloss",
            "n_jobs": -1,
            "random_state": 42,
        }
        defaults.update(params)
        return XGBClassifier(**defaults)
    raise ValueError(f"Tipo de modelo por píxel no soportado: {model_type!r}. Use 'rf' o 'xgboost'.")


def _impute_nan(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if np.isnan(arr).any():
        col_medians = np.nanmedian(arr, axis=0)
        col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)
        inds = np.where(np.isnan(arr))
        arr = arr.copy()
        arr[inds] = np.take(col_medians, inds[1])
    return arr


def train_pixel_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str = "rf",
    **params: Any,
):
    """Entrena el modelo por píxel manejando valores NaN de forma segura."""
    clf = build_pixel_classifier(model_type=model_type, **params)
    clf.fit(_impute_nan(X_train), np.asarray(y_train, dtype=np.int64))
    return clf


def cross_validate_spatial(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_type: str = "rf",
    n_splits: int = 5,
    lemna_class_id: int = 1,
    **params: Any,
) -> dict[str, Any]:
    """Ejecuta GroupKFold sobre bloques espaciales y reporta F1 de Lemna por pliegue."""
    X_clean = _impute_nan(X)
    y_arr = np.asarray(y, dtype=np.int64)
    unique_groups = np.unique(groups)
    actual_splits = min(int(n_splits), len(unique_groups))
    if actual_splits < 2:
        raise ValueError("Se requieren al menos 2 bloques espaciales distintos para GroupKFold.")

    gkf = GroupKFold(n_splits=actual_splits)
    fold_f1: list[float] = []
    for train_idx, val_idx in gkf.split(X_clean, y_arr, groups=groups):
        clf = build_pixel_classifier(model_type=model_type, **params)
        clf.fit(X_clean[train_idx], y_arr[train_idx])
        preds = clf.predict(X_clean[val_idx])
        score = f1_score(
            (y_arr[val_idx] == lemna_class_id).astype(int),
            (preds == lemna_class_id).astype(int),
            zero_division=0,
        )
        fold_f1.append(float(score))

    return {
        "n_splits": actual_splits,
        "fold_f1_lemna": fold_f1,
        "mean_f1_lemna": float(np.mean(fold_f1)),
        "std_f1_lemna": float(np.std(fold_f1)),
    }


def tune_lemna_probability_threshold(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lemna_class_id: int = 1,
    thresholds: Sequence[float] = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
) -> dict[str, float]:
    """Elige el umbral de probabilidad de Lemna óptimo en validación (sin tocar test)."""
    probs = predict_lemna_proba(model, X_val, lemna_class_id=lemna_class_id)
    y_bin = (np.asarray(y_val) == lemna_class_id).astype(int)
    best_th, best_f1 = 0.5, -1.0
    for th in thresholds:
        pred_bin = (probs >= th).astype(int)
        score = float(f1_score(y_bin, pred_bin, zero_division=0))
        if score > best_f1:
            best_th, best_f1 = float(th), score
    return {"best_threshold": best_th, "val_f1_lemna": best_f1}


def predict_lemna_proba(model: Any, X: np.ndarray, lemna_class_id: int = 1) -> np.ndarray:
    """Devuelve el vector de probabilidad predicha para la clase Lemna."""
    X_clean = _impute_nan(X)
    probs = model.predict_proba(X_clean)
    classes = list(model.classes_)
    if lemna_class_id not in classes:
        return np.zeros(len(X_clean), dtype=np.float32)
    idx = classes.index(lemna_class_id)
    return probs[:, idx].astype(np.float32)


def predict_raster(
    model: Any,
    feature_stack: np.ndarray,
    valid_mask: np.ndarray,
    lemna_class_id: int = 1,
    lemna_prob_threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predice mapa de clases (uint8) y probabilidad de Lemna (float32) sobre un cubo (F, H, W)."""
    _, h, w = feature_stack.shape
    pred_class = np.zeros((h, w), dtype=np.uint8)
    prob_lemna = np.zeros((h, w), dtype=np.float32)

    rows, cols = np.where(valid_mask)
    if len(rows) == 0:
        return pred_class, prob_lemna

    X = _impute_nan(feature_stack[:, rows, cols].T)
    preds = model.predict(X).astype(np.uint8)
    probs = predict_lemna_proba(model, X, lemna_class_id=lemna_class_id)

    if lemna_prob_threshold is not None:
        preds = np.where(probs >= float(lemna_prob_threshold), lemna_class_id, preds)

    pred_class[rows, cols] = preds
    prob_lemna[rows, cols] = probs
    return pred_class, prob_lemna
