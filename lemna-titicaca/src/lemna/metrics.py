"""Métricas de evaluación: IoU, F1, precisión, exhaustividad, matriz de confusión y error de área."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_CLASSES: dict[int, str] = {
    0: "agua",
    1: "lemna",
    2: "totora",
    3: "nube_sombra",
}


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: Sequence[int] = (0, 1, 2, 3),
    class_names: Mapping[int, str] = DEFAULT_CLASSES,
) -> pd.DataFrame:
    """Construye la matriz de confusión (filas = real, columnas = predicho) como DataFrame."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    n = len(class_ids)
    mat = np.zeros((n, n), dtype=np.int64)
    id_to_idx = {cid: i for i, cid in enumerate(class_ids)}

    for t, p in zip(yt, yp):
        if t in id_to_idx and p in id_to_idx:
            mat[id_to_idx[t], id_to_idx[p]] += 1

    labels = [class_names.get(cid, str(cid)) for cid in class_ids]
    return pd.DataFrame(mat, index=labels, columns=labels)


def compute_area_error(
    area_pred_ha: Sequence[float],
    area_ref_ha: Sequence[float],
    scenes: Sequence[str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Calcula MAE y sesgo (bias = pred - ref) del área en hectáreas por escena."""
    pred = np.asarray(area_pred_ha, dtype=np.float64)
    ref = np.asarray(area_ref_ha, dtype=np.float64)
    diff = pred - ref
    mae = float(np.mean(np.abs(diff))) if len(diff) > 0 else 0.0
    bias = float(np.mean(diff)) if len(diff) > 0 else 0.0

    scene_col = list(scenes) if scenes is not None else [f"scene_{i}" for i in range(len(pred))]
    df = pd.DataFrame(
        {
            "scene": scene_col,
            "area_ref_ha": ref,
            "area_pred_ha": pred,
            "error_ha": diff,
            "abs_error_ha": np.abs(diff),
        }
    )
    return {"mae": round(mae, 4), "bias": round(bias, 4)}, df


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    run_id: str = "",
    split: str = "test",
    split_hash: str = "",
    class_names: Mapping[int, str] = DEFAULT_CLASSES,
    area_pred_ha: Sequence[float] | None = None,
    area_ref_ha: Sequence[float] | None = None,
    pixel_area_ha: float = 0.01,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Calcula el esquema exacto de metrics.json (Sección 6.3) y la matriz de confusión."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    class_ids = sorted(class_names.keys())
    cm_df = compute_confusion_matrix(yt, yp, class_ids=class_ids, class_names=class_names)
    cm = cm_df.to_numpy()

    total = int(cm.sum())
    overall_acc = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, float]] = {}
    for i, cid in enumerate(class_ids):
        name = class_names[cid]
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        iou = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        per_class[name] = {
            "iou": round(float(iou), 4),
            "f1": round(float(f1), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
        }

    lemna_m = per_class.get("lemna", {"iou": 0.0, "f1": 0.0})
    if area_pred_ha is not None and area_ref_ha is not None:
        area_summary, _ = compute_area_error(area_pred_ha, area_ref_ha)
    else:
        pred_ha = float(np.sum(yp == 1)) * float(pixel_area_ha)
        ref_ha = float(np.sum(yt == 1)) * float(pixel_area_ha)
        area_summary, _ = compute_area_error([pred_ha], [ref_ha])

    metrics_dict: dict[str, Any] = {
        "run_id": run_id,
        "split": split,
        "split_hash": split_hash,
        "global": {
            "iou_lemna": lemna_m["iou"],
            "f1_lemna": lemna_m["f1"],
            "overall_accuracy": round(overall_acc, 4),
        },
        "per_class": per_class,
        "area_error_ha": area_summary,
    }
    return metrics_dict, cm_df
