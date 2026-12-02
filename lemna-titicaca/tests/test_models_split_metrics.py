"""Pruebas de métricas (esquema metrics.json), partición anti-fuga, modelos N1/N2 y postproceso."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lemna.metrics import evaluate_predictions
from lemna.models.pixel import cross_validate_spatial, train_pixel_model
from lemna.models.threshold import grid_search_thresholds, predict_threshold_mask
from lemna.postprocess import clean_binary_mask
from lemna.split import compute_split_hash, create_spatiotemporal_split


def test_metrics_schema_and_values():
    y_true = np.array([0, 0, 1, 1, 1, 2, 2, 3])
    y_pred = np.array([0, 0, 1, 1, 0, 2, 1, 3])
    metrics, cm = evaluate_predictions(y_true, y_pred, run_id="r1", split="test", split_hash="deadbeef")

    assert metrics["run_id"] == "r1"
    assert metrics["split_hash"] == "deadbeef"
    assert set(metrics["per_class"].keys()) == {"agua", "lemna", "totora", "nube_sombra"}
    # Lemna: TP=2, FP=1, FN=1 -> precision=2/3, recall=2/3, F1=2/3, IoU=0.5
    assert np.isclose(metrics["global"]["iou_lemna"], 0.5, atol=1e-4)
    assert np.isclose(metrics["global"]["f1_lemna"], 2 / 3, atol=1e-4)
    assert cm.loc["lemna", "lemna"] == 2


def test_spatiotemporal_split_has_no_block_or_date_leakage():
    rows = []
    for date in ("20250110", "20250315", "20250620"):
        for bx in range(5):
            for by in range(4):
                rows.append(
                    {
                        "date": date,
                        "x": 390000.0 + bx * 1000.0 + 50.0,
                        "y": 8240000.0 + by * 1000.0 + 50.0,
                        "label": (bx + by) % 4,
                    }
                )
    df = pd.DataFrame(rows)
    out, spec = create_spatiotemporal_split(df, holdout_test_dates=["20250620"], seed=42)

    # Fecha reservada completa está únicamente en test
    assert set(out.loc[out["date"] == "20250620", "split"]) == {"test"}

    # En fechas restantes, ningún bloque espacial se comparte entre train, val y test
    rem = out[out["date"] != "20250620"]
    tr_b = set(rem.loc[rem["split"] == "train", "block_id"])
    va_b = set(rem.loc[rem["split"] == "val", "block_id"])
    te_b = set(rem.loc[rem["split"] == "test", "block_id"])
    assert tr_b.isdisjoint(va_b)
    assert tr_b.isdisjoint(te_b)
    assert va_b.isdisjoint(te_b)

    # Hash determinista
    assert spec["split_hash"] == compute_split_hash(spec)


def test_threshold_rf_and_morphology_end_to_end():
    fai_arr = np.array([[0.0, 0.0, 0.1, 0.1], [0.0, 0.0, 0.1, 0.1], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    ndvi_arr = np.array([[-0.1, -0.1, 0.5, 0.5], [-0.1, -0.1, 0.5, 0.5], [-0.1, -0.1, -0.1, -0.1]], dtype=np.float32)
    water = np.ones_like(fai_arr, dtype=bool)

    mask = predict_threshold_mask(fai_arr, ndvi_arr, water, fai_min=0.02, ndvi_min=0.20)
    assert int(mask.sum()) == 4

    gs = grid_search_thresholds(fai_arr.ravel(), ndvi_arr.ravel(), mask.ravel())
    assert gs["best"]["f1_lemna"] == 1.0

    clean, labeled = clean_binary_mask(mask, opening_radius=0, closing_radius=0, min_area_pixels=4)
    assert int(clean.sum()) == 4
    assert int(labeled.max()) == 1

    # Random Forest + GroupKFold sobre datos sintéticos pequeños
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(0.0, 0.1, (40, 4)), rng.normal(1.5, 0.1, (40, 4))])
    y = np.array([0] * 40 + [1] * 40)
    groups = np.array([f"b{i % 4}" for i in range(80)])
    cv = cross_validate_spatial(X, y, groups, model_type="rf", n_splits=4, n_estimators=20)
    assert cv["mean_f1_lemna"] > 0.95
    clf = train_pixel_model(X, y, model_type="rf", n_estimators=20)
    assert clf.predict(X[:2]).tolist() == [0, 0]
