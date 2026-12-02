"""Pruebas de carga/fusión de YAML (local vs Colab) y tracking con un run ficticio."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from lemna.config import load_config
from lemna.metrics import evaluate_predictions
from lemna import tracking


def test_load_config_merges_yaml_and_detects_colab(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[1]
    cfg_local = load_config("configs/base.yaml", "configs/rf.yaml", root=project_root, force_colab=False)
    assert cfg_local["project"]["crs"] == "EPSG:32719"
    assert cfg_local["model"] == "rf"
    assert cfg_local["in_colab"] is False
    assert str(project_root) in cfg_local["resolved_paths"]["data_raw"]

    cfg_colab = load_config("configs/base.yaml", "configs/rf.yaml", root=project_root, force_colab=True)
    assert cfg_colab["in_colab"] is True
    assert cfg_colab["resolved_paths"]["data_raw"].replace("\\", "/").startswith("/content/drive/MyDrive/lemna-titicaca")
    # labels permanece en el repo Git, no se redirige a Drive
    assert str(project_root) in cfg_colab["resolved_paths"]["data_labels"]


def test_tracking_fictitious_run_and_promotion(tmp_path: Path):
    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config("configs/base.yaml", "configs/rf.yaml", root=project_root, force_colab=False)
    res_dir = tmp_path / "results"

    with tracking.start_run(
        stage="05_rf",
        level="N2",
        tag="run_ficticio",
        cfg=cfg,
        author="test_user",
        notes="prueba semana 1",
        results_dir=res_dir,
    ) as run:
        metrics, cm = evaluate_predictions(
            y_true=[0, 0, 1, 1, 2, 2, 3, 3],
            y_pred=[0, 0, 1, 0, 2, 2, 3, 3],
            run_id=run.run_id,
            split="test",
            split_hash="a3f9c100",
        )
        run.log_metrics(metrics)
        run.save_confusion(cm)
        run_id = run.run_id

    run_dir = res_dir / "runs" / run_id
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "meta.json").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "confusion.csv").exists()

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "ok"
    assert meta["level"] == "N2"

    reg = pd.read_csv(res_dir / "experiments.csv")
    assert len(reg) == 1
    assert reg.loc[0, "run_id"] == run_id
    assert reg.loc[0, "estado"] == "ok"
    assert reg.loc[0, "split_hash"] == "a3f9c100"

    final_dst = tracking.promote_run_to_final(run_id, results_dir=res_dir)
    assert (final_dst / "metrics.json").exists()
    reg_after = pd.read_csv(res_dir / "experiments.csv")
    assert reg_after.loc[0, "estado"] == "final"
