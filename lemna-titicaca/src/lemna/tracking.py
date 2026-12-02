"""Registro ligero de experimentos (runs + results/experiments.csv), compatible local y Colab.

Implementa exactamente la Sección 6 de ARQUITECTURA_DESARROLLO.md.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
import getpass
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import joblib
import pandas as pd
import yaml

EXPERIMENTS_COLUMNS = [
    "run_id",
    "fecha",
    "autor",
    "git_commit",
    "nivel",
    "modelo",
    "tag",
    "split_hash",
    "iou_lemna",
    "f1_lemna",
    "area_mae_ha",
    "estado",
    "notas",
]


def _git_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "nogit"


def _resolve_results_dirs(cfg: dict[str, Any], results_dir: Path | None = None) -> tuple[Path, Path, Path]:
    """Resuelve (results_root, runs_root, models_root) respetando config.py (local o Colab)."""
    if results_dir is not None:
        res_root = Path(results_dir)
        return res_root, res_root / "runs", res_root.parent / "models"

    resolved = cfg.get("resolved_paths", {})
    project_root = Path(cfg.get("project_root", "."))
    res_root = Path(resolved.get("results", project_root / "results"))
    runs_root = Path(resolved.get("runs", res_root / "runs"))
    models_root = Path(resolved.get("models", project_root / "models"))
    return res_root, runs_root, models_root


class Run:
    """Representa una ejecución única bajo results/runs/<run_id>/."""

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        level: str,
        model_name: str,
        tag: str,
        models_root: Path,
        notes: str = "",
    ) -> None:
        self.dir = run_dir
        self.run_id = run_id
        self.level = level
        self.model_name = model_name
        self.tag = tag
        self.models_root = models_root
        self.notes = notes
        self.status = "ok"
        self.metrics: dict[str, Any] = {}
        self.model_path: str | None = None
        self.scenes: list[str] = []

        self.figures_dir = self.dir / "figures"
        self.predictions_dir = self.dir / "predictions"
        self.polygons_path = self.dir / "polygons.gpkg"

    def initialize(self, cfg: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=False)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def log_metrics(self, metrics: dict[str, Any]) -> Path:
        payload = dict(metrics)
        payload["run_id"] = self.run_id
        self.metrics = payload
        out = self.dir / "metrics.json"
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    def save_confusion(self, cm_df: pd.DataFrame) -> Path:
        out = self.dir / "confusion.csv"
        cm_df.to_csv(out, index=True)
        return out

    def save_area_error(self, area_df: pd.DataFrame) -> Path:
        out = self.dir / "area_error.csv"
        area_df.to_csv(out, index=False)
        return out

    def save_model(self, model: Any, suffix: str = ".joblib") -> Path:
        target_dir = self.models_root / self.level
        target_dir.mkdir(parents=True, exist_ok=True)
        out = target_dir / f"{self.run_id}{suffix}"
        if suffix == ".joblib":
            joblib.dump(model, out)
        else:
            import torch

            torch.save(model.state_dict() if hasattr(model, "state_dict") else model, out)
        self.model_path = str(out)
        return out

    def save_figure(self, fig: Any, filename: str, dpi: int = 150) -> Path:
        out = self.figures_dir / filename
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        return out

    def write_meta(
        self,
        stage: str,
        author: str,
        duration_sec: float,
        git_commit: str,
        notebook: str | None = None,
    ) -> Path:
        meta = {
            "run_id": self.run_id,
            "stage": stage,
            "level": self.level,
            "model": self.model_name,
            "tag": self.tag,
            "author": author,
            "git_commit": git_commit,
            "notebook": notebook or stage,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "duration_sec": round(float(duration_sec), 2),
            "scenes": self.scenes,
            "model_path": self.model_path,
            "status": self.status,
            "notes": self.notes,
        }
        out = self.dir / "meta.json"
        out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return out


def _append_registry(
    registry_path: Path,
    run: Run,
    author: str,
    git_commit: str,
) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not registry_path.exists() or registry_path.stat().st_size == 0

    g = run.metrics.get("global", {})
    area_err = run.metrics.get("area_error_ha", {})
    row = {
        "run_id": run.run_id,
        "fecha": time.strftime("%Y-%m-%d %H:%M"),
        "autor": author,
        "git_commit": git_commit,
        "nivel": run.level,
        "modelo": run.model_name,
        "tag": run.tag,
        "split_hash": run.metrics.get("split_hash", ""),
        "iou_lemna": g.get("iou_lemna", ""),
        "f1_lemna": g.get("f1_lemna", ""),
        "area_mae_ha": area_err.get("mae", ""),
        "estado": run.status,
        "notas": run.notes,
    }

    with registry_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXPERIMENTS_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


@contextmanager
def start_run(
    stage: str,
    level: str,
    tag: str,
    cfg: dict[str, Any],
    author: str | None = None,
    notes: str = "",
    results_dir: Path | None = None,
):
    """Context manager que crea el run, guarda config/meta/artefactos y actualiza experiments.csv."""
    res_root, runs_root, models_root = _resolve_results_dirs(cfg, results_dir=results_dir)
    model_name = str(cfg.get("model", "na"))
    safe_tag = str(tag).replace(" ", "_")
    base_id = f"{time.strftime('%Y%m%d-%H%M')}_{level}_{model_name}_{safe_tag}"

    run_id = base_id
    run_dir = runs_root / run_id
    suffix = 1
    while run_dir.exists():
        run_id = f"{base_id}_{suffix:02d}"
        run_dir = runs_root / run_id
        suffix += 1

    resolved_author = author or getpass.getuser()
    commit = _git_commit(Path(cfg.get("project_root", ".")))
    run = Run(
        run_dir=run_dir,
        run_id=run_id,
        level=level,
        model_name=model_name,
        tag=safe_tag,
        models_root=models_root,
        notes=notes,
    )
    run.initialize(cfg)
    t0 = time.time()
    try:
        yield run
        if run.status not in {"final", "descartado"}:
            run.status = "ok"
    except Exception:
        run.status = "fallido"
        raise
    finally:
        run.write_meta(stage=stage, author=resolved_author, duration_sec=time.time() - t0, git_commit=commit)
        _append_registry(res_root / "experiments.csv", run=run, author=resolved_author, git_commit=commit)


def promote_run_to_final(
    run_id: str,
    results_dir: str | Path = "results",
) -> Path:
    """Marca un run como estado='final' en experiments.csv y copia sus tablas/figuras a results/final/."""
    res_root = Path(results_dir)
    reg_path = res_root / "experiments.csv"
    df = pd.read_csv(reg_path)
    if run_id not in set(df["run_id"]):
        raise ValueError(f"run_id no encontrado en {reg_path}: {run_id}")

    df.loc[df["run_id"] == run_id, "estado"] = "final"
    df.to_csv(reg_path, index=False)

    src_dir = res_root / "runs" / run_id
    dst_dir = res_root / "final" / run_id
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("metrics.json", "confusion.csv", "area_error.csv", "config.yaml", "polygons.gpkg"):
        src_file = src_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, dst_dir / fname)
    fig_src = src_dir / "figures"
    if fig_src.exists():
        shutil.copytree(fig_src, dst_dir / "figures", dirs_exist_ok=True)
    return dst_dir
