"""Carga y fusión de archivos YAML y resolución de rutas (local vs Google Colab)."""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any

import yaml

# Rutas que se redirigen a Google Drive cuando se ejecuta en Colab (Sección 8)
COLAB_REDIRECT_KEYS = {
    "data_raw",
    "data_external",
    "data_interim",
    "data_processed",
    "models",
    "runs",
}


def is_colab() -> bool:
    """Detecta si el código se está ejecutando en Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def find_project_root(start: Path | None = None) -> Path:
    """Encuentra la raíz del proyecto buscando configs/base.yaml o pyproject.toml."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "configs" / "base.yaml").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return current


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Fusiona recursivamente dos diccionarios sin mutar los originales."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _resolve_config_path(path: str | Path, root: Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    candidate = root / p
    return candidate if candidate.exists() else p


def load_config(
    *config_paths: str | Path,
    root: Path | None = None,
    force_colab: bool | None = None,
) -> dict[str, Any]:
    """Carga uno o varios YAML en orden, los fusiona y resuelve rutas absolutas.

    Ejemplo:
        cfg = load_config("configs/base.yaml", "configs/rf.yaml")
    """
    project_root = (root or find_project_root()).resolve()
    merged: dict[str, Any] = {}
    for cfg_path in config_paths:
        resolved = _resolve_config_path(cfg_path, project_root)
        with resolved.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"El archivo de configuración debe contener un mapeo YAML: {resolved}")
        merged = deep_merge(merged, data)

    running_in_colab = is_colab() if force_colab is None else force_colab
    drive_root = Path(merged.get("colab", {}).get("drive_root", "/content/drive/MyDrive/lemna-titicaca"))

    resolved_paths: dict[str, str] = {}
    for key, rel_value in merged.get("paths", {}).items():
        p = Path(rel_value)
        if p.is_absolute():
            resolved_paths[key] = str(p)
        elif running_in_colab and key in COLAB_REDIRECT_KEYS:
            resolved_paths[key] = str(drive_root / p)
        else:
            resolved_paths[key] = str(project_root / p)

    merged["project_root"] = str(project_root)
    merged["in_colab"] = running_in_colab
    if resolved_paths:
        merged["resolved_paths"] = resolved_paths
    return merged


def get_path(cfg: dict[str, Any], key: str, create: bool = False) -> Path:
    """Devuelve la ruta resuelta para una clave definida en configs/base.yaml."""
    resolved = cfg.get("resolved_paths", {})
    if key in resolved:
        path = Path(resolved[key])
    else:
        raw = cfg.get("paths", {}).get(key)
        if raw is None:
            raise KeyError(f"Ruta '{key}' no encontrada en la configuración.")
        path = Path(cfg.get("project_root", ".")) / raw
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path
