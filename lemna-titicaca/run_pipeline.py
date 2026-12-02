"""Ejecutor de punta a punta del pipeline Lemna Titicaca mediante papermill.

Respeta las etapas definidas en ARQUITECTURA_DESARROLLO.md (Sección 8):
  - data:     01_descarga -> 02_preprocesamiento
  - baseline: 03_indices_umbral
  - train:    04_dataset_etiquetas -> 05_entrenamiento_rf (-> 06_entrenamiento_unet si --enable-unet)
  - evaluate: 07_postproceso_poligonos -> 08_evaluacion_validacion
  - report:   09_series_temporales -> 10_mapa_web_figuras
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

STAGES: dict[str, list[str]] = {
    "data": [
        "notebooks/01_descarga.ipynb",
        "notebooks/02_preprocesamiento.ipynb",
    ],
    "baseline": [
        "notebooks/03_indices_umbral.ipynb",
    ],
    "train": [
        "notebooks/04_dataset_etiquetas.ipynb",
        "notebooks/05_entrenamiento_rf.ipynb",
    ],
    "evaluate": [
        "notebooks/07_postproceso_poligonos.ipynb",
        "notebooks/08_evaluacion_validacion.ipynb",
    ],
    "report": [
        "notebooks/09_series_temporales.ipynb",
        "notebooks/10_mapa_web_figuras.ipynb",
    ],
}

UNET_NOTEBOOK = "notebooks/06_entrenamiento_unet.ipynb"


def run_notebooks(
    notebooks: list[str],
    output_dir: Path,
    parameters: dict | None = None,
    dry_run: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        for nb in notebooks:
            print(f"[DRY-RUN] Ejecutaría: {nb} -> {output_dir / Path(nb).name}")
        return

    import papermill as pm

    for nb in notebooks:
        in_path = Path(nb)
        out_path = output_dir / in_path.name
        print(f"▶ Ejecutando {in_path} ...")
        pm.execute_notebook(
            str(in_path),
            str(out_path),
            parameters=parameters or {},
        )
        print(f"✔ Finalizado: {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline reproducible Lemna Titicaca")
    parser.add_argument(
        "--stage",
        choices=["data", "baseline", "train", "evaluate", "report", "all"],
        default="all",
        help="Etapa a ejecutar.",
    )
    parser.add_argument(
        "--enable-unet",
        action="store_true",
        help="Incluye 06_entrenamiento_unet.ipynb dentro de la etapa train.",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Etiqueta opcional inyectada al parámetro RUN_TAG de los notebooks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/runs/_executed_notebooks"),
        help="Carpeta donde se guardan las copias ejecutadas de los notebooks.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra el orden de ejecución sin correr papermill.",
    )
    args = parser.parse_args(argv)

    stage_order = ["data", "baseline", "train", "evaluate", "report"] if args.stage == "all" else [args.stage]
    notebooks: list[str] = []
    for st in stage_order:
        notebooks.extend(STAGES[st])
        if st == "train" and args.enable_unet:
            notebooks.append(UNET_NOTEBOOK)

    params = {"RUN_TAG": args.run_tag} if args.run_tag else {}
    run_notebooks(notebooks, args.output_dir, parameters=params, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
