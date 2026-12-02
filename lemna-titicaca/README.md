# Lemna Titicaca — Detección y Segmentación con Sentinel-2

Flujo reproducible 100% open source para detectar, segmentar y cuantificar cobertura de *Lemna* (lenteja de agua) en la Bahía Interior de Puno y la desembocadura del río Coata (Lago Titicaca), siguiendo estrictamente la arquitectura definida en `ARQUITECTURA_DESARROLLO.md`.

## Principios de arquitectura
- **Notebooks delgados, `src/lemna/` grueso:** toda la lógica vive en `src/lemna/`; los notebooks (`00`–`10`) solo parametrizan, orquestan y visualizan.
- **Configuración externa:** AOI, fechas, umbrales e hiperparámetros en `configs/*.yaml`.
- **Trazabilidad de experimentos:** cada ejecución crea un *run* en `results/runs/<run_id>/` y registra una fila en `results/experiments.csv`.
- **Tres niveles progresivos:**
  - **N1 (`03_indices_umbral`):** línea base por umbrales (`FAI`, `NDVI`, `NDAVI`).
  - **N2 (`05_entrenamiento_rf`):** clasificación por píxel (`Random Forest` / `XGBoost`) con `GroupKFold` espacial y split anti-fuga congelado (`split.json`).
  - **N3 (`06_entrenamiento_unet`, opcional):** U-Net por parches `64×64` en Colab GPU (`ENABLE_UNET=1`).

## Instalación rápida

```bash
# Con conda/mamba
conda env create -f environment.yml
conda activate lemna-titicaca
pip install -e ".[dev]"

# Configurar hooks de pre-commit (nbstripout + ruff)
pre-commit install
```

## Ejecución del pipeline

```bash
make data        # 01_descarga -> 02_preprocesamiento
make baseline    # 03_indices_umbral (run N1)
make train       # 04_dataset_etiquetas -> 05_entrenamiento_rf (run N2; añadir ENABLE_UNET=1 para N3)
make evaluate    # 07_postproceso_poligonos -> 08_evaluacion_validacion
make report      # 09_series_temporales -> 10_mapa_web_figuras
make test        # pruebas unitarias de src/lemna/
```

En Windows sin `make`, usar directamente:

```powershell
python run_pipeline.py --stage all --dry-run
```
