"""Nivel 3 (opcional) — U-Net ligera sobre parches 64x64 con checkpoints en Drive."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from lemna.config import UnetConfig
from lemna.constants import IGNORE_CLASS_ID
from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def build_unet(unet_cfg: UnetConfig) -> Any:
    """Construye una arquitectura U-Net usando ``segmentation-models-pytorch``.

    Parameters
    ----------
    unet_cfg : UnetConfig
        Configuración de encoder, pesos, bandas de entrada y número de clases.

    Returns
    -------
    torch.nn.Module
        Modelo U-Net listo para entrenamiento.
    """
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "Nivel 3 requiere torch y segmentation-models-pytorch. "
            "Instale en Colab con: pip install torch segmentation-models-pytorch"
        ) from exc

    return smp.Unet(
        encoder_name=unet_cfg.encoder_name,
        encoder_weights=unet_cfg.encoder_weights,
        in_channels=len(unet_cfg.input_bands),
        classes=unet_cfg.num_classes,
    )


def train_unet(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    unet_cfg: UnetConfig,
    checkpoint_dir: Path,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Entrena la U-Net guardando ``best.pt`` y ``last.pt`` en ``checkpoint_dir``.

    Parameters
    ----------
    train_x, val_x : np.ndarray
        Parches de entrada ``float32`` con forma ``(N, C, 64, 64)``.
    train_y, val_y : np.ndarray
        Máscaras ``uint8`` con forma ``(N, 64, 64)`` y ``255`` como clase ignorada.
    unet_cfg : UnetConfig
        Hiperparámetros de entrenamiento N3.
    checkpoint_dir : Path
        Carpeta destino ``models/n3/<run_id>/``.
    random_seed : int, optional
        Semilla reproducible para PyTorch.

    Returns
    -------
    dict
        Resumen con ``best_val_loss``, rutas ``best_checkpoint`` y ``last_checkpoint``.
    """
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet(unet_cfg).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y.astype(np.int64))),
        batch_size=unet_cfg.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y.astype(np.int64))),
        batch_size=unet_cfg.batch_size,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_CLASS_ID)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=unet_cfg.learning_rate,
        weight_decay=unet_cfg.weight_decay,
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, unet_cfg.epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            if torch.rand(1).item() > 0.5:
                batch_x = torch.flip(batch_x, dims=[3])
                batch_y = torch.flip(batch_y, dims=[2])
            if torch.rand(1).item() > 0.5:
                batch_x = torch.flip(batch_x, dims=[2])
                batch_y = torch.flip(batch_y, dims=[1])

            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                val_loss_sum += float(criterion(model(batch_x), batch_y).item()) * len(batch_x)
        val_loss = val_loss_sum / max(1, len(val_x))

        torch.save(model.state_dict(), last_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1
            if patience_counter >= unet_cfg.early_stopping_patience:
                logger.info("Early stopping en época %d (best_val_loss=%.4f)", epoch, best_val_loss)
                break

    return {
        "best_val_loss": best_val_loss,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "device": str(device),
    }
