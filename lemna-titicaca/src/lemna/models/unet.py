"""Nivel 3 (opcional) — U-Net ligera por parches 64x64 con segmentation-models-pytorch.

Se importa de forma diferida para no exigir PyTorch en laptops sin GPU (Sección 8).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def extract_patches(
    image_chw: np.ndarray,
    label_hw: np.ndarray,
    patch_size: int = 64,
    stride: int = 32,
    ignore_index: int = 255,
    min_labeled_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrae parches (N, C, P, P) y máscaras (N, P, P) descartando ventanas sin etiquetas."""
    _, h, w = image_chw.shape
    xs, ys = [], []
    for r in range(0, h - patch_size + 1, stride):
        for c in range(0, w - patch_size + 1, stride):
            lbl = label_hw[r : r + patch_size, c : c + patch_size]
            labeled_frac = float(np.mean(lbl != ignore_index))
            if labeled_frac >= min_labeled_fraction:
                patch = np.nan_to_num(image_chw[:, r : r + patch_size, c : c + patch_size], nan=0.0)
                xs.append(patch.astype(np.float32))
                ys.append(lbl.astype(np.int64))
    if not xs:
        return (
            np.empty((0, image_chw.shape[0], patch_size, patch_size), dtype=np.float32),
            np.empty((0, patch_size, patch_size), dtype=np.int64),
        )
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def build_unet_model(
    in_channels: int = 6,
    num_classes: int = 4,
    encoder_name: str = "resnet18",
    encoder_weights: str | None = "imagenet",
):
    """Crea una U-Net con segmentation-models-pytorch (requiere extra opcional [unet])."""
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "El Nivel 3 requiere PyTorch y segmentation-models-pytorch. "
            "Instale en Colab con: pip install torch segmentation-models-pytorch"
        ) from exc

    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
    )


def train_unet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg_unet: dict[str, Any],
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Entrena la U-Net con aumento geométrico y guardado de mejor checkpoint (Colab-safe)."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet_model(
        in_channels=int(cfg_unet.get("in_channels", X_train.shape[1])),
        num_classes=int(cfg_unet.get("num_classes", 4)),
        encoder_name=cfg_unet.get("encoder_name", "resnet18"),
        encoder_weights=cfg_unet.get("encoder_weights", "imagenet"),
    ).to(device)

    train_cfg = cfg_unet.get("training", {})
    batch_size = int(train_cfg.get("batch_size", 16))
    epochs = int(train_cfg.get("epochs", 40))
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    ignore_index = int(cfg_unet.get("ignore_index", 255))
    patience = int(train_cfg.get("early_stopping_patience", 8))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    wait = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            # Aumento geométrico ligero en vuelo
            if torch.rand(1).item() > 0.5:
                xb = torch.flip(xb, dims=[3])
                yb = torch.flip(yb, dims=[2])
            if torch.rand(1).item() > 0.5:
                xb = torch.flip(xb, dims=[2])
                yb = torch.flip(yb, dims=[1])

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(xb)
        tr_loss /= max(1, len(X_train))

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_loss += float(criterion(model(xb), yb).item()) * len(xb)
        va_loss /= max(1, len(X_val))
        history.append({"epoch": float(epoch), "train_loss": tr_loss, "val_loss": va_loss})

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            wait = 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= patience:
                break

    return {"best_val_loss": best_val_loss, "checkpoint": str(ckpt), "history": history, "device": str(device)}
