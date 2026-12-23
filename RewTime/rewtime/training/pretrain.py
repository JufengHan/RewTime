"""Stage I: train the reweaving encoder and decoder by patch reconstruction."""

import numpy as np
import torch
from torch import nn

from rewtime.config import PATCH_LENGTH
from rewtime.data.factory import make_loader
from rewtime.training.common import EarlyStopping, set_seed


@torch.no_grad()
def reconstruction_loss(model, loader, criterion, device):
    model.eval()
    losses = []
    for patches, _, _, _ in loader:
        patches = patches.float().to(device)
        losses.append(criterion(model(patches), patches).item())
    return float(np.average(losses))


def pretrain(autoencoder_factory, dataset, dataset_root, settings, seed, checkpoint, device, num_workers):
    set_seed(seed)
    model = autoencoder_factory().float().to(device)
    # The source loader reserves a P-step target window. Only its P-step input
    # patch enters the reconstruction objective.
    train_loader = make_loader(
        dataset, dataset_root, "train", PATCH_LENGTH, PATCH_LENGTH,
        dataset.forecast_stride,
        settings.batch_size, num_workers,
        )
    val_loader = make_loader(
        dataset, dataset_root, "val", PATCH_LENGTH, PATCH_LENGTH,
        dataset.forecast_stride,
        settings.batch_size, num_workers,
        )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    early_stopping = EarlyStopping(patience=settings.patience)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)

    for epoch in range(1, settings.epochs + 1):
        model.train()
        losses = []
        for patches, _, _, _ in train_loader:
            patches = patches.float().to(device)
            optimizer.zero_grad()
            loss = criterion(model(patches), patches)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val_loss = reconstruction_loss(model, val_loader, criterion, device)
        print(f"Epoch {epoch:03d}/{settings.epochs} | Train MAE {np.average(losses):.7f} | Val MAE {val_loss:.7f}")
        early_stopping(val_loss, model, str(checkpoint.parent))
        if early_stopping.early_stop:
            break

