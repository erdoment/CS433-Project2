import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import MSE
from torch.utils.data import TensorDataset, DataLoader
from autoencoder import Autoencoder, encode_batch
import logging
import copy

logger: logging.Logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def train_autoencoder(
    model,
    train_data,
    val_data,
    criterion,
    optimizer,
    epochs,
    save_path,
    device,
    batch_size=32,
    patience=10,
    delta=1e-5,
    beta_local=0.01, #Learning rate at the local net level
    beta_global=0.01 #Learning rate at the global net level
):

    model = model.to(device)

    train_data = torch.tensor(train_data, dtype=torch.float32)
    val_data = torch.tensor(val_data, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(train_data),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        TensorDataset(val_data),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda")
    )

    best_val_loss = float('inf')
    best_weights = None
    stagnating_epochs = 0

    train_losses = []
    val_losses = []

    def calculate_loss(features):
        reconstruction, local_dist, global_dist = model(features)

        recon_loss = criterion(reconstruction, features)

        local_prior = torch.distributions.Normal(
            torch.zeros_like(local_dist.loc),
            torch.ones_like(local_dist.scale)
        )

        global_prior = torch.distributions.Normal(
            torch.zeros_like(global_dist.loc[:, :, 0]),
            torch.ones_like(global_dist.scale[:, :, 0])
        )

        local_kl = torch.distributions.kl_divergence(
            local_dist, local_prior
        ).mean()

        global_kl = torch.distributions.kl_divergence(
            torch.distributions.Normal(
                global_dist.loc[:, :, 0],
                global_dist.scale[:, :, 0]
            ),
            global_prior
        ).mean()

        loss = (
            recon_loss
            + beta_local * local_kl
            + beta_global * global_kl
        )

        return loss

    for epoch in tqdm(range(epochs), desc="Training autoencoder"):

        model.train()
        epoch_loss = 0.0

        for (features,) in train_loader:

            features = features.to(device, non_blocking=True)

            optimizer.zero_grad()

            loss = calculate_loss(features)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        train_loss = epoch_loss / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        epoch_loss = 0.0

        with torch.no_grad():

            for (features,) in val_loader:

                features = features.to(device, non_blocking=True)

                loss = calculate_loss(features)

                epoch_loss += loss.item()

        val_loss = epoch_loss / len(val_loader)
        val_losses.append(val_loss)

        # Early stopping
        if val_loss < best_val_loss - delta:

            best_val_loss = val_loss
            stagnating_epochs = 0

            best_weights = copy.deepcopy(model.state_dict())

        else:
            stagnating_epochs += 1

        if stagnating_epochs >= patience:
            logger.warning(f"Early stopping at epoch {epoch+1}")
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    torch.save(model.state_dict(), save_path + "VAE.pt")

#     plt.figure(figsize=(9, 5))
#     plt.plot(train_losses, label="Training")
#     plt.plot(val_losses, label="Validation")
#     plt.xlabel("Epoch")
#     plt.ylabel("Loss")
#     plt.title("Autoencoder training")
#     plt.grid(True)
#     plt.legend()
#     plt.tight_layout()
#     plt.show()

    return model


def test_autoencoder(model, test_data, device):

    model = model.to(device)
    model.eval()

    test_data = torch.tensor(
        test_data,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():

        reconstruction, local_dist, global_dist = model(test_data)

        reconstruction = reconstruction.cpu().numpy()
        test_data = test_data.cpu().numpy()

    mse = np.mean((test_data - reconstruction)**2)
    mae = np.mean(np.abs(test_data - reconstruction))

    feature_mse = np.mean(
        (test_data - reconstruction)**2,
        axis=(0, 1)
    )

    feature_mae = np.mean(
        np.abs(test_data - reconstruction),
        axis=(0, 1)
    )

    logger.info("========== AUTOENCODER TEST ==========")
    logger.info(f"Reconstruction MSE: {mse:.6f}")
    logger.info(f"Reconstruction MAE: {mae:.6f}")

    logger.info("\nPer-feature reconstruction errors:")

    for i, (mse_i, mae_i) in enumerate(zip(feature_mse, feature_mae)):
        logger.info(
            f"Feature {i:3d}: MSE={mse_i:.6f}, MAE={mae_i:.6f}"
        )

    return reconstruction, feature_mse, feature_mae
