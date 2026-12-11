####################################################################################
# Adapted from https://github.com/muqiaoy/eGeMAPS_estimator/blob/main/model/vae.py #
####################################################################################

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import copy
import numpy as np

def output_to_dist(output, dim=-1):
    z_size = output.size(dim)//2
    mean, log_var = torch.split(output, z_size, dim=dim)
    return torch.distributions.Normal(mean, torch.exp(0.5*log_var))


class Autoencoder(nn.Module):
    def __init__(self, num_features, input_dim, latent_dim):
        super().__init__()
        self.encoder = Encoder(num_features, input_dim, latent_dim)
        self.decoder = Decoder(num_features, latent_dim)

    def forward(self, input):
        # input shape: (batch_size, seq_len, num_features) -> (batch_size, num_features, seq_len)
        x = input.transpose(1, 2)
        local_dist, local_samples, global_dist, _ = self.encoder(x)
        decoded_output = self.decoder(local_samples).transpose(1, 2)

        return decoded_output, local_dist, global_dist


    def encode_for_cnn(self, input):
        """
        Deterministic latent map for CNN input.
        input shape: (batch_size, seq_len, num_features)
        returns shape: (batch_size, 1, latent_dim, seq_len)
        """
        input = input.squeeze(1).transpose(1,2)
        _, local_features, _, _ = self.encoder(input)
        return local_features.unsqueeze(1)


def extract_vae_features(vae: Autoencoder | None, data: torch.Tensor, batch_size: int, device: torch.device) -> np.ndarray:

    if vae is None:
        return data

    vae = vae.to(device)
    vae.eval()
    loader = DataLoader(TensorDataset(data), batch_size=batch_size, shuffle=False)
    outputs = []
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            z = vae.decoder(batch).cpu().numpy()
            outputs.append(z)
    return np.concatenate(outputs, axis=0)

class Encoder(nn.Module):
    def __init__(self, num_features, input_dim, latent_dim):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(num_features, input_dim // 4, kernel_size=3, stride=1),
            nn.Tanh(),
            nn.BatchNorm1d(input_dim // 4),
            nn.Conv1d(input_dim // 4, input_dim // 2, kernel_size=3, stride=1),
            nn.Tanh(),
            nn.BatchNorm1d(input_dim // 2),
            nn.Conv1d(input_dim // 2, input_dim, kernel_size=3, stride=1),
            nn.Tanh(),
            nn.BatchNorm1d(input_dim),
            nn.Conv1d(input_dim, 2 * input_dim, kernel_size=1, stride=1),
        )

        self.local_features = nn.Sequential(
            nn.Conv1d(num_features + input_dim, latent_dim, kernel_size=1, stride=1),
            nn.Tanh(),
            nn.BatchNorm1d(latent_dim),
            nn.Conv1d(latent_dim, latent_dim, kernel_size=1, stride=1),
            nn.Tanh(),
            nn.BatchNorm1d(latent_dim),
            nn.Conv1d(latent_dim, 2 * latent_dim, kernel_size=1, stride=1),
        )

    def forward(self, input):
        global_features = self.features(input)
        global_features = torch.mean(global_features, dim=2)
        global_features = global_features.unsqueeze(2)
        global_features = global_features.repeat(1, 1, input.size(2))

        global_dist = output_to_dist(global_features, dim=1)
        resized_samples = global_dist.rsample()

        local_features = self.local_features(
            torch.cat(
                (
                    F.dropout(input, p=0.2, training=self.training),
                    resized_samples,
                ),
                dim=1,
            )
        )

        local_dist = output_to_dist(local_features, dim=1)
        local_samples = local_dist.rsample()
        return local_dist, local_samples, global_dist, resized_samples


class Decoder(nn.Module):
    def __init__(self, num_features, latent_dim):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(latent_dim, num_features, kernel_size=1, stride=1),
            nn.Tanh(),
            nn.BatchNorm1d(num_features),
            nn.Conv1d(num_features, num_features, kernel_size=1, stride=1),
            nn.Tanh(),
            nn.BatchNorm1d(num_features),
            nn.Conv1d(num_features, num_features, kernel_size=1, stride=1),
            nn.Tanh(),
            nn.BatchNorm1d(num_features),
            nn.Conv1d(num_features, num_features, kernel_size=1, stride=1),
        )

    def forward(self, input):
        return self.features(input)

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
    beta_local=0.01,
    beta_global=0.01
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

        # Validation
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

        print(
            f"\nEpoch {epoch+1}/{epochs} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"Best: {best_val_loss:.6f}"
        )

        if stagnating_epochs >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    torch.save(model.state_dict(), save_path + "VAE.pt")

    plt.figure(figsize=(9, 5))
    plt.plot(train_losses, label="Training")
    plt.plot(val_losses, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Autoencoder training")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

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

    print("========== AUTOENCODER TEST ==========")
    print(f"Reconstruction MSE: {mse:.6f}")
    print(f"Reconstruction MAE: {mae:.6f}")

    print("\nPer-feature reconstruction errors:")

    for i, (mse_i, mae_i) in enumerate(zip(feature_mse, feature_mae)):
        print(
            f"Feature {i:3d}: "
            f"MSE={mse_i:.6f}, "
            f"MAE={mae_i:.6f}"
        )

    return reconstruction, feature_mse, feature_mae
