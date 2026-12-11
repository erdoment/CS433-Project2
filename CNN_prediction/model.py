import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import MSE
from torch.utils.data import TensorDataset, DataLoader
import logging
from autoencoder import extract_vae_features, Autoencoder

logger: logging.Logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)


class CNN(nn.Module):
    def __init__(self, hidden_dim=64, compounds=25) -> None:
        super().__init__()
        self.weights = None
        self.features = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((40, 6)), # Potentially drop with inversely varying features are mapped too similarly because of averaging
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),

            nn.Linear(128 * 40 * 6, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(hidden_dim // 2, compounds)
        )

    def forward(self, x):
        return self.regressor(self.features(x))

def train_CNN(
        train_data: np.ndarray,
        val_data: np.ndarray,
        train_labels: np.ndarray,
        val_labels: np.ndarray,
        model,
        criterion,
        optimizer,
        epochs,
        save_path,
        patience = 10,
        delta = 1e-5,
        batch_size = 64,
        device='cpu',
        vae=None
        ) -> None:
    model.to(device)
    if vae is not None:
        vae = vae.to(device)
        vae.eval()

    # Performs on the fly extraction otherwise

    train_data      = torch.tensor(train_data, dtype=torch.float32).unsqueeze(1)
    val_data        = torch.tensor(val_data, dtype=torch.float32).unsqueeze(1)
    train_labels    = torch.tensor(train_labels, dtype=torch.float32)
    val_labels      = torch.tensor(val_labels, dtype=torch.float32)
    
    train_dataset   = TensorDataset(train_data, train_labels)
    val_dataset     = TensorDataset(val_data, val_labels)
    train_loader    = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader      = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    def prepare_input(batch: torch.Tensor) -> torch.Tensor:
            if vae is not None:
                with torch.no_grad():
                    x = batch.squeeze(1).transpose(1, 2)
                    _, local_samples, _, _ = vae.encoder(x)
                    return local_samples.unsqueeze(1)
            return batch

    best_val_loss = float('inf')
    stagnating_epochs = 0
    best_weights = None

    train_losses: np.ndarray = np.empty(epochs)
    val_losses: np.ndarray = np.empty(epochs)

    for epoch in tqdm(range(epochs), desc="Training..."):
        model.train()
        epoch_loss: float = 0.

        for spectrum, features in train_loader:
            spectrum = spectrum.to(device)
            features = features.to(device)
            latent_spectrum = prepare_input(spectrum)
            
            optimizer.zero_grad()
            pred = model(latent_spectrum)
            loss = criterion(pred, features)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_losses[epoch] = epoch_loss/len(train_loader)
        
        model.eval()
        epoch_loss: float = 0

        with torch.no_grad():
            for spectrum, features in val_loader:
                spectrum = spectrum.to(device)
                features = features.to(device)
                latent_spectrum = prepare_input(spectrum)
            
                pred = model(latent_spectrum)
                loss = criterion(pred, features)
                epoch_loss += loss.item()

        val_losses[epoch] = min(epoch_loss / len(val_loader), 1e10)
        
        # Early stopping on validation loss not improving
        if val_losses[epoch] < best_val_loss - delta:

            best_val_loss = val_losses[epoch]
            stagnating_epochs = 0

            best_weights = {
                    k: v.detach().clone()
                    for k, v in model.state_dict().items()
                    }
        else:
            stagnating_epochs += 1

        if stagnating_epochs >= patience:
            print(f"\nEarly stopping due to validation loss not improving. {epoch=}")
            break
    if best_weights is not None: 
        model.load_state_dict(best_weights)
    torch.save(model.state_dict(), save_path + "weights.pt")

    _, loss_plot = plt.subplots()
    loss_plot.plot(np.arange(1, epoch+1), train_losses[:epoch], label=f'Training loss')
    loss_plot.plot(np.arange(1, epoch+1), val_losses[:epoch], label=f'Validation loss')
    loss_plot.set_xlabel(f'Epoch [-]')
    loss_plot.set_ylabel(r'$\mathcal{L}(\hat{x}, x^*)$')
    loss_plot.grid(True)
    loss_plot.legend()
    loss_plot.loglog()
    
    plt.show()


def test_model(model, test_data: np.ndarray, test_labels: np.ndarray, device='cpu', vae=None) -> None:
    model.to(device)
    model.eval()
    if vae is not None:
        vae = vae.to(device)
        vae.eval()

    with torch.no_grad():
        test_data = torch.tensor(test_data, dtype=torch.float32).to(device)
        latent_spectrum = prepare_input(spectrum)
        
        log_preds =model(latent_spectrum).cpu().numpy()
        print("====== Does it suck ? =======")

        feature_losses = np.mean((test_labels - log_preds)**2, axis=0)

        for i, loss in enumerate(feature_losses):
            print(f"Feature {i}: {loss:.4f}")

        print(f"MSE = {MSE(log_preds, test_labels)}")

    return

