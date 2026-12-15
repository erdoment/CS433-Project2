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

logger: logging.Logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def train_CNN(
        train_data: np.ndarray,
        val_data: np.ndarray,
        train_labels: np.ndarray,
        val_labels: np.ndarray,
        model,
        criterion,
        optimizer,
        epochs,
        save_path: str,
        patience: int = 10,
        delta: float = 1e-5,
        batch_size: int = 64,
        device='cpu',
        vae: Autoencoder | None = None
        ) -> None:
    model.to(device)
    if vae is not None:
        vae = vae.to(device)
        vae.eval()


    train_data      = torch.tensor(train_data, dtype=torch.float32).unsqueeze(1)
    val_data        = torch.tensor(val_data, dtype=torch.float32).unsqueeze(1)
    train_labels    = torch.tensor(train_labels, dtype=torch.float32)
    val_labels      = torch.tensor(val_labels, dtype=torch.float32)
    
    train_dataset   = TensorDataset(train_data, train_labels)
    val_dataset     = TensorDataset(val_data, val_labels)
    train_loader    = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader      = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        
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
            latent_spectrum = encode_batch(spectrum, vae)
            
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
                latent_spectrum = encode_batch(spectrum, vae)
            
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
            logger.warning(f"\nEarly stopping due to validation loss not improving. {epoch=}")
            break
    if best_weights is not None: 
        model.load_state_dict(best_weights)
    torch.save(model.state_dict(), save_path + "weights.pt")

# Here to check the curves of training and validation loss to have insight in what to tweak
#     fig, loss_plot = plt.subplots()
#     loss_plot.plot(np.arange(1, epoch+1), train_losses[:epoch], label=f'Training loss')
#     loss_plot.plot(np.arange(1, epoch+1), val_losses[:epoch], label=f'Validation loss')
#     loss_plot.set_xlabel(f'Epoch [-]')
#     loss_plot.set_ylabel(r'$\mathcal{L}(\hat{x}, x^*)$')
#     loss_plot.grid(True)
#     loss_plot.legend()
#     loss_plot.loglog()
#     fig.savefig("./loss.png", dpi=300, bbox_inches='tight')

def test_model(
        model,
        test_data: np.ndarray,
        test_labels: np.ndarray,
        device='cpu',
        batch_size=64,
        vae: Autoencoder | None =None
    ) -> None:

    model.to(device)
    model.eval()
    if vae is not None:
        vae = vae.to(device)
        vae.eval()

    test_data = torch.tensor(test_data, dtype=torch.float32).unsqueeze(1)
    preds = []
    with torch.no_grad():
        for i in range(0, len(test_data), batch_size):
            batch = test_data[i:i + batch_size].to(device)
            preds.append(model(encode_batch(batch, vae)).cpu().numpy())
    preds = np.concatenate(preds, axis=0)

    feature_losses = np.mean((test_labels - preds) ** 2, axis=0)
    for i, loss in enumerate(feature_losses):
        logger.info(f"Feature {i}: {loss:.4f}")
    logger.info(f"MSE = {MSE(preds, test_labels)}")
    logger.info(f"MAE = {np.mean(np.abs(test_labels - preds)):.4f}")
    
    return

