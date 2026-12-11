import numpy as np
import torch
import torch.nn as nn
import yaml
from paths import CONFIG_PATH
from utils import import_data_labels
from model import CNN, train_CNN, test_model
from autoencoder import Autoencoder

with open(CONFIG_PATH) as config_path:
    config = yaml.safe_load(config_path)

model_save_path = config["paths"]["CNN_weigths_path"]

X_train, X_val, X_test, Y_train, Y_val, Y_test = import_data_labels(mask="balanced")

model = CNN(compounds=Y_train.shape[1])
baseline = np.mean(Y_train, axis=0)

baseline_loss = np.mean((Y_val - baseline)**2)

print("Baseline:", baseline_loss)

#     LLDs = pd.read_csv(labels_files[0]).keys()

use_best_weights: bool = True
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

do_training: bool = True
use_vae: bool = False

if do_training: 
    if use_vae:

        vae_weights_path = config["paths"].get("VAE_weights_path", "./CNN_prediction/VAE.pt")

        num_features = X_train.shape[-1]
        vae_input_dim = 64
        vae_latent_dim = 16

        vae = Autoencoder(
            num_features=num_features,
            input_dim=vae_input_dim,
            latent_dim=vae_latent_dim,
        ).to(device)
        vae.load_state_dict(torch.load(vae_weights_path, map_location=device))
        vae.eval()

        train_CNN(
            X_train,
            X_val,
            Y_train,
            Y_val,
            model,
            nn.L1Loss(),
            torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4),
            int(1e3),
            model_save_path,
            vae=vae,
            patience=10,
            delta=1e-5,
            batch_size=64,
            device=device,
        )
        test_model(model, X_test, Y_test, vae=vae, device=device)

    else:
        train_CNN(
                X_train,
                X_val,
                Y_train,
                Y_val,
                model,
                nn.L1Loss(),
                torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4),
                int(1e3),
                model_save_path,
                patience = 10,
                delta=1e-5,
                batch_size=64,
                device=device
            )
        test_model(model, X_test, Y_test, device=device)


else:
    weights_name = "weights.pt"
    weights = config["paths"]["CNN_weigths_path"] + weights_name
    model.load_state_dict(torch.load(weights))


