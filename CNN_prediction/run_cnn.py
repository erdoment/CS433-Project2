import sys
import os

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
import numpy as np
import torch
import torch.nn as nn
import yaml
from paths import CONFIG_PATH
from utils import import_data_labels
from model import CNN 
from train_cnn import train_CNN, test_model
from autoencoder import Autoencoder, VAE_model
from frequency_net_model import FreqNet
import logging
import argparse

logger: logging.Logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


with open(CONFIG_PATH) as config_path:
    config = yaml.safe_load(config_path)

parser = argparse.ArgumentParser()
parser.add_argument('--train', action='store_true')
parser.add_argument('--vae', action='store_true')
parser.add_argument('--freqnet', action='store_true')
parser.add_argument('--mask', type=str, default='noise', choices=['healthy', 'path', 'balanced', 'noise'], help="Which file distribution to use")
parser.add_argument('--noisy', action='store_true')
args = parser.parse_args()

do_training: bool   = args.train   # Train the weights or evaluate them
use_vae: bool       = args.vae     # Use the VAE 
use_freq_net: bool  = args.freqnet # Use general model or frequency net model

model_save_path = config["paths"]["CNN_weigths_path"]

X_train, X_val, X_test, Y_train, Y_val, Y_test = import_data_labels(mask=args.mask, use_noisy=args.noisy)

model = FreqNet() if use_freq_net else CNN(in_shape=X_train.shape[1:], compounds=Y_train.shape[1])

baseline = np.mean(Y_train, axis=0)
baseline_loss = np.mean(np.abs(Y_val - baseline))

logger.info(f"Baseline: {baseline_loss}")

#     LLDs = pd.read_csv(labels_files[0]).keys()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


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
        
        model = VAE_model(num_features, vae_latent_dim)

        train_CNN(
            X_train,
            X_val,
            Y_train,
            Y_val,
            model,
            nn.L1Loss(),
            torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4),
            300,
            model_save_path,
            vae=vae,
            patience=10,
            delta=1e-5,
            batch_size=256,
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
                torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-6),
                300,
                model_save_path,
                patience = 30,
                delta=1e-5,
                batch_size=256,
                device=device
            )
        test_model(model, X_test, Y_test, device=device)


else:
    X_all = np.concatenate((X_train, X_val, X_test), axis=0)
    Y_all = np.concatenate((Y_train, Y_val, Y_test), axis=0)

    weights = config["paths"]["CNN_weigths_path"]
    model.load_state_dict(torch.load(weights, map_location=device))
    test_model(model, X_all, Y_all)

