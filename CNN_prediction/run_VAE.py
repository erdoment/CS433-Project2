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
from train_VAE import train_autoencoder, test_autoencoder
from autoencoder import Autoencoder
from paths import CONFIG_PATH
import argparse

with open(CONFIG_PATH) as config_path:
    config = yaml.safe_load(config_path)

parser = argparse.ArgumentParser()
parser.add_argument('--train', action='store_true')
parser.add_argument('--mask', type=str, default='balanced', choices=['healthy', 'path', 'balanced', 'noise'], help="Which file distribution to use")

args = parser.parse_args()
do_training: bool   = args.train # Train the weights or evaluate them

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


X_train, X_val, X_test, Y_train, Y_val, Y_test = import_data_labels(mask=args.mask)

num_features = X_train.shape[-1]
input_dim = 64   # Global latent dimension
latent_dim = 16  # Local latent dimension

model = Autoencoder(
    num_features=num_features,
    input_dim=input_dim,
    latent_dim=latent_dim,
)

model_save_path = config["paths"]["CNN_weigths_path"]

if do_training:


    model = Autoencoder(
        num_features=num_features,
        input_dim=input_dim,
        latent_dim=latent_dim,
    )
    
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )
    model = train_autoencoder(
                model, 
                X_train, 
                X_val, 
                criterion, 
                optimizer, 
                300, 
                model_save_path,
                patience = 100,
                delta=1e-5,
                batch_size=128,
                beta_local=0.01,
                beta_global=0.01,
                device=device
            )

    reconstruction, feature_mse, feature_mae = test_autoencoder(
        model,
        X_test,
        device=device
    )

else:
    reconstruction, feature_mse, feature_mae = test_autoencoder(
        model,
        X_test,
        device=device
    )
