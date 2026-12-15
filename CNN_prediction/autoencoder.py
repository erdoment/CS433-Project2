####################################################################################
# Adapted from https://github.com/muqiaoy/eGeMAPS_estimator/blob/main/model/vae.py #
####################################################################################

# The original code for the VAE is pretty scattered across different files. To avoid to overload
# This small replica, I manually made some operations such as the transpososition of tensors
# Therefore this code may be a bit messy looking as it is a lot of bootstrapping. To get a better 
# overview of the architecture and how it works, kindly follow the above-given link to the original files

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import copy
import numpy as np

def encode_batch(batch, vae=None):
    """Returns the batch when piped through the encoder and just returns the batch if there is no encoder"""
    if vae is None:
        return batch
    with torch.no_grad():
        x = batch.squeeze(1).transpose(1, 2)      # (B, F, T)
        local_dist, _, _, _ = vae.encoder(x)
        return local_dist.loc.transpose(1, 2)     # (B, T, latent)
        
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



class VAE_model(nn.Module):
    def __init__(self, compounds, latent_dim, hidden=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(latent_dim, hidden, kernel_size=1),
            nn.Tanh(),
            nn.BatchNorm1d(hidden),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.Tanh(),
            nn.BatchNorm1d(hidden),
        )
        self.out = nn.Linear(hidden, compounds)

    def forward(self, z):               # z: (B, T, latent_dim)
        h = self.features(z.transpose(1, 2))   # (B, hidden, T)
        return self.out(h.mean(dim=2))         # (B, compounds)

