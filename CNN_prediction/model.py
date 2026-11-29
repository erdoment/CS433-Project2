import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import wav2Spectrum
from torch.utils.data import TensorDataset, DataLoader

def MSE(x: np.ndarray, y: np.ndarray) -> np.float64:
    assert x.size == y.size, "Dimension mismatch in MSE calculation"
    return np.mean((x-y)**2)

class CNN(nn.Module):
    def __init__(self, hidden_dim=256, compounds=144) -> None:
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

            nn.AdaptiveAvgPool2d((4, 4)), # Potentially drop with inversely varying features are mapped too similarly because of averaging
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),

            nn.Linear(128 * 4 * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim // 2, compounds)
        )

    def forward(self, x):
        return self.regressor(self.features(x))

def train_CNN(
        train_data: np.ndarray,
        result_path: list[os.PathLike] | None,
        model,
        criterion,
        optimizer,
        epochs,
        save_path
        ) -> None:
    
    # Performs on the fly extraction otherwise
    on_the_fly: bool = result_path is None
    true_features: np.ndarray = np.empty_like(result_path)

    if not on_the_fly:
        for idx, file in enumerate(result_path):
            true_features[idx] = pd.read_csv(file).drop(["file", "start", "end"]) # Remove these three columns which obvioulsy don't have anything to do with the features
    else:
        from openSMILE_prediction.openSMILE_prediction import predict as predict_opensmile
        for idx, file in enumerate(train_data):
            true_features[idx] = predict_opensmile(file).drop(["file", "start", "end"])

    train_data = torch.tensor(train_data, dtype=torch.float32).unsqueeze(1)
    true_features = torch.tensor(true_features, dtype=torch.float32)
    
    
    dataset = TensorDataset(train_data, true_features)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    losses: np.ndarray = np.empty(epochs)
    model.train()

    for epoch in tqdm(range(epochs), desc="Training..."):
        epoch_loss: float = 0.
        for spectrum, features in loader:
            optimizer.zero_grad()
            pred = model(spectrum)
            loss = criterion(pred, features)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        losses[epoch] = epoch_loss/len(loader)
    
    model.state_dict()
    torch.save(model.state_dict(), save_path + "weights.pt")

    _, loss_plot = plt.subfigures(constrained_layout=True)
    loss_plot.plot(losses, np.arange(epochs), label=f'Training loss')
    loss_plot.set_xlabel(f'Epoch [-]')
    loss_plot.set_ylabel(r'$\mathcal L(\hat x, x^*)$')
    loss_plot.grid(True)
    plt.show()


def test_model(model, test_data: np.ndarray, test_labels: np.ndarray) -> None:
    with torch.no_grad():
        test_data = torch.tensor(test_data, dtype=torch.float32).unsqueeze(1)
        test_labels = torch.tensor(test_labels)
        
        log_preds = model(test_data)
        print("====== Does it suck ? =======")
        print(f"MSE = {MSE(log_preds, test_labels)}")

    return


if __name__ == '__main__':
    from paths import CONFIG_PATH
    import yaml

    with open(CONFIG_PATH) as config_path:
        config = yaml.safe_load(config_path)
    
    data_path = config["path"]["original_audio"]
    labels_path = config["path"]["opensmile_feature_prediction_path"]
    model_save_path = config["path"]["CNN_weigths_path"]
    

    valid_data_files = [
                file for file in os.scandir(data_path) 
                if file.is_file() and file.name.lower().endswith('.wav')
            ]

    N_files = len(valid_data_files)
    arrangement = np.arange(N_files)
    np.random.shuffle(arrangement)

    # Note: since this is pretty restrained as a data set in terms of different samples,
    # maybe we should find a way to split up the samples themselves or generate more (healthy) samples 

    # Will look for a opensmile feature extraction file with the same name as the audio if path is not None,

    # Split data three ways: training 60%, validation 20%, test 20%
    train_end = int(N_files*0.6)
    val_end = int(N_files*0.8)
    train   = arrangement[:train_end]
    val     = arrangement[train_end:val_end]
    test    = arrangement[val_end:]
    
    
    freq, times, spectrogram = wav2Spectrum(valid_data_files)
    
    model = CNN()
    
    train_CNN(
            spectrogram[:,:,train],
            labels_path[train],
            model,
            nn.MSELoss(),
            torch.optim.Adam(model.parameters(), lr=0.001),
            int(1e2),
            model_save_path 
            )

    test_model(model, spectrogram[:,:,test], labels_path[test])
