from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from TCN.data import HOP, N_FEATURES, pad_collate


class TCN(nn.Module):
    def __init__(self, frontend="stft", channels=128, dilations=(1, 2, 4, 8, 16), n_features=N_FEATURES):
        super().__init__()
        if frontend == "stft":
            self.frontend = STFTFrontend(channels)
        else:
            self.frontend = ConvFrontend(channels)

        blocks = []
        for d in dilations:
            blocks.append(TCNBlock(channels, dilation=d))
        self.blocks = nn.Sequential(*blocks)

        self.head = nn.Conv1d(channels, n_features, kernel_size=1)

    def forward(self, audio):
        # B = batch size, N = number of 10 ms frames, C = channels
        # audio: (B, N * 160)
        x = self.frontend(audio)  # (B, C, N)
        x = self.blocks(x)        # (B, C, N)
        x = self.head(x)          # (B, 25, N)
        return x.transpose(1, 2)  # (B, N, 25)


class TCNBlock(nn.Module):
    def __init__(self, channels, dilation, kernel_size=3, dropout=0.1):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=pad),
            ChannelLayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=pad),
            ChannelLayerNorm(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
    #residuall skip
    def forward(self, x):
        return x + self.net(x)


# give model the freq information
class STFTFrontend(nn.Module):
   
    def __init__(self, channels, n_fft=512, win_length=400):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length))
        self.proj = nn.Sequential(
            nn.Conv1d(n_fft // 2 + 1, channels, kernel_size=1),
            ChannelLayerNorm(channels),
            nn.GELU(),
        )

    def forward(self, audio):
        pad = (self.n_fft - HOP) // 2
        padded = F.pad(audio, (pad, pad))
        spec = torch.stft(
            padded,
            n_fft=self.n_fft,
            hop_length=HOP,
            win_length=self.win_length,
            window=self.window,
            center=False,
            return_complex=True,
        )
        mag = torch.log1p(spec.abs())
        return self.proj(mag)


# learn filters directly from raw audio
class ConvFrontend(nn.Module):
    def __init__(self, channels, kernel_size=400):
        super().__init__()
        pad = (kernel_size - HOP) // 2
        self.conv = nn.Conv1d(1, channels, kernel_size, stride=HOP, padding=pad)
        self.norm = ChannelLayerNorm(channels)

    def forward(self, audio):
        x = audio.unsqueeze(1)
        x = self.conv(x)
        x = self.norm(x)
        return F.gelu(x)


class ChannelLayerNorm(nn.Module):
    # normalize across channels at each frame so padding does not affect real frames
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.norm(x)
        return x.transpose(1, 2)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_frames = 0

    with torch.set_grad_enabled(is_train):
        for audio, targets, mask, _ in loader:
            audio = audio.to(device)
            targets = targets.to(device)
            mask = mask.to(device)

            preds = model(audio)
            loss = criterion(preds[mask], targets[mask])

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            n_frames = mask.sum().item()
            total_loss += loss.item() * n_frames
            total_frames += n_frames

    return total_loss / total_frames


def train_TCN(
    train_set,
    val_set,
    model,
    criterion,
    optimizer,
    epochs,
    save_path,
    weights_name="tcn_weights.pt",
    patience=10,
    delta=1e-5,
    batch_size=32,
    device="cpu",
):
    model.to(device)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=pad_collate)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False, collate_fn=pad_collate)

    best_loss = float("inf")
    best_weights = None
    bad_epochs = 0
    train_losses = []
    val_losses = []

    for epoch in tqdm(range(1, epochs + 1)):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss = run_epoch(model, val_loader, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_loss - delta:
            best_loss = val_loss
            bad_epochs = 0
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                
                break

    model.load_state_dict(best_weights)
    torch.save(model.state_dict(), Path(save_path) / weights_name)
    return train_losses, val_losses


def test_model(model, test_set, normalizer, device="cpu", source_normalizer=None):
    # source_normalizer: z-scores the model was trained with, if not the test set's own (VoiceBank model on PVQD)
    model.to(device)
    model.eval()

    preds = []
    targets = []
    health_labels = []
    test_loader = DataLoader(test_set, batch_size=16, shuffle=False, collate_fn=pad_collate)

    with torch.no_grad():
        for audio, y, mask, health in test_loader:
            out = model(audio.to(device)).cpu()
            for i in range(len(health)):
                preds.append(out[i][mask[i]].numpy())
                targets.append(y[i][mask[i]].numpy())
            health_labels.extend(health)

    if source_normalizer is not None:
        assert source_normalizer.feature_names == normalizer.feature_names
        preds = [normalizer.normalize(source_normalizer.denormalize(p)) for p in preds]

    feature_names = normalizer.feature_names
    all_preds = np.concatenate(preds)
    all_targets = np.concatenate(targets)

    # L1 on z-scored targets at the CNN's test frames, so it can go next to the CNN's numbers:
    # create_windows in utils.py keeps the centre of each 25-frame window, every 10th frame,
    # over min(spectrogram frames, label frames), with 20 ms spectrogram windows
    cnn_preds = []
    cnn_targets = []
    for p, t, rec in zip(preds, targets, test_set.records):
        n_spec = (sf.info(rec["wav"]).frames - 320) // HOP + 1
        rows = np.arange(12, min(n_spec, len(t)) - 12, 10)
        cnn_preds.append(p[rows])
        cnn_targets.append(t[rows])
    cnn_preds = np.concatenate(cnn_preds)
    cnn_targets = np.concatenate(cnn_targets)
    l1 = np.mean(np.abs(cnn_preds - cnn_targets), axis=0)

    mae = np.mean(np.abs(normalizer.denormalize(all_preds) - normalizer.denormalize(all_targets)), axis=0)
    corrs = []
    for i, name in enumerate(feature_names):
        r = np.corrcoef(all_preds[:, i], all_targets[:, i])[0, 1]
        corrs.append(r)
        print(f"{name:30s}  r = {r:.3f}  MAE = {mae[i]:.3f}  L1 = {l1[i]:.3f}")

    overall_mse = np.mean((all_preds - all_targets) ** 2)
    print(f"\nAll speakers: MSE = {overall_mse:.4f}, mean r = {np.mean(corrs):.3f}")
    print(
        f"CNN test frames ({len(cnn_targets)}): baseline L1 = {np.mean(np.abs(cnn_targets)):.3f}, "
        f"L1 = {l1.mean():.3f}, MSE = {np.mean((cnn_preds - cnn_targets) ** 2):.3f}"
    )

    for group in ("healthy", "pathological"):
        group_preds = []
        group_targets = []
        for p, t, h in zip(preds, targets, health_labels):
            if h == group:
                group_preds.append(p)
                group_targets.append(t)

        if not group_preds:
            continue

        gp = np.concatenate(group_preds)
        gt = np.concatenate(group_targets)
        group_rs = [np.corrcoef(gp[:, i], gt[:, i])[0, 1] for i in range(len(feature_names))]
        group_mse = np.mean((gp - gt) ** 2)
        print(f"{group.capitalize()}: MSE = {group_mse:.4f}, mean r = {np.mean(group_rs):.3f}")

    return {
        "feature_names": feature_names,
        "pearson_r": [float(r) for r in corrs],
        "l1": [float(x) for x in l1],
        "baseline_l1": float(np.mean(np.abs(cnn_targets))),
        "sample_pred": normalizer.denormalize(preds[0]),
        "sample_target": normalizer.denormalize(targets[0]),
        "sample_name": f"{test_set.records[0]['name']} ({health_labels[0]})",
    }
