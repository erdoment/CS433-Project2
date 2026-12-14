import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from TCN.data import load_datasets, load_voicebank_datasets
from TCN.model import TCN, get_device, test_model, train_TCN
from TCN.plots import plot_loss_curve, plot_per_feature_r, plot_trajectory

TRAIN = True
TRAIN_ON = "pvqd"  # "pvqd" or "voicebank"
MASK = sys.argv[1] if len(sys.argv) > 1 else "balanced"  # same as the CNN: "healthy", "path" or "balanced"
FRONTEND = "stft"  # "stft" or "conv"
OUT = Path(__file__).resolve().parent
PLOTS_DIR = OUT / "results"
PLOTS_DIR.mkdir(exist_ok=True)

torch.manual_seed(42)
device = get_device()
model = TCN(frontend=FRONTEND)

if TRAIN_ON == "pvqd":
    train_set, val_set, test_set, normalizer = load_datasets(mask=MASK, seed=42)
    vb_test_set = None
    weights_name = f"tcn_{MASK}_weights.pt"
    prefix = f"{MASK}_"
    epochs = 300  # upper limit, early stopping (patience 10) ends the run
else:
    train_set, val_set, vb_test_set, test_set, normalizer = load_voicebank_datasets(seed=42)
    weights_name = "tcn_voicebank_weights.pt"
    prefix = "voicebank_"
    epochs = 30

if TRAIN:
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_losses, val_losses = train_TCN(
        train_set,
        val_set,
        model,
        criterion=criterion,
        optimizer=optimizer,
        epochs=epochs,
        save_path=OUT,
        weights_name=weights_name,
        device=device,
    )
    plot_loss_curve(train_losses, val_losses, PLOTS_DIR / f"{prefix}loss_curve.png")
else:
    weights = torch.load(OUT / weights_name, map_location=device)
    model.load_state_dict(weights)

if vb_test_set is not None:
    print("\n--- VoiceBank test (in-domain healthy) ---")
    test_model(model, vb_test_set, normalizer, device)
    print("\n--- PVQD test (cross-domain healthy vs pathological) ---")

res = test_model(model, test_set, normalizer, device)
plot_per_feature_r(res["feature_names"], res["pearson_r"], PLOTS_DIR / f"{prefix}test_results.png")
plot_trajectory(
    res["sample_pred"],
    res["sample_target"],
    res["feature_names"],
    res["sample_name"],
    PLOTS_DIR / f"{prefix}test_trajectory.png",
)
