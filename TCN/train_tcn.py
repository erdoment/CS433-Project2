import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from TCN.data import load_datasets, load_voicebank_datasets
from TCN.model import TCN, get_device, test_model, train_TCN
from TCN.plots import plot_loss_curve, plot_per_feature_r, plot_trajectory

parser = argparse.ArgumentParser()
parser.add_argument("data", nargs="?", default="balanced", help="healthy, path or balanced (PVQD, same split as the CNN), or voicebank")
parser.add_argument("--conv", action="store_true", help="learned Conv1d front end instead of the STFT")
parser.add_argument("--eval", action="store_true", help="load saved weights and only test")
args = parser.parse_args()

name = args.data + ("_conv" if args.conv else "")
OUT = Path(__file__).resolve().parent
PLOTS_DIR = OUT / "results"
PLOTS_DIR.mkdir(exist_ok=True)

torch.manual_seed(42)
device = get_device()
model = TCN(frontend="conv" if args.conv else "stft")
weights_name = f"tcn_{name}_weights.pt"

if args.data == "voicebank":
    train_set, val_set, test_set, normalizer = load_voicebank_datasets(seed=42)
else:
    train_set, val_set, test_set, normalizer = load_datasets(mask=args.data, seed=42)

if args.eval:
    model.load_state_dict(torch.load(OUT / weights_name, map_location=device))
else:
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_losses, val_losses = train_TCN(
        train_set,
        val_set,
        model,
        criterion=criterion,
        optimizer=optimizer,
        epochs=300,  # upper limit, early stopping (patience 10) ends the run
        save_path=OUT,
        weights_name=weights_name,
        device=device,
    )
    print(f"stopped after {len(train_losses)} epochs")
    plot_loss_curve(train_losses, val_losses, PLOTS_DIR / f"{name}_loss_curve.png")


def report(res, tag):
    plot_per_feature_r(res["feature_names"], res["pearson_r"], PLOTS_DIR / f"{tag}_test_results.png")
    plot_trajectory(
        res["sample_pred"],
        res["sample_target"],
        res["feature_names"],
        res["sample_name"],
        PLOTS_DIR / f"{tag}_test_trajectory.png",
    )
    metrics = {k: res[k] for k in ("feature_names", "pearson_r", "l1", "baseline_l1")}
    (PLOTS_DIR / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=1))


if args.data == "voicebank":
    print("--- VoiceBank test (in-domain) ---")
    test_model(model, test_set, normalizer, device)
    # the CNN's PVQD test sets, in each split's own z-scores so L1 lines up with the CNN table
    for mask in ("healthy", "balanced"):
        print(f"\n--- PVQD {mask} test set (cross-domain) ---")
        _, _, pvqd_test, pvqd_normalizer = load_datasets(mask=mask, seed=42)
        res = test_model(model, pvqd_test, pvqd_normalizer, device, source_normalizer=normalizer)
        report(res, f"{name}_on_{mask}")
else:
    report(test_model(model, test_set, normalizer, device), name)
